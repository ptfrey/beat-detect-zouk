//! Zero-dependency in-memory ONNX graph optimizer for Beat This! models.
//!
//! Why in memory at session load time:
//! - Keeps the on-disk `.onnx` model 100% pure standard ONNX opset 17 (preserving full Apple
//!   CoreML MLProgram compatibility on macOS) and automatically accelerates any compatible
//!   Beat This! model passed via `--model`.
//! - **DirectML (`FuseTarget::DirectMl`)**: Rewrites attention blocks to zero-transpose
//!   `Split -> Gather-RoPE -> com.microsoft::MultiHeadAttention -> Sigmoid gate`, fuses RMSNorm
//!   into `SimplifiedLayerNormalization` (`epsilon = 1e-5` in FP16), scales static batch size
//!   (`B = 1` or `B = 4`), and converts weights/activations to FP16 with FP32 I/O boundary casts
//!   so the entire network compiles into a single `DmlFusedNode` (~2.4-2.6x faster than FP32 MHA).
//! - **CPU (`FuseTarget::Cpu`)**: Rewrites attention blocks to zero-transpose fused `QKV+Gates`
//!   `MatMul -> Split`, `com.microsoft::RotaryEmbedding` (0D scalar `position_ids`),
//!   `com.microsoft::MultiHeadAttention`, `SkipSimplifiedLayerNormalization` +
//!   `SimplifiedLayerNormalization`, and exact `com.microsoft::BiasGelu` (~1.33-1.44x faster CPU
//!   inference with exact FP32 accuracy and ~2x faster session load).

use std::collections::{HashMap, HashSet};

// Wire types in protobuf binary encoding.
const WIRE_VARINT: u32 = 0;
const WIRE_FIXED64: u32 = 1;
const WIRE_LEN: u32 = 2;
const WIRE_FIXED32: u32 = 5;

// ONNX AttributeProto::AttributeType values.
const ATTR_FLOAT: u64 = 1;
const ATTR_INT: u64 = 2;
const ATTR_INTS: u64 = 7;

// ONNX TensorProto::DataType values.
const TENSOR_FLOAT: u64 = 1;
const TENSOR_INT64: u64 = 7;
const TENSOR_FLOAT16: u64 = 10;

/// Backend-specific graph optimization target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuseTarget {
    /// Windows DirectML: zero-transpose MHA + Gather-RoPE + SimplifiedLN + optional FP16 & batching.
    DirectMl { fp16: bool, batch_size: usize },
    /// Cross-platform CPU: zero-transpose MHA + fused QKV+Gates + RotaryEmbedding + SkipSLN + exact BiasGelu.
    Cpu,
}

/// Optimize raw ONNX protobuf bytes in memory for `target`.
///
/// Returns `Some(optimized_bytes)` when at least one optimization pass applies, or `None` if the
/// model does not match or cannot be parsed.
pub fn optimize_for_target(onnx_bytes: &[u8], target: FuseTarget) -> Option<Vec<u8>> {
    let mut top_fields: Vec<(u32, u32, &[u8])> = Vec::new();
    let mut graph_idx: Option<usize> = None;
    let mut has_ms_domain = false;

    let mut pos = 0;
    while pos < onnx_bytes.len() {
        let (field_num, wire_type, raw_val, next) = read_field(onnx_bytes, pos)?;
        if field_num == 7 && wire_type == WIRE_LEN {
            graph_idx = Some(top_fields.len());
        } else if field_num == 8 && wire_type == WIRE_LEN && opset_is_ms(raw_val) {
            has_ms_domain = true;
        }
        top_fields.push((field_num, wire_type, raw_val));
        pos = next;
    }

    let g_idx = graph_idx?;
    let (new_graph, needs_ms_domain) = optimize_graph(top_fields[g_idx].2, target)?;

    let mut out = Vec::with_capacity(new_graph.len() + 4096);
    for (i, &(field_num, wire_type, raw_val)) in top_fields.iter().enumerate() {
        if i == g_idx {
            write_len_field(&mut out, 7, &new_graph);
        } else {
            write_raw_field(&mut out, field_num, wire_type, raw_val);
        }
    }
    if needs_ms_domain && !has_ms_domain {
        let mut opset = Vec::with_capacity(24);
        write_len_field(&mut opset, 1, b"com.microsoft");
        write_varint_field(&mut opset, 2, 1);
        write_len_field(&mut out, 8, &opset);
    }

    Some(out)
}

/// Legacy entrypoint: fuse SDPA blocks into `com.microsoft::MultiHeadAttention` in FP32.
pub fn fuse_sdpa_to_mha(onnx_bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let bytes = optimize_for_target(
        onnx_bytes,
        FuseTarget::DirectMl { fp16: false, batch_size: 1 },
    )?;
    // Count emitted MultiHeadAttention nodes as an approximate count for callers/tests.
    let cnt = bytes
        .windows(b"MultiHeadAttention".len())
        .filter(|w| *w == b"MultiHeadAttention")
        .count();
    (cnt > 0).then_some((bytes, cnt))
}

#[derive(Clone)]
struct GraphNode {
    raw: Option<Vec<u8>>, // None when modified or newly constructed; encoded from fields
    name: String,
    op_type: String,
    domain: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    // Raw AttributeProto blobs preserved verbatim when `raw` is None (or replaced explicitly)
    attrs_raw: Vec<Vec<u8>>,
    // Parsed convenience attributes
    perm: Option<Vec<i64>>,
    cast_to: Option<u64>,
    const_i64: Option<Vec<i64>>,
}

impl GraphNode {
    fn from_raw(bytes: &[u8]) -> Option<Self> {
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut name = String::new();
        let mut op_type = String::new();
        let mut domain = String::new();
        let mut attrs_raw = Vec::new();
        let mut perm = None;
        let mut cast_to = None;
        let mut const_i64 = None;

        let mut pos = 0;
        while pos < bytes.len() {
            let (f, w, val, next) = read_field(bytes, pos)?;
            if w == WIRE_LEN {
                match f {
                    1 => inputs.push(std::str::from_utf8(val).ok()?.to_string()),
                    2 => outputs.push(std::str::from_utf8(val).ok()?.to_string()),
                    3 => name = std::str::from_utf8(val).ok()?.to_string(),
                    4 => op_type = std::str::from_utf8(val).ok()?.to_string(),
                    5 => {
                        parse_attribute(val, &mut perm, &mut cast_to, &mut const_i64);
                        attrs_raw.push(val.to_vec());
                    }
                    7 => domain = std::str::from_utf8(val).ok()?.to_string(),
                    _ => {}
                }
            }
            pos = next;
        }

        Some(Self {
            raw: Some(bytes.to_vec()),
            name,
            op_type,
            domain,
            inputs,
            outputs,
            attrs_raw,
            perm,
            cast_to,
            const_i64,
        })
    }

    fn make(
        op_type: &str,
        domain: &str,
        name: String,
        inputs: Vec<String>,
        outputs: Vec<String>,
        attrs_raw: Vec<Vec<u8>>,
    ) -> Self {
        Self {
            raw: None,
            name,
            op_type: op_type.to_string(),
            domain: domain.to_string(),
            inputs,
            outputs,
            attrs_raw,
            perm: None,
            cast_to: None,
            const_i64: None,
        }
    }

    fn encode(&self) -> Vec<u8> {
        if let Some(ref r) = self.raw {
            return r.clone();
        }
        let mut node = Vec::with_capacity(128);
        for inp in &self.inputs {
            write_len_field(&mut node, 1, inp.as_bytes());
        }
        for out in &self.outputs {
            write_len_field(&mut node, 2, out.as_bytes());
        }
        if !self.name.is_empty() {
            write_len_field(&mut node, 3, self.name.as_bytes());
        }
        write_len_field(&mut node, 4, self.op_type.as_bytes());
        for a in &self.attrs_raw {
            write_len_field(&mut node, 5, a);
        }
        if !self.domain.is_empty() {
            write_len_field(&mut node, 7, self.domain.as_bytes());
        }
        node
    }
}

#[derive(Clone)]
enum InitData<'a> {
    RawRef(&'a [u8]),
    Owned(Vec<u8>),
}

#[derive(Clone)]
struct ParsedInit<'a> {
    name: String,
    dims: Vec<i64>,
    data_type: u64,
    // Keep original encoded TensorProto bytes when unmodified for zero-copy emission
    raw_proto: InitData<'a>,
}

impl<'a> ParsedInit<'a> {
    fn from_raw(bytes: &'a [u8]) -> Option<Self> {
        let mut name = String::new();
        let mut dims = Vec::new();
        let mut data_type = 0u64;
        let mut pos = 0;
        while pos < bytes.len() {
            let (f, w, val, next) = read_field(bytes, pos)?;
            match (f, w) {
                (1, WIRE_VARINT) => dims.push(read_varint(val, 0)?.0 as i64),
                (1, WIRE_LEN) => {
                    let mut p = 0;
                    while p < val.len() {
                        let (v, np) = read_varint(val, p)?;
                        dims.push(v as i64);
                        p = np;
                    }
                }
                (2, WIRE_VARINT) => data_type = read_varint(val, 0)?.0,
                (8, WIRE_LEN) => name = std::str::from_utf8(val).ok()?.to_string(),
                _ => {}
            }
            pos = next;
        }
        Some(Self { name, dims, data_type, raw_proto: InitData::RawRef(bytes) })
    }

    fn as_proto_bytes(&self) -> &[u8] {
        match &self.raw_proto {
            InitData::RawRef(s) => s,
            InitData::Owned(v) => v.as_slice(),
        }
    }

    fn read_f32(&self) -> Option<Vec<f32>> {
        parse_f32_tensor(self.as_proto_bytes())
    }

    fn read_i64(&self) -> Option<Vec<i64>> {
        parse_i64_tensor(self.as_proto_bytes())
    }

    fn from_f32(name: String, dims: Vec<i64>, vals: &[f32]) -> Self {
        let proto = encode_f32_tensor(&name, &dims, vals);
        Self { name, dims, data_type: TENSOR_FLOAT, raw_proto: InitData::Owned(proto) }
    }

    fn from_i64(name: String, dims: Vec<i64>, vals: &[i64]) -> Self {
        let proto = encode_i64_tensor_dims(&name, &dims, vals);
        Self { name, dims, data_type: TENSOR_INT64, raw_proto: InitData::Owned(proto) }
    }
}

fn build_graph_index(nodes: &[GraphNode]) -> (HashMap<String, usize>, HashMap<String, Vec<usize>>) {
    let mut by_out: HashMap<String, usize> = HashMap::with_capacity(nodes.len() * 2);
    let mut consumers: HashMap<String, Vec<usize>> = HashMap::with_capacity(nodes.len() * 2);
    for (i, n) in nodes.iter().enumerate() {
        for o in &n.outputs {
            if !o.is_empty() {
                by_out.insert(o.clone(), i);
            }
        }
        for inp in &n.inputs {
            if !inp.is_empty() {
                consumers.entry(inp.clone()).or_default().push(i);
            }
        }
    }
    (by_out, consumers)
}

fn dce_nodes(mut nodes: Vec<GraphNode>, graph_outputs: &HashSet<String>) -> Vec<GraphNode> {
    loop {
        let mut used: HashSet<&str> = graph_outputs.iter().map(String::as_str).collect();
        for n in &nodes {
            for inp in &n.inputs {
                if !inp.is_empty() {
                    used.insert(inp.as_str());
                }
            }
        }
        let prev_len = nodes.len();
        let keep: Vec<bool> = nodes
            .iter()
            .map(|n| n.outputs.iter().any(|o| !o.is_empty() && used.contains(o.as_str())))
            .collect();
        let mut next = Vec::with_capacity(prev_len);
        for (n, k) in nodes.into_iter().zip(keep) {
            if k {
                next.push(n);
            }
        }
        nodes = next;
        if nodes.len() == prev_len {
            break;
        }
    }
    nodes
}

fn optimize_graph(graph_bytes: &[u8], target: FuseTarget) -> Option<(Vec<u8>, bool)> {
    let mut nodes: Vec<GraphNode> = Vec::new();
    let mut inits: HashMap<String, ParsedInit<'_>> = HashMap::new();
    let mut init_order: Vec<String> = Vec::new();
    let mut inputs_vi: Vec<Vec<u8>> = Vec::new();
    let mut outputs_vi: Vec<Vec<u8>> = Vec::new();
    let mut other_fields: Vec<(u32, u32, &[u8])> = Vec::new();

    let mut pos = 0;
    while pos < graph_bytes.len() {
        let (field_num, wire_type, raw_val, next) = read_field(graph_bytes, pos)?;
        match (field_num, wire_type) {
            (1, WIRE_LEN) => nodes.push(GraphNode::from_raw(raw_val)?),
            (5, WIRE_LEN) => {
                let init = ParsedInit::from_raw(raw_val)?;
                init_order.push(init.name.clone());
                inits.insert(init.name.clone(), init);
            }
            (11, WIRE_LEN) => inputs_vi.push(raw_val.to_vec()),
            (12, WIRE_LEN) => outputs_vi.push(raw_val.to_vec()),
            _ => other_fields.push((field_num, wire_type, raw_val)),
        }
        pos = next;
    }

    let input_names: Vec<String> = inputs_vi
        .iter()
        .filter_map(|v| parse_value_info_name(v))
        .collect();
    let output_names: Vec<String> = outputs_vi
        .iter()
        .filter_map(|v| parse_value_info_name(v))
        .collect();
    let graph_out_set: HashSet<String> = output_names.iter().cloned().collect();

    let mut did_anything = false;
    let mut needs_ms_domain = false;

    let is_cpu = matches!(target, FuseTarget::Cpu);
    let (use_fp16, batch_size) = match target {
        FuseTarget::DirectMl { fp16, batch_size } => (fp16, batch_size.max(1)),
        FuseTarget::Cpu => (false, 1),
    };

    // Helper to insert new initializer and remember emission order.
    let add_init = |inits: &mut HashMap<String, ParsedInit<'_>>,
                    init_order: &mut Vec<String>,
                    init: ParsedInit<'static>| {
        let name = init.name.clone();
        if !inits.contains_key(&name) {
            init_order.push(name.clone());
        }
        inits.insert(name, init);
    };

    // --- Pass 1: Fuse Attention blocks (Zero-Transpose MHA + RoPE/Gather + Gate; fallback to 4D MHA) ---
    let attn_fused = fuse_attention_blocks(&mut nodes, &mut inits, &mut init_order, is_cpu, &add_init);
    if attn_fused > 0 {
        did_anything = true;
        needs_ms_domain = true;
        if !graph_out_set.is_empty() {
            nodes = dce_nodes(nodes, &graph_out_set);
        }
    }

    // --- Pass 2: Fuse RMSNorm -> SimplifiedLayerNormalization ---
    // (For DirectML FP16, use epsilon = 1e-5 so zero-padded frames never underflow to 0 in FP16!)
    let sln_eps = if use_fp16 { 1e-5f32 } else { 1e-12f32 };
    let sln_fused = fuse_rmsnorm_to_sln(&mut nodes, &mut inits, &mut init_order, sln_eps, &add_init);
    if sln_fused > 0 {
        did_anything = true;
        if !graph_out_set.is_empty() {
            nodes = dce_nodes(nodes, &graph_out_set);
        }
    }

    // --- Pass 3 (CPU only): Fuse Residual Add + SimplifiedLN -> SkipSimplifiedLayerNormalization ---
    if is_cpu {
        let skip_fused = fuse_skip_sln(&mut nodes, &inits);
        if skip_fused > 0 {
            did_anything = true;
            needs_ms_domain = true;
            if !graph_out_set.is_empty() {
                nodes = dce_nodes(nodes, &graph_out_set);
            }
        }

        // --- Pass 4 (CPU only): Fuse Add(bias) + Erf-GELU -> exact com.microsoft::BiasGelu ---
        let bg_fused = fuse_bias_gelu(&mut nodes, &inits);
        if bg_fused > 0 {
            did_anything = true;
            needs_ms_domain = true;
            if !graph_out_set.is_empty() {
                nodes = dce_nodes(nodes, &graph_out_set);
            }
        }
    }

    if !did_anything {
        return None;
    }

    // --- Pass 5: Static batch scaling (DirectML B > 1) ---
    if batch_size > 1 {
        let bs = batch_size as i64;
        for vi in &mut inputs_vi {
            *vi = scale_value_info_batch_dim(vi, bs);
        }
        for vi in &mut outputs_vi {
            *vi = scale_value_info_batch_dim(vi, bs);
        }
        let reshape_shapes: HashSet<String> = nodes
            .iter()
            .filter(|n| n.op_type == "Reshape" && n.inputs.len() >= 2)
            .map(|n| n.inputs[1].clone())
            .collect();
        for sname in reshape_shapes {
            if let Some(init) = inits.get(&sname)
                && let Some(mut arr) = init.read_i64()
                && arr.len() >= 2
                && arr[0] > 0
            {
                arr[0] *= bs;
                let dims = init.dims.clone();
                inits.insert(sname.clone(), ParsedInit::from_i64(sname, dims, &arr));
            }
        }
    }

    // --- Pass 6: In-memory FP32 -> FP16 conversion (DirectML FP16) ---
    if use_fp16 && !input_names.is_empty() && !output_names.is_empty() {
        let in_name = input_names[0].clone();
        let in_f16 = format!("{in_name}__bd_f16");
        for n in &mut nodes {
            let mut touched = false;
            for inp in &mut n.inputs {
                if *inp == in_name {
                    *inp = in_f16.clone();
                    touched = true;
                }
            }
            if n.op_type == "Cast" && n.cast_to == Some(TENSOR_FLOAT) {
                n.attrs_raw = vec![encode_attr_int("to", TENSOR_FLOAT16 as i64)];
                n.cast_to = Some(TENSOR_FLOAT16);
                touched = true;
            }
            if touched {
                n.raw = None;
            }
        }
        nodes.insert(
            0,
            GraphNode::make(
                "Cast",
                "",
                "__bd_cast_in_f16".to_string(),
                vec![in_name],
                vec![in_f16],
                vec![encode_attr_int("to", TENSOR_FLOAT16 as i64)],
            ),
        );

        for oname in &output_names {
            let of16 = format!("{oname}__bd_f16");
            for n in &mut nodes {
                let mut touched = false;
                for o in &mut n.outputs {
                    if *o == *oname {
                        *o = of16.clone();
                        touched = true;
                    }
                }
                for inp in &mut n.inputs {
                    if *inp == *oname {
                        *inp = of16.clone();
                        touched = true;
                    }
                }
                if touched {
                    n.raw = None;
                }
            }
            nodes.push(GraphNode::make(
                "Cast",
                "",
                format!("__bd_cast_out_{oname}"),
                vec![of16],
                vec![oname.clone()],
                vec![encode_attr_int("to", TENSOR_FLOAT as i64)],
            ));
        }
    }

    // Collect live initializer names so unused initializers are dropped.
    let mut used_inits: HashSet<&str> = HashSet::with_capacity(inits.len());
    for n in &nodes {
        for inp in &n.inputs {
            if !inp.is_empty() {
                used_inits.insert(inp.as_str());
            }
        }
    }

    // Assemble output GraphProto.
    let est_cap = if use_fp16 { graph_bytes.len() / 2 + 65536 } else { graph_bytes.len() + 65536 };
    let mut out = Vec::with_capacity(est_cap);

    for n in &nodes {
        write_len_field(&mut out, 1, &n.encode());
    }
    for &(f, w, v) in &other_fields {
        write_raw_field(&mut out, f, w, v);
    }
    let mut emitted: HashSet<&str> = HashSet::with_capacity(inits.len());
    let mut live_inits: Vec<&ParsedInit<'_>> = Vec::with_capacity(used_inits.len());
    for name in &init_order {
        if !used_inits.contains(name.as_str()) || !emitted.insert(name.as_str()) {
            continue;
        }
        if let Some(init) = inits.get(name) {
            live_inits.push(init);
        }
    }
    if use_fp16 && live_inits.len() >= 8 {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let n_inits = live_inits.len();
        let n_threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(1, 6)
            .min(n_inits);
        let next_i = AtomicUsize::new(0);
        let converted: Vec<std::sync::Mutex<Option<Vec<u8>>>> =
            (0..n_inits).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|s| {
            for _ in 0..n_threads {
                let live_ref = &live_inits;
                let next_ref = &next_i;
                let conv_ref = &converted;
                s.spawn(move || {
                    loop {
                        let i = next_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= n_inits {
                            break;
                        }
                        if live_ref[i].data_type == TENSOR_FLOAT {
                            let f16_proto = convert_f32_tensor_to_f16(live_ref[i]);
                            *conv_ref[i].lock().unwrap() = Some(f16_proto);
                        }
                    }
                });
            }
        });
        for (init, slot) in live_inits.iter().zip(converted) {
            if let Some(f16_proto) = slot.into_inner().unwrap() {
                write_len_field(&mut out, 5, &f16_proto);
            } else {
                write_len_field(&mut out, 5, init.as_proto_bytes());
            }
        }
    } else {
        for init in &live_inits {
            if use_fp16 && init.data_type == TENSOR_FLOAT {
                let f16_proto = convert_f32_tensor_to_f16(init);
                write_len_field(&mut out, 5, &f16_proto);
            } else {
                write_len_field(&mut out, 5, init.as_proto_bytes());
            }
        }
    }
    for vi in &inputs_vi {
        write_len_field(&mut out, 11, vi);
    }
    for vi in &outputs_vi {
        write_len_field(&mut out, 12, vi);
    }

    Some((out, needs_ms_domain))
}

struct MatchedAttention {
    // Minimal 6-op SDPA block (always present)
    sdpa_remove: [usize; 6],
    anchor_mm2: usize,
    q4d: String,
    k4d: String,
    v4d: String,
    out4d: String,
    num_heads: i64,
    head_dim: i64,
    // Extended zero-transpose clean block (present when Q/K use Gather-RoPE and gate follows out4d)
    ztr: Option<ZtrBlock>,
}

struct ZtrBlock {
    remove_all: Vec<usize>,
    anchor_rs_out: usize,
    mm_qkv_idx: usize,
    mm_qkv_out: String,
    mm_qkv_input: String,
    mm_qkv_weight: String,
    mm_gate_idx: Option<usize>,
    mm_gate_out: Option<String>,
    mm_gate_weight: Option<String>,
    add_g_out: String,
    attn_final_out: String,
    cos_init_name: String,
    ssin_init_name: String,
    gather_idx_name: String,
}

fn fuse_attention_blocks<'a, F>(
    nodes: &mut Vec<GraphNode>,
    inits: &mut HashMap<String, ParsedInit<'a>>,
    init_order: &mut Vec<String>,
    is_cpu: bool,
    add_init: &F,
) -> usize
where
    F: Fn(&mut HashMap<String, ParsedInit<'a>>, &mut Vec<String>, ParsedInit<'static>),
{
    let (by_out, consumers) = build_graph_index(nodes);
    let mut matches: Vec<MatchedAttention> = Vec::new();
    let mut claimed: HashSet<usize> = HashSet::new();

    for (sm_idx, sm) in nodes.iter().enumerate() {
        if sm.op_type != "Softmax" || sm.inputs.len() != 1 || sm.outputs.len() != 1 {
            continue;
        }
        let Some(&mm1_idx) = by_out.get(&sm.inputs[0]) else { continue };
        let mm1 = &nodes[mm1_idx];
        if mm1.op_type != "MatMul" || mm1.inputs.len() != 2 || mm1.outputs.len() != 1 {
            continue;
        }
        let Some(sm_cons) = consumers.get(&sm.outputs[0]) else { continue };
        if sm_cons.len() != 1 {
            continue;
        }
        let mm2_idx = sm_cons[0];
        let mm2 = &nodes[mm2_idx];
        if mm2.op_type != "MatMul"
            || mm2.inputs.len() != 2
            || mm2.outputs.len() != 1
            || mm2.inputs[0] != sm.outputs[0]
        {
            continue;
        }
        let Some(&qm_idx) = by_out.get(&mm1.inputs[0]) else { continue };
        let Some(&km_idx) = by_out.get(&mm1.inputs[1]) else { continue };
        let qm = &nodes[qm_idx];
        let km = &nodes[km_idx];
        if qm.op_type != "Mul" || qm.inputs.len() != 2 || qm.outputs.len() != 1 {
            continue;
        }
        if km.op_type != "Mul" || km.inputs.len() != 2 || km.outputs.len() != 1 {
            continue;
        }
        let Some(&ktr_idx) = by_out.get(&km.inputs[0]) else { continue };
        let ktr = &nodes[ktr_idx];
        if ktr.op_type != "Transpose"
            || ktr.perm.as_deref() != Some(&[0, 1, 3, 2])
            || ktr.inputs.len() != 1
            || ktr.outputs.len() != 1
        {
            continue;
        }

        let internals = [qm_idx, ktr_idx, km_idx, mm1_idx, sm_idx];
        if internals
            .iter()
            .any(|&i| consumers.get(&nodes[i].outputs[0]).map_or(0, Vec::len) != 1)
        {
            continue;
        }

        let v4d = &mm2.inputs[1];
        let Some((num_heads, head_dim, qkv_chain)) = trace_v4d_qkv(v4d, nodes, &by_out, inits) else {
            continue;
        };

        let sdpa_remove = [qm_idx, ktr_idx, km_idx, mm1_idx, sm_idx, mm2_idx];
        if sdpa_remove.iter().any(|i| claimed.contains(i)) {
            continue;
        }
        for &i in &sdpa_remove {
            claimed.insert(i);
        }

        let q4d = qm.inputs[0].clone();
        let k4d = ktr.inputs[0].clone();
        let out4d = mm2.outputs[0].clone();

        // Try matching the full zero-transpose clean block (Gather-RoPE + Sigmoid gate + out transpose).
        let ztr = try_match_ztr(
            &q4d,
            &k4d,
            &out4d,
            &sdpa_remove,
            qkv_chain,
            nodes,
            &by_out,
            &consumers,
            inits,
        );

        matches.push(MatchedAttention {
            sdpa_remove,
            anchor_mm2: mm2_idx,
            q4d,
            k4d,
            v4d: v4d.clone(),
            out4d,
            num_heads,
            head_dim,
            ztr,
        });
    }

    if matches.is_empty() {
        return 0;
    }

    let mut removed: HashSet<usize> = HashSet::new();
    let mut insert_at: HashMap<usize, Vec<GraphNode>> = HashMap::new();
    let mut need_fallback_shapes = false;
    let mut hd_shapes: HashSet<(i64, i64)> = HashSet::new();
    let mut need_pos0 = false;

    for (m_idx, blk) in matches.iter().enumerate() {
        let pfx = format!("__bd_mha_{m_idx}");
        let h = blk.num_heads;
        let d = blk.head_dim;
        let scale = 1.0f32 / (d as f32).sqrt();

        if let Some(ref z) = blk.ztr {
            for &r in &z.remove_all {
                removed.insert(r);
            }
            let mut rep: Vec<GraphNode> = Vec::with_capacity(20);
            let q3 = format!("{pfx}_q3");
            let k3 = format!("{pfx}_k3");
            let v3 = format!("{pfx}_v3");

            // On CPU, also fuse sibling to_qkv + to_gates MatMuls into ONE MatMul + 4-way Split!
            let mut fused_qkvg = false;
            if is_cpu
                && let (Some(g_idx), Some(g_out), Some(g_wname)) =
                    (z.mm_gate_idx, z.mm_gate_out.as_ref(), z.mm_gate_weight.as_ref())
                && g_idx > z.mm_qkv_idx
                && let (Some(wq_init), Some(wg_init)) = (inits.get(&z.mm_qkv_weight), inits.get(g_wname))
                && wq_init.dims.len() == 2
                && wg_init.dims.len() == 2
                && wq_init.dims[0] == wg_init.dims[0]
                && let (Some(wq), Some(wg)) = (wq_init.read_f32(), wg_init.read_f32())
            {
                let d_in = wq_init.dims[0] as usize;
                let cq = wq_init.dims[1] as usize;
                let cg = wg_init.dims[1] as usize;
                let mut w_comb = Vec::with_capacity(d_in * (cq + cg));
                for r in 0..d_in {
                    w_comb.extend_from_slice(&wq[r * cq..(r + 1) * cq]);
                    w_comb.extend_from_slice(&wg[r * cg..(r + 1) * cg]);
                }
                let w_comb_name = format!("{pfx}_w_qkvg");
                add_init(
                    inits,
                    init_order,
                    ParsedInit::from_f32(w_comb_name.clone(), vec![d_in as i64, (cq + cg) as i64], &w_comb),
                );
                let sp_name = format!("{pfx}_sp4");
                add_init(
                    inits,
                    init_order,
                    ParsedInit::from_i64(sp_name.clone(), vec![4], &[h * d, h * d, h * d, cg as i64]),
                );
                removed.insert(z.mm_qkv_idx);
                removed.insert(g_idx);
                let mm_out = format!("{pfx}_qkvg_mm");
                // Insert the combined MatMul + Split right at z.mm_qkv_idx (before gate Add!).
                insert_at.insert(
                    z.mm_qkv_idx,
                    vec![
                        GraphNode::make(
                            "MatMul",
                            "",
                            format!("{pfx}_qkvg_mm"),
                            vec![z.mm_qkv_input.clone(), w_comb_name],
                            vec![mm_out.clone()],
                            vec![],
                        ),
                        GraphNode::make(
                            "Split",
                            "",
                            format!("{pfx}_qkvg_sp"),
                            vec![mm_out, sp_name],
                            vec![q3.clone(), k3.clone(), v3.clone(), g_out.clone()],
                            vec![encode_attr_int("axis", -1)],
                        ),
                    ],
                );
                fused_qkvg = true;
            }

            if !fused_qkvg {
                let sp_name = format!("{pfx}_sp3");
                add_init(
                    inits,
                    init_order,
                    ParsedInit::from_i64(sp_name.clone(), vec![3], &[h * d, h * d, h * d]),
                );
                rep.push(GraphNode::make(
                    "Split",
                    "",
                    format!("{pfx}_sp_qkv"),
                    vec![z.mm_qkv_out.clone(), sp_name],
                    vec![q3.clone(), k3.clone(), v3.clone()],
                    vec![encode_attr_int("axis", -1)],
                ));
            }

            let qr3 = format!("{pfx}_qr3");
            let kr3 = format!("{pfx}_kr3");

            let cos_arr = inits.get(&z.cos_init_name).and_then(ParsedInit::read_f32);
            let ssin_arr = inits.get(&z.ssin_init_name).and_then(ParsedInit::read_f32);
            let s_len = inits
                .get(&z.cos_init_name)
                .map_or(0, |i| i.dims.first().copied().unwrap_or(0));

            if is_cpu
                && let (Some(cos_v), Some(ssin_v)) = (cos_arr.as_ref(), ssin_arr.as_ref())
                && s_len > 0
                && d % 2 == 0
            {
                // CPU: com.microsoft::RotaryEmbedding (0D scalar position_ids=0, interleaved=1)!
                need_pos0 = true;
                let half_d = (d / 2) as usize;
                let s_usize = s_len as usize;
                let d_usize = d as usize;
                let cos_half_name = format!("__bd_cos_half_{s_len}_{half_d}");
                let sin_half_name = format!("__bd_sin_half_{s_len}_{half_d}");
                if !inits.contains_key(&cos_half_name) {
                    let mut ch = Vec::with_capacity(s_usize * half_d);
                    let mut sh = Vec::with_capacity(s_usize * half_d);
                    for row in 0..s_usize {
                        let base = row * d_usize;
                        for j in 0..half_d {
                            ch.push(cos_v[base + 2 * j]);
                            // ssin[2*j] = -sin, ssin[2*j + 1] = +sin
                            sh.push(ssin_v[base + 2 * j + 1]);
                        }
                    }
                    add_init(
                        inits,
                        init_order,
                        ParsedInit::from_f32(cos_half_name.clone(), vec![s_len, half_d as i64], &ch),
                    );
                    add_init(
                        inits,
                        init_order,
                        ParsedInit::from_f32(sin_half_name.clone(), vec![s_len, half_d as i64], &sh),
                    );
                }
                for (tag, inp, out) in [("q", &q3, &qr3), ("k", &k3, &kr3)] {
                    rep.push(GraphNode::make(
                        "RotaryEmbedding",
                        "com.microsoft",
                        format!("{pfx}_rope_{tag}"),
                        vec![
                            inp.clone(),
                            "__bd_pos_scalar_0".to_string(),
                            cos_half_name.clone(),
                            sin_half_name.clone(),
                        ],
                        vec![out.clone()],
                        vec![
                            encode_attr_int("interleaved", 1),
                            encode_attr_int("num_heads", h),
                            encode_attr_int("rotary_embedding_dim", d),
                        ],
                    ));
                }
            } else {
                // DirectML: Gather-RoPE directly in [B, S, D] (if H==1) or [B, S, H, D] (if H>1)!
                let cos_v = cos_arr.unwrap();
                let ssin_v = ssin_arr.unwrap();
                if h == 1 {
                    let cos_3d = format!("__bd_cos3_{s_len}_{d}");
                    let ssin_3d = format!("__bd_ssin3_{s_len}_{d}");
                    if !inits.contains_key(&cos_3d) {
                        add_init(inits, init_order, ParsedInit::from_f32(cos_3d.clone(), vec![1, s_len, d], &cos_v));
                        add_init(inits, init_order, ParsedInit::from_f32(ssin_3d.clone(), vec![1, s_len, d], &ssin_v));
                    }
                    for (tag, inp, out) in [("q", &q3, &qr3), ("k", &k3, &kr3)] {
                        let mc = format!("{pfx}_{tag}_mc");
                        let swp = format!("{pfx}_{tag}_swp");
                        let ms = format!("{pfx}_{tag}_ms");
                        rep.push(GraphNode::make("Mul", "", mc.clone(), vec![inp.clone(), cos_3d.clone()], vec![mc.clone()], vec![]));
                        rep.push(GraphNode::make(
                            "Gather",
                            "",
                            swp.clone(),
                            vec![inp.clone(), z.gather_idx_name.clone()],
                            vec![swp.clone()],
                            vec![encode_attr_int("axis", -1)],
                        ));
                        rep.push(GraphNode::make("Mul", "", ms.clone(), vec![swp, ssin_3d.clone()], vec![ms.clone()], vec![]));
                        rep.push(GraphNode::make("Add", "", format!("{pfx}_{tag}_add"), vec![mc, ms], vec![out.clone()], vec![]));
                    }
                } else {
                    let cos_4d = format!("__bd_cos4_{s_len}_{d}");
                    let ssin_4d = format!("__bd_ssin4_{s_len}_{d}");
                    if !inits.contains_key(&cos_4d) {
                        add_init(inits, init_order, ParsedInit::from_f32(cos_4d.clone(), vec![1, s_len, 1, d], &cos_v));
                        add_init(inits, init_order, ParsedInit::from_f32(ssin_4d.clone(), vec![1, s_len, 1, d], &ssin_v));
                    }
                    let sh4 = format!("__bd_sh4_{h}_{d}");
                    let sh3 = format!("__bd_sh3_{}", h * d);
                    if !inits.contains_key(&sh4) {
                        add_init(inits, init_order, ParsedInit::from_i64(sh4.clone(), vec![4], &[0, 0, h, d]));
                    }
                    if !inits.contains_key(&sh3) {
                        add_init(inits, init_order, ParsedInit::from_i64(sh3.clone(), vec![3], &[0, 0, h * d]));
                    }
                    for (tag, inp, out) in [("q", &q3, &qr3), ("k", &k3, &kr3)] {
                        let r4 = format!("{pfx}_{tag}_r4");
                        let mc = format!("{pfx}_{tag}_mc");
                        let swp = format!("{pfx}_{tag}_swp");
                        let ms = format!("{pfx}_{tag}_ms");
                        let add = format!("{pfx}_{tag}_add");
                        rep.push(GraphNode::make("Reshape", "", r4.clone(), vec![inp.clone(), sh4.clone()], vec![r4.clone()], vec![]));
                        rep.push(GraphNode::make("Mul", "", mc.clone(), vec![r4.clone(), cos_4d.clone()], vec![mc.clone()], vec![]));
                        rep.push(GraphNode::make(
                            "Gather",
                            "",
                            swp.clone(),
                            vec![r4, z.gather_idx_name.clone()],
                            vec![swp.clone()],
                            vec![encode_attr_int("axis", -1)],
                        ));
                        rep.push(GraphNode::make("Mul", "", ms.clone(), vec![swp, ssin_4d.clone()], vec![ms.clone()], vec![]));
                        rep.push(GraphNode::make("Add", "", add.clone(), vec![mc, ms], vec![add.clone()], vec![]));
                        rep.push(GraphNode::make("Reshape", "", format!("{pfx}_{tag}_r3"), vec![add, sh3.clone()], vec![out.clone()], vec![]));
                    }
                }
            }

            // MultiHeadAttention([B, S, H*D], [B, S, H*D], [B, S, H*D]) -> [B, S, H*D]
            let o3 = format!("{pfx}_mha_o");
            rep.push(GraphNode::make(
                "MultiHeadAttention",
                "com.microsoft",
                format!("{pfx}_mha"),
                vec![qr3, kr3, v3],
                vec![o3.clone()],
                vec![encode_attr_int("num_heads", h), encode_attr_float("scale", scale)],
            ));

            // Sigmoid gate in [B, S, H, D] (or [B, S, D] when H==1) -> attn_final_out!
            let gsig = format!("{pfx}_gsig");
            rep.push(GraphNode::make("Sigmoid", "", gsig.clone(), vec![z.add_g_out.clone()], vec![gsig.clone()], vec![]));
            if h == 1 {
                rep.push(GraphNode::make(
                    "Mul",
                    "",
                    format!("{pfx}_gmul"),
                    vec![o3, gsig],
                    vec![z.attn_final_out.clone()],
                    vec![],
                ));
            } else {
                let sh4 = format!("__bd_sh4_{h}_{d}");
                let sh3 = format!("__bd_sh3_{}", h * d);
                let shg4 = format!("__bd_shg4_{h}");
                if !inits.contains_key(&sh4) {
                    add_init(inits, init_order, ParsedInit::from_i64(sh4.clone(), vec![4], &[0, 0, h, d]));
                }
                if !inits.contains_key(&sh3) {
                    add_init(inits, init_order, ParsedInit::from_i64(sh3.clone(), vec![3], &[0, 0, h * d]));
                }
                if !inits.contains_key(&shg4) {
                    add_init(inits, init_order, ParsedInit::from_i64(shg4.clone(), vec![4], &[0, 0, h, 1]));
                }
                let o4 = format!("{pfx}_o4");
                let g4 = format!("{pfx}_g4");
                let og4 = format!("{pfx}_og4");
                rep.push(GraphNode::make("Reshape", "", o4.clone(), vec![o3, sh4], vec![o4.clone()], vec![]));
                rep.push(GraphNode::make("Reshape", "", g4.clone(), vec![gsig, shg4], vec![g4.clone()], vec![]));
                rep.push(GraphNode::make("Mul", "", og4.clone(), vec![o4, g4], vec![og4.clone()], vec![]));
                rep.push(GraphNode::make("Reshape", "", format!("{pfx}_ro3"), vec![og4, sh3], vec![z.attn_final_out.clone()], vec![]));
            }

            insert_at.insert(z.anchor_rs_out, rep);
        } else {
            // Fallback for legacy/raw PyTorch-exported models: replace 6-op SDPA with 4D->3D MHA->4D.
            need_fallback_shapes = true;
            hd_shapes.insert((h, d));
            for &r in &blk.sdpa_remove {
                removed.insert(r);
            }
            let flat = "__bd_mha_shape_00m1".to_string();
            let hd_name = format!("__bd_mha_shape_{h}_{d}");
            let qt = format!("{pfx}_qt");
            let q3 = format!("{pfx}_q3");
            let kt = format!("{pfx}_kt");
            let k3 = format!("{pfx}_k3");
            let vt = format!("{pfx}_vt");
            let v3 = format!("{pfx}_v3");
            let o3 = format!("{pfx}_o3");
            let o4t = format!("{pfx}_o4t");
            let perm_a = vec![encode_attr_ints("perm", &[0, 2, 1, 3])];
            insert_at.insert(
                blk.anchor_mm2,
                vec![
                    GraphNode::make("Transpose", "", format!("{pfx}_tr_q"), vec![blk.q4d.clone()], vec![qt.clone()], perm_a.clone()),
                    GraphNode::make("Reshape", "", format!("{pfx}_rs_q"), vec![qt, flat.clone()], vec![q3.clone()], vec![]),
                    GraphNode::make("Transpose", "", format!("{pfx}_tr_k"), vec![blk.k4d.clone()], vec![kt.clone()], perm_a.clone()),
                    GraphNode::make("Reshape", "", format!("{pfx}_rs_k"), vec![kt, flat.clone()], vec![k3.clone()], vec![]),
                    GraphNode::make("Transpose", "", format!("{pfx}_tr_v"), vec![blk.v4d.clone()], vec![vt.clone()], perm_a.clone()),
                    GraphNode::make("Reshape", "", format!("{pfx}_rs_v"), vec![vt, flat], vec![v3.clone()], vec![]),
                    GraphNode::make(
                        "MultiHeadAttention",
                        "com.microsoft",
                        format!("{pfx}_mha"),
                        vec![q3, k3, v3],
                        vec![o3.clone()],
                        vec![encode_attr_int("num_heads", h), encode_attr_float("scale", scale)],
                    ),
                    GraphNode::make("Reshape", "", format!("{pfx}_rs_o"), vec![o3, hd_name], vec![o4t.clone()], vec![]),
                    GraphNode::make("Transpose", "", format!("{pfx}_tr_o"), vec![o4t], vec![blk.out4d.clone()], perm_a),
                ],
            );
        }
    }

    if need_pos0 {
        add_init(inits, init_order, ParsedInit::from_i64("__bd_pos_scalar_0".to_string(), vec![], &[0]));
    }
    if need_fallback_shapes {
        add_init(inits, init_order, ParsedInit::from_i64("__bd_mha_shape_00m1".to_string(), vec![3], &[0, 0, -1]));
        for (h, d) in hd_shapes {
            let name = format!("__bd_mha_shape_{h}_{d}");
            add_init(inits, init_order, ParsedInit::from_i64(name, vec![4], &[0, 0, h, d]));
        }
    }

    let old = std::mem::take(nodes);
    let mut next_nodes = Vec::with_capacity(old.len());
    for (idx, n) in old.into_iter().enumerate() {
        if let Some(rep) = insert_at.remove(&idx) {
            next_nodes.extend(rep);
        } else if !removed.contains(&idx) {
            next_nodes.push(n);
        }
    }
    *nodes = next_nodes;
    matches.len()
}

struct QkvChain {
    sq_v_idx: usize,
    sp_qkv_idx: usize,
    tr_qkv_idx: usize,
    rs_qkv_idx: usize,
    mm_qkv_idx: usize,
}

fn trace_v4d_qkv(
    v4d: &str,
    nodes: &[GraphNode],
    by_out: &HashMap<String, usize>,
    inits: &HashMap<String, ParsedInit<'_>>,
) -> Option<(i64, i64, QkvChain)> {
    let &sq_v_idx = by_out.get(v4d)?;
    let sq = &nodes[sq_v_idx];
    if sq.op_type != "Squeeze" || sq.inputs.is_empty() {
        return None;
    }
    let &sp_qkv_idx = by_out.get(&sq.inputs[0])?;
    let sp = &nodes[sp_qkv_idx];
    if sp.op_type != "Split" || sp.inputs.is_empty() || sp.outputs.len() != 3 {
        return None;
    }
    let &tr_qkv_idx = by_out.get(&sp.inputs[0])?;
    let tr = &nodes[tr_qkv_idx];
    if tr.op_type != "Transpose" || tr.inputs.is_empty() {
        return None;
    }
    let &rs_qkv_idx = by_out.get(&tr.inputs[0])?;
    let rs = &nodes[rs_qkv_idx];
    if rs.op_type != "Reshape" || rs.inputs.len() < 2 {
        return None;
    }
    let shape = if let Some(init) = inits.get(&rs.inputs[1]) {
        init.read_i64()?
    } else if let Some(&c_idx) = by_out.get(&rs.inputs[1]) {
        nodes[c_idx].const_i64.clone()?
    } else {
        return None;
    };
    if shape.len() == 5 && shape[2] == 3 && shape[3] >= 1 && shape[4] >= 1 {
        let &mm_qkv_idx = by_out.get(&rs.inputs[0])?;
        Some((
            shape[3],
            shape[4],
            QkvChain { sq_v_idx, sp_qkv_idx, tr_qkv_idx, rs_qkv_idx, mm_qkv_idx },
        ))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn try_match_ztr(
    q4d: &str,
    k4d: &str,
    out4d: &str,
    sdpa_remove: &[usize; 6],
    chain: QkvChain,
    nodes: &[GraphNode],
    by_out: &HashMap<String, usize>,
    consumers: &HashMap<String, Vec<usize>>,
    inits: &HashMap<String, ParsedInit<'_>>,
) -> Option<ZtrBlock> {
    let mm_qkv = &nodes[chain.mm_qkv_idx];
    if mm_qkv.op_type != "MatMul" || mm_qkv.inputs.len() != 2 {
        return None;
    }
    let sp_qkv = &nodes[chain.sp_qkv_idx];
    let q_sq_idx = *consumers.get(&sp_qkv.outputs[0])?.first()?;
    let k_sq_idx = *consumers.get(&sp_qkv.outputs[1])?.first()?;
    if nodes[q_sq_idx].op_type != "Squeeze" || nodes[k_sq_idx].op_type != "Squeeze" {
        return None;
    }
    let q_raw = &nodes[q_sq_idx].outputs[0];
    let k_raw = &nodes[k_sq_idx].outputs[0];

    // Match Gather-RoPE on q_raw -> q4d and k_raw -> k4d:
    // Add(Mul(raw, cos_init), Mul(Gather(raw, gather_idx), ssin_init))
    let match_gather_rope = |raw_name: &str, out_name: &str| -> Option<([usize; 4], String, String, String)> {
        let &add_i = by_out.get(out_name)?;
        let add_n = &nodes[add_i];
        if add_n.op_type != "Add" || add_n.inputs.len() != 2 {
            return None;
        }
        let &m0_i = by_out.get(&add_n.inputs[0])?;
        let &m1_i = by_out.get(&add_n.inputs[1])?;
        let (mc_i, ms_i) = if nodes[m0_i].op_type == "Mul" && nodes[m0_i].inputs.first().map(String::as_str) == Some(raw_name) {
            (m0_i, m1_i)
        } else if nodes[m1_i].op_type == "Mul" && nodes[m1_i].inputs.first().map(String::as_str) == Some(raw_name) {
            (m1_i, m0_i)
        } else {
            return None;
        };
        let mc = &nodes[mc_i];
        let ms = &nodes[ms_i];
        if mc.op_type != "Mul" || ms.op_type != "Mul" || mc.inputs.len() != 2 || ms.inputs.len() != 2 {
            return None;
        }
        let cos_name = mc.inputs[1].clone();
        if !inits.contains_key(&cos_name) {
            return None;
        }
        let &g_i = by_out.get(&ms.inputs[0])?;
        let gn = &nodes[g_i];
        if gn.op_type != "Gather" || gn.inputs.len() != 2 || gn.inputs[0] != raw_name {
            return None;
        }
        let gather_idx = gn.inputs[1].clone();
        let ssin_name = ms.inputs[1].clone();
        if !inits.contains_key(&ssin_name) || !inits.contains_key(&gather_idx) {
            return None;
        }
        Some(([mc_i, g_i, ms_i, add_i], cos_name, ssin_name, gather_idx))
    };

    let (q_rope_ids, cos_name, ssin_name, gather_idx) = match_gather_rope(q_raw, q4d)?;
    let (k_rope_ids, _, _, _) = match_gather_rope(k_raw, k4d)?;

    // Trace downstream gate: out4d -> Mul(out4d, Sigmoid(Reshape(Transpose(add_g_out)))) -> Transpose -> Reshape
    let mul_g_cons = consumers.get(out4d)?;
    if mul_g_cons.len() != 1 {
        return None;
    }
    let mul_g_idx = mul_g_cons[0];
    let mul_g = &nodes[mul_g_idx];
    if mul_g.op_type != "Mul" || mul_g.inputs.len() != 2 {
        return None;
    }
    let sig_name = if mul_g.inputs[0] == out4d { &mul_g.inputs[1] } else { &mul_g.inputs[0] };
    let &sig_g_idx = by_out.get(sig_name)?;
    if nodes[sig_g_idx].op_type != "Sigmoid" {
        return None;
    }
    let &rs_g_idx = by_out.get(&nodes[sig_g_idx].inputs[0])?;
    if nodes[rs_g_idx].op_type != "Reshape" {
        return None;
    }
    let &tr_g_idx = by_out.get(&nodes[rs_g_idx].inputs[0])?;
    if nodes[tr_g_idx].op_type != "Transpose" {
        return None;
    }
    let add_g_out = nodes[tr_g_idx].inputs[0].clone();

    let tr_out_cons = consumers.get(&mul_g.outputs[0])?;
    if tr_out_cons.len() != 1 {
        return None;
    }
    let tr_out_idx = tr_out_cons[0];
    if nodes[tr_out_idx].op_type != "Transpose" {
        return None;
    }
    let rs_out_cons = consumers.get(&nodes[tr_out_idx].outputs[0])?;
    if rs_out_cons.len() != 1 {
        return None;
    }
    let rs_out_idx = rs_out_cons[0];
    if nodes[rs_out_idx].op_type != "Reshape" {
        return None;
    }
    let attn_final_out = nodes[rs_out_idx].outputs[0].clone();

    // Optionally find sibling to_gates MatMul sharing the same norm output as to_qkv.
    let mut mm_gate_idx = None;
    let mut mm_gate_out = None;
    let mut mm_gate_weight = None;
    if let Some(&add_g_idx) = by_out.get(&add_g_out)
        && nodes[add_g_idx].op_type == "Add"
    {
        for inp in &nodes[add_g_idx].inputs {
            if let Some(&cand_i) = by_out.get(inp) {
                let cn = &nodes[cand_i];
                if cn.op_type == "MatMul"
                    && cn.inputs.len() == 2
                    && cn.inputs[0] == mm_qkv.inputs[0]
                    && inits.contains_key(&cn.inputs[1])
                    && inits.contains_key(&mm_qkv.inputs[1])
                {
                    mm_gate_idx = Some(cand_i);
                    mm_gate_out = Some(cn.outputs[0].clone());
                    mm_gate_weight = Some(cn.inputs[1].clone());
                }
            }
        }
    }

    let mut remove_all = Vec::with_capacity(26);
    remove_all.extend_from_slice(&[
        chain.rs_qkv_idx,
        chain.tr_qkv_idx,
        chain.sp_qkv_idx,
        q_sq_idx,
        k_sq_idx,
        chain.sq_v_idx,
        tr_g_idx,
        rs_g_idx,
        sig_g_idx,
        mul_g_idx,
        tr_out_idx,
        rs_out_idx,
    ]);
    remove_all.extend_from_slice(sdpa_remove);
    remove_all.extend_from_slice(&q_rope_ids);
    remove_all.extend_from_slice(&k_rope_ids);

    Some(ZtrBlock {
        remove_all,
        anchor_rs_out: rs_out_idx,
        mm_qkv_idx: chain.mm_qkv_idx,
        mm_qkv_out: mm_qkv.outputs[0].clone(),
        mm_qkv_input: mm_qkv.inputs[0].clone(),
        mm_qkv_weight: mm_qkv.inputs[1].clone(),
        mm_gate_idx,
        mm_gate_out,
        mm_gate_weight,
        add_g_out,
        attn_final_out,
        cos_init_name: cos_name,
        ssin_init_name: ssin_name,
        gather_idx_name: gather_idx,
    })
}

fn fuse_rmsnorm_to_sln<'a, F>(
    nodes: &mut Vec<GraphNode>,
    inits: &mut HashMap<String, ParsedInit<'a>>,
    init_order: &mut Vec<String>,
    epsilon: f32,
    add_init: &F,
) -> usize
where
    F: Fn(&mut HashMap<String, ParsedInit<'a>>, &mut Vec<String>, ParsedInit<'static>),
{
    let (by_out, consumers) = build_graph_index(nodes);
    let mut skip: HashSet<usize> = HashSet::new();
    let mut replace_at: HashMap<usize, GraphNode> = HashMap::new();
    let mut cnt = 0usize;

    for (idx, n) in nodes.iter().enumerate() {
        if n.op_type != "ReduceL2" || n.inputs.len() != 1 || n.outputs.len() != 1 {
            continue;
        }
        let x_name = &n.inputs[0];
        let Some(c1) = consumers.get(&n.outputs[0]) else { continue };
        if c1.len() != 1 || nodes[c1[0]].op_type != "Clip" {
            continue;
        }
        let clip_i = c1[0];
        let Some(c2) = consumers.get(&nodes[clip_i].outputs[0]) else { continue };
        if c2.len() != 1 {
            continue;
        }

        // Case A (cleaned model): ReduceL2 -> Clip -> Div(x, clip) -> Mul(div, scaled_gamma)
        if nodes[c2[0]].op_type == "Div" {
            let div_i = c2[0];
            let Some(c3) = consumers.get(&nodes[div_i].outputs[0]) else { continue };
            if c3.len() != 1 || nodes[c3[0]].op_type != "Mul" {
                continue;
            }
            let mul_i = c3[0];
            let gamma_scaled_name = &nodes[mul_i].inputs[1];
            let Some(g_init) = inits.get(gamma_scaled_name) else { continue };
            let Some(g_vals) = g_init.read_f32() else { continue };
            let inv_sqrt_d = 1.0f32 / (g_vals.len() as f32).sqrt();
            let unscaled: Vec<f32> = g_vals.into_iter().map(|v| v * inv_sqrt_d).collect();
            let unscaled_name = format!("__bd_sln_gamma_{cnt}");
            let dims = g_init.dims.clone();
            add_init(inits, init_order, ParsedInit::from_f32(unscaled_name.clone(), dims, &unscaled));
            skip.extend([idx, clip_i, div_i, mul_i]);
            replace_at.insert(
                mul_i,
                GraphNode::make(
                    "SimplifiedLayerNormalization",
                    "",
                    format!("__bd_sln_{cnt}"),
                    vec![x_name.clone(), unscaled_name],
                    vec![nodes[mul_i].outputs[0].clone()],
                    vec![
                        encode_attr_int("axis", -1),
                        encode_attr_float("epsilon", epsilon),
                        encode_attr_int("stash_type", 1),
                    ],
                ),
            );
            cnt += 1;
        } else if nodes[c2[0]].op_type == "Expand" {
            // Case B (raw model): ReduceL2 -> Clip -> Expand(clip, Shape(x)) -> Div -> Mul(sqrt_d) -> Mul(gamma)
            let exp_i = c2[0];
            let Some(c3) = consumers.get(&nodes[exp_i].outputs[0]) else { continue };
            if c3.len() != 1 || nodes[c3[0]].op_type != "Div" {
                continue;
            }
            let div_i = c3[0];
            let Some(c4) = consumers.get(&nodes[div_i].outputs[0]) else { continue };
            if c4.len() != 1 || nodes[c4[0]].op_type != "Mul" {
                continue;
            }
            let m1_i = c4[0];
            let Some(c5) = consumers.get(&nodes[m1_i].outputs[0]) else { continue };
            if c5.len() != 1 || nodes[c5[0]].op_type != "Mul" {
                continue;
            }
            let m2_i = c5[0];
            let gamma_name = nodes[m2_i].inputs[1].clone();
            if !inits.contains_key(&gamma_name) {
                continue;
            }
            if let Some(&sh_i) = by_out.get(&nodes[exp_i].inputs[1])
                && nodes[sh_i].op_type == "Shape"
            {
                skip.insert(sh_i);
            }
            skip.extend([idx, clip_i, exp_i, div_i, m1_i, m2_i]);
            replace_at.insert(
                m2_i,
                GraphNode::make(
                    "SimplifiedLayerNormalization",
                    "",
                    format!("__bd_sln_{cnt}"),
                    vec![x_name.clone(), gamma_name],
                    vec![nodes[m2_i].outputs[0].clone()],
                    vec![
                        encode_attr_int("axis", -1),
                        encode_attr_float("epsilon", epsilon),
                        encode_attr_int("stash_type", 1),
                    ],
                ),
            );
            cnt += 1;
        }
    }

    if cnt > 0 {
        let old = std::mem::take(nodes);
        let mut next = Vec::with_capacity(old.len());
        for (i, n) in old.into_iter().enumerate() {
            if let Some(rep) = replace_at.remove(&i) {
                next.push(rep);
            } else if !skip.contains(&i) {
                next.push(n);
            }
        }
        *nodes = next;
    }
    cnt
}

fn fuse_skip_sln(nodes: &mut Vec<GraphNode>, inits: &HashMap<String, ParsedInit<'_>>) -> usize {
    let (by_out, consumers) = build_graph_index(nodes);
    let mut skip: HashSet<usize> = HashSet::new();
    let mut replace_at: HashMap<usize, GraphNode> = HashMap::new();
    let mut cnt = 0usize;

    for (idx, n) in nodes.iter().enumerate() {
        if n.op_type != "SimplifiedLayerNormalization" || n.inputs.len() != 2 {
            continue;
        }
        let x_in = &n.inputs[0];
        let gamma = &n.inputs[1];
        let Some(&add_i) = by_out.get(x_in) else { continue };
        let add_n = &nodes[add_i];
        if add_n.op_type != "Add" || add_n.inputs.len() != 2 {
            continue;
        }
        if inits.contains_key(&add_n.inputs[0]) || inits.contains_key(&add_n.inputs[1]) {
            continue;
        }
        let other_cons: Vec<usize> = consumers
            .get(x_in)
            .map(|cs| cs.iter().copied().filter(|&c| c != idx).collect())
            .unwrap_or_default();
        if !other_cons.iter().all(|&c| c > idx) {
            continue;
        }
        skip.insert(add_i);
        skip.insert(idx);
        let outs = if other_cons.is_empty() {
            vec![n.outputs[0].clone()]
        } else {
            vec![n.outputs[0].clone(), String::new(), String::new(), x_in.clone()]
        };
        replace_at.insert(
            idx,
            GraphNode::make(
                "SkipSimplifiedLayerNormalization",
                "com.microsoft",
                format!("__bd_skip_sln_{cnt}"),
                vec![add_n.inputs[0].clone(), add_n.inputs[1].clone(), gamma.clone()],
                outs,
                vec![encode_attr_float("epsilon", 1e-12)],
            ),
        );
        cnt += 1;
    }

    if cnt > 0 {
        let old = std::mem::take(nodes);
        let mut next = Vec::with_capacity(old.len());
        for (i, n) in old.into_iter().enumerate() {
            if let Some(rep) = replace_at.remove(&i) {
                next.push(rep);
            } else if !skip.contains(&i) {
                next.push(n);
            }
        }
        *nodes = next;
    }
    cnt
}

fn fuse_bias_gelu(nodes: &mut Vec<GraphNode>, inits: &HashMap<String, ParsedInit<'_>>) -> usize {
    let (by_out, consumers) = build_graph_index(nodes);
    let mut skip: HashSet<usize> = HashSet::new();
    let mut replace_at: HashMap<usize, GraphNode> = HashMap::new();
    let mut cnt = 0usize;

    for (idx, n) in nodes.iter().enumerate() {
        if n.op_type != "Erf" || n.inputs.len() != 1 || n.outputs.len() != 1 {
            continue;
        }
        let Some(&div_i) = by_out.get(&n.inputs[0]) else { continue };
        if nodes[div_i].op_type != "Div" || nodes[div_i].inputs.len() != 2 {
            continue;
        }
        let x_in = &nodes[div_i].inputs[0];
        let Some(c_add1) = consumers.get(&n.outputs[0]) else { continue };
        if c_add1.len() != 1 || nodes[c_add1[0]].op_type != "Add" {
            continue;
        }
        let add1_i = c_add1[0];
        let Some(c_m1) = consumers.get(&nodes[add1_i].outputs[0]) else { continue };
        if c_m1.len() != 1 || nodes[c_m1[0]].op_type != "Mul" {
            continue;
        }
        let mul1_i = c_m1[0];
        let Some(c_m2) = consumers.get(&nodes[mul1_i].outputs[0]) else { continue };
        if c_m2.len() != 1 || nodes[c_m2[0]].op_type != "Mul" {
            continue;
        }
        let mul2_i = c_m2[0];

        let Some(&add_b_i) = by_out.get(x_in) else { continue };
        let add_b = &nodes[add_b_i];
        if add_b.op_type != "Add" || add_b.inputs.len() != 2 {
            continue;
        }
        let Some(x_cons) = consumers.get(x_in) else { continue };
        if x_cons.len() != 2 || !x_cons.contains(&div_i) || !x_cons.contains(&mul1_i) {
            continue;
        }

        let (data_in, bias_in) = if inits.get(&add_b.inputs[0]).is_some_and(|i| i.dims.len() == 1) {
            (&add_b.inputs[1], &add_b.inputs[0])
        } else if inits.get(&add_b.inputs[1]).is_some_and(|i| i.dims.len() == 1) {
            (&add_b.inputs[0], &add_b.inputs[1])
        } else {
            continue;
        };

        skip.extend([add_b_i, div_i, idx, add1_i, mul1_i, mul2_i]);
        replace_at.insert(
            mul2_i,
            GraphNode::make(
                "BiasGelu",
                "com.microsoft",
                format!("__bd_bgelu_{cnt}"),
                vec![data_in.clone(), bias_in.clone()],
                vec![nodes[mul2_i].outputs[0].clone()],
                vec![],
            ),
        );
        cnt += 1;
    }

    if cnt > 0 {
        let old = std::mem::take(nodes);
        let mut next = Vec::with_capacity(old.len());
        for (i, n) in old.into_iter().enumerate() {
            if let Some(rep) = replace_at.remove(&i) {
                next.push(rep);
            } else if !skip.contains(&i) {
                next.push(n);
            }
        }
        *nodes = next;
    }
    cnt
}

/// IEEE 754 binary32 -> binary16 round-to-nearest-even bit conversion.
#[inline]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> clamp to max finite FP16? Match numpy astype(float16): saturate to Inf for > 65504
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        // Underflow to signed zero
        return sign;
    }
    if unbiased < -14 {
        // Subnormal FP16
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let mut q = full_mant >> shift;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }

    // Normal FP16 with round-to-nearest-even
    let h_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1FFF;
    let mut h_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x400 {
            let next_exp = h_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

fn extract_f32_raw_slice(bytes: &[u8]) -> Option<&[u8]> {
    let mut data_type: u64 = 0;
    let mut has_float_data = false;
    let mut raw_data: Option<&[u8]> = None;

    let mut pos = 0;
    while pos < bytes.len() {
        let (f, w, val, next) = read_field(bytes, pos)?;
        match (f, w) {
            (2, WIRE_VARINT) => data_type = read_varint(val, 0)?.0,
            (4, WIRE_FIXED32 | WIRE_LEN) => has_float_data = true,
            (9, WIRE_LEN) => raw_data = Some(val),
            _ => {}
        }
        pos = next;
    }

    if data_type == TENSOR_FLOAT && !has_float_data {
        let raw = raw_data?;
        if raw.len() % 4 == 0 {
            return Some(raw);
        }
    }
    None
}

fn convert_f32_tensor_to_f16(init: &ParsedInit<'_>) -> Vec<u8> {
    if let Some(raw_f32) = extract_f32_raw_slice(init.as_proto_bytes()) {
        let n_elems = raw_f32.len() / 4;
        let clamp_eps = n_elems == 1 && {
            let v = f32::from_le_bytes(raw_f32.try_into().unwrap());
            v > 0.0 && v < 1e-5
        };
        let mut t = Vec::with_capacity(n_elems * 2 + init.name.len() + 48);
        for &d in &init.dims {
            write_varint_field(&mut t, 1, d as u64);
        }
        write_varint_field(&mut t, 2, TENSOR_FLOAT16);
        write_len_field(&mut t, 8, init.name.as_bytes());
        write_tag(&mut t, 9, WIRE_LEN);
        write_varint(&mut t, (n_elems * 2) as u64);
        if clamp_eps {
            t.extend_from_slice(&f32_to_f16_bits(1e-4).to_le_bytes());
        } else {
            let start = t.len();
            t.resize(start + n_elems * 2, 0);
            let dst = &mut t[start..];
            for (c, out_c) in raw_f32.chunks_exact(4).zip(dst.chunks_exact_mut(2)) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let h = f32_to_f16_bits(v).to_le_bytes();
                out_c[0] = h[0];
                out_c[1] = h[1];
            }
        }
        return t;
    }

    let vals = init.read_f32().unwrap_or_default();
    // Clamp tiny scalar epsilon (<1e-5, >0) to 1e-4 so Clip/Div never divides by 0 in FP16.
    let clamp_eps = vals.len() == 1 && vals[0] > 0.0 && vals[0] < 1e-5;
    let mut t = Vec::with_capacity(vals.len() * 2 + init.name.len() + 48);
    for &d in &init.dims {
        write_varint_field(&mut t, 1, d as u64);
    }
    write_varint_field(&mut t, 2, TENSOR_FLOAT16);
    write_len_field(&mut t, 8, init.name.as_bytes());
    write_tag(&mut t, 9, WIRE_LEN);
    write_varint(&mut t, (vals.len() * 2) as u64);
    if clamp_eps {
        t.extend_from_slice(&f32_to_f16_bits(1e-4).to_le_bytes());
    } else {
        for &v in &vals {
            t.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
    }
    t
}

fn encode_attr_int(name: &str, val: i64) -> Vec<u8> {
    let mut a = Vec::with_capacity(name.len() + 16);
    write_len_field(&mut a, 1, name.as_bytes());
    write_varint_field(&mut a, 3, val as u64);
    write_varint_field(&mut a, 20, ATTR_INT);
    a
}

fn encode_attr_float(name: &str, val: f32) -> Vec<u8> {
    let mut a = Vec::with_capacity(name.len() + 16);
    write_len_field(&mut a, 1, name.as_bytes());
    write_fixed32_field(&mut a, 2, val.to_bits());
    write_varint_field(&mut a, 20, ATTR_FLOAT);
    a
}

fn encode_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = Vec::with_capacity(name.len() + vals.len() * 2 + 16);
    write_len_field(&mut a, 1, name.as_bytes());
    for &v in vals {
        write_varint_field(&mut a, 8, v as u64);
    }
    write_varint_field(&mut a, 20, ATTR_INTS);
    a
}

fn encode_f32_tensor(name: &str, dims: &[i64], vals: &[f32]) -> Vec<u8> {
    let mut t = Vec::with_capacity(vals.len() * 4 + name.len() + 48);
    for &d in dims {
        write_varint_field(&mut t, 1, d as u64);
    }
    write_varint_field(&mut t, 2, TENSOR_FLOAT);
    write_len_field(&mut t, 8, name.as_bytes());
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_len_field(&mut t, 9, &raw);
    t
}

fn encode_i64_tensor_dims(name: &str, dims: &[i64], vals: &[i64]) -> Vec<u8> {
    let mut t = Vec::with_capacity(vals.len() * 8 + name.len() + 48);
    for &d in dims {
        write_varint_field(&mut t, 1, d as u64);
    }
    write_varint_field(&mut t, 2, TENSOR_INT64);
    write_len_field(&mut t, 8, name.as_bytes());
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_len_field(&mut t, 9, &raw);
    t
}

fn parse_value_info_name(bytes: &[u8]) -> Option<String> {
    let mut pos = 0;
    while pos < bytes.len() {
        let (f, w, val, next) = read_field(bytes, pos)?;
        if f == 1 && w == WIRE_LEN {
            return std::str::from_utf8(val).ok().map(String::from);
        }
        pos = next;
    }
    None
}

/// Multiply dim[0].dim_value inside a ValueInfoProto by `batch_size`.
fn scale_value_info_batch_dim(vi: &[u8], batch_size: i64) -> Vec<u8> {
    let mut out = Vec::with_capacity(vi.len() + 8);
    let mut pos = 0;
    while pos < vi.len() {
        let Some((f, w, val, next)) = read_field(vi, pos) else { return vi.to_vec() };
        if f == 2 && w == WIRE_LEN {
            write_len_field(&mut out, 2, &scale_type_proto_batch_dim(val, batch_size));
        } else {
            write_raw_field(&mut out, f, w, val);
        }
        pos = next;
    }
    out
}

fn scale_type_proto_batch_dim(tp: &[u8], batch_size: i64) -> Vec<u8> {
    let mut out = Vec::with_capacity(tp.len() + 8);
    let mut pos = 0;
    while pos < tp.len() {
        let Some((f, w, val, next)) = read_field(tp, pos) else { return tp.to_vec() };
        if f == 1 && w == WIRE_LEN {
            write_len_field(&mut out, 1, &scale_tensor_type_batch_dim(val, batch_size));
        } else {
            write_raw_field(&mut out, f, w, val);
        }
        pos = next;
    }
    out
}

fn scale_tensor_type_batch_dim(tt: &[u8], batch_size: i64) -> Vec<u8> {
    let mut out = Vec::with_capacity(tt.len() + 8);
    let mut pos = 0;
    while pos < tt.len() {
        let Some((f, w, val, next)) = read_field(tt, pos) else { return tt.to_vec() };
        if f == 2 && w == WIRE_LEN {
            write_len_field(&mut out, 2, &scale_shape_proto_batch_dim(val, batch_size));
        } else {
            write_raw_field(&mut out, f, w, val);
        }
        pos = next;
    }
    out
}

fn scale_shape_proto_batch_dim(sp: &[u8], batch_size: i64) -> Vec<u8> {
    let mut out = Vec::with_capacity(sp.len() + 8);
    let mut pos = 0;
    let mut dim_idx = 0usize;
    while pos < sp.len() {
        let Some((f, w, val, next)) = read_field(sp, pos) else { return sp.to_vec() };
        if f == 1 && w == WIRE_LEN {
            if dim_idx == 0 {
                let mut dim_out = Vec::with_capacity(val.len() + 8);
                let mut dp = 0;
                while dp < val.len() {
                    let Some((df, dw, dval, dnext)) = read_field(val, dp) else {
                        return sp.to_vec();
                    };
                    if df == 1 && dw == WIRE_VARINT
                        && let Some((v, _)) = read_varint(dval, 0)
                    {
                        write_varint_field(&mut dim_out, 1, (v as i64 * batch_size) as u64);
                    } else {
                        write_raw_field(&mut dim_out, df, dw, dval);
                    }
                    dp = dnext;
                }
                write_len_field(&mut out, 1, &dim_out);
            } else {
                write_len_field(&mut out, 1, val);
            }
            dim_idx += 1;
        } else {
            write_raw_field(&mut out, f, w, val);
        }
        pos = next;
    }
    out
}

fn opset_is_ms(bytes: &[u8]) -> bool {
    let mut pos = 0;
    while pos < bytes.len() {
        let Some((f, w, val, next)) = read_field(bytes, pos) else { return false };
        if f == 1 && w == WIRE_LEN && val == b"com.microsoft" {
            return true;
        }
        pos = next;
    }
    false
}

fn parse_attribute(
    bytes: &[u8],
    perm_out: &mut Option<Vec<i64>>,
    cast_to_out: &mut Option<u64>,
    const_i64_out: &mut Option<Vec<i64>>,
) {
    let mut name: &[u8] = &[];
    let mut int_val: Option<u64> = None;
    let mut ints: Vec<i64> = Vec::new();
    let mut tensor_bytes: Option<&[u8]> = None;

    let mut pos = 0;
    while pos < bytes.len() {
        let Some((f, w, val, next)) = read_field(bytes, pos) else { return };
        match (f, w) {
            (1, WIRE_LEN) => name = val,
            (3, WIRE_VARINT) => int_val = read_varint(val, 0).map(|(v, _)| v),
            (5, WIRE_LEN) => tensor_bytes = Some(val),
            (8, WIRE_VARINT) => {
                if let Some((v, _)) = read_varint(val, 0) {
                    ints.push(v as i64);
                }
            }
            (8, WIRE_LEN) => {
                let mut p = 0;
                while p < val.len() {
                    let Some((v, np)) = read_varint(val, p) else { break };
                    ints.push(v as i64);
                    p = np;
                }
            }
            _ => {}
        }
        pos = next;
    }

    if name == b"perm" && !ints.is_empty() {
        *perm_out = Some(ints);
    } else if name == b"to" && let Some(v) = int_val {
        *cast_to_out = Some(v);
    } else if name == b"value" && let Some(tb) = tensor_bytes {
        *const_i64_out = parse_i64_tensor(tb);
    }
}

fn parse_f32_tensor(bytes: &[u8]) -> Option<Vec<f32>> {
    let mut data_type: u64 = 0;
    let mut float_data: Vec<f32> = Vec::new();
    let mut raw_data: Option<&[u8]> = None;

    let mut pos = 0;
    while pos < bytes.len() {
        let (f, w, val, next) = read_field(bytes, pos)?;
        match (f, w) {
            (2, WIRE_VARINT) => data_type = read_varint(val, 0)?.0,
            (4, WIRE_FIXED32) => float_data.push(f32::from_le_bytes(val.try_into().ok()?)),
            (4, WIRE_LEN) => {
                for c in val.chunks_exact(4) {
                    float_data.push(f32::from_le_bytes(c.try_into().unwrap()));
                }
            }
            (9, WIRE_LEN) => raw_data = Some(val),
            _ => {}
        }
        pos = next;
    }

    if data_type != TENSOR_FLOAT {
        return None;
    }
    if !float_data.is_empty() {
        return Some(float_data);
    }
    let raw = raw_data?;
    if raw.len() % 4 != 0 {
        return None;
    }
    Some(
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

fn parse_i64_tensor(bytes: &[u8]) -> Option<Vec<i64>> {
    let mut data_type: u64 = 0;
    let mut int64_data: Vec<i64> = Vec::new();
    let mut raw_data: Option<&[u8]> = None;

    let mut pos = 0;
    while pos < bytes.len() {
        let (f, w, val, next) = read_field(bytes, pos)?;
        match (f, w) {
            (2, WIRE_VARINT) => data_type = read_varint(val, 0)?.0,
            (7, WIRE_VARINT) => int64_data.push(read_varint(val, 0)?.0 as i64),
            (7, WIRE_LEN) => {
                let mut p = 0;
                while p < val.len() {
                    let (v, np) = read_varint(val, p)?;
                    int64_data.push(v as i64);
                    p = np;
                }
            }
            (9, WIRE_LEN) => raw_data = Some(val),
            _ => {}
        }
        pos = next;
    }

    if data_type != TENSOR_INT64 {
        return None;
    }
    if !int64_data.is_empty() {
        return Some(int64_data);
    }
    let raw = raw_data?;
    if raw.len() % 8 != 0 {
        return None;
    }
    Some(
        raw.chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

#[inline]
fn read_varint(buf: &[u8], mut pos: usize) -> Option<(u64, usize)> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while pos < buf.len() && shift < 64 {
        let b = buf[pos];
        pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return Some((val, pos));
        }
        shift += 7;
    }
    None
}

#[inline]
fn read_field(buf: &[u8], pos: usize) -> Option<(u32, u32, &[u8], usize)> {
    let (tag, p) = read_varint(buf, pos)?;
    let field_num = (tag >> 3) as u32;
    let wire_type = (tag & 7) as u32;
    match wire_type {
        WIRE_VARINT => {
            let (_, next) = read_varint(buf, p)?;
            Some((field_num, wire_type, &buf[p..next], next))
        }
        WIRE_FIXED64 => {
            let next = p.checked_add(8)?;
            if next > buf.len() {
                return None;
            }
            Some((field_num, wire_type, &buf[p..next], next))
        }
        WIRE_LEN => {
            let (len, start) = read_varint(buf, p)?;
            let next = start.checked_add(len as usize)?;
            if next > buf.len() {
                return None;
            }
            Some((field_num, wire_type, &buf[start..next], next))
        }
        WIRE_FIXED32 => {
            let next = p.checked_add(4)?;
            if next > buf.len() {
                return None;
            }
            Some((field_num, wire_type, &buf[p..next], next))
        }
        _ => None,
    }
}

#[inline]
fn write_varint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
            out.push(b);
        } else {
            out.push(b);
            break;
        }
    }
}

#[inline]
fn write_tag(out: &mut Vec<u8>, field_num: u32, wire_type: u32) {
    write_varint(out, (u64::from(field_num) << 3) | u64::from(wire_type));
}

#[inline]
fn write_varint_field(out: &mut Vec<u8>, field_num: u32, val: u64) {
    write_tag(out, field_num, WIRE_VARINT);
    write_varint(out, val);
}

#[inline]
fn write_fixed32_field(out: &mut Vec<u8>, field_num: u32, bits: u32) {
    write_tag(out, field_num, WIRE_FIXED32);
    out.extend_from_slice(&bits.to_le_bytes());
}

#[inline]
fn write_len_field(out: &mut Vec<u8>, field_num: u32, data: &[u8]) {
    write_tag(out, field_num, WIRE_LEN);
    write_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

#[inline]
fn write_raw_field(out: &mut Vec<u8>, field_num: u32, wire_type: u32, raw_val: &[u8]) {
    if wire_type == WIRE_LEN {
        write_len_field(out, field_num, raw_val);
    } else {
        write_tag(out, field_num, wire_type);
        out.extend_from_slice(raw_val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_matching_model_returns_none() {
        let node = GraphNode::make("Reshape", "", "r".into(), vec!["a".into(), "s".into()], vec!["b".into()], vec![]);
        let mut graph = Vec::new();
        write_len_field(&mut graph, 1, &node.encode());
        let mut model = Vec::new();
        write_len_field(&mut model, 7, &graph);
        assert!(fuse_sdpa_to_mha(&model).is_none());
    }

    #[test]
    fn encodes_and_decodes_negative_i64_tensor() {
        let bytes = encode_i64_tensor_dims("shape", &[3], &[0, 0, -1]);
        assert_eq!(parse_i64_tensor(&bytes), Some(vec![0, 0, -1]));
    }

    #[test]
    fn f32_to_f16_matches_ieee754() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(100_000.0), 0x7C00); // +inf
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        // Smallest positive subnormal: 2^-24 -> 0x0001
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001);
        // 1e-4 -> normal/subnormal non-zero
        assert_ne!(f32_to_f16_bits(1e-4), 0x0000);
    }

    #[test]
    fn fuses_matching_sdpa_subgraph_and_adds_ms_opset() {
        let mk = |op: &str, ins: &[&str], outs: &[&str], attrs: Vec<Vec<u8>>| -> Vec<u8> {
            GraphNode::make(
                op,
                "",
                String::new(),
                ins.iter().map(|s| s.to_string()).collect(),
                outs.iter().map(|s| s.to_string()).collect(),
                attrs,
            )
            .encode()
        };
        let mut const_shape = Vec::new();
        write_len_field(&mut const_shape, 2, b"shape_c");
        write_len_field(&mut const_shape, 4, b"Constant");
        let mut attr = Vec::new();
        write_len_field(&mut attr, 1, b"value");
        write_len_field(&mut attr, 5, &encode_i64_tensor_dims("", &[5], &[1, 1500, 3, 16, 32]));
        write_varint_field(&mut attr, 20, 4);
        write_len_field(&mut const_shape, 5, &attr);

        // Minimal ValueInfo for output "out4d" so DCE keeps the graph alive
        let mut vi_out = Vec::new();
        write_len_field(&mut vi_out, 1, b"out4d");

        let mut graph = Vec::new();
        write_len_field(&mut graph, 1, &const_shape);
        write_len_field(&mut graph, 1, &mk("MatMul", &["x_in", "w_qkv"], &["qkv_lin"], vec![]));
        write_len_field(&mut graph, 1, &mk("Reshape", &["qkv_lin", "shape_c"], &["rs_out"], vec![]));
        write_len_field(&mut graph, 1, &mk("Transpose", &["rs_out"], &["tr0_out"], vec![encode_attr_ints("perm", &[2, 0, 3, 1, 4])]));
        write_len_field(&mut graph, 1, &mk("Split", &["tr0_out"], &["sp0", "sp1", "sp2"], vec![]));
        write_len_field(&mut graph, 1, &mk("Squeeze", &["sp2"], &["v4d"], vec![]));
        write_len_field(&mut graph, 1, &mk("Mul", &["q4d", "sc_q"], &["qm"], vec![]));
        write_len_field(&mut graph, 1, &mk("Transpose", &["k4d"], &["kt"], vec![encode_attr_ints("perm", &[0, 1, 3, 2])]));
        write_len_field(&mut graph, 1, &mk("Mul", &["kt", "sc_k"], &["km"], vec![]));
        write_len_field(&mut graph, 1, &mk("MatMul", &["qm", "km"], &["scores"], vec![]));
        write_len_field(&mut graph, 1, &mk("Softmax", &["scores"], &["probs"], vec![]));
        write_len_field(&mut graph, 1, &mk("MatMul", &["probs", "v4d"], &["out4d"], vec![]));
        write_len_field(&mut graph, 12, &vi_out);

        let mut model = Vec::new();
        write_len_field(&mut model, 7, &graph);

        let (fused, count) = fuse_sdpa_to_mha(&model).expect("should fuse");
        assert_eq!(count, 1);
        assert!(fused.windows(b"com.microsoft".len()).any(|w| w == b"com.microsoft"));
        assert!(fused.windows(b"MultiHeadAttention".len()).any(|w| w == b"MultiHeadAttention"));
        assert!(fuse_sdpa_to_mha(&fused).is_none());
    }

    #[test]
    fn bundled_model_optimizes_for_dml_and_cpu_targets() {
        let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("beat_this_zouk_v3_full.onnx");
        let Ok(raw) = std::fs::read(&model_path) else {
            return;
        };

        let count_ops = |bytes: &[u8]| -> HashMap<String, usize> {
            let mut pos = 0;
            let mut graph = None;
            while pos < bytes.len() {
                let Some((f, w, val, next)) = read_field(bytes, pos) else { break };
                if f == 7 && w == WIRE_LEN {
                    graph = Some(val);
                    break;
                }
                pos = next;
            }
            let mut counts = HashMap::new();
            let g = graph.expect("graph field");
            let mut gp = 0;
            while gp < g.len() {
                let Some((f, w, val, next)) = read_field(g, gp) else { break };
                if f == 1 && w == WIRE_LEN
                    && let Some(node) = GraphNode::from_raw(val)
                {
                    *counts.entry(node.op_type).or_insert(0) += 1;
                }
                gp = next;
            }
            counts
        };

        let dml_b1 = optimize_for_target(&raw, FuseTarget::DirectMl { fp16: true, batch_size: 1 })
            .expect("dml b1");
        let dml_b1_ops = count_ops(&dml_b1);
        assert_eq!(dml_b1_ops.get("MultiHeadAttention").copied(), Some(12));
        assert_eq!(dml_b1_ops.get("SimplifiedLayerNormalization").copied(), Some(25));
        assert_eq!(dml_b1_ops.get("RotaryEmbedding").copied(), None);
        assert!(dml_b1.len() < raw.len() * 6 / 10, "fp16 model should shrink by ~45%");

        let dml_b4 = optimize_for_target(&raw, FuseTarget::DirectMl { fp16: true, batch_size: 4 })
            .expect("dml b4");
        let dml_b4_ops = count_ops(&dml_b4);
        assert_eq!(dml_b4_ops.get("MultiHeadAttention").copied(), Some(12));
        assert_eq!(dml_b4_ops.get("SimplifiedLayerNormalization").copied(), Some(25));

        let cpu = optimize_for_target(&raw, FuseTarget::Cpu).expect("cpu");
        let cpu_ops = count_ops(&cpu);
        assert_eq!(cpu_ops.get("MultiHeadAttention").copied(), Some(12));
        assert_eq!(cpu_ops.get("RotaryEmbedding").copied(), Some(24));
        assert_eq!(cpu_ops.get("BiasGelu").copied(), Some(12));
        assert_eq!(cpu_ops.get("SkipSimplifiedLayerNormalization").copied(), Some(18));
        assert_eq!(cpu_ops.get("SimplifiedLayerNormalization").copied(), Some(7));
    }
}
