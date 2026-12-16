//! The beat network (Beat This!, CPJKU, MIT licence) run with ONNX Runtime in overlapping 1500-frame
//! windows (`beat_this.inference.split_piece`, `avoid_short_end=True`, `overlap_mode="keep_first"`):
//! the spectrogram is preceded by 6 zero frames and cut into 1500-frame windows that overlap by 12;
//! each window contributes its outputs 6..1494. When the track fits one window it is zero padded;
//! otherwise the last window holds the final 1488 real frames followed by 12 zero frames and
//! supplies whatever frames are still missing.

use super::mel::N_MELS;
use super::onnx_fuse::{self, FuseTarget};
use ort::session::Session;
use ort::session::builder::{GraphOptimizationLevel, PrepackedWeights};
use ort::value::TensorRef;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Frames per network window.
pub const WINDOW: usize = 1500;
/// Frames dropped at each window edge.
pub const BORDER: usize = 6;
/// New frames per full window.
pub const STEP: usize = WINDOW - 2 * BORDER;
/// File name of the default model (Beat This! Zouk v3 full).
pub const MODEL_FILE: &str = "beat_this_zouk_v3_full.onnx";
/// Fallback model filenames checked when the default file is absent.
pub const FALLBACK_MODEL_FILES: &[&str] = &[
    "beat_this_zouk_v2_full.onnx",
    "beat_this_final0.onnx",
];

/// Per-frame logits for the whole track.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Logits {
    pub beat: Vec<f32>,
    pub downbeat: Vec<f32>,
}

/// Where to look for the model: `BEAT_DETECT_MODEL` (or `RUSTDJ_BEAT_MODEL`), then
/// `models/beat_this_zouk_v3_full.onnx` (or fallback filenames) next to the executable and its
/// parents, then `models/` under the working directory.
pub fn find_model() -> Option<PathBuf> {
    for var in ["BEAT_DETECT_MODEL", "RUSTDJ_BEAT_MODEL"] {
        if let Some(path) = std::env::var_os(var).map(PathBuf::from)
            && path.is_file()
        {
            return Some(path);
        }
    }
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        dirs.extend(exe.ancestors().skip(1).take(4).map(Path::to_path_buf));
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd);
    }
    std::iter::once(MODEL_FILE)
        .chain(FALLBACK_MODEL_FILES.iter().copied())
        .find_map(|file| dirs.iter().map(|d| d.join("models").join(file)).find(|p| p.is_file()))
}

/// True when the environment requests CPU-only inference.
pub fn cpu_forced_by_env() -> bool {
    std::env::var_os("BEAT_DETECT_CPU").is_some() || std::env::var_os("RUSTDJ_BEAT_CPU").is_some()
}

/// True when the environment disables DirectML FP16 and forces FP32.
pub fn fp32_forced_by_env() -> bool {
    std::env::var_os("BEAT_DETECT_FP32").is_some()
}

/// A loaded network session.
pub struct BeatModel {
    session: Session,
    backend: &'static str,
    batch_size: usize,
    window_buf: Vec<f32>,
}

/// Lazily loaded & cached raw/optimized ONNX bytes shared across worker sessions so the file is
/// read and rewritten at most once per run.
pub struct PreparedModelBytes {
    path: PathBuf,
    raw: OnceLock<Option<Vec<u8>>>,
    cpu_fused: OnceLock<Option<Vec<u8>>>,
}

impl PreparedModelBytes {
    /// Prepare a handle for `path`. File read and backend-specific graph rewrites run lazily only
    /// on backends that need them, so macOS CoreML never pays the read/copy cost.
    pub fn from_path(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
            raw: OnceLock::new(),
            cpu_fused: OnceLock::new(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn raw(&self) -> Option<&[u8]> {
        self.raw.get_or_init(|| std::fs::read(&self.path).ok()).as_deref()
    }

    fn cpu_fused(&self) -> Option<&[u8]> {
        self.cpu_fused
            .get_or_init(|| {
                self.raw()
                    .and_then(|raw| onnx_fuse::optimize_for_target(raw, FuseTarget::Cpu))
            })
            .as_deref()
    }

    #[cfg(target_os = "windows")]
    fn directml_optimized(&self, fp16: bool, batch_size: usize) -> Option<Vec<u8>> {
        self.raw()
            .and_then(|raw| onnx_fuse::optimize_for_target(raw, FuseTarget::DirectMl { fp16, batch_size }))
    }
}

/// ONNX Runtime allows one environment per process; every session shares it.
fn environment() -> Result<&'static ort::environment::Environment, String> {
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| ort::init().with_name("beat-detect").build().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

fn commit_maybe_fused(
    mut builder: ort::session::builder::SessionBuilder,
    path: &Path,
    fused: Option<&[u8]>,
) -> ort::Result<Session> {
    if let Some(bytes) = fused {
        builder.commit_from_memory(bytes)
    } else {
        builder.commit_from_file(path)
    }
}

/// Describe a single window to extract from a spectrogram and where to write its valid outputs.
#[derive(Clone, Copy, Debug)]
pub struct WindowSpec {
    /// Start frame in the spectrogram (may be negative for leading zero padding).
    pub start: isize,
    /// First valid output frame inside the 1500-frame network output.
    pub out_offset: usize,
    /// Destination frame index in the track's `Logits`.
    pub dst_offset: usize,
    /// Number of valid frames to copy.
    pub count: usize,
}

/// Compute the exact sequence of window specs matching `beat_this.inference.split_piece`
/// (`avoid_short_end=True`, `overlap_mode="keep_first"`).
pub fn plan_windows(frames: usize) -> Vec<WindowSpec> {
    if frames == 0 {
        return Vec::new();
    }
    let mut specs = Vec::with_capacity(frames.div_ceil(STEP));
    let mut done = 0usize;
    while done + STEP <= frames {
        specs.push(WindowSpec {
            start: done as isize - BORDER as isize,
            out_offset: BORDER,
            dst_offset: done,
            count: STEP,
        });
        done += STEP;
    }
    if done < frames {
        let start = if done == 0 {
            -(BORDER as isize)
        } else {
            frames as isize - (WINDOW - BORDER) as isize
        };
        let r0 = (done as isize - start) as usize;
        specs.push(WindowSpec {
            start,
            out_offset: r0,
            dst_offset: done,
            count: frames - done,
        });
    }
    specs
}

impl BeatModel {
    /// Load with hardware acceleration when available (DirectML on Windows, CoreML on macOS),
    /// unless `BEAT_DETECT_CPU` / `RUSTDJ_BEAT_CPU` is set.
    pub fn load(path: &Path) -> Result<BeatModel, String> {
        BeatModel::load_on(path, !cpu_forced_by_env())
    }

    /// Name of the active execution backend (`"DirectML"`, `"CoreML"`, or `"CPU"`).
    pub fn backend(&self) -> &'static str {
        self.backend
    }

    /// Static batch size of the loaded session (`1` on CPU/CoreML/single-track, up to `4` on batched DirectML).
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Load on CPU, or with the platform's native hardware execution provider when `gpu` is true.
    pub fn load_on(path: &Path, gpu: bool) -> Result<BeatModel, String> {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
        let prepared = PreparedModelBytes::from_path(path);
        Self::load_prepared(&prepared, gpu, threads)
    }

    /// Load a session from pre-prepared model bytes with an explicit intra-op thread count.
    pub fn load_prepared(
        prepared: &PreparedModelBytes,
        gpu: bool,
        intra_threads: usize,
    ) -> Result<BeatModel, String> {
        Self::load_prepared_with_options(prepared, gpu, intra_threads, 1, true, None)
    }

    /// Load a session with full tuning control (static batch size for DirectML, spin-wait policy
    /// and shared `PrepackedWeights` for multi-session CPU execution).
    pub fn load_prepared_with_options(
        prepared: &PreparedModelBytes,
        gpu: bool,
        intra_threads: usize,
        batch_size: usize,
        allow_spinning: bool,
        prepacked: Option<&PrepackedWeights>,
    ) -> Result<BeatModel, String> {
        let path = &prepared.path;
        let env = environment()?;
        let threads = intra_threads.max(1);
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());

        let build_cpu = || -> Result<BeatModel, String> {
            let fused = prepared.cpu_fused();
            let make_builder = || -> Result<ort::session::builder::SessionBuilder, String> {
                let mut b = Session::builder(env)
                    .map_err(|e| fail(&e))?
                    .with_optimization_level(GraphOptimizationLevel::All)
                    .map_err(|e| fail(&e))?
                    .with_intra_threads(threads)
                    .map_err(|e| fail(&e))?
                    .with_inter_threads(1)
                    .map_err(|e| fail(&e))?;
                if !allow_spinning {
                    b = b
                        .with_config_entry("session.intra_op.allow_spinning", "0")
                        .map_err(|e| fail(&e))?;
                }
                if let Some(pw) = prepacked {
                    b = b.with_prepacked_weights(pw).map_err(|e| fail(&e))?;
                }
                Ok(b)
            };
            let session = if fused.is_some() {
                match commit_maybe_fused(make_builder()?, path, fused) {
                    Ok(s) => s,
                    Err(_) => make_builder()?.commit_from_file(path).map_err(|e| fail(&e))?,
                }
            } else {
                make_builder()?.commit_from_file(path).map_err(|e| fail(&e))?
            };
            Ok(BeatModel {
                session,
                backend: "CPU",
                batch_size: 1,
                window_buf: Vec::new(),
            })
        };

        if !gpu {
            return build_cpu();
        }

        #[cfg(target_os = "windows")]
        {
            let want_fp16 = !fp32_forced_by_env();
            let req_batch = batch_size.max(1);
            let make_dml = || -> Result<ort::session::builder::SessionBuilder, String> {
                Session::builder(env)
                    .map_err(|e| fail(&e))?
                    .with_optimization_level(GraphOptimizationLevel::All)
                    .map_err(|e| fail(&e))?
                    // Entire optimized graph fuses into 1 DmlFusedNode; 1 CPU thread avoids pool overhead.
                    .with_intra_threads(1)
                    .map_err(|e| fail(&e))?
                    .with_inter_threads(1)
                    .map_err(|e| fail(&e))?
                    // DirectML needs memory patterns off and sequential execution.
                    .with_memory_pattern(false)
                    .map_err(|e| fail(&e))?
                    .with_parallel_execution(false)
                    .map_err(|e| fail(&e))?
                    .with_execution_providers([ort::ep::DirectML::default()
                        .with_performance_preference(
                            ort::ep::directml::PerformancePreference::HighPerformance,
                        )
                        .build()])
                    .map_err(|e| fail(&e))
            };

            // Try fastest valid configuration first, cascading gracefully on legacy GPU drivers.
            let mut candidates: Vec<(bool, usize)> = Vec::new();
            if want_fp16 {
                if req_batch > 1 {
                    candidates.push((true, req_batch));
                }
                candidates.push((true, 1));
            }
            if req_batch > 1 && !want_fp16 {
                candidates.push((false, req_batch));
            }
            candidates.push((false, 1));

            let mut last_err: Option<String> = None;
            for (fp16, bs) in candidates {
                if let Some(bytes) = prepared.directml_optimized(fp16, bs) {
                    match make_dml()?.commit_from_memory(&bytes) {
                        Ok(session) => {
                            return Ok(BeatModel {
                                session,
                                backend: "DirectML",
                                batch_size: bs,
                                window_buf: Vec::new(),
                            });
                        }
                        Err(e) => last_err = Some(e.to_string()),
                    }
                }
            }

            // Final DirectML fallback: load unmodified file directly.
            match make_dml()?.commit_from_file(path) {
                Ok(session) => Ok(BeatModel {
                    session,
                    backend: "DirectML",
                    batch_size: 1,
                    window_buf: Vec::new(),
                }),
                Err(e) => {
                    let msg = last_err.unwrap_or_else(|| e.to_string());
                    eprintln!("beat-detect: DirectML init failed ({msg}), falling back to CPU");
                    build_cpu()
                }
            }
        }

        #[cfg(target_os = "macos")]
        {
            let _ = batch_size;
            // Keep standard ONNX ops for CoreML (do not inject com.microsoft contrib ops).
            let cache_dir = std::env::temp_dir().join("beat-detect-coreml-cache");
            let _ = std::fs::create_dir_all(&cache_dir);
            let mut ep = ort::ep::CoreML::default()
                .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
                .with_specialization_strategy(ort::ep::coreml::SpecializationStrategy::FastPrediction)
                .with_static_input_shapes(true);
            if let Some(dir_str) = cache_dir.to_str() {
                ep = ep.with_model_cache_dir(dir_str);
            }
            let tuned = Session::builder(env)
                .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::All))
                .and_then(|b| b.with_intra_threads(threads))
                .and_then(|b| b.with_execution_providers([ep.build()]))
                .and_then(|mut b| b.commit_from_file(path));
            if let Ok(session) = tuned {
                return Ok(BeatModel {
                    session,
                    backend: "CoreML",
                    batch_size: 1,
                    window_buf: Vec::new(),
                });
            }
            let fallback = Session::builder(env)
                .map_err(|e| fail(&e))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| fail(&e))?
                .with_intra_threads(threads)
                .map_err(|e| fail(&e))?
                .with_execution_providers([ort::ep::CoreML::default().build()])
                .map_err(|e| fail(&e))?
                .commit_from_file(path);
            match fallback {
                Ok(session) => Ok(BeatModel {
                    session,
                    backend: "CoreML",
                    batch_size: 1,
                    window_buf: Vec::new(),
                }),
                Err(e) => {
                    eprintln!("beat-detect: CoreML init failed ({e}), falling back to CPU");
                    build_cpu()
                }
            }
        }

        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            let _ = batch_size;
            build_cpu()
        }
    }

    /// Run one full static batch (`batch_size * WINDOW * N_MELS` floats) and invoke `on_output`
    /// with the flat `(beat, downbeat)` slices (`batch_size * WINDOW` floats each) without extra copies.
    pub fn run_batch_with<F>(&mut self, batch_input: &[f32], mut on_output: F) -> Result<(), String>
    where
        F: FnMut(&[f32], &[f32]),
    {
        let bs = self.batch_size;
        let expected_in = bs * WINDOW * N_MELS;
        if batch_input.len() != expected_in {
            return Err(format!(
                "batch input length {} != expected {}",
                batch_input.len(),
                expected_in
            ));
        }
        let input = TensorRef::from_array_view(([bs, WINDOW, N_MELS], batch_input))
            .map_err(|e| e.to_string())?;
        let outputs = self
            .session
            .run(ort::inputs!["spect" => input])
            .map_err(|e| e.to_string())?;
        let beat = outputs["beat"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?
            .1;
        let downbeat = outputs["downbeat"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?
            .1;
        let expected_out = bs * WINDOW;
        if beat.len() != expected_out || downbeat.len() != expected_out {
            return Err(format!(
                "unexpected output length {} / {} (expected {})",
                beat.len(),
                downbeat.len(),
                expected_out
            ));
        }
        on_output(beat, downbeat);
        Ok(())
    }

    /// Logits for every frame of `spect` (`frames * N_MELS` values), reusing the window buffer and
    /// copying output tensors directly without intermediate `Vec` allocations.
    pub fn logits(&mut self, spect: &[f32]) -> Result<Logits, String> {
        let frames = spect.len() / N_MELS;
        let mut out = Logits { beat: vec![0.0; frames], downbeat: vec![0.0; frames] };
        if frames == 0 {
            return Ok(out);
        }
        let specs = plan_windows(frames);
        let bs = self.batch_size;
        let stride = WINDOW * N_MELS;
        let total = bs * stride;
        if self.window_buf.len() != total {
            self.window_buf.resize(total, 0.0);
        }

        for chunk in specs.chunks(bs) {
            for (slot, spec) in chunk.iter().enumerate() {
                fill_window_into(
                    spect,
                    frames,
                    spec.start,
                    &mut self.window_buf[slot * stride..(slot + 1) * stride],
                );
            }
            // Zero any unused trailing slots in the final partial batch
            for slot in chunk.len()..bs {
                self.window_buf[slot * stride..(slot + 1) * stride].fill(0.0);
            }
            let input = TensorRef::from_array_view(([bs, WINDOW, N_MELS], self.window_buf.as_slice()))
                .map_err(|e| e.to_string())?;
            let outputs = self
                .session
                .run(ort::inputs!["spect" => input])
                .map_err(|e| e.to_string())?;
            let beat = outputs["beat"]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?
                .1;
            let downbeat = outputs["downbeat"]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?
                .1;
            let expected_out = bs * WINDOW;
            if beat.len() != expected_out || downbeat.len() != expected_out {
                return Err(format!("unexpected output length {} / {}", beat.len(), downbeat.len()));
            }
            for (slot, spec) in chunk.iter().enumerate() {
                let base = slot * WINDOW + spec.out_offset;
                out.beat[spec.dst_offset..spec.dst_offset + spec.count]
                    .copy_from_slice(&beat[base..base + spec.count]);
                out.downbeat[spec.dst_offset..spec.dst_offset + spec.count]
                    .copy_from_slice(&downbeat[base..base + spec.count]);
            }
        }
        Ok(out)
    }
}

/// Fill a single `WINDOW * N_MELS` slice from `spect` starting at `start` (zero-padding edges).
#[inline]
pub fn fill_window_into(spect: &[f32], frames: usize, start: isize, window: &mut [f32]) {
    debug_assert_eq!(window.len(), WINDOW * N_MELS);
    let valid_r_start = (-start).max(0) as usize;
    let valid_r_end = ((frames as isize - start).clamp(0, WINDOW as isize)) as usize;
    if valid_r_start > 0 {
        window[..valid_r_start * N_MELS].fill(0.0);
    }
    if valid_r_start < valid_r_end {
        let src_start = (start + valid_r_start as isize) as usize;
        let count = valid_r_end - valid_r_start;
        window[valid_r_start * N_MELS..valid_r_end * N_MELS]
            .copy_from_slice(&spect[src_start * N_MELS..(src_start + count) * N_MELS]);
    }
    if valid_r_end < WINDOW {
        window[valid_r_end * N_MELS..].fill(0.0);
    }
}

/// The windowing, independent of the network so it can be tested with a stand-in.
pub fn run_windows(
    spect: &[f32],
    infer: &mut dyn FnMut(&[f32]) -> Result<(Vec<f32>, Vec<f32>), String>,
) -> Result<Logits, String> {
    let frames = spect.len() / N_MELS;
    let mut out = Logits { beat: vec![0.0; frames], downbeat: vec![0.0; frames] };
    if frames == 0 {
        return Ok(out);
    }
    let mut window = vec![0.0f32; WINDOW * N_MELS];
    for spec in plan_windows(frames) {
        fill_window_into(spect, frames, spec.start, &mut window);
        let (beat, downbeat) = infer(&window)?;
        out.beat[spec.dst_offset..spec.dst_offset + spec.count]
            .copy_from_slice(&beat[spec.out_offset..spec.out_offset + spec.count]);
        out.downbeat[spec.dst_offset..spec.dst_offset + spec.count]
            .copy_from_slice(&downbeat[spec.out_offset..spec.out_offset + spec.count]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_every_frame_once() {
        let frames = 3100usize;
        let mut spect = vec![0.0f32; frames * N_MELS];
        for f in 0..frames {
            spect[f * N_MELS] = f as f32;
        }
        let mut infer = |w: &[f32]| -> Result<(Vec<f32>, Vec<f32>), String> {
            let b: Vec<f32> = (0..WINDOW).map(|r| w[r * N_MELS]).collect();
            let d = b.iter().map(|v| v * 2.0).collect();
            Ok((b, d))
        };
        let out = run_windows(&spect, &mut infer).unwrap();
        assert_eq!(out.beat.len(), frames);
        for f in 0..frames {
            assert_eq!(out.beat[f], f as f32);
            assert_eq!(out.downbeat[f], (f * 2) as f32);
        }
    }
}
