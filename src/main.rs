//! Standalone CLI for the Beat This! Zouk v3 neural beat & downbeat detection pipeline.
//!
//! Usage:
//!   beat-detect [OPTIONS] <audio-file-or-dir>...
//!
//! Outputs a `grids.json` compatible with the bundled `web/` review interface (or minimal
//! `{ "bpm", "downbeat", "beatgrid" }` JSON with `--minimal`).

use beat_detect::audio::{self, TrackInfo};
use beat_detect::grid::beat_ai;
use beat_detect::grid::beat_ai::beatgrid::{
    BeatGridConfig, BeatGridDiag, Confidence, Doubt, GridAnchor, GridMode, expand_beats_with_bar_pos,
};
use beat_detect::grid::beat_ai::mel::{self, N_MELS};
use beat_detect::grid::beat_ai::model::{
    BeatModel, Logits, MODEL_FILE, PreparedModelBytes, WINDOW, WindowSpec, fill_window_into,
    find_model, plan_windows,
};
use beat_detect::tags::{collect_audio_files, read_tags};
use ort::session::builder::PrepackedWeights;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

fn usage() {
    eprintln!(
        "Usage: beat-detect [OPTIONS] <audio-file-or-dir>...\n\n\
         Options:\n  \
           -o, --out <PATH>        Output JSON file (default: web/grids.json; use '-' for stdout)\n  \
           -m, --model <PATH>      Path to ONNX beat model (default: auto-discover models/{MODEL_FILE})\n  \
           -j, --jobs <N>          Parallel worker count (default: auto)\n  \
               --cpu               Force CPU inference (skip DirectML / CoreML)\n  \
               --minimal           Output minimal {{bpm, downbeat, beatgrid}} JSON schema\n  \
               --pretty            Pretty-print JSON output\n  \
               --prefer-50-120     Auto-fold steady linear tracks outside [--min-bpm, --max-bpm]\n  \
               --min-bpm <BPM>     Preferred DJ minimum BPM (default: 50.0)\n  \
               --max-bpm <BPM>     Preferred DJ maximum BPM (default: 120.0)\n  \
               --no-transient-snap Disable sub-frame kick/transient snapping\n  \
               --no-snap-bpm       Disable audio-verified 0.5-BPM snapping\n  \
               --no-bar-flip       Disable mid-song bar-flip detection\n  \
               --no-dynamic        Force single-tempo linear mode\n  \
               --no-macro-bar1     Disable full-song macro-structural Bar-1 tie-breaker\n  \
           -h, --help              Show this help message"
    );
}

#[derive(Serialize)]
struct DeviationJson {
    start: f64,
    end: f64,
    bpm: f64,
}

#[derive(Serialize)]
struct KickJson {
    call: String,
    share: f64,
}

#[derive(Serialize)]
struct ConfidenceJson {
    sure: bool,
    doubts: Vec<Doubt>,
    steady_share: Option<f64>,
    downbeat_strength: Option<f64>,
    bar_support: Option<[f64; 4]>,
    bar_changes: usize,
    kick: KickJson,
}

#[derive(Serialize)]
struct DiagJson {
    mode: &'static str,
    n_anchors: usize,
    effective_bpm: f64,
    linear_bpm_raw: f64,
    inlier_rms_ms: f64,
    p90_wrapped_ms: f64,
    ptp12_ms: f64,
    inlier_25_frac: f64,
    transient_shift_ms: f64,
    transient_snr: f64,
    snapped_half_bpm: bool,
    bpm_octave_folded: Option<&'static str>,
    bpm_flag: String,
    bpm_out_of_range: bool,
    macro_bar1_c3: f64,
    macro_bar1_flipped: bool,
    triple_vs_duple: f64,
    harm3_vs_24: f64,
    possible_6_8: bool,
    db_win_prob: f64,
    db_runner_prob: f64,
    db_phase_margin: f64,
    med_beat_prob: f64,
}

#[derive(Serialize)]
struct MinimalTrackJson {
    bpm: Option<f64>,
    downbeat: Option<f64>,
    beatgrid: Vec<GridAnchor>,
}

#[derive(Serialize)]
struct FullTrackJson {
    file: String,
    source: String,
    artist: String,
    title: String,
    duration: f64,
    tag_bpm: Option<f64>,
    tag_key: String,
    bpm: Option<f64>,
    steady: bool,
    mode: &'static str,
    beatgrid: Vec<GridAnchor>,
    deviations: Vec<DeviationJson>,
    first_downbeat: Option<f64>,
    confidence: Option<ConfidenceJson>,
    beats: Vec<(f64, u8)>,
    diag: DiagJson,
}

enum TrackOutput {
    Minimal(String, MinimalTrackJson),
    Full(FullTrackJson),
}

struct PreparedTrack {
    idx: usize,
    file: PathBuf,
    abs_file: PathBuf,
    info: TrackInfo,
    duration: f64,
    spect: Vec<f32>,
    mono_22k: Option<Vec<f32>>,
    prep_secs: f64,
}

struct InferredTrack {
    idx: usize,
    file: PathBuf,
    abs_file: PathBuf,
    info: TrackInfo,
    duration: f64,
    logits: Option<Logits>,
    spect: Vec<f32>,
    mono_22k: Option<Vec<f32>>,
    work_secs: f64,
}

fn prepare_track(idx: usize, file: &Path, keep_audio: bool) -> Result<PreparedTrack, String> {
    let abs_file = std::fs::canonicalize(file).unwrap_or_else(|_| file.to_path_buf());
    let info = read_tags(file);
    let decoded = audio::decode_for_analysis(file)?;
    let duration = decoded.duration_secs();
    let t_prep = Instant::now();
    let spect = mel::spectrogram(&decoded.mono_22k);
    let mono_22k = if keep_audio { Some(decoded.mono_22k) } else { None };
    let prep_secs = t_prep.elapsed().as_secs_f64();
    Ok(PreparedTrack {
        idx,
        file: file.to_path_buf(),
        abs_file,
        info,
        duration,
        spect,
        mono_22k,
        prep_secs,
    })
}

fn infer_track(model: &mut BeatModel, track: PreparedTrack) -> InferredTrack {
    let t0 = Instant::now();
    let logits = if track.spect.is_empty() {
        None
    } else {
        match model.logits(&track.spect) {
            Ok(l) => Some(l),
            Err(e) => {
                eprintln!("beat analyzer: {e}");
                None
            }
        }
    };
    let infer_secs = t0.elapsed().as_secs_f64();
    InferredTrack {
        idx: track.idx,
        file: track.file,
        abs_file: track.abs_file,
        info: track.info,
        duration: track.duration,
        logits,
        spect: track.spect,
        mono_22k: track.mono_22k,
        work_secs: track.prep_secs + infer_secs,
    }
}

/// Run a single track across multiple CPU sessions by parallelizing across its 1500-frame windows.
fn infer_track_window_parallel(models: &mut [BeatModel], track: PreparedTrack) -> InferredTrack {
    if models.len() <= 1 || track.spect.is_empty() {
        return infer_track(&mut models[0], track);
    }
    let frames = track.spect.len() / N_MELS;
    let specs = plan_windows(frames);
    if specs.len() <= 1 {
        return infer_track(&mut models[0], track);
    }

    let t0 = Instant::now();
    let next_w = AtomicUsize::new(0);
    let spect_ref = &track.spect;
    let specs_ref = &specs;
    let out_logits = Mutex::new((
        Logits { beat: vec![0.0; frames], downbeat: vec![0.0; frames] },
        false,
    ));

    std::thread::scope(|s| {
        for model in models.iter_mut() {
            let nw = &next_w;
            let out_ref = &out_logits;
            s.spawn(move || {
                let mut win_buf = vec![0.0f32; WINDOW * N_MELS];
                let mut beat_tmp = Vec::with_capacity(WINDOW);
                let mut db_tmp = Vec::with_capacity(WINDOW);
                loop {
                    let wi = nw.fetch_add(1, Ordering::Relaxed);
                    if wi >= specs_ref.len() {
                        break;
                    }
                    let spec = specs_ref[wi];
                    fill_window_into(spect_ref, frames, spec.start, &mut win_buf);
                    beat_tmp.clear();
                    db_tmp.clear();
                    match model.run_batch_with(&win_buf, |beat, downbeat| {
                        beat_tmp.extend_from_slice(&beat[spec.out_offset..spec.out_offset + spec.count]);
                        db_tmp.extend_from_slice(&downbeat[spec.out_offset..spec.out_offset + spec.count]);
                    }) {
                        Ok(()) => {
                            let mut g = out_ref.lock().unwrap_or_else(|p| p.into_inner());
                            g.0.beat[spec.dst_offset..spec.dst_offset + spec.count]
                                .copy_from_slice(&beat_tmp);
                            g.0.downbeat[spec.dst_offset..spec.dst_offset + spec.count]
                                .copy_from_slice(&db_tmp);
                        }
                        Err(e) => {
                            eprintln!("beat analyzer: {e}");
                            out_ref.lock().unwrap_or_else(|p| p.into_inner()).1 = true;
                        }
                    }
                }
            });
        }
    });

    let (logits, had_err) = out_logits.into_inner().unwrap_or_else(|p| p.into_inner());
    let infer_secs = t0.elapsed().as_secs_f64();
    InferredTrack {
        idx: track.idx,
        file: track.file,
        abs_file: track.abs_file,
        info: track.info,
        duration: track.duration,
        logits: (!had_err).then_some(logits),
        spect: track.spect,
        mono_22k: track.mono_22k,
        work_secs: track.prep_secs + infer_secs,
    }
}

struct CpuTrackState {
    id: usize,
    idx: usize,
    file: PathBuf,
    abs_file: PathBuf,
    info: TrackInfo,
    duration: f64,
    spect: Arc<Vec<f32>>,
    mono_22k: Option<Vec<f32>>,
    prep_secs: f64,
    frames: usize,
    specs: Vec<WindowSpec>,
    next_win: usize,
    done_wins: usize,
    logits: Logits,
    infer_secs: f64,
    had_err: bool,
}

struct CpuWorkQueue {
    active: Vec<CpuTrackState>,
    next_id: usize,
}

/// Window-level work-stealing CPU inference loop shared by all CPU session workers.
/// Eliminates track-length tail straggling so every physical core stays utilized until the final window.
fn run_cpu_window_worker(
    model: &mut BeatModel,
    queue: &Mutex<CpuWorkQueue>,
    prep_rx: &Mutex<mpsc::Receiver<PreparedTrack>>,
    post_tx: &mpsc::SyncSender<InferredTrack>,
) {
    let mut win_buf = vec![0.0f32; WINDOW * N_MELS];
    let mut beat_tmp = Vec::with_capacity(WINDOW);
    let mut db_tmp = Vec::with_capacity(WINDOW);

    loop {
        let job = {
            let mut st = queue.lock().unwrap_or_else(|p| p.into_inner());
            let mut found = None;
            for t in &mut st.active {
                if t.next_win < t.specs.len() {
                    let spec = t.specs[t.next_win];
                    t.next_win += 1;
                    found = Some((t.id, Arc::clone(&t.spect), t.frames, spec));
                    break;
                }
            }
            found
        };

        let (track_id, spect, frames, spec) = match job {
            Some(j) => j,
            None => {
                let next = {
                    let guard = prep_rx.lock().unwrap_or_else(|p| p.into_inner());
                    guard.recv().ok()
                };
                let Some(prep) = next else { break };
                let frames = prep.spect.len() / N_MELS;
                if frames == 0 {
                    let inf = InferredTrack {
                        idx: prep.idx,
                        file: prep.file,
                        abs_file: prep.abs_file,
                        info: prep.info,
                        duration: prep.duration,
                        logits: None,
                        spect: prep.spect,
                        mono_22k: prep.mono_22k,
                        work_secs: prep.prep_secs,
                    };
                    if post_tx.send(inf).is_err() {
                        return;
                    }
                    continue;
                }
                let specs = plan_windows(frames);
                let first_spec = specs[0];
                let spect = Arc::new(prep.spect);
                let spect_ref = Arc::clone(&spect);
                let mut st = queue.lock().unwrap_or_else(|p| p.into_inner());
                let id = st.next_id;
                st.next_id += 1;
                st.active.push(CpuTrackState {
                    id,
                    idx: prep.idx,
                    file: prep.file,
                    abs_file: prep.abs_file,
                    info: prep.info,
                    duration: prep.duration,
                    spect,
                    mono_22k: prep.mono_22k,
                    prep_secs: prep.prep_secs,
                    frames,
                    specs,
                    next_win: 1,
                    done_wins: 0,
                    logits: Logits { beat: vec![0.0; frames], downbeat: vec![0.0; frames] },
                    infer_secs: 0.0,
                    had_err: false,
                });
                (id, spect_ref, frames, first_spec)
            }
        };

        fill_window_into(&spect, frames, spec.start, &mut win_buf);
        // Drop local Arc before acquiring the queue lock so Arc::try_unwrap succeeds zero-copy on finish.
        drop(spect);

        beat_tmp.clear();
        db_tmp.clear();
        let t0 = Instant::now();
        let res = model.run_batch_with(&win_buf, |beat, downbeat| {
            beat_tmp.extend_from_slice(&beat[spec.out_offset..spec.out_offset + spec.count]);
            db_tmp.extend_from_slice(&downbeat[spec.out_offset..spec.out_offset + spec.count]);
        });
        let dt = t0.elapsed().as_secs_f64();

        let finished = {
            let mut st = queue.lock().unwrap_or_else(|p| p.into_inner());
            let pos = st.active.iter().position(|t| t.id == track_id).expect("active track");
            let t = &mut st.active[pos];
            t.infer_secs += dt;
            match res {
                Ok(()) => {
                    t.logits.beat[spec.dst_offset..spec.dst_offset + spec.count]
                        .copy_from_slice(&beat_tmp);
                    t.logits.downbeat[spec.dst_offset..spec.dst_offset + spec.count]
                        .copy_from_slice(&db_tmp);
                }
                Err(e) => {
                    eprintln!("beat analyzer: {e}");
                    t.had_err = true;
                }
            }
            t.done_wins += 1;
            if t.done_wins == t.specs.len() {
                Some(st.active.swap_remove(pos))
            } else {
                None
            }
        };

        if let Some(t) = finished {
            let spect_vec = Arc::try_unwrap(t.spect).unwrap_or_else(|a| (*a).clone());
            let inf = InferredTrack {
                idx: t.idx,
                file: t.file,
                abs_file: t.abs_file,
                info: t.info,
                duration: t.duration,
                logits: (!t.had_err).then_some(t.logits),
                spect: spect_vec,
                mono_22k: t.mono_22k,
                work_secs: t.prep_secs + t.infer_secs,
            };
            if post_tx.send(inf).is_err() {
                return;
            }
        }
    }
}

/// Cross-track batched inference loop for static `B > 1` DirectML sessions: packs windows from
/// consecutive tracks into full batches with zero idle padding (except possibly the final call)
/// and dispatches each track to Stage 3 immediately upon finishing its last window.
fn run_batched_inference(
    model: &mut BeatModel,
    prep_rx: &Mutex<mpsc::Receiver<PreparedTrack>>,
    post_tx: &mpsc::SyncSender<InferredTrack>,
) {
    struct ActiveTrack {
        track: PreparedTrack,
        frames: usize,
        specs: Vec<WindowSpec>,
        next_win: usize,
        logits: Logits,
        infer_secs: f64,
    }

    let bs = model.batch_size();
    let stride = WINDOW * N_MELS;
    let mut batch_buf = vec![0.0f32; bs * stride];
    let mut active: Vec<ActiveTrack> = Vec::with_capacity(bs + 1);
    let mut input_done = false;

    let recv_next = |rx: &Mutex<mpsc::Receiver<PreparedTrack>>| -> Option<PreparedTrack> {
        let guard = rx.lock().unwrap_or_else(|p| p.into_inner());
        guard.recv().ok()
    };

    loop {
        let mut assignments: Vec<(usize, WindowSpec)> = Vec::with_capacity(bs);
        let mut cur_a = 0usize;

        while assignments.len() < bs {
            // Find an active track with an unscheduled window.
            while cur_a < active.len() && active[cur_a].next_win >= active[cur_a].specs.len() {
                cur_a += 1;
            }
            if cur_a < active.len() {
                let spec = active[cur_a].specs[active[cur_a].next_win];
                let slot = assignments.len();
                fill_window_into(
                    &active[cur_a].track.spect,
                    active[cur_a].frames,
                    spec.start,
                    &mut batch_buf[slot * stride..(slot + 1) * stride],
                );
                active[cur_a].next_win += 1;
                assignments.push((cur_a, spec));
            } else if !input_done {
                match recv_next(prep_rx) {
                    Some(prep) => {
                        let frames = prep.spect.len() / N_MELS;
                        if frames == 0 {
                            let inf = InferredTrack {
                                idx: prep.idx,
                                file: prep.file,
                                abs_file: prep.abs_file,
                                info: prep.info,
                                duration: prep.duration,
                                logits: None,
                                spect: prep.spect,
                                mono_22k: prep.mono_22k,
                                work_secs: prep.prep_secs,
                            };
                            if post_tx.send(inf).is_err() {
                                return;
                            }
                            continue;
                        }
                        let specs = plan_windows(frames);
                        active.push(ActiveTrack {
                            track: prep,
                            frames,
                            specs,
                            next_win: 0,
                            logits: Logits { beat: vec![0.0; frames], downbeat: vec![0.0; frames] },
                            infer_secs: 0.0,
                        });
                    }
                    None => {
                        input_done = true;
                        break;
                    }
                }
            } else {
                break;
            }
        }

        if assignments.is_empty() {
            break;
        }

        for slot in assignments.len()..bs {
            batch_buf[slot * stride..(slot + 1) * stride].fill(0.0);
        }

        let t0 = Instant::now();
        let mut run_ok = true;
        if let Err(e) = model.run_batch_with(&batch_buf, |beat, downbeat| {
            for (slot, &(a_idx, spec)) in assignments.iter().enumerate() {
                let base = slot * WINDOW + spec.out_offset;
                let dst = &mut active[a_idx].logits;
                dst.beat[spec.dst_offset..spec.dst_offset + spec.count]
                    .copy_from_slice(&beat[base..base + spec.count]);
                dst.downbeat[spec.dst_offset..spec.dst_offset + spec.count]
                    .copy_from_slice(&downbeat[base..base + spec.count]);
            }
        }) {
            eprintln!("beat analyzer: {e}");
            run_ok = false;
        }
        let per_slot_secs = t0.elapsed().as_secs_f64() / assignments.len() as f64;
        for &(a_idx, _) in &assignments {
            active[a_idx].infer_secs += per_slot_secs;
        }

        // Flush completed tracks in order.
        let mut remaining: Vec<ActiveTrack> = Vec::with_capacity(active.len());
        for a in active {
            if a.next_win >= a.specs.len() || !run_ok {
                let inf = InferredTrack {
                    idx: a.track.idx,
                    file: a.track.file,
                    abs_file: a.track.abs_file,
                    info: a.track.info,
                    duration: a.track.duration,
                    logits: run_ok.then_some(a.logits),
                    spect: a.track.spect,
                    mono_22k: a.track.mono_22k,
                    work_secs: a.track.prep_secs + a.infer_secs,
                };
                if post_tx.send(inf).is_err() {
                    return;
                }
            } else {
                remaining.push(a);
            }
        }
        active = remaining;
    }
}

fn build_deviations(beatgrid: &[GridAnchor], duration_sec: f64) -> Vec<DeviationJson> {
    if beatgrid.len() <= 1 {
        return Vec::new();
    }
    let mut devs = Vec::with_capacity(beatgrid.len());
    for (i, anc) in beatgrid.iter().enumerate() {
        let start = anc.pos;
        let end = beatgrid.get(i + 1).map_or(duration_sec, |next| next.pos);
        if end > start + 0.2 {
            devs.push(DeviationJson {
                start: (start * 1000.0).round() / 1000.0,
                end: (end * 1000.0).round() / 1000.0,
                bpm: (anc.bpm * 100.0).round() / 100.0,
            });
        }
    }
    devs
}

fn finish_track(
    track: InferredTrack,
    cfg: &BeatGridConfig,
    minimal: bool,
    done_num: usize,
    total: usize,
) -> TrackOutput {
    let t0 = Instant::now();
    let analysis = match track.logits {
        Some(ref logits) => beat_ai::analyze_prepared(
            logits,
            &track.spect,
            track.mono_22k.as_deref(),
            cfg,
        ),
        None => beat_ai::Analysis::default(),
    };
    let secs = track.work_secs + t0.elapsed().as_secs_f64();

    let name = track
        .file
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let diag = &analysis.diag;
    let mode_str = diag.mode.as_str();
    let steady = diag.mode != GridMode::Dynamic;

    let (bpm_disp, first_downbeat, beats, beatgrid_anchors, deviations) = match &analysis.output {
        Some(out) => {
            let bpm_d = (diag.effective_bpm * 100.0).round() / 100.0;
            let beats_pairs = if minimal {
                Vec::new()
            } else {
                expand_beats_with_bar_pos(&out.beatgrid, track.duration)
            };
            let devs = if !minimal && diag.mode == GridMode::Dynamic {
                build_deviations(&out.beatgrid, track.duration)
            } else {
                Vec::new()
            };
            (Some(bpm_d), Some(out.downbeat), beats_pairs, out.beatgrid.clone(), devs)
        }
        None => (None, None, Vec::new(), Vec::new(), Vec::new()),
    };

    let doubts: Vec<&str> = analysis.confidence.doubts.iter().map(|d| d.code.as_str()).collect();
    let mode_label = match diag.mode {
        GridMode::Linear => "linear".to_string(),
        GridMode::LinearBarFlip => format!("bar_flip({}a)", diag.n_anchors),
        GridMode::Dynamic => format!("dynamic({}a)", diag.n_anchors),
        _ => mode_str.to_string(),
    };
    eprintln!(
        "[{done_num}/{total}] {name}: tag {:?} bpm {:?} {} 1st={:?} {} ({secs:.2}s)",
        track.info.tag_bpm,
        bpm_disp,
        mode_label,
        first_downbeat.map(|v| (v * 1000.0).round() / 1000.0),
        if doubts.is_empty() { "sure".to_string() } else { format!("CHECK: {}", doubts.join(", ")) },
    );

    if minimal {
        let val = match analysis.output {
            Some(out) => MinimalTrackJson {
                bpm: Some(out.bpm),
                downbeat: Some(out.downbeat),
                beatgrid: out.beatgrid,
            },
            None => MinimalTrackJson { bpm: None, downbeat: None, beatgrid: Vec::new() },
        };
        return TrackOutput::Minimal(name, val);
    }

    let confidence = analysis.output.as_ref().map(|_| to_confidence_json(analysis.confidence));
    let val = FullTrackJson {
        file: name,
        source: strip_win_unc_prefix(&track.abs_file),
        artist: track.info.artist,
        title: track.info.title,
        duration: (track.duration * 1000.0).round() / 1000.0,
        tag_bpm: track.info.tag_bpm,
        tag_key: track.info.tag_key,
        bpm: bpm_disp,
        steady,
        mode: mode_str,
        beatgrid: beatgrid_anchors,
        deviations,
        first_downbeat,
        confidence,
        beats,
        diag: to_diag_json(analysis.diag),
    };
    TrackOutput::Full(val)
}

fn cpu_session_plan(avail: usize, track_count: usize, jobs: Option<usize>) -> (usize, usize) {
    let phys_est = if avail >= 12 { avail / 2 } else { avail }.max(1);
    if track_count <= 1 {
        return (1, phys_est.clamp(1, 8));
    }
    let sessions = jobs
        .unwrap_or_else(|| phys_est.clamp(1, 12))
        .clamp(1, track_count);
    let intra = (phys_est / sessions).clamp(1, 6);
    (sessions, intra)
}

fn main() {
    let mut out_path = PathBuf::from("web/grids.json");
    let mut model_path: Option<PathBuf> = None;
    let mut force_cpu = beat_ai::model::cpu_forced_by_env();
    let mut jobs: Option<usize> = None;
    let mut minimal = false;
    let mut pretty = false;
    let mut cfg = BeatGridConfig::default();
    let mut inputs: Vec<PathBuf> = Vec::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                usage();
                return;
            }
            "-o" | "--out" => {
                let Some(val) = args.next() else {
                    eprintln!("error: {arg} requires a path");
                    std::process::exit(2);
                };
                out_path = PathBuf::from(val);
            }
            "-m" | "--model" => {
                let Some(val) = args.next() else {
                    eprintln!("error: {arg} requires a path");
                    std::process::exit(2);
                };
                model_path = Some(PathBuf::from(val));
            }
            "-j" | "--jobs" => {
                let Some(val) = args.next() else {
                    eprintln!("error: {arg} requires a positive integer");
                    std::process::exit(2);
                };
                match val.parse::<usize>() {
                    Ok(n) if n >= 1 => jobs = Some(n),
                    _ => {
                        eprintln!("error: invalid {arg} value '{val}' (expected positive integer)");
                        std::process::exit(2);
                    }
                }
            }
            "--min-bpm" => {
                let Some(val) = args.next() else {
                    eprintln!("error: {arg} requires a number");
                    std::process::exit(2);
                };
                match val.parse::<f64>() {
                    Ok(v) if v.is_finite() && v > 0.0 => cfg.preferred_bpm_min = v,
                    _ => {
                        eprintln!("error: invalid {arg} value '{val}'");
                        std::process::exit(2);
                    }
                }
            }
            "--max-bpm" => {
                let Some(val) = args.next() else {
                    eprintln!("error: {arg} requires a number");
                    std::process::exit(2);
                };
                match val.parse::<f64>() {
                    Ok(v) if v.is_finite() && v > 0.0 => cfg.preferred_bpm_max = v,
                    _ => {
                        eprintln!("error: invalid {arg} value '{val}'");
                        std::process::exit(2);
                    }
                }
            }
            "--cpu" => force_cpu = true,
            "--minimal" => minimal = true,
            "--pretty" => pretty = true,
            "--prefer-50-120" => cfg.enforce_bpm_range = true,
            "--no-transient-snap" => cfg.transient_snap = false,
            "--no-snap-bpm" => cfg.snap_half_bpm = false,
            "--no-bar-flip" => cfg.enable_bar_flip = false,
            "--no-dynamic" => cfg.enable_dynamic = false,
            "--no-macro-bar1" => cfg.enable_macro_bar1_resolve = false,
            s if s.starts_with('-') => {
                eprintln!("error: unknown option {s}");
                usage();
                std::process::exit(2);
            }
            path => inputs.push(PathBuf::from(path)),
        }
    }

    if inputs.is_empty() {
        usage();
        std::process::exit(2);
    }

    let single_file_input = inputs.len() == 1 && inputs[0].is_file();
    let files = collect_audio_files(&inputs);
    if files.is_empty() {
        eprintln!("error: no supported audio files found in the given paths");
        std::process::exit(1);
    }

    let resolved_model = match model_path {
        Some(p) => p,
        None => match find_model() {
            Some(p) => p,
            None => {
                eprintln!(
                    "error: no beat model found (expected models/{MODEL_FILE} or BEAT_DETECT_MODEL)"
                );
                std::process::exit(2);
            }
        },
    };

    let avail = std::thread::available_parallelism().map_or(4, |n| n.get());
    let total_files = files.len();
    let keep_audio = cfg.transient_snap;
    let wants_gpu = !force_cpu && cfg!(any(target_os = "windows", target_os = "macos"));
    let (planned_cpu_sessions, cpu_intra) = cpu_session_plan(avail, total_files, jobs);
    let phys_est = if avail >= 12 { avail / 2 } else { avail }.max(1);
    let cpu_allow_spin = planned_cpu_sessions < phys_est;
    // Cross-track static B=4 batching on Windows DirectML pays off starting at 3+ tracks (~18+ windows).
    let dml_batch = if wants_gpu && cfg!(target_os = "windows") && total_files >= 3 { 4 } else { 1 };
    let first_threads = if wants_gpu { avail.clamp(1, 8) } else { cpu_intra };

    let (outputs, total_start): (Vec<TrackOutput>, Instant) = if total_files == 1 {
        // Overlap audio decode + log-mel spectrogram WITH model file read, graph fusion, and session init!
        // On CPU with >=4 physical cores and a full-length track, 2 sessions sharing PrepackedWeights
        // parallelize across windows for ~10% faster single-track latency.
        let use_dual_cpu = !wants_gpu
            && phys_est >= 4
            && jobs != Some(1)
            && std::fs::metadata(&files[0]).map_or(true, |m| m.len() >= 250_000);
        let (models_res, prep_res) = std::thread::scope(|s| {
            let prep_h = s.spawn(|| prepare_track(0, &files[0], keep_audio));
            let prepared_model = PreparedModelBytes::from_path(&resolved_model);
            let res: Result<Vec<BeatModel>, String> = if use_dual_cpu {
                let intra = (phys_est / 2).clamp(1, 4);
                let prepacked = PrepackedWeights::new();
                match BeatModel::load_prepared_with_options(
                    &prepared_model,
                    false,
                    intra,
                    1,
                    false,
                    Some(&prepacked),
                ) {
                    Ok(first) => {
                        let mut ms = vec![first];
                        if let Ok(second) = BeatModel::load_prepared_with_options(
                            &prepared_model,
                            false,
                            intra,
                            1,
                            false,
                            Some(&prepacked),
                        ) {
                            ms.push(second);
                        }
                        Ok(ms)
                    }
                    Err(e) => Err(e),
                }
            } else {
                BeatModel::load_prepared_with_options(
                    &prepared_model,
                    wants_gpu,
                    first_threads,
                    1,
                    true,
                    None,
                )
                .map(|m| vec![m])
            };
            drop(prepared_model);
            (res, prep_h.join().expect("track prep thread"))
        });
        let mut models = match models_res {
            Ok(ms) => ms,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        };
        eprintln!(
            "beat-detect: model={} backend={} tracks=1",
            resolved_model.display(),
            models[0].backend(),
        );
        let t_start = Instant::now();
        let out = match prep_res {
            Ok(prep) => {
                let inf = infer_track_window_parallel(&mut models, prep);
                vec![finish_track(inf, &cfg, minimal, 1, 1)]
            }
            Err(e) => {
                eprintln!("[1/1] SKIP {}: {e}", files[0].display());
                Vec::new()
            }
        };
        (out, t_start)
    } else {
        // Multi-track: start Stage 1 (decode + log-mel) IMMEDIATELY in parallel with model loading
        // so tracks are already decoded and queued the instant DirectML/CPU finishes initializing!
        let prep_workers = if wants_gpu {
            jobs.unwrap_or_else(|| avail.clamp(2, 8)).clamp(1, total_files)
        } else {
            (phys_est / 2).clamp(1, 4).min(total_files)
        };
        let post_workers = 2.min(total_files);
        let prep_queue_cap = if wants_gpu {
            16.min(total_files).max(4)
        } else {
            (planned_cpu_sessions * 2 + 2).max(4)
        };
        let post_queue_cap = (planned_cpu_sessions * 2 + 4).max(8);

        let next_idx = AtomicUsize::new(0);
        let done_count = AtomicUsize::new(0);
        let results: Mutex<Vec<Option<TrackOutput>>> =
            Mutex::new((0..total_files).map(|_| None).collect());

        let (prep_tx, prep_rx) = mpsc::sync_channel::<PreparedTrack>(prep_queue_cap);
        let (post_tx, post_rx) = mpsc::sync_channel::<InferredTrack>(post_queue_cap);
        let prep_rx = Mutex::new(prep_rx);
        let post_rx = Mutex::new(post_rx);
        let cpu_queue = Mutex::new(CpuWorkQueue {
            active: Vec::with_capacity(planned_cpu_sessions + 2),
            next_id: 0,
        });

        let mut t_start = Instant::now();

        std::thread::scope(|scope| {
            // Stage 1: launch audio decode + mel threads immediately (overlaps with model init!)
            for _ in 0..prep_workers {
                let tx = prep_tx.clone();
                let files_ref = &files;
                let next_ref = &next_idx;
                let done_ref = &done_count;
                scope.spawn(move || {
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= total_files {
                            break;
                        }
                        match prepare_track(idx, &files_ref[idx], keep_audio) {
                            Ok(prep) => {
                                if tx.send(prep).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                let n = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
                                eprintln!(
                                    "[{n}/{total_files}] SKIP {}: {e}",
                                    files_ref[idx].display()
                                );
                            }
                        }
                    }
                });
            }
            drop(prep_tx);

            // Load inference model(s) concurrently while Stage 1 decodes & computes mel spectrograms!
            let prepared_model = PreparedModelBytes::from_path(&resolved_model);
            let prepacked = PrepackedWeights::new();
            let first_prepacked = (!wants_gpu).then_some(&prepacked);
            let first_model = match BeatModel::load_prepared_with_options(
                &prepared_model,
                wants_gpu,
                first_threads,
                dml_batch,
                cpu_allow_spin,
                first_prepacked,
            ) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            };
            let backend = first_model.backend();
            let mut models = vec![first_model];

            if backend == "CPU" && planned_cpu_sessions > 1 {
                let extra = planned_cpu_sessions - 1;
                let loaded: Vec<Result<BeatModel, String>> = std::thread::scope(|ls| {
                    let handles: Vec<_> = (0..extra)
                        .map(|_| {
                            ls.spawn(|| {
                                BeatModel::load_prepared_with_options(
                                    &prepared_model,
                                    false,
                                    cpu_intra,
                                    1,
                                    cpu_allow_spin,
                                    Some(&prepacked),
                                )
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().expect("model loader thread")).collect()
                });
                for res in loaded {
                    if let Ok(m) = res {
                        models.push(m);
                    }
                }
            }
            drop(prepared_model);

            eprintln!(
                "beat-detect: model={} backend={} tracks={}",
                resolved_model.display(),
                backend,
                total_files
            );
            t_start = Instant::now();

            // Stage 2: dedicated inference session worker(s)
            // - GPU B>1: cross-track batched inference
            // - Multi-session CPU: window-level work-stealing across all sessions (zero tail stragglers)
            // - Single-session B=1: per-track inference
            let use_cpu_window_pool = models.len() > 1 && models[0].batch_size() == 1;
            for mut model in models {
                let rx_ref = &prep_rx;
                let tx = post_tx.clone();
                let queue_ref = &cpu_queue;
                scope.spawn(move || {
                    if model.batch_size() > 1 {
                        run_batched_inference(&mut model, rx_ref, &tx);
                    } else if use_cpu_window_pool {
                        run_cpu_window_worker(&mut model, queue_ref, rx_ref, &tx);
                    } else {
                        loop {
                            let next = {
                                let guard = rx_ref.lock().unwrap_or_else(|p| p.into_inner());
                                guard.recv()
                            };
                            let Ok(prep) = next else { break };
                            let inf = infer_track(&mut model, prep);
                            if tx.send(inf).is_err() {
                                break;
                            }
                        }
                    }
                });
            }
            drop(post_tx);

            // Stage 3: parallel CASM decoding + Dual-Mode BeatGrid fitting
            for _ in 0..post_workers {
                let rx_ref = &post_rx;
                let done_ref = &done_count;
                let results_ref = &results;
                let cfg_ref = &cfg;
                scope.spawn(move || {
                    loop {
                        let next = {
                            let guard = rx_ref.lock().unwrap_or_else(|p| p.into_inner());
                            guard.recv()
                        };
                        let Ok(inf) = next else { break };
                        let idx = inf.idx;
                        let n = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
                        let item = finish_track(inf, cfg_ref, minimal, n, total_files);
                        results_ref.lock().unwrap_or_else(|p| p.into_inner())[idx] = Some(item);
                    }
                });
            }
        });

        let collected = results
            .into_inner()
            .unwrap_or_else(|p| p.into_inner())
            .into_iter()
            .flatten()
            .collect();
        (collected, t_start)
    };

    let n_written = outputs.len();

    let write_json = |writer: &mut dyn Write| -> serde_json::Result<()> {
        if minimal {
            if single_file_input && n_written == 1 {
                if let TrackOutput::Minimal(_, val) = &outputs[0] {
                    return if pretty {
                        serde_json::to_writer_pretty(writer, val)
                    } else {
                        serde_json::to_writer(writer, val)
                    };
                }
            }
            let mut map: BTreeMap<&str, &MinimalTrackJson> = BTreeMap::new();
            for item in &outputs {
                if let TrackOutput::Minimal(name, val) = item {
                    map.insert(name.as_str(), val);
                }
            }
            if pretty {
                serde_json::to_writer_pretty(writer, &map)
            } else {
                serde_json::to_writer(writer, &map)
            }
        } else {
            #[derive(Serialize)]
            struct FullPayload<'a> {
                tracks: Vec<&'a FullTrackJson>,
            }
            let tracks: Vec<&FullTrackJson> = outputs
                .iter()
                .filter_map(|item| match item {
                    TrackOutput::Full(v) => Some(v),
                    TrackOutput::Minimal(_, _) => None,
                })
                .collect();
            let payload = FullPayload { tracks };
            if pretty {
                serde_json::to_writer_pretty(writer, &payload)
            } else {
                serde_json::to_writer(writer, &payload)
            }
        }
    };

    if out_path.as_os_str() == "-" {
        let stdout = std::io::stdout();
        let mut writer = BufWriter::with_capacity(256 * 1024, stdout.lock());
        let res = write_json(&mut writer)
            .and_then(|()| writer.write_all(b"\n").and_then(|()| writer.flush()).map_err(serde_json::Error::io));
        if let Err(e) = res {
            eprintln!("error: could not write stdout: {e}");
            std::process::exit(1);
        }
    } else {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            eprintln!("error: could not create {}: {e}", parent.display());
            std::process::exit(1);
        }

        let file = match File::create(&out_path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("error: could not create {}: {e}", out_path.display());
                std::process::exit(1);
            }
        };
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        let res = write_json(&mut writer)
            .and_then(|()| writer.flush().map_err(serde_json::Error::io));
        if let Err(e) = res {
            eprintln!("error: could not write {}: {e}", out_path.display());
            std::process::exit(1);
        }
        eprintln!(
            "wrote {} tracks to {} in {:.1}s",
            n_written,
            out_path.display(),
            total_start.elapsed().as_secs_f64()
        );
    }
}

fn strip_win_unc_prefix(path: &Path) -> String {
    let s = path.to_string_lossy();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

fn to_confidence_json(c: Confidence) -> ConfidenceJson {
    let kick_call = if c.transient_shift_ms.abs() > 0.05 {
        format!("snapped {:+.1} ms", c.transient_shift_ms)
    } else {
        "not snapped (low SNR)".to_string()
    };
    ConfidenceJson {
        sure: c.is_sure(),
        doubts: c.doubts,
        steady_share: c.steady_share,
        downbeat_strength: c.downbeat_strength,
        bar_support: c.bar_support,
        bar_changes: c.bar_changes,
        kick: KickJson { call: kick_call, share: c.transient_snr },
    }
}

fn to_diag_json(d: BeatGridDiag) -> DiagJson {
    DiagJson {
        mode: d.mode.as_str(),
        n_anchors: d.n_anchors,
        effective_bpm: d.effective_bpm,
        linear_bpm_raw: d.linear_bpm_raw,
        inlier_rms_ms: d.inlier_rms_ms,
        p90_wrapped_ms: d.p90_wrapped_ms,
        ptp12_ms: d.ptp12_ms,
        inlier_25_frac: d.inlier_25_frac,
        transient_shift_ms: d.transient_shift_ms,
        transient_snr: d.transient_snr,
        snapped_half_bpm: d.snapped_half_bpm,
        bpm_octave_folded: d.bpm_octave_folded,
        bpm_flag: d.bpm_flag,
        bpm_out_of_range: d.bpm_out_of_range,
        macro_bar1_c3: d.macro_bar1_c3,
        macro_bar1_flipped: d.macro_bar1_flipped,
        triple_vs_duple: d.triple_vs_duple,
        harm3_vs_24: d.harm3_vs_24,
        possible_6_8: d.possible_6_8,
        db_win_prob: d.db_win_prob,
        db_runner_prob: d.db_runner_prob,
        db_phase_margin: d.db_phase_margin,
        med_beat_prob: d.med_beat_prob,
    }
}
