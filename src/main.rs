//! Standalone CLI for the Beat This! Zouk v3 neural beat & downbeat detection pipeline.
//!
//! Usage:
//!   beat-detect [OPTIONS] <audio-file-or-dir>...
//!
//! Outputs a `grids.json` compatible with the bundled `web/` review interface (or minimal
//! `{ "bpm", "downbeat", "beatgrid" }` JSON with `--minimal`).

use beat_detect::audio::{self, TrackInfo};
use beat_detect::grid::beat_ai::beatgrid::{
    BeatGridConfig, BeatGridDiag, Confidence, GridAnchor, GridMode, expand_beats_with_bar_pos,
};
use beat_detect::grid::beat_ai::mel;
use beat_detect::grid::beat_ai::model::{BeatModel, Logits, MODEL_FILE, PreparedModelBytes, find_model};
use beat_detect::grid::beat_ai;
use beat_detect::tags::{collect_audio_files, read_tags};
use serde_json::{Map, Value, json};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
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

fn build_deviations(beatgrid: &[GridAnchor], duration_sec: f64) -> Vec<Value> {
    if beatgrid.len() <= 1 {
        return Vec::new();
    }
    let mut devs = Vec::with_capacity(beatgrid.len());
    for (i, anc) in beatgrid.iter().enumerate() {
        let start = anc.pos;
        let end = beatgrid.get(i + 1).map_or(duration_sec, |next| next.pos);
        if end > start + 0.2 {
            devs.push(json!({
                "start": (start * 1000.0).round() / 1000.0,
                "end": (end * 1000.0).round() / 1000.0,
                "bpm": (anc.bpm * 100.0).round() / 100.0,
            }));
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
) -> (String, Value) {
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

    let (bpm_disp, first_downbeat, beats, beatgrid_json, deviations) = match &analysis.output {
        Some(out) => {
            let bpm_d = (diag.effective_bpm * 100.0).round() / 100.0;
            let beats_pairs = expand_beats_with_bar_pos(&out.beatgrid, track.duration);
            let beats_val: Vec<Value> = beats_pairs.into_iter().map(|(t, b)| json!([t, b])).collect();
            let bg_val: Vec<Value> = out
                .beatgrid
                .iter()
                .map(|a| json!({ "pos": a.pos, "bpm": a.bpm }))
                .collect();
            let devs = if diag.mode == GridMode::Dynamic {
                build_deviations(&out.beatgrid, track.duration)
            } else {
                Vec::new()
            };
            (Some(bpm_d), Some(out.downbeat), beats_val, bg_val, devs)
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
        let val = match &analysis.output {
            Some(out) => json!({
                "bpm": out.bpm,
                "downbeat": out.downbeat,
                "beatgrid": beatgrid_json,
            }),
            None => json!({ "bpm": null, "downbeat": null, "beatgrid": [] }),
        };
        return (name, val);
    }

    let confidence = analysis.output.as_ref().map(|_| confidence_json(&analysis.confidence));
    let val = json!({
        "file": name,
        "source": strip_win_unc_prefix(&track.abs_file),
        "artist": track.info.artist,
        "title": track.info.title,
        "duration": (track.duration * 1000.0).round() / 1000.0,
        "tag_bpm": track.info.tag_bpm,
        "tag_key": track.info.tag_key,
        "bpm": bpm_disp,
        "steady": steady,
        "mode": mode_str,
        "beatgrid": beatgrid_json,
        "deviations": deviations,
        "first_downbeat": first_downbeat,
        "confidence": confidence,
        "beats": beats,
        "diag": diag_json(diag),
    });
    (name, val)
}

fn cpu_session_plan(avail: usize, track_count: usize, jobs: Option<usize>) -> (usize, usize) {
    if track_count <= 1 {
        return (1, avail.clamp(1, 8));
    }
    let phys_est = if avail >= 12 { avail / 2 } else { avail };
    let sessions = jobs
        .unwrap_or_else(|| (phys_est / 3).clamp(1, 4))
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
    let prepared_model = PreparedModelBytes::from_path(&resolved_model);

    let wants_gpu = !force_cpu && cfg!(any(target_os = "windows", target_os = "macos"));
    let (planned_cpu_sessions, cpu_intra) = cpu_session_plan(avail, files.len(), jobs);
    let first_threads = if wants_gpu { avail.clamp(1, 8) } else { cpu_intra };

    let first_model = match BeatModel::load_prepared(&prepared_model, wants_gpu, first_threads) {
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
        let loaded: Vec<Result<BeatModel, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..extra)
                .map(|_| s.spawn(|| BeatModel::load_prepared(&prepared_model, false, cpu_intra)))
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

    let infer_workers = models.len();
    eprintln!(
        "beat-detect: model={} backend={} tracks={}",
        resolved_model.display(),
        backend,
        files.len()
    );

    let total_start = Instant::now();
    let total_files = files.len();
    let keep_audio = cfg.transient_snap;

    let outputs: Vec<(String, Value)> = if total_files == 1 {
        match prepare_track(0, &files[0], keep_audio) {
            Ok(prep) => {
                let inf = infer_track(&mut models[0], prep);
                vec![finish_track(inf, &cfg, minimal, 1, 1)]
            }
            Err(e) => {
                eprintln!("[1/1] SKIP {}: {e}", files[0].display());
                Vec::new()
            }
        }
    } else {
        let prep_workers = if backend == "CPU" {
            (infer_workers + 1).clamp(1, 4).min(total_files)
        } else {
            jobs.unwrap_or_else(|| avail.clamp(2, 6)).clamp(1, total_files)
        };
        let post_workers = 2.min(total_files);
        let queue_cap = (infer_workers * 2 + 2).max(4);

        let next_idx = AtomicUsize::new(0);
        let done_count = AtomicUsize::new(0);
        let results: Mutex<Vec<Option<(String, Value)>>> = Mutex::new(vec![None; total_files]);

        let (prep_tx, prep_rx) = mpsc::sync_channel::<PreparedTrack>(queue_cap);
        let (post_tx, post_rx) = mpsc::sync_channel::<InferredTrack>(queue_cap);
        let prep_rx = Mutex::new(prep_rx);
        let post_rx = Mutex::new(post_rx);

        std::thread::scope(|scope| {
            // Stage 1: parallel audio decode + log-mel spectrogram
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
                                eprintln!("[{n}/{total_files}] SKIP {}: {e}", files_ref[idx].display());
                            }
                        }
                    }
                });
            }
            drop(prep_tx);

            // Stage 2: dedicated inference session worker(s) (1 on GPU, N on CPU)
            for mut model in models {
                let rx_ref = &prep_rx;
                let tx = post_tx.clone();
                scope.spawn(move || {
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
                });
            }
            drop(post_tx);

            // Stage 3: parallel CASM decoding + Dual-Mode BeatGrid fitting + JSON building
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

        results.into_inner().unwrap_or_else(|p| p.into_inner()).into_iter().flatten().collect()
    };

    let n_written = outputs.len();
    let payload: Value = if minimal {
        if single_file_input && n_written == 1 {
            outputs.into_iter().next().unwrap().1
        } else {
            let mut map = Map::new();
            for (name, val) in outputs {
                map.insert(name, val);
            }
            Value::Object(map)
        }
    } else {
        let tracks: Vec<Value> = outputs.into_iter().map(|(_, v)| v).collect();
        json!({ "tracks": tracks })
    };

    if out_path.as_os_str() == "-" {
        let stdout = std::io::stdout();
        let mut writer = BufWriter::new(stdout.lock());
        let res = if pretty {
            serde_json::to_writer_pretty(&mut writer, &payload)
        } else {
            serde_json::to_writer(&mut writer, &payload)
        };
        if let Err(e) = res.and_then(|()| writer.write_all(b"\n").and_then(|()| writer.flush()).map_err(serde_json::Error::io)) {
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
        let mut writer = BufWriter::new(file);
        let res = if pretty {
            serde_json::to_writer_pretty(&mut writer, &payload)
        } else {
            serde_json::to_writer(&mut writer, &payload)
        };
        if let Err(e) = res.and_then(|()| writer.flush().map_err(serde_json::Error::io)) {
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

fn confidence_json(c: &Confidence) -> Value {
    let kick_call = if c.transient_shift_ms.abs() > 0.05 {
        format!("snapped {:+.1} ms", c.transient_shift_ms)
    } else {
        "not snapped (low SNR)".to_string()
    };
    json!({
        "sure": c.is_sure(),
        "doubts": c.doubts.iter().map(|d| json!({
            "code": d.code,
            "about": d.about,
            "text": d.text,
        })).collect::<Vec<_>>(),
        "steady_share": c.steady_share,
        "downbeat_strength": c.downbeat_strength,
        "bar_support": c.bar_support,
        "bar_changes": c.bar_changes,
        "kick": {
            "call": kick_call,
            "share": c.transient_snr,
        },
    })
}

fn diag_json(d: &BeatGridDiag) -> Value {
    json!({
        "mode": d.mode.as_str(),
        "n_anchors": d.n_anchors,
        "effective_bpm": d.effective_bpm,
        "linear_bpm_raw": d.linear_bpm_raw,
        "inlier_rms_ms": d.inlier_rms_ms,
        "p90_wrapped_ms": d.p90_wrapped_ms,
        "ptp12_ms": d.ptp12_ms,
        "inlier_25_frac": d.inlier_25_frac,
        "transient_shift_ms": d.transient_shift_ms,
        "transient_snr": d.transient_snr,
        "snapped_half_bpm": d.snapped_half_bpm,
        "bpm_octave_folded": d.bpm_octave_folded,
        "bpm_flag": d.bpm_flag,
        "bpm_out_of_range": d.bpm_out_of_range,
        "macro_bar1_c3": d.macro_bar1_c3,
        "macro_bar1_flipped": d.macro_bar1_flipped,
        "triple_vs_duple": d.triple_vs_duple,
        "harm3_vs_24": d.harm3_vs_24,
        "possible_6_8": d.possible_6_8,
        "db_win_prob": d.db_win_prob,
        "db_runner_prob": d.db_runner_prob,
        "db_phase_margin": d.db_phase_margin,
        "med_beat_prob": d.med_beat_prob,
    })
}
