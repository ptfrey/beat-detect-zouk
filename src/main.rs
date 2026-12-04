//! Standalone CLI for the neural beat & downbeat detection pipeline.
//!
//! Usage:
//!   beat-detect [--out web/grids.json] [--model path/to/model.onnx] [--cpu] [-j N] [--stems | --no-stems] <file-or-dir> ...
//!
//! Outputs a `grids.json` compatible with the bundled `web/` review interface.

use beat_detect::audio::{self, TrackInfo};
use beat_detect::grid::beat_ai::mel;
use beat_detect::grid::beat_ai::model::{BeatModel, Logits, MODEL_FILE, PreparedModelBytes, find_model};
use beat_detect::grid::beat_ai::post::{Confidence, KickCall};
use beat_detect::grid::{self, beat_ai};
use beat_detect::tags::{collect_audio_files, read_tags};
use serde_json::{Value, json};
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
           -o, --out <PATH>     Output JSON file (default: web/grids.json)\n  \
           -m, --model <PATH>   Path to ONNX beat model (default: auto-discover models/{MODEL_FILE})\n  \
           -j, --jobs <N>       Parallel worker count (default: auto)\n  \
               --cpu            Force CPU inference (skip DirectML / CoreML)\n  \
               --stems          Use VirtualDJ .vdjstems kick stem when present next to a track\n  \
               --no-stems       Ignore .vdjstems files (default)\n  \
           -h, --help           Show this help message"
    );
}

struct PreparedTrack {
    idx: usize,
    file: PathBuf,
    abs_file: PathBuf,
    info: TrackInfo,
    sample_rate: u32,
    duration: f64,
    spect: Vec<f32>,
    low: Vec<f32>,
    stem_mono: Option<Vec<f32>>,
    prep_secs: f64,
}

struct InferredTrack {
    idx: usize,
    file: PathBuf,
    abs_file: PathBuf,
    info: TrackInfo,
    sample_rate: u32,
    duration: f64,
    logits: Option<Logits>,
    low: Vec<f32>,
    stem_mono: Option<Vec<f32>>,
    work_secs: f64,
}

fn prepare_track(idx: usize, file: &Path, use_stems: bool) -> Result<PreparedTrack, String> {
    let abs_file = std::fs::canonicalize(file).unwrap_or_else(|_| file.to_path_buf());
    let info = read_tags(file);
    let decoded = audio::decode_for_analysis(file)?;
    let duration = decoded.duration_secs();
    let sample_rate = decoded.sample_rate;
    let frames = decoded.frames;
    let t_prep = Instant::now();
    let spect = mel::spectrogram(&decoded.mono_22k);
    let low = mel::low_band(&spect);
    drop(decoded);
    let stem_mono = if use_stems { grid::kick_stem_for(file, sample_rate, frames) } else { None };
    let prep_secs = t_prep.elapsed().as_secs_f64();
    Ok(PreparedTrack {
        idx,
        file: file.to_path_buf(),
        abs_file,
        info,
        sample_rate,
        duration,
        spect,
        low,
        stem_mono,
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
        sample_rate: track.sample_rate,
        duration: track.duration,
        logits,
        low: track.low,
        stem_mono: track.stem_mono,
        work_secs: track.prep_secs + infer_secs,
    }
}

fn finish_track(track: InferredTrack, done_num: usize, total: usize) -> Value {
    let t0 = Instant::now();
    let analysis = match track.logits {
        Some(ref logits) => beat_ai::analyze_prepared(logits, &track.low, track.stem_mono, track.sample_rate),
        None => beat_ai::Analysis {
            grid: None,
            kick: beat_ai::KickSource::Mix,
            confidence: Confidence::default(),
        },
    };
    let secs = track.work_secs + t0.elapsed().as_secs_f64();

    let (grid, kick) = (analysis.grid, analysis.kick);
    let confidence = grid.is_some().then(|| confidence_json(&analysis.confidence));

    let (kick_label, kick_fit) = match kick {
        beat_ai::KickSource::Mix => ("mix".to_string(), None),
        beat_ai::KickSource::Stem(fit) => ("stem".to_string(), Some(fit)),
        beat_ai::KickSource::StemRejected(fit, why) => (format!("mix (stem {why})"), Some(fit)),
    };
    let kick_fit = kick_fit.map(|f| {
        json!({ "extra_frames": f.extra_frames, "level": f.level, "lag": f.lag })
    });
    let (bpm, first_downbeat, beats) = match &grid {
        Some(g) => {
            let mut list = Vec::new();
            let first = g.anchors().first().map_or(0.0, |a| a.time);
            g.beats_in(first - 1e-6, track.duration, &mut list);
            let beats: Vec<Value> = list
                .iter()
                .map(|&(t, b)| json!([(t * 10000.0).round() / 10000.0, g.bar_beat(b)]))
                .collect();
            (Some((g.bpm() * 100.0).round() / 100.0), Some(g.time_at(0.0)), beats)
        }
        None => (None, None, Vec::new()),
    };
    let steady = grid.as_ref().is_some_and(|g| g.is_constant());
    let deviations: Vec<Value> = grid
        .as_ref()
        .map(|g| g.tempo_deviations())
        .unwrap_or_default()
        .iter()
        .map(|d| json!({ "start": d.start, "end": d.end, "bpm": (d.bpm * 100.0).round() / 100.0 }))
        .collect();
    let name = track
        .file
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let doubts: Vec<&str> = analysis.confidence.doubts.iter().map(|d| d.code()).collect();
    eprintln!(
        "[{done_num}/{total}] {name}: tag {:?} bpm {:?} {} 1st={:?} {} ({secs:.2}s)",
        track.info.tag_bpm,
        bpm,
        if steady { "steady".to_string() } else { format!("variable({} dev)", deviations.len()) },
        first_downbeat.map(|v| (v * 1000.0).round() / 1000.0),
        if doubts.is_empty() { "sure".to_string() } else { format!("CHECK: {}", doubts.join(", ")) },
    );

    json!({
        "file": name,
        "source": strip_win_unc_prefix(&track.abs_file),
        "artist": track.info.artist,
        "title": track.info.title,
        "duration": track.duration,
        "tag_bpm": track.info.tag_bpm,
        "tag_key": track.info.tag_key,
        "bpm": bpm,
        "steady": steady,
        "deviations": deviations,
        "first_downbeat": first_downbeat,
        "kick": kick_label,
        "kick_fit": kick_fit,
        "confidence": confidence,
        "beats": beats,
    })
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
    let mut use_stems = grid::USE_KICK_STEM;
    let mut jobs: Option<usize> = None;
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
            "--cpu" => force_cpu = true,
            "--stems" => use_stems = true,
            "--no-stems" => use_stems = false,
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

    // Load the first session (using CPU worker thread count up front when CPU mode is known).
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

    let tracks: Vec<Value> = if total_files == 1 {
        match prepare_track(0, &files[0], use_stems) {
            Ok(prep) => {
                let inf = infer_track(&mut models[0], prep);
                vec![finish_track(inf, 1, 1)]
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
        let results: Mutex<Vec<Option<Value>>> = Mutex::new(vec![None; total_files]);

        let (prep_tx, prep_rx) = mpsc::sync_channel::<PreparedTrack>(queue_cap);
        let (post_tx, post_rx) = mpsc::sync_channel::<InferredTrack>(queue_cap);
        let prep_rx = Mutex::new(prep_rx);
        let post_rx = Mutex::new(post_rx);

        std::thread::scope(|scope| {
            // Stage 1: parallel audio decode + log-mel spectrogram + optional kick stem.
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
                        match prepare_track(idx, &files_ref[idx], use_stems) {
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

            // Stage 2: dedicated inference session worker(s) (1 on GPU, N on CPU).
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

            // Stage 3: parallel DBN tracking + post-processing + JSON building.
            for _ in 0..post_workers {
                let rx_ref = &post_rx;
                let done_ref = &done_count;
                let results_ref = &results;
                scope.spawn(move || {
                    loop {
                        let next = {
                            let guard = rx_ref.lock().unwrap_or_else(|p| p.into_inner());
                            guard.recv()
                        };
                        let Ok(inf) = next else { break };
                        let idx = inf.idx;
                        let n = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
                        let val = finish_track(inf, n, total_files);
                        results_ref.lock().unwrap_or_else(|p| p.into_inner())[idx] = Some(val);
                    }
                });
            }
        });

        results.into_inner().unwrap_or_else(|p| p.into_inner()).into_iter().flatten().collect()
    };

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
    if let Err(e) = serde_json::to_writer(&mut writer, &json!({ "tracks": tracks }))
        .and_then(|()| writer.flush().map_err(serde_json::Error::io))
    {
        eprintln!("error: could not write {}: {e}", out_path.display());
        std::process::exit(1);
    }
    eprintln!(
        "wrote {} tracks to {} in {:.1}s",
        tracks.len(),
        out_path.display(),
        total_start.elapsed().as_secs_f64()
    );
}

fn strip_win_unc_prefix(path: &Path) -> String {
    let s = path.to_string_lossy();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

fn r3(v: f32) -> f64 {
    (f64::from(v) * 1000.0).round() / 1000.0
}

fn confidence_json(c: &Confidence) -> Value {
    let kick = c.kick.map(|k| match k {
        KickCall::NoKick => json!({ "call": "none" }),
        KickCall::Agrees => json!({ "call": "agrees" }),
        KickCall::Ignored { offset, share } => {
            json!({ "call": "ignored", "offset": offset, "share": r3(share) })
        }
        KickCall::Overruled { share, leads_in } => {
            json!({ "call": "overruled", "share": r3(share), "leads_in": leads_in })
        }
        KickCall::LeadIn { share } => json!({ "call": "lead_in", "share": r3(share) }),
        KickCall::KickAlone => json!({ "call": "alone" }),
    });
    json!({
        "sure": c.is_sure(),
        "doubts": c.doubts.iter().map(|d| json!({
            "code": d.code(),
            "about": if d.is_about_bar() { "bar" } else { "beat" },
            "text": d.explain(),
        })).collect::<Vec<_>>(),
        "steady_share": c.steady_share.map(r3),
        "half_ratio": c.half_ratio.map(r3),
        "halved_beats": c.halved_beats,
        "jump": c.jump,
        "bar_support": c.bar_support.map(|s| s.map(r3)),
        "downbeat_strength": c.downbeat_strength.map(r3),
        "kick": kick,
        "bar_changes": c.bar_changes,
    })
}
