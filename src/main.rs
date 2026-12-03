//! Standalone CLI for the neural beat & downbeat detection pipeline.
//!
//! Usage:
//!   beat-detect [--out web/grids.json] [--model path/to/model.onnx] [--cpu] [--stems | --no-stems] <file-or-dir> ...
//!
//! Outputs a `grids.json` compatible with the bundled `web/` review interface.

use beat_detect::audio;
use beat_detect::grid::beat_ai::post::{Confidence, KickCall};
use beat_detect::grid::{self, beat_ai};
use beat_detect::tags::{collect_audio_files, read_tags};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn usage() {
    eprintln!(
        "Usage: beat-detect [OPTIONS] <audio-file-or-dir>...\n\n\
         Options:\n  \
           -o, --out <PATH>     Output JSON file (default: web/grids.json)\n  \
           -m, --model <PATH>   Path to ONNX beat model (default: auto-discover models/beat_this_ft949_wise75.onnx)\n  \
               --cpu            Force CPU inference (skip DirectML / CoreML)\n  \
               --stems          Use VirtualDJ .vdjstems kick stem when present next to a track\n  \
               --no-stems       Ignore .vdjstems files (default)\n  \
           -h, --help           Show this help message"
    );
}

fn main() {
    let mut out_path = PathBuf::from("web/grids.json");
    let mut model_path: Option<PathBuf> = None;
    let mut force_cpu = beat_ai::model::cpu_forced_by_env();
    let mut use_stems = grid::USE_KICK_STEM;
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

    let (backend, resolved_model) = match beat_ai::init_model(model_path.as_deref(), !force_cpu) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    eprintln!(
        "beat-detect: model={} backend={} tracks={}",
        resolved_model.display(),
        backend,
        files.len()
    );

    let total_start = Instant::now();
    let mut tracks: Vec<Value> = Vec::with_capacity(files.len());
    for (i, file) in files.iter().enumerate() {
        let abs_file = std::fs::canonicalize(file).unwrap_or_else(|_| file.clone());
        let info = read_tags(file);
        let decoded = match audio::decode_file(file) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("[{}/{}] SKIP {}: {e}", i + 1, files.len(), file.display());
                continue;
            }
        };
        let duration = decoded.duration_secs();
        let started = Instant::now();
        let analysis = beat_ai::analyze_full(&decoded.samples, decoded.sample_rate, || {
            if use_stems { grid::kick_stem(file, &decoded) } else { None }
        });
        let (grid, kick) = (analysis.grid, analysis.kick);
        let confidence = grid.is_some().then(|| confidence_json(&analysis.confidence));
        let secs = started.elapsed().as_secs_f64();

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
                g.beats_in(first - 1e-6, duration, &mut list);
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
        let name = file
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let doubts: Vec<&str> = analysis.confidence.doubts.iter().map(|d| d.code()).collect();
        eprintln!(
            "[{}/{}] {name}: tag {:?} bpm {:?} {} 1st={:?} {} ({secs:.2}s)",
            i + 1,
            files.len(),
            info.tag_bpm,
            bpm,
            if steady { "steady".to_string() } else { format!("variable({} dev)", deviations.len()) },
            first_downbeat.map(|v| (v * 1000.0).round() / 1000.0),
            if doubts.is_empty() { "sure".to_string() } else { format!("CHECK: {}", doubts.join(", ")) },
        );

        tracks.push(json!({
            "file": name,
            "source": strip_win_unc_prefix(&abs_file),
            "artist": info.artist,
            "title": info.title,
            "duration": duration,
            "tag_bpm": info.tag_bpm,
            "tag_key": info.tag_key,
            "bpm": bpm,
            "steady": steady,
            "deviations": deviations,
            "first_downbeat": first_downbeat,
            "kick": kick_label,
            "kick_fit": kick_fit,
            "confidence": confidence,
            "beats": beats,
        }));
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        eprintln!("error: could not create {}: {e}", parent.display());
        std::process::exit(1);
    }

    let text = serde_json::to_string(&json!({ "tracks": tracks })).expect("serialize json");
    if let Err(e) = std::fs::write(&out_path, text) {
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
