//! Beat grids: model and detection (neural Beat This! ONNX pipeline + DSP fallback).

pub mod beat_ai;
pub mod detect;
pub mod model;

pub use beat_ai::post::Doubt;
pub use model::{Anchor, BeatGrid, GridSource};

use crate::audio::{TrackAudio, stems};
use std::path::Path;

/// Tempo range for detected grids, in BPM. A tempo outside it is folded by octaves.
pub const TEMPO_RANGE_BPM: (f64, f64) = (50.0, 130.0);

/// Double or halve a beat period until its tempo lies in [`TEMPO_RANGE_BPM`].
pub fn fold_spb(spb: f64) -> f64 {
    let (min_bpm, max_bpm) = TEMPO_RANGE_BPM;
    if !(spb.is_finite() && spb > 0.0) {
        return spb;
    }
    let mut spb = spb;
    while 60.0 / spb > max_bpm {
        spb *= 2.0;
    }
    while 60.0 / spb < min_bpm {
        spb *= 0.5;
    }
    spb
}

/// Whether detection checks VirtualDJ's kick stem (`.vdjstems`) by default.
pub const USE_KICK_STEM: bool = false;

/// Detect a beat grid from the decoded audio of `path`.
pub fn detect_grid(path: &Path, audio: &TrackAudio, tag_bpm: Option<f64>) -> Option<BeatGrid> {
    detect_grid_checked(path, audio, tag_bpm).map(|(grid, _)| grid)
}

/// [`detect_grid`], plus the analyzer's doubts about the grid (`None` from the DSP fallback).
pub fn detect_grid_checked(
    path: &Path,
    audio: &TrackAudio,
    tag_bpm: Option<f64>,
) -> Option<(BeatGrid, Option<Vec<Doubt>>)> {
    if beat_ai::available() {
        let stem = || if USE_KICK_STEM { kick_stem(path, audio) } else { None };
        let analysis = beat_ai::analyze_full(&audio.samples, audio.sample_rate, stem);
        if let beat_ai::KickSource::StemRejected(fit, why) = analysis.kick {
            eprintln!("{}: kick stem not used, {why} ({fit:?})", path.display());
        }
        return analysis.grid.map(|grid| (grid, Some(analysis.confidence.doubts)));
    }
    let detection = detect::detect(&audio.samples, audio.sample_rate)?;
    let beat0_time = detection.phase + f64::from(detection.downbeat) * detection.spb;
    let spb = tag_bpm.filter(|b| *b > 0.0).map_or(detection.spb, |b| 60.0 / b);
    Some((BeatGrid::constant(fold_spb(spb), beat0_time), None))
}

/// VirtualDJ's kick stem of `path`, mono at the track's rate, when a `.vdjstems` file sits next to it.
pub fn kick_stem(path: &Path, audio: &TrackAudio) -> Option<Vec<f32>> {
    kick_stem_for(path, audio.sample_rate, audio.frames())
}

/// [`kick_stem`], given just the track's `sample_rate` and `frames` (no decoded mix buffer needed).
pub fn kick_stem_for(path: &Path, sample_rate: u32, frames: usize) -> Option<Vec<f32>> {
    let file = stems::find_stems(path)?;
    stems::decode_stem_mono(&file, stems::Stem::Kick, sample_rate, frames)
        .inspect_err(|e| eprintln!("kick stem: {e}"))
        .ok()
}
