//! Beat grids: model and detection (neural Beat This! Zouk v3 ONNX pipeline + DSP fallback).

pub mod beat_ai;
pub mod detect;
pub mod model;

pub use beat_ai::beatgrid::{
    BeatGridConfig, BeatGridDiag, BeatGridOutput, Confidence, Doubt, GridAnchor, GridMode,
};
pub use model::{Anchor, BeatGrid, GridSource};

use crate::audio::TrackAudio;
use std::path::Path;

/// Preferred DJ tempo range (used by the non-neural DSP fallback).
pub const TEMPO_RANGE_BPM: (f64, f64) = (50.0, 120.0);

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

/// Detect a beat grid from the decoded audio of `path`.
pub fn detect_grid(_path: &Path, audio: &TrackAudio, tag_bpm: Option<f64>) -> Option<BeatGrid> {
    detect_grid_checked(_path, audio, tag_bpm).map(|(grid, _)| grid)
}

/// [`detect_grid`], plus the analyzer's doubts about the grid (`None` from the DSP fallback).
pub fn detect_grid_checked(
    _path: &Path,
    audio: &TrackAudio,
    tag_bpm: Option<f64>,
) -> Option<(BeatGrid, Option<Vec<Doubt>>)> {
    if beat_ai::available() {
        let analysis = beat_ai::analyze_full(&audio.samples, audio.sample_rate, &BeatGridConfig::default());
        return analysis.grid.map(|grid| (grid, Some(analysis.confidence.doubts)));
    }
    let detection = detect::detect(&audio.samples, audio.sample_rate)?;
    let beat0_time = detection.phase + f64::from(detection.downbeat) * detection.spb;
    let spb = tag_bpm.filter(|b| *b > 0.0).map_or(detection.spb, |b| 60.0 / b);
    Some((BeatGrid::constant(fold_spb(spb), beat0_time), None))
}
