//! Standalone cross-platform beat and downbeat detection pipeline (Beat This! Zouk v3).
//!
//! Decodes audio via `symphonia`, computes a 128-band Slaney log-mel spectrogram via `rustfft`,
//! runs the Beat This! Zouk v3 ONNX model via `ort` (DirectML on Windows, CoreML on macOS, CPU
//! fallback everywhere), decodes beats/downbeats via CASM (30-300 BPM), and fits a steady,
//! bar-flip, or continuous dynamic [`BeatGrid`].

pub mod audio;
pub mod grid;
pub mod tags;

pub use audio::{AnalysisAudio, TrackAudio, TrackInfo, decode_file, decode_for_analysis};
pub use grid::{
    Anchor, BeatGrid, BeatGridConfig, BeatGridDiag, BeatGridOutput, Confidence, Doubt, GridAnchor,
    GridMode, GridSource, beat_ai, detect_grid, detect_grid_checked,
};
