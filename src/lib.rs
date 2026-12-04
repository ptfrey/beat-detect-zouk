//! Standalone cross-platform beat and downbeat detection pipeline.
//!
//! Decodes audio via `symphonia`, computes a 128-band log-mel spectrogram via `rustfft`, runs the
//! Beat This! ONNX model via `ort` (DirectML on Windows, CoreML on macOS, CPU fallback everywhere),
//! tracks beats with a madmom-style DBN, and post-processes into a steady or variable [`BeatGrid`].

pub mod audio;
pub mod grid;
pub mod tags;

pub use audio::{AnalysisAudio, TrackAudio, TrackInfo, decode_file, decode_for_analysis};
pub use grid::{Anchor, BeatGrid, Doubt, GridSource, beat_ai, detect_grid, detect_grid_checked};
