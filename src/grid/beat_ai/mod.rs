//! Neural beat and downbeat analysis pipeline (Beat This! Zouk v3).
//!
//! Pipeline:
//! 128-band Slaney log-mel spectrogram ([`mel`]) -> Beat This! ONNX network in 1500-frame
//! windows ([`model`], with in-memory SDPA->MHA fusion via [`onnx_fuse`]) -> 30-300 BPM CASM
//! beat/downbeat decoder with parabolic refinement ([`casm`]) -> Dual-Mode BeatGrid & BPM engine
//! with kick-weighted sub-frame transient snap, mid-song bar-flip Viterbi, Foote macro Bar-1
//! tie-breaker, 6/8 detector, and continuous dynamic spline ([`beatgrid`]).

pub mod beatgrid;
pub mod casm;
pub mod mel;
pub mod model;
pub mod onnx_fuse;

use crate::grid::BeatGrid;
use beatgrid::{BeatGridConfig, BeatGridDiag, BeatGridOutput, Confidence};
use casm::CasmConfig;
use model::BeatModel;
use std::sync::{Mutex, OnceLock};

/// The network, loaded on first use; None when no model file is found or it fails to load.
static MODEL: OnceLock<Option<Mutex<BeatModel>>> = OnceLock::new();

fn shared_model() -> Option<&'static Mutex<BeatModel>> {
    MODEL
        .get_or_init(|| {
            // Unit tests stay on the DSP fallback unless a model is named explicitly.
            if cfg!(test)
                && std::env::var_os("BEAT_DETECT_MODEL").is_none()
                && std::env::var_os("RUSTDJ_BEAT_MODEL").is_none()
            {
                return None;
            }
            let path = model::find_model()?;
            match BeatModel::load(&path) {
                Ok(m) => Some(Mutex::new(m)),
                Err(e) => {
                    eprintln!("beat analyzer: {e}");
                    None
                }
            }
        })
        .as_ref()
}

/// Explicitly initialize the shared model with an optional custom path and GPU/CPU preference.
/// Returns the active backend name (`"DirectML"`, `"CoreML"`, or `"CPU"`) and the resolved model path.
pub fn init_model(
    path: Option<&std::path::Path>,
    gpu: bool,
) -> Result<(&'static str, std::path::PathBuf), String> {
    let resolved = match path {
        Some(p) => p.to_path_buf(),
        None => model::find_model().ok_or_else(|| {
            format!(
                "no beat model found (expected models/{} or BEAT_DETECT_MODEL)",
                model::MODEL_FILE
            )
        })?,
    };
    let loaded = BeatModel::load_on(&resolved, gpu)?;
    let backend = loaded.backend();
    let _ = MODEL.set(Some(Mutex::new(loaded)));
    Ok((backend, resolved))
}

/// True when the model file is present and loads.
pub fn available() -> bool {
    shared_model().is_some()
}

/// Everything one analysis gives: the piecewise-linear grid, minimal anchor output, diagnostics,
/// and review confidence.
#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub grid: Option<BeatGrid>,
    pub output: Option<BeatGridOutput>,
    pub diag: BeatGridDiag,
    pub confidence: Confidence,
}

/// Run CASM decoding + Dual-Mode BeatGrid fitting on already-computed `logits`, `spect`, and
/// optional mono 22,050 Hz `audio_22k`.
pub fn analyze_prepared(
    logits: &model::Logits,
    spect: &[f32],
    audio_22k: Option<&[f32]>,
    cfg: &BeatGridConfig,
) -> Analysis {
    if logits.beat.is_empty() || !logits.beat.iter().any(|&x| x > 0.0) {
        return Analysis::default();
    }
    let beat_prob: Vec<f64> = logits
        .beat
        .iter()
        .map(|&x| casm::sigmoid_f64(f64::from(x)))
        .collect();
    let db_prob: Vec<f64> = logits
        .downbeat
        .iter()
        .map(|&x| casm::sigmoid_f64(f64::from(x)))
        .collect();
    let casm_cfg = CasmConfig { fps: cfg.fps, ..CasmConfig::default() };
    let (beats, downbeats) =
        casm::casm_decode_with_probs(&logits.beat, &logits.downbeat, &beat_prob, &db_prob, &casm_cfg);
    let (output, diag, confidence) = beatgrid::fit_beatgrid_with_probs(
        &beats,
        &downbeats,
        &logits.beat,
        &logits.downbeat,
        &beat_prob,
        &db_prob,
        audio_22k,
        (!spect.is_empty()).then_some(spect),
        cfg,
    );
    let grid = beatgrid::to_beatgrid_model(&output);
    Analysis { grid, output: Some(output), diag, confidence }
}

/// Analyze interleaved stereo `samples` at `sample_rate` with the full v3 pipeline.
pub fn analyze_full(samples: &[f32], sample_rate: u32, cfg: &BeatGridConfig) -> Analysis {
    let Some(model) = shared_model() else {
        return Analysis::default();
    };
    let mono_22k = mel::decimate(samples, sample_rate);
    let spect = mel::spectrogram(&mono_22k);
    if spect.is_empty() {
        return Analysis::default();
    }
    let logits = {
        let mut model = model.lock().unwrap_or_else(|p| p.into_inner());
        match model.logits(&spect) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("beat analyzer: {e}");
                return Analysis::default();
            }
        }
    };
    let audio_opt = cfg.transient_snap.then_some(mono_22k.as_slice());
    analyze_prepared(&logits, &spect, audio_opt, cfg)
}

/// Convenience wrapper returning just the [`BeatGrid`] with default v3 settings.
pub fn analyze(samples: &[f32], sample_rate: u32) -> Option<BeatGrid> {
    analyze_full(samples, sample_rate, &BeatGridConfig::default()).grid
}
