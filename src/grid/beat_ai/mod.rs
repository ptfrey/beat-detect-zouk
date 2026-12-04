//! Neural beat and downbeat analysis, ported from VirtualDJ's "beatAI" analyzer (`CAnalyzeBeatAIWorker` and
//! `beatgrid_engine_publish_result`, see docs/ARCHITECTURE.md). Pipeline:
//! log-mel spectrogram ([`mel`]) -> Beat This! network in 1500-frame windows ([`model`]) -> madmom-style DBN beat
//! tracker over the beat activations ([`dbn`]) -> musical-region trim, downbeat phase, local tempo smoothing and
//! segment merging into a variable grid ([`post`]).

pub mod dbn;
pub mod mel;
pub mod model;
pub mod onnx_fuse;
pub mod post;

use crate::grid::BeatGrid;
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

/// Analyse interleaved stereo `samples` at `sample_rate` into a (usually variable) beat grid with VirtualDJ's
/// default settings. None without a model, for silence or too few beats. Blocking: run it on a loader thread.
pub fn analyze(samples: &[f32], sample_rate: u32) -> Option<BeatGrid> {
    analyze_with_kick(samples, sample_rate, || None).0
}

/// Whether the groove's first kick ([`post::groove_kick`]) was checked against VirtualDJ's kick stem.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KickSource {
    /// No stem: the low band of the mix alone, where bass notes sit too.
    Mix,
    /// The kick stem confirmed the kicks.
    Stem(StemFit),
    /// A kick stem came but did not fit the track, so it was not used; why.
    StemRejected(StemFit, &'static str),
}

/// How a kick stem fits the track, measured on the low bands (about 30-200 Hz, [`mel::low_band`]) of the two.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StemFit {
    /// Stem length minus track length, in spectrogram frames (50 per second).
    pub extra_frames: i64,
    /// Peak level of the stem's low band minus the mix's: their 99th percentiles (the loudest 1 % of frames, a few
    /// seconds of the hardest hits), in ln units of magnitude (ln 2 = 6 dB). The stem lacks the bass, so it is
    /// below 0 even when the kick is all there.
    pub level: f32,
    /// Offset in frames at which the rises of the stem's low band line up best with the mix's (0 = in time).
    pub lag: i32,
}

/// A stem may be this many frames (1 s) longer or shorter than the track: AAC frames pad the end.
const STEM_SLACK: i64 = 50;
/// Offsets (frames, +-0.2 s) searched for [`StemFit::lag`]; under half a beat at 130 BPM, so the next kick
/// cannot pass for the same one.
const STEM_MAX_LAG: i64 = 10;
/// A stem whose peak level is this far under the mix's (ln 10 = 20 dB) has no kick to speak of: a drumless track.
const STEM_MIN_LEVEL: f32 = -std::f32::consts::LN_10;

impl StemFit {
    /// Measure how the stem's low band `stem` fits the track's `mix`.
    pub fn measure(mix: &[f32], stem: &[f32]) -> StemFit {
        let peak = |v: &[f32]| {
            let mut s: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
            s.sort_by(f32::total_cmp);
            s.get(s.len().saturating_sub(1) * 99 / 100).copied().unwrap_or(0.0)
        };
        let rises = |v: &[f32]| -> Vec<f32> { v.windows(2).map(|w| (w[1] - w[0]).max(0.0)).collect() };
        let (a, b) = (rises(mix), rises(stem));
        let n = a.len().min(b.len()) as i64;
        let mut lag = 0i64;
        if n > 2 * STEM_MAX_LAG {
            let score = |l: i64| -> f32 {
                (STEM_MAX_LAG..n - STEM_MAX_LAG).map(|t| a[t as usize] * b[(t + l) as usize]).sum()
            };
            let mut best = score(0);
            // Nearest offsets first, so a tie keeps the smaller one.
            for d in 1..=STEM_MAX_LAG {
                for l in [d, -d] {
                    let s = score(l);
                    if s > best {
                        (best, lag) = (s, l);
                    }
                }
            }
        }
        StemFit { extra_frames: stem.len() as i64 - mix.len() as i64, level: peak(stem) - peak(mix), lag: lag as i32 }
    }

    /// Ok when the stem is this track's (its length, in time) and holds a kick; else why not.
    pub fn check(&self) -> Result<(), &'static str> {
        if self.extra_frames.abs() > STEM_SLACK {
            Err("not the length of the track")
        } else if self.lag.abs() > 1 {
            Err("out of time with the track")
        } else if self.level < STEM_MIN_LEVEL {
            Err("no kick in it")
        } else {
            Ok(())
        }
    }
}

/// [`analyze`] with `kick`: VirtualDJ's kick stem of this very track, mono, at `sample_rate`. The kick tests still
/// read the mix's low band, which they were tuned on; the stem holds the drums' low end only, and tells them which
/// low hits are kicks and which are bass notes ([`post::groove_kick`]). `kick` runs on its own thread while the
/// network runs, so decoding the stem adds no time. A stem that does not fit the track ([`StemFit::check`]) is not
/// used; the [`KickSource`] says what happened.
pub fn analyze_with_kick(
    samples: &[f32],
    sample_rate: u32,
    kick: impl FnOnce() -> Option<Vec<f32>> + Send,
) -> (Option<BeatGrid>, KickSource) {
    let a = analyze_full(samples, sample_rate, kick);
    (a.grid, a.kick)
}

/// Everything one analysis gives: the grid, where the kick came from and how sure it is of the grid.
#[derive(Clone, Debug)]
pub struct Analysis {
    pub grid: Option<BeatGrid>,
    pub kick: KickSource,
    pub confidence: post::Confidence,
}

/// Run post-processing on already-computed `logits`, `low_band`, and optional `kick_stem` low band.
pub fn analyze_prepared(
    logits: &model::Logits,
    low: &[f32],
    stem_mono: Option<Vec<f32>>,
    sample_rate: u32,
) -> Analysis {
    let (stem, source) = match stem_mono {
        None => (Vec::new(), KickSource::Mix),
        Some(stem) => {
            let stem = mel::low_band(&mel::log_mel_mono(&stem, sample_rate));
            let fit = StemFit::measure(low, &stem);
            match fit.check() {
                Ok(()) => (stem, KickSource::Stem(fit)),
                Err(why) => (Vec::new(), KickSource::StemRejected(fit, why)),
            }
        }
    };
    let (grid, confidence) = post::analyze_logits(logits, low, &stem, &post::Settings::default());
    Analysis { grid, kick: source, confidence }
}

/// [`analyze_with_kick`], with the grid's [`post::Confidence`].
pub fn analyze_full(samples: &[f32], sample_rate: u32, kick: impl FnOnce() -> Option<Vec<f32>> + Send) -> Analysis {
    let none = || Analysis { grid: None, kick: KickSource::Mix, confidence: post::Confidence::default() };
    let Some(model) = shared_model() else {
        return none();
    };
    std::thread::scope(|scope| {
        let kick = scope.spawn(kick);
        let spect = mel::log_mel(samples, sample_rate);
        if spect.is_empty() {
            return none();
        }
        let logits = {
            let mut model = model.lock().unwrap_or_else(|p| p.into_inner());
            match model.logits(&spect) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("beat analyzer: {e}");
                    return none();
                }
            }
        };
        let low = mel::low_band(&spect);
        analyze_prepared(&logits, &low, kick.join().ok().flatten(), sample_rate)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A low band with a kick every 35 frames (85 BPM) from frame `first`: `peak` at the hit, decaying by 1 a frame
    /// to `floor`.
    fn kicks(len: usize, first: usize, peak: f32, floor: f32) -> Vec<f32> {
        (0..len)
            .map(|f| match f.checked_sub(first) {
                Some(d) => (peak - (d % 35) as f32).max(floor),
                None => floor,
            })
            .collect()
    }

    #[test]
    fn a_stem_in_time_with_the_track_is_used() {
        // The mix has bass under the kicks; the stem has the kicks alone, a little quieter.
        let fit = StemFit::measure(&kicks(3000, 10, 7.0, 4.0), &kicks(3010, 10, 6.0, 0.0));
        assert_eq!((fit.lag, fit.extra_frames), (0, 10));
        assert!((fit.level + 1.0).abs() < 1e-6, "{fit:?}");
        assert_eq!(fit.check(), Ok(()));
    }

    #[test]
    fn a_stem_out_of_time_or_of_another_length_is_not_used() {
        let mix = kicks(3000, 10, 7.0, 4.0);
        let late = StemFit::measure(&mix, &kicks(3000, 13, 6.0, 0.0));
        assert_eq!(late.lag, 3);
        assert_eq!(late.check(), Err("out of time with the track"));
        assert_eq!(StemFit::measure(&mix, &kicks(3000, 8, 6.0, 0.0)).lag, -2);
        // One frame (20 ms) off is still in time.
        assert_eq!(StemFit::measure(&mix, &kicks(3000, 11, 6.0, 0.0)).check(), Ok(()));
        let short = StemFit::measure(&mix, &kicks(2900, 10, 6.0, 0.0));
        assert_eq!(short.check(), Err("not the length of the track"));
    }

    #[test]
    fn a_stem_without_a_kick_is_not_used() {
        // A drumless track: the kick stem holds only a faint rumble, 30 dB under the mix's peaks.
        let rumble: Vec<f32> = (0..3000).map(|f| 0.2 * (f % 7) as f32 / 7.0).collect();
        let fit = StemFit::measure(&kicks(3000, 10, 7.0, 4.0), &rumble);
        assert!(fit.level < -6.0, "{fit:?}");
        assert_eq!(fit.check(), Err("no kick in it"));
    }
}
