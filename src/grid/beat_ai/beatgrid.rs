//! Dual-Mode Beat-Grid & BPM Engine (v3 production pipeline).
//!
//! Pure-Rust implementation with v3 quality/doubt assessment:
//! 1. Circular-phase-anchored two-pass outlier-rejected least-squares linear grid fitting.
//! 2. Automatic Dual-Mode Routing:
//!    - `linear` (1 anchor): constant-tempo steady tracks.
//!    - `linear_bar_flip` (2+ constant-BPM anchors): constant-tempo tracks with high-certainty
//!      sustained mid-song bar-phase flips (4-state logit Viterbi + two-sided certainty check +
//!      exact boundary refinement).
//!    - `dynamic` (multi-anchor continuous piecewise-linear Bar-1 spline): drifting/live tracks
//!      (detected via coherent multi-beat phase drift, immune to isolated jitter), fitted with
//!      O(1)-prefix-sum DP + joint continuous tridiagonal least-squares knot optimization.
//! 3. Kick-weighted sub-frame transient snapping (sparse beat-window low + broadband spectral
//!    flux, SNR-gated, clamped to ±8 ms) + calibrated model offset compensation (`0.0 s` for v3).
//! 4. Audio-verified 0.5-BPM snapping for steady linear tracks within ±0.05 BPM.
//! 5. Full-song 3-scale Foote checkerboard macro-structural Bar-1 tie-breaker (S0 <-> S2) and
//!    fast 50 fps log-mel triple-subdivision (6/8 & 12/8) detector.

use super::casm::{median_filter_nearest, sigmoid_f64};
use super::mel::{FPS, N_MELS, SAMPLE_RATE};
use crate::grid::model::{Anchor, BeatGrid, MAX_SPB, MIN_SPB};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

/// Calibrated raw timing offset for `beat_this_zouk_v3_full` (0.0 s).
pub const DEFAULT_MODEL_OFFSET_SEC: f64 = 0.0;

/// Centered `n_fft=512` Hann STFT kick-weighted pulse flux peaks ~3.5 ms before the beat reference.
pub const FLUX_ATTACK_SHIFT_SEC: f64 = 0.0035;

/// Minimal beatgrid anchor `{ "pos": float, "bpm": float }`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridAnchor {
    pub pos: f64,
    pub bpm: f64,
}

/// Routing mode chosen by the Dual-Mode BeatGrid engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridMode {
    #[default]
    Linear,
    LinearBarFlip,
    Dynamic,
    FallbackShort,
    FallbackNofit,
}

impl GridMode {
    pub fn as_str(self) -> &'static str {
        match self {
            GridMode::Linear => "linear",
            GridMode::LinearBarFlip => "linear_bar_flip",
            GridMode::Dynamic => "dynamic",
            GridMode::FallbackShort => "fallback_short",
            GridMode::FallbackNofit => "fallback_nofit",
        }
    }
}

/// Configuration for [`fit_beatgrid`] (exact defaults from `analyzer/beatgrid.py`).
#[derive(Clone, Copy, Debug)]
pub struct BeatGridConfig {
    pub fps: f64,
    pub model_offset_sec: f64,
    pub transient_snap: bool,
    pub transient_max_shift_sec: f64,
    pub transient_snr_lo: f64,
    pub transient_snr_hi: f64,
    pub snap_half_bpm: bool,
    pub snap_bpm_tol: f64,
    pub snap_max_rms_degrade_ms: f64,
    pub snap_max_endpoint_drift_ms: f64,
    // High-certainty mid-song bar-flip parameters
    pub enable_bar_flip: bool,
    pub bar_flip_use_logits: bool,
    pub bar_flip_logit_clip: f64,
    pub bar_flip_logit_bias: f64,
    pub bar_flip_penalty: f64,
    pub bar_flip_min_gain: f64,
    pub bar_flip_min_bars: usize,
    pub bar_flip_min_prob: f64,
    pub bar_flip_min_margin: f64,
    pub bar_flip_fix_intro_dilution: bool,
    // Full-song 3-scale macro-structural Foote Bar-1 resolver (S0 <-> S2 tie-breaker)
    pub enable_macro_bar1_resolve: bool,
    pub macro_bar1_min_margin: f64,
    pub macro_bar1_max_margin: f64,
    pub macro_bar1_max_odd_prob: f64,
    pub macro_bar1_min_s2_prob: f64,
    pub macro_bar1_flip_thresh: f64,
    // Fast 50-fps log-mel triple-subdivision (6/8 compound meter) flag
    pub triple_bpm_max: f64,
    pub triple_h3_min: f64,
    pub triple_td_min: f64,
    // Coherent-drift dynamic routing parameters
    pub enable_dynamic: bool,
    pub dyn_inlier25_max: f64,
    pub dyn_p90_min_ms: f64,
    pub dyn_ptp12_min_ms: f64,
    pub dyn_severe_inlier25_max: f64,
    pub dyn_severe_ibi4_max: f64,
    // Dynamic piecewise-linear segmentation parameters
    pub dyn_seg_tol_ms: f64,
    pub dyn_seg_sigma_ms: f64,
    pub dyn_seg_max_ms: f64,
    pub dyn_anchor_cost: f64,
    pub dyn_min_bpm: f64,
    pub dyn_max_bpm: f64,
    // Preferred DJ tempo range (default 50-120 BPM)
    pub preferred_bpm_min: f64,
    pub preferred_bpm_max: f64,
    pub enforce_bpm_range: bool,
}

impl Default for BeatGridConfig {
    fn default() -> Self {
        Self {
            fps: FPS,
            model_offset_sec: DEFAULT_MODEL_OFFSET_SEC,
            transient_snap: true,
            transient_max_shift_sec: 0.008,
            transient_snr_lo: 1.80,
            transient_snr_hi: 2.60,
            snap_half_bpm: true,
            snap_bpm_tol: 0.05,
            snap_max_rms_degrade_ms: 0.5,
            snap_max_endpoint_drift_ms: 6.0,
            enable_bar_flip: true,
            bar_flip_use_logits: true,
            bar_flip_logit_clip: 8.0,
            bar_flip_logit_bias: 2.0,
            bar_flip_penalty: 65.0,
            bar_flip_min_gain: 70.0,
            bar_flip_min_bars: 8,
            bar_flip_min_prob: 0.65,
            bar_flip_min_margin: 0.45,
            bar_flip_fix_intro_dilution: true,
            enable_macro_bar1_resolve: true,
            macro_bar1_min_margin: 0.0,
            macro_bar1_max_margin: 0.50,
            macro_bar1_max_odd_prob: 0.15,
            macro_bar1_min_s2_prob: 0.25,
            macro_bar1_flip_thresh: -0.50,
            triple_bpm_max: 65.0,
            triple_h3_min: 0.70,
            triple_td_min: 1.25,
            enable_dynamic: true,
            dyn_inlier25_max: 0.78,
            dyn_p90_min_ms: 38.0,
            dyn_ptp12_min_ms: 55.0,
            dyn_severe_inlier25_max: 0.65,
            dyn_severe_ibi4_max: 0.82,
            dyn_seg_tol_ms: 24.0,
            dyn_seg_sigma_ms: 11.0,
            dyn_seg_max_ms: 65.0,
            dyn_anchor_cost: 34.0,
            dyn_min_bpm: 32.0,
            dyn_max_bpm: 220.0,
            preferred_bpm_min: 50.0,
            preferred_bpm_max: 120.0,
            enforce_bpm_range: false,
        }
    }
}

/// Minimal beatgrid output schema.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeatGridOutput {
    pub bpm: f64,
    pub downbeat: f64,
    pub beatgrid: Vec<GridAnchor>,
}

/// Detailed diagnostics from [`fit_beatgrid`].
#[derive(Clone, Debug, Default)]
pub struct BeatGridDiag {
    pub mode: GridMode,
    pub n_anchors: usize,
    pub effective_bpm: f64,
    pub linear_bpm_raw: f64,
    pub inlier_rms_ms: f64,
    pub wrapped_rms_ms: f64,
    pub p90_wrapped_ms: f64,
    pub ptp12_ms: f64,
    pub ptp24_ms: f64,
    pub inlier_25_frac: f64,
    pub inlier_45_frac: f64,
    pub ibi_within_4pct: f64,
    pub rescued_octave_bounce: bool,
    pub transient_shift_ms: f64,
    pub transient_snr: f64,
    pub snapped_half_bpm: bool,
    pub bpm_octave_folded: Option<&'static str>,
    pub bpm_flag: String,
    pub bpm_out_of_range: bool,
    pub macro_bar1_c3: f64,
    pub macro_bar1_r8: f64,
    pub macro_bar1_r16: f64,
    pub macro_bar1_r32: f64,
    pub macro_bar1_flipped: bool,
    pub triple_vs_duple: f64,
    pub harm3_vs_24: f64,
    pub possible_6_8: bool,
    pub dynamic_bpb: usize,
    // Unsupervised neural coherence quality metrics
    pub med_beat_prob: f64,
    pub p10_beat_prob: f64,
    pub active_beat_frac: f64,
    pub db_win_prob: f64,
    pub db_runner_prob: f64,
    pub db_phase_margin: f64,
    pub bar_slot_means: [f64; 4],
}

/// A human-readable review flag raised on a track.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Doubt {
    pub code: String,
    pub about: &'static str,
    pub text: String,
}

/// Confidence & review diagnostics attached to each analyzed track.
#[derive(Clone, Debug, Default)]
pub struct Confidence {
    pub sure: bool,
    pub doubts: Vec<Doubt>,
    pub steady_share: Option<f64>,
    pub downbeat_strength: Option<f64>,
    pub bar_changes: usize,
    pub bar_support: Option<[f64; 4]>,
    pub transient_shift_ms: f64,
    pub transient_snr: f64,
}

impl Confidence {
    pub fn is_sure(&self) -> bool {
        self.sure
    }
}

#[inline]
fn round_n(val: f64, scale: f64) -> f64 {
    (val * scale).round_ties_even() / scale
}

#[inline]
pub fn wrap_signed(x: f64, period: f64) -> f64 {
    (x + 0.5 * period).rem_euclid(period) - 0.5 * period
}

/// Exact O(N) equivalent of `np.percentile(data, q)` (linear interpolation) in place.
fn percentile_mut(data: &mut [f64], q: f64) -> f64 {
    let n = data.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return data[0];
    }
    let pos = (q.clamp(0.0, 100.0) / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    let (_, lo_val, right) = data.select_nth_unstable_by(lo, f64::total_cmp);
    let lo_v = *lo_val;
    if lo == hi {
        lo_v
    } else {
        let hi_v = right.iter().copied().fold(f64::INFINITY, f64::min);
        lo_v + frac * (hi_v - lo_v)
    }
}

/// Exact equivalent of `np.percentile(data, q)` (linear interpolation).
fn percentile(data: &[f64], q: f64) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut s = data.to_vec();
    percentile_mut(&mut s, q)
}

fn median_mut(data: &mut [f64]) -> f64 {
    percentile_mut(data, 50.0)
}

fn median(data: &[f64]) -> f64 {
    percentile(data, 50.0)
}

fn maximum_filter1d_nearest(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || size <= 1 {
        return x.to_vec();
    }
    let half_left = (size / 2) as isize;
    let half_right = (size - 1 - size / 2) as isize;
    let last = (n - 1) as isize;
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let ic = i as isize;
        let mut mx = f64::NEG_INFINITY;
        for off in -half_left..=half_right {
            let p = (ic + off).clamp(0, last) as usize;
            if x[p] > mx {
                mx = x[p];
            }
        }
        out[i] = mx;
    }
    out
}

/// Expand minimal `{pos, bpm}` beatgrid anchors into `(beats, downbeats)`.
pub fn expand_beatgrid(
    beatgrid: &[GridAnchor],
    duration_sec: f64,
    start_sec: f64,
) -> (Vec<f64>, Vec<f64>) {
    if beatgrid.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut beats = Vec::new();
    let mut downbeats = Vec::new();

    // Backward projection before beatgrid[0]
    let pos0 = beatgrid[0].pos;
    let t0 = 60.0 / beatgrid[0].bpm;
    if t0 > 0.0 && t0.is_finite() {
        let k_min = ((start_sec - pos0) / t0).ceil() as i64;
        for k in k_min..0 {
            let t = pos0 + k as f64 * t0;
            if t >= start_sec - 1e-9 {
                beats.push(t);
                if k.rem_euclid(4) == 0 {
                    downbeats.push(t);
                }
            }
        }
    }

    // Forward segments
    let n_seg = beatgrid.len();
    for (i, anchor) in beatgrid.iter().enumerate() {
        let pos_i = anchor.pos;
        let t_i = 60.0 / anchor.bpm;
        if !(t_i > 0.0 && t_i.is_finite()) {
            continue;
        }
        let seg_end = if i + 1 < n_seg {
            beatgrid[i + 1].pos - 0.45 * t_i
        } else {
            duration_sec
        };
        if seg_end < pos_i - 1e-6 {
            continue;
        }
        let mut k = 0i64;
        loop {
            let t = pos_i + k as f64 * t_i;
            if t > seg_end + 1e-9 {
                break;
            }
            beats.push(t);
            if k % 4 == 0 {
                downbeats.push(t);
            }
            k += 1;
            if beats.len() >= 100_000 {
                break;
            }
        }
    }
    (beats, downbeats)
}

/// Expand `{pos, bpm}` anchors into `(time_sec, bar_pos_0_to_3)` starting at `beatgrid[0].pos`
/// (matching `tagger/export_to_tagger.py:expand_beats_with_bar_pos`).
pub fn expand_beats_with_bar_pos(beatgrid: &[GridAnchor], duration_sec: f64) -> Vec<(f64, u8)> {
    if beatgrid.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let n_seg = beatgrid.len();
    for (i, anc) in beatgrid.iter().enumerate() {
        let pos_i = anc.pos;
        let t_i = 60.0 / anc.bpm;
        if !(t_i > 0.0 && t_i.is_finite()) {
            continue;
        }
        let seg_end = if i + 1 < n_seg {
            beatgrid[i + 1].pos - 0.45 * t_i
        } else {
            duration_sec
        };
        if seg_end < pos_i - 1e-6 {
            continue;
        }
        let mut k = 0i64;
        loop {
            let t = pos_i + k as f64 * t_i;
            if t > seg_end + 1e-9 {
                break;
            }
            out.push((round_n(t, 10_000.0), (k % 4) as u8));
            k += 1;
            if out.len() >= 100_000 {
                break;
            }
        }
    }
    out
}

/// Convert minimal `{pos, bpm}` anchors into the piecewise-linear [`BeatGrid`] model.
pub fn to_beatgrid_model(out: &BeatGridOutput) -> Option<BeatGrid> {
    let anchors_in = &out.beatgrid;
    if anchors_in.is_empty() {
        return None;
    }
    if anchors_in.len() == 1 {
        let spb = (60.0 / anchors_in[0].bpm).clamp(MIN_SPB, MAX_SPB);
        return Some(BeatGrid::constant(spb, anchors_in[0].pos));
    }
    let mut anchors: Vec<Anchor> = Vec::with_capacity(anchors_in.len());
    let mut cum_beat = 0i64;
    for (i, anc) in anchors_in.iter().enumerate() {
        anchors.push(Anchor { time: anc.pos, beat: cum_beat, bar: Some(0) });
        if i + 1 < anchors_in.len() {
            let dt = anchors_in[i + 1].pos - anc.pos;
            let spb = (60.0 / anc.bpm).clamp(MIN_SPB, MAX_SPB);
            let n_beats = (dt / spb).round().max(1.0) as i64;
            cum_beat += n_beats;
        }
    }
    let tail_spb = (60.0 / anchors_in.last().unwrap().bpm).clamp(MIN_SPB, MAX_SPB);
    BeatGrid::from_anchors(anchors, tail_spb).or_else(|| {
        let spb = (60.0 / out.bpm).clamp(MIN_SPB, MAX_SPB);
        Some(BeatGrid::constant(spb, out.downbeat))
    })
}

/// Cached 512-point FFT plan and pre-scaled periodic Hann window for [`estimate_sparse_transient_offset`].
struct TransientPlan {
    fft: Arc<dyn Fft<f32>>,
    scratch_len: usize,
    /// Periodic Hann window pre-scaled by `0.5` for paired 2-in-1 real FFT frames.
    window_half: [f32; 512],
}

fn transient_plan() -> &'static TransientPlan {
    static PLAN: OnceLock<TransientPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let fft = FftPlanner::<f32>::new().plan_fft_forward(512);
        let scratch_len = fft.get_inplace_scratch_len();
        let window_half = std::array::from_fn(|n| (0.25 - 0.25 * (2.0 * PI * n as f64 / 512.0).cos()) as f32);
        TransientPlan { fft, scratch_len, window_half }
    })
}

/// Ultra-fast kick-weighted sub-frame transient alignment via sparse beat-window STFT.
///
/// Computes kick-weighted positive log-spectral flux (`0.65 * low[30-250 Hz] + 0.35 * broadband[30-10 kHz]`)
/// ONLY in ±20 ms windows around up to 160 evenly spaced beats, packing two real frames per complex FFT.
pub fn estimate_sparse_transient_offset(
    y: &[f32],
    beats: &[f64],
    sample_rate: u32,
) -> (f64, f64) {
    const N_FFT: usize = 512;
    const N_BINS: usize = N_FFT / 2 + 1;
    const HOP: usize = 44;
    const HW_FRAMES: usize = 10;
    const N_OFFS: usize = 2 * HW_FRAMES + 2; // -11 ..= +10 (22 frames = 11 paired FFTs)
    const N_FLUX: usize = 2 * HW_FRAMES + 1; // -10 ..= +10
    const MAX_BEATS: usize = 160;

    if y.len() < N_FFT * 4 || beats.len() < 6 || sample_rate == 0 {
        return (0.0, 0.0);
    }

    let sr = f64::from(sample_rate);
    let dt = HOP as f64 / sr;
    let margin = ((HW_FRAMES + 2) * HOP + N_FFT) as f64;
    let n_s = y.len() as f64;

    let mut b: Vec<f64> = beats
        .iter()
        .copied()
        .filter(|&bt| bt * sr >= margin && bt * sr < n_s - margin)
        .collect();
    if b.len() < 6 {
        return (0.0, 0.0);
    }

    if b.len() >= 24 {
        let lo_i = b.len() / 10;
        let hi_i = b.len() - lo_i;
        b = b[lo_i..hi_i].to_vec();
    }

    if b.len() > MAX_BEATS {
        let last = (b.len() - 1) as f64;
        let denom = (MAX_BEATS - 1) as f64;
        b = (0..MAX_BEATS)
            .map(|i| b[((i as f64) * last / denom) as usize])
            .collect();
    }

    let n_beats = b.len();
    let plan = transient_plan();
    let win = &plan.window_half;
    let mut buf = [Complex::new(0.0f32, 0.0); N_FFT];
    let mut scratch = vec![Complex::new(0.0f32, 0.0); plan.scratch_len];

    // Frequency bands are contiguous bin ranges (enables direct slice vectorization).
    let (mut low_lo, mut low_hi) = (N_BINS, 0usize);
    let (mut all_lo, mut all_hi) = (N_BINS, 0usize);
    for k in 0..N_BINS {
        let freq = k as f64 * (sr * 0.5) / (N_BINS - 1) as f64;
        if (30.0..=250.0).contains(&freq) {
            low_lo = low_lo.min(k);
            low_hi = low_hi.max(k + 1);
        }
        if (30.0..=10_000.0).contains(&freq) {
            all_lo = all_lo.min(k);
            all_hi = all_hi.max(k + 1);
        }
    }
    if low_lo >= low_hi || all_lo >= all_hi {
        return (0.0, 0.0);
    }
    let inv_low = 1.0 / (low_hi - low_lo) as f64;
    let inv_all = 1.0 / (all_hi - all_lo) as f64;

    let mut flux_low = vec![0.0f64; n_beats * N_FLUX];
    let mut flux_all = vec![0.0f64; n_beats * N_FLUX];
    let mut prev_logm = [0.0f32; N_BINS];
    let mut logm_a = [0.0f32; N_BINS];
    let mut logm_b = [0.0f32; N_BINS];

    #[inline]
    fn band_pos_flux(cur: &[f32], prev: &[f32]) -> f64 {
        let mut s = 0.0f64;
        for (&c, &p) in cur.iter().zip(prev.iter()) {
            let d = c - p;
            if d > 0.0 {
                s += f64::from(d);
            }
        }
        s
    }

    for (bi, &bt) in b.iter().enumerate() {
        let center_base = ((bt - FLUX_ATTACK_SHIFT_SEC) * sr).round_ties_even() as isize;
        let row_off = bi * N_FLUX;
        // Pack two consecutive offset frames (2*p, 2*p+1) into each 512-pt complex FFT.
        for p in 0..(N_OFFS / 2) {
            let oi_a = 2 * p;
            let oi_b = oi_a + 1;
            let off_a = oi_a as isize - (HW_FRAMES as isize + 1);
            let off_b = off_a + 1;
            let start_a = (center_base + off_a * HOP as isize - (N_FFT / 2) as isize) as usize;
            let start_b = (center_base + off_b * HOP as isize - (N_FFT / 2) as isize) as usize;
            let sa = &y[start_a..start_a + N_FFT];
            let sb = &y[start_b..start_b + N_FFT];
            for n in 0..N_FFT {
                let w = win[n];
                buf[n] = Complex::new(sa[n] * w, sb[n] * w);
            }
            plan.fft.process_with_scratch(&mut buf, &mut scratch);

            logm_a[0] = (200.0f32 * buf[0].re.abs()).ln_1p();
            logm_b[0] = (200.0f32 * buf[0].im.abs()).ln_1p();
            logm_a[N_FFT / 2] = (200.0f32 * buf[N_FFT / 2].re.abs()).ln_1p();
            logm_b[N_FFT / 2] = (200.0f32 * buf[N_FFT / 2].im.abs()).ln_1p();
            let fwd = &buf[1..N_FFT / 2];
            let rev = &buf[N_FFT / 2 + 1..N_FFT];
            let da = &mut logm_a[1..N_FFT / 2];
            let db = &mut logm_b[1..N_FFT / 2];
            for ((&a, &b_c), (oa, ob)) in fwd.iter().zip(rev.iter().rev()).zip(da.iter_mut().zip(db.iter_mut())) {
                let xa_re = a.re + b_c.re;
                let xa_im = a.im - b_c.im;
                let xb_re = a.im + b_c.im;
                let xb_im = b_c.re - a.re;
                *oa = (100.0f32 * (xa_re * xa_re + xa_im * xa_im).sqrt()).ln_1p();
                *ob = (100.0f32 * (xb_re * xb_re + xb_im * xb_im).sqrt()).ln_1p();
            }

            if oi_a > 0 {
                flux_low[row_off + (oi_a - 1)] = band_pos_flux(&logm_a[low_lo..low_hi], &prev_logm[low_lo..low_hi]) * inv_low;
                flux_all[row_off + (oi_a - 1)] = band_pos_flux(&logm_a[all_lo..all_hi], &prev_logm[all_lo..all_hi]) * inv_all;
            }
            flux_low[row_off + (oi_b - 1)] = band_pos_flux(&logm_b[low_lo..low_hi], &logm_a[low_lo..low_hi]) * inv_low;
            flux_all[row_off + (oi_b - 1)] = band_pos_flux(&logm_b[all_lo..all_hi], &logm_a[all_lo..all_hi]) * inv_all;
            prev_logm.copy_from_slice(&logm_b);
        }
    }

    let s_low = percentile(&flux_low, 95.0) + 1e-6;
    let s_all = percentile(&flux_all, 95.0) + 1e-6;
    let inv_s_low = 0.65 / s_low;
    let inv_s_all = 0.35 / s_all;

    let mut prof = [0.0f64; N_FLUX];
    let mut col = vec![0.0f64; n_beats];
    for t in 0..N_FLUX {
        for bi in 0..n_beats {
            let idx = bi * N_FLUX + t;
            col[bi] = flux_low[idx] * inv_s_low + flux_all[idx] * inv_s_all;
        }
        prof[t] = median_mut(&mut col);
    }

    let med_bg = median(&prof);
    let mut pk = 0usize;
    let mut pk_val = f64::NEG_INFINITY;
    for (i, &v) in prof.iter().enumerate() {
        if v > pk_val {
            pk_val = v;
            pk = i;
        }
    }
    let snr = pk_val / (med_bg + 1e-9);

    let d = if pk > 0 && pk + 1 < N_FLUX {
        let denom = prof[pk - 1] - 2.0 * prof[pk] + prof[pk + 1];
        if denom.abs() > 1e-12 {
            (0.5 * (prof[pk - 1] - prof[pk + 1]) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let offset_sec = ((pk as f64 - HW_FRAMES as f64) + d) * dt;
    (offset_sec, snr)
}

/// Sample local max of a 1D 50-fps array within `±radius` frames of each timestamp.
pub(crate) fn sample_local_max(arr: &[f64], times: &[f64], fps: f64, radius: isize) -> Vec<f64> {
    let n = arr.len() as isize;
    let mut out = vec![0.0f64; times.len()];
    if n == 0 || times.is_empty() {
        return out;
    }
    for (idx, &t) in times.iter().enumerate() {
        let f = (t * fps).round_ties_even() as isize;
        if f >= -radius && f < n + radius {
            let lo = (f - radius).max(0) as usize;
            let hi = (f + radius + 1).min(n) as usize;
            if lo < hi {
                let mut mx = f64::NEG_INFINITY;
                for &v in &arr[lo..hi] {
                    if v > mx {
                        mx = v;
                    }
                }
                out[idx] = mx;
            }
        }
    }
    out
}

fn sample_local_max_f32(arr: &[f32], times: &[f64], fps: f64, radius: isize) -> Vec<f64> {
    let n = arr.len() as isize;
    let mut out = vec![0.0f64; times.len()];
    if n == 0 || times.is_empty() {
        return out;
    }
    for (idx, &t) in times.iter().enumerate() {
        let f = (t * fps).round_ties_even() as isize;
        if f >= -radius && f < n + radius {
            let lo = (f - radius).max(0) as usize;
            let hi = (f + radius + 1).min(n) as usize;
            if lo < hi {
                let mut mx = f64::NEG_INFINITY;
                for &v in &arr[lo..hi] {
                    let vf = f64::from(v);
                    if vf > mx {
                        mx = vf;
                    }
                }
                out[idx] = mx;
            }
        }
    }
    out
}

/// Global consensus phase anchor (immune to breakdowns at song midpoint).
fn circular_phase_anchor(beats: &[f64], period: f64, weights: &[f64]) -> f64 {
    let mut c = 0.0f64;
    let mut s = 0.0f64;
    let scale = 2.0 * PI / period;
    for (&b, &w_raw) in beats.iter().zip(weights.iter()) {
        let w = w_raw.max(1e-6);
        let ang = scale * b;
        c += w * ang.cos();
        s += w * ang.sin();
    }
    let phase_sec = (s.atan2(c) / (2.0 * PI)) * period;
    let mid_t = median(beats);
    let k_shift = ((mid_t - phase_sec) / period).round_ties_even();
    phase_sec + k_shift * period
}

/// Closed-form 2-parameter OLS fit `y ≈ t_mid + n * T_fit`.
fn ols_line(ns: &[f64], ys: &[f64]) -> Option<(f64, f64)> {
    let m = ns.len();
    if m < 2 {
        return None;
    }
    let mf = m as f64;
    let mean_x = ns.iter().sum::<f64>() / mf;
    let mean_y = ys.iter().sum::<f64>() / mf;
    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    for (&x, &y) in ns.iter().zip(ys.iter()) {
        let dx = x - mean_x;
        sxx += dx * dx;
        sxy += dx * (y - mean_y);
    }
    if sxx <= 1e-12 {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;
    Some((intercept, slope))
}

struct LinearFit {
    t_mid: f64,
    t_fit: f64,
    bpm: f64,
    inlier_rms_ms: f64,
    inlier_span_beats: f64,
    wrapped_rms_ms: f64,
    p90_wrapped_ms: f64,
    ptp12_ms: f64,
    ptp24_ms: f64,
    inlier_25_frac: f64,
    inlier_45_frac: f64,
    ibi_within_4pct: f64,
    frac_half_ibis: f64,
    inlier_beats: Vec<f64>,
    inlier_ns: Vec<f64>,
}

fn fit_two_pass_linear(
    beats: &[f64],
    weights: Option<&[f64]>,
    t_init_override: Option<f64>,
) -> Option<LinearFit> {
    if beats.len() < 6 {
        return None;
    }

    let (fit_b, fit_w): (Vec<f64>, Vec<f64>) = if let Some(w) = weights {
        let c55 = w.iter().filter(|&&v| v >= 0.55).count();
        let c40 = w.iter().filter(|&&v| v >= 0.40).count();
        if c55 >= 12 {
            beats.iter().zip(w.iter()).filter(|&(_, &wi)| wi >= 0.55).map(|(&bi, &wi)| (bi, wi)).unzip()
        } else if c40 >= 12 {
            beats.iter().zip(w.iter()).filter(|&(_, &wi)| wi >= 0.40).map(|(&bi, &wi)| (bi, wi)).unzip()
        } else {
            (beats.to_vec(), vec![1.0; beats.len()])
        }
    } else {
        (beats.to_vec(), vec![1.0; beats.len()])
    };

    let valid_ibis: Vec<f64> = fit_b
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| (0.20..=2.00).contains(&d))
        .collect();
    if valid_ibis.len() < 4 {
        return None;
    }

    let t_init = if let Some(ov) = t_init_override {
        ov
    } else {
        let t_med = median(&valid_ibis);
        let inlier_ibis: Vec<f64> = valid_ibis
            .iter()
            .copied()
            .filter(|&d| (d - t_med).abs() <= 0.08 * t_med)
            .collect();
        let mut ti = if inlier_ibis.len() >= 4 {
            inlier_ibis.iter().sum::<f64>() / inlier_ibis.len() as f64
        } else {
            t_med
        };
        if fit_b.len() >= 16 {
            let stride = 16usize.min(fit_b.len() / 3);
            let good_spans: Vec<f64> = (0..fit_b.len() - stride)
                .map(|i| (fit_b[i + stride] - fit_b[i]) / stride as f64)
                .filter(|&sp| (sp - ti).abs() <= 0.04 * ti)
                .collect();
            if good_spans.len() >= 4 {
                ti = median(&good_spans);
            }
        }
        ti
    };

    let b_ref = circular_phase_anchor(&fit_b, t_init, &fit_w);

    // Pass 1
    let ns1: Vec<f64> = fit_b.iter().map(|&b| ((b - b_ref) / t_init).round_ties_even()).collect();
    let inl1: Vec<usize> = (0..fit_b.len())
        .filter(|&i| (fit_b[i] - (b_ref + ns1[i] * t_init)).abs() <= 0.15 * t_init)
        .collect();
    let use1: Vec<usize> = if inl1.len() >= 4 { inl1 } else { (0..fit_b.len()).collect() };
    let x1: Vec<f64> = use1.iter().map(|&i| ns1[i]).collect();
    let y1: Vec<f64> = use1.iter().map(|&i| fit_b[i]).collect();
    let (mut t_mid, mut t_fit) = ols_line(&x1, &y1)?;
    if t_fit <= 0.15 || t_fit >= 2.2 {
        return None;
    }

    // Pass 2
    let ns2: Vec<f64> = fit_b.iter().map(|&b| ((b - t_mid) / t_fit).round_ties_even()).collect();
    let inl2: Vec<usize> = (0..fit_b.len())
        .filter(|&i| (fit_b[i] - (t_mid + ns2[i] * t_fit)).abs() <= 0.15 * t_fit)
        .collect();

    let (inlier_rms_ms, inlier_span_beats, inlier_beats, inlier_ns) = if inl2.len() >= 4 {
        let x2: Vec<f64> = inl2.iter().map(|&i| ns2[i]).collect();
        let y2: Vec<f64> = inl2.iter().map(|&i| fit_b[i]).collect();
        let (tm, tf) = ols_line(&x2, &y2)?;
        t_mid = tm;
        t_fit = tf;
        if t_fit <= 0.15 || t_fit >= 2.2 {
            return None;
        }
        let mse = x2
            .iter()
            .zip(y2.iter())
            .map(|(&n, &b)| {
                let r = b - (t_mid + n * t_fit);
                r * r
            })
            .sum::<f64>()
            / x2.len() as f64;
        let n_min = x2.iter().copied().fold(f64::INFINITY, f64::min);
        let n_max = x2.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (mse.sqrt() * 1000.0, n_max - n_min, y2, x2)
    } else {
        let mse = ns2
            .iter()
            .zip(fit_b.iter())
            .map(|(&n, &b)| {
                let r = b - (t_mid + n * t_fit);
                r * r
            })
            .sum::<f64>()
            / fit_b.len() as f64;
        let n_min = ns2.iter().copied().fold(f64::INFINITY, f64::min);
        let n_max = ns2.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (mse.sqrt() * 1000.0, n_max - n_min, fit_b.clone(), ns2)
    };

    // Robust full-track coherent-drift diagnostics evaluated on confident beats
    let signed_wrapped_ms: Vec<f64> = fit_b
        .iter()
        .map(|&b| wrap_signed(b - t_mid, t_fit) * 1000.0)
        .collect();
    let abs_wrapped_ms: Vec<f64> = signed_wrapped_ms.iter().map(|v| v.abs()).collect();
    let wrapped_rms_ms =
        (abs_wrapped_ms.iter().map(|v| v * v).sum::<f64>() / abs_wrapped_ms.len() as f64).sqrt();
    let p90_wrapped_ms = percentile(&abs_wrapped_ms, 90.0);
    let inlier_25_frac =
        abs_wrapped_ms.iter().filter(|&&v| v <= 25.0).count() as f64 / abs_wrapped_ms.len() as f64;
    let inlier_45_frac =
        abs_wrapped_ms.iter().filter(|&&v| v <= 45.0).count() as f64 / abs_wrapped_ms.len() as f64;
    let ibi_within_4pct = valid_ibis
        .iter()
        .filter(|&&d| (d - t_fit).abs() <= 0.04 * t_fit)
        .count() as f64
        / valid_ibis.len() as f64;
    let frac_half_ibis = valid_ibis
        .iter()
        .filter(|&&d| (d - 0.5 * t_fit).abs() <= 0.08 * (0.5 * t_fit))
        .count() as f64
        / valid_ibis.len() as f64;

    let (ptp12_ms, ptp24_ms) = if signed_wrapped_ms.len() >= 24 {
        let rmed12 = median_filter_nearest(&signed_wrapped_ms, 12);
        let p12 = percentile(&rmed12, 97.0) - percentile(&rmed12, 3.0);
        let rmed24 = median_filter_nearest(&signed_wrapped_ms, 24);
        let p24 = percentile(&rmed24, 95.0) - percentile(&rmed24, 5.0);
        (p12, p24)
    } else {
        (0.0, 0.0)
    };

    Some(LinearFit {
        t_mid,
        t_fit,
        bpm: 60.0 / t_fit,
        inlier_rms_ms,
        inlier_span_beats,
        wrapped_rms_ms,
        p90_wrapped_ms,
        ptp12_ms,
        ptp24_ms,
        inlier_25_frac,
        inlier_45_frac,
        ibi_within_4pct,
        frac_half_ibis,
        inlier_beats,
        inlier_ns,
    })
}

fn maybe_snap_half_bpm(fit: &LinearFit, cfg: &BeatGridConfig) -> (f64, f64, f64, bool) {
    let bpm_raw = fit.bpm;
    let t_raw = fit.t_fit;
    let t_mid = fit.t_mid;
    if !cfg.snap_half_bpm {
        return (bpm_raw, t_raw, t_mid, false);
    }

    let bpm_cand = (bpm_raw * 2.0).round_ties_even() / 2.0;
    if (bpm_raw - bpm_cand).abs() > cfg.snap_bpm_tol || bpm_cand <= 0.0 {
        return (bpm_raw, t_raw, t_mid, false);
    }

    let t_cand = 60.0 / bpm_cand;
    let diffs: Vec<f64> = fit
        .inlier_beats
        .iter()
        .zip(fit.inlier_ns.iter())
        .map(|(&b, &n)| b - n * t_cand)
        .collect();
    let t_mid_cand = median(&diffs);
    let mse = fit
        .inlier_beats
        .iter()
        .zip(fit.inlier_ns.iter())
        .map(|(&b, &n)| {
            let r = b - (t_mid_cand + n * t_cand);
            r * r
        })
        .sum::<f64>()
        / fit.inlier_beats.len() as f64;
    let rms_cand_ms = mse.sqrt() * 1000.0;
    let endpoint_drift_ms = (t_cand - t_raw).abs() * (0.5 * fit.inlier_span_beats) * 1000.0;

    if rms_cand_ms <= fit.inlier_rms_ms + cfg.snap_max_rms_degrade_ms
        && endpoint_drift_ms <= cfg.snap_max_endpoint_drift_ms
    {
        (bpm_cand, t_cand, t_mid_cand, true)
    } else {
        (bpm_raw, t_raw, t_mid, false)
    }
}

/// Full-song 3-scale (`L=8, 16, 32` beat) Foote checkerboard novelty Bar-1 (`S0` vs `S2`) score.
///
/// Uses the exact rank-1 algebraic identity for the Gaussian checkerboard kernel:
/// `K[r, c] = h[r] * h[c]` where `h[r] = +g[r]` (`r < L`) and `h[r] = -g[r]` (`r >= L`), so
/// `sum_{r,c} K[r,c] * (X[k-L+r] · X[k-L+c]) = || sum_r h[r] * X[k-L+r] ||_2^2`.
/// This eliminates both the `O(N_b^2)` self-similarity matrix and the 10 MB cumulative-sum buffer
/// while producing mathematically identical results (~30-40x faster).
pub fn compute_macro_structural_bar1_score(
    spect: &[f32],
    grid_times: &[f64],
    slots: &[usize],
    t_beat: f64,
    fps: f64,
) -> (f64, f64, f64, f64) {
    let n_f = spect.len() / N_MELS;
    let n_b = grid_times.len();
    if n_f < 64 || n_b < 24 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    // Directly average beat-aligned log-mel frames and L2-normalize (avoids 10 MB csum table).
    let mut xn = vec![0.0f64; n_b * N_MELS];
    for k in 0..n_b {
        let f0 = ((grid_times[k] * fps).round_ties_even() as isize).clamp(0, (n_f - 1) as isize) as usize;
        let f1 = (((grid_times[k] + t_beat) * fps).round_ties_even() as isize).clamp(1, n_f as isize) as usize;
        let dst = &mut xn[k * N_MELS..(k + 1) * N_MELS];
        if f1 > f0 {
            let inv_cnt = 1.0 / (f1 - f0) as f64;
            for f in f0..f1 {
                let src = &spect[f * N_MELS..(f + 1) * N_MELS];
                for m in 0..N_MELS {
                    dst[m] += f64::from(src[m]);
                }
            }
            let mut norm2 = 0.0f64;
            for v in dst.iter_mut() {
                *v *= inv_cnt;
                norm2 += *v * *v;
            }
            let inv_norm = 1.0 / (norm2.sqrt() + 1e-8);
            for v in dst.iter_mut() {
                *v *= inv_norm;
            }
        }
    }

    let foote_nov = |l: usize| -> Vec<f64> {
        let mut nov = vec![0.0f64; n_b];
        if n_b < 2 * l + 2 {
            return nov;
        }
        let sz = 2 * l;
        let half_l = 0.5 * l as f64;
        let inv_2sig2 = -0.5 / (half_l * half_l);
        let h: Vec<f64> = (0..sz)
            .map(|i| {
                let d = (i as isize - l as isize) as f64 + 0.5;
                let g = (inv_2sig2 * d * d).exp();
                if i < l { g } else { -g }
            })
            .collect();
        let mut acc = [0.0f64; N_MELS];
        for k in l..(n_b - l) {
            acc.fill(0.0);
            let base_k = k - l;
            for r in 0..sz {
                let hr = h[r];
                let row = &xn[(base_k + r) * N_MELS..(base_k + r + 1) * N_MELS];
                for m in 0..N_MELS {
                    acc[m] += hr * row[m];
                }
            }
            let mut norm2 = 0.0f64;
            for &v in &acc {
                norm2 += v * v;
            }
            nov[k] = norm2;
        }
        nov
    };

    let peak_ratio = |nov: &[f64], top_k: usize, min_dist: usize| -> f64 {
        let mut cand: Vec<(f64, usize)> = Vec::new();
        for k in 2..n_b.saturating_sub(2) {
            if nov[k] > nov[k - 1] && nov[k] >= nov[k + 1] && nov[k] > 0.0 {
                cand.push((nov[k], k));
            }
        }
        // Sort descending by (val, k) matching Python tuple sort(reverse=True)
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let mut picked: Vec<(f64, usize)> = Vec::with_capacity(top_k);
        for (val, k) in cand {
            if picked.iter().all(|&(_, pk)| k.abs_diff(pk) >= min_dist) {
                picked.push((val, k));
                if picked.len() >= top_k {
                    break;
                }
            }
        }
        let mut s0 = 0.0f64;
        let mut s2 = 0.0f64;
        for (v, k) in picked {
            if slots[k] == 0 {
                s0 += v;
            } else if slots[k] == 2 {
                s2 += v;
            }
        }
        let tot = s0 + s2;
        if tot > 1e-9 { (s0 - s2) / tot } else { 0.0 }
    };

    let r8 = peak_ratio(&foote_nov(8), 10, 6);
    let r16 = peak_ratio(&foote_nov(16), 8, 8);
    let r32 = peak_ratio(&foote_nov(32), 5, 12);
    let c3 = 0.25 * r8 + 0.45 * r16 + 0.30 * r32;
    (
        round_n(c3, 10_000.0),
        round_n(r8, 10_000.0),
        round_n(r16, 10_000.0),
        round_n(r32, 10_000.0),
    )
}

/// Fast (<1 ms) beat-phase triple-vs-duple flux detector on the 50 fps log-mel spectrogram (flags 6/8 & 12/8).
pub fn compute_triple_subdivision_metrics(
    spect: &[f32],
    beat_times: &[f64],
    fps: f64,
) -> (f64, f64) {
    let n_f = spect.len() / N_MELS;
    if beat_times.len() < 8 || n_f < 100 {
        return (0.0, 0.0);
    }

    let inv_mels = 1.0 / N_MELS as f64;
    let mut flux = vec![0.0f64; n_f - 1];
    let (rows, _) = spect.as_chunks::<N_MELS>();
    for f in 0..n_f - 1 {
        let a = &rows[f];
        let b = &rows[f + 1];
        let mut sum = 0.0f32;
        for m in 0..N_MELS {
            sum += (b[m] - a[m]).max(0.0);
        }
        flux[f] = f64::from(sum) * inv_mels;
    }

    let mut b_int = Vec::new();
    let mut t_loc = Vec::new();
    for i in 2..beat_times.len() - 2 {
        let dt = beat_times[i + 1] - beat_times[i];
        if dt > 0.15 && dt < 2.5 {
            b_int.push(beat_times[i]);
            t_loc.push(dt);
        }
    }
    if b_int.len() < 4 {
        return (0.0, 0.0);
    }

    let flen = flux.len() as isize;
    let sample_frac = |fracs: &[f64]| -> f64 {
        let mut vals = Vec::new();
        for &frac in fracs {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for (&bi, &tl) in b_int.iter().zip(t_loc.iter()) {
                let idx = ((bi + frac * tl) * fps).round_ties_even() as isize;
                if idx >= 1 && idx < flen - 1 {
                    let u = idx as usize;
                    let loc = flux[u].max(flux[u - 1].max(flux[u + 1]));
                    sum += loc;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                vals.push(sum / cnt as f64);
            }
        }
        if vals.is_empty() { 0.0 } else { vals.iter().sum::<f64>() / vals.len() as f64 }
    };

    let sub2 = sample_frac(&[0.5]);
    let sub3 = sample_frac(&[1.0 / 3.0, 2.0 / 3.0]);

    const N_BINS: usize = 24;
    let mut hist = [0.0f64; N_BINS];
    for bi in 0..N_BINS {
        let frac = bi as f64 / N_BINS as f64;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for (&b0, &tl) in b_int.iter().zip(t_loc.iter()) {
            let idx = ((b0 + frac * tl) * fps).round_ties_even() as isize;
            if idx >= 0 && idx < flen {
                sum += flux[idx as usize];
                cnt += 1;
            }
        }
        if cnt > 0 {
            hist[bi] = sum / cnt as f64;
        }
    }
    let h_mean = hist.iter().sum::<f64>() / N_BINS as f64;
    let dft_mag = |k: usize| -> f64 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (n, &v) in hist.iter().enumerate() {
            let ang = -2.0 * PI * (k * n) as f64 / N_BINS as f64;
            let x = v - h_mean;
            re += x * ang.cos();
            im += x * ang.sin();
        }
        (re * re + im * im).sqrt()
    };
    let h2 = dft_mag(2);
    let h3 = dft_mag(3);
    let h4 = dft_mag(4);

    let triple_vs_duple = round_n(sub3 / sub2.max(1e-6), 1000.0);
    let harm3_vs_24 = round_n(h3 / (h2 + h4).max(1e-6), 1000.0);
    (triple_vs_duple, harm3_vs_24)
}

/// 4-state Viterbi + two-sided certainty validation to find Bar-1 phase(s) for steady linear tracks.
fn detect_linear_bar_phases(
    t_mid: f64,
    t_fit: f64,
    beat_prob: &[f64],
    db_prob: &[f64],
    cfg: &BeatGridConfig,
    db_logits: &[f32],
) -> Vec<(i64, usize)> {
    let n_frames = db_prob.len();
    let fps = cfg.fps;
    let k_lo = ((0.0 - t_mid) / t_fit).ceil() as i64;
    let k_hi = (((n_frames.saturating_sub(1)) as f64 / fps - t_mid) / t_fit).floor() as i64;
    if k_hi < k_lo || (k_hi - k_lo + 1) < 4 {
        return vec![(0, 0)];
    }

    let n_k = (k_hi - k_lo + 1) as usize;
    let ks: Vec<i64> = (k_lo..=k_hi).collect();
    let grid_times: Vec<f64> = ks.iter().map(|&k| t_mid + k as f64 * t_fit).collect();
    let b_w = sample_local_max(beat_prob, &grid_times, fps, 2);
    let p_db = sample_local_max(db_prob, &grid_times, fps, 2);

    let active: Vec<bool> = b_w.iter().map(|&v| v >= 0.30).collect();
    let mut w: Vec<f64> = b_w.iter().zip(active.iter()).map(|(&v, &a)| if a { v } else { 0.0 }).collect();
    if w.iter().sum::<f64>() < 1.0 {
        w.fill(1.0);
    }

    let k_mod: Vec<usize> = ks.iter().map(|&k| k.rem_euclid(4) as usize).collect();
    let mut emit = vec![[0.0f64; 4]; n_k];

    if cfg.bar_flip_use_logits {
        let d_l = if db_logits.len() == n_frames {
            sample_local_max_f32(db_logits, &grid_times, fps, 2)
        } else {
            p_db.iter()
                .map(|&p| {
                    let ps = p.clamp(1e-4, 1.0 - 1e-4);
                    (ps / (1.0 - ps)).ln()
                })
                .collect()
        };
        for i in 0..n_k {
            let dl_cal = (d_l[i] - cfg.bar_flip_logit_bias)
                .clamp(-cfg.bar_flip_logit_clip, cfg.bar_flip_logit_clip);
            emit[i][k_mod[i]] = w[i] * dl_cal;
        }
    } else {
        for i in 0..n_k {
            let pc = p_db[i].clamp(0.03, 0.97);
            let lp = pc.ln();
            let lq = (1.0 - pc).ln();
            for s in 0..4 {
                emit[i][s] = w[i] * if k_mod[i] == s { lp } else { lq };
            }
        }
    }

    // Global single-phase winner uses standard clipped log-likelihood parity
    let mut global_ll = [0.0f64; 4];
    let mut global_scores = [0.0f64; 4];
    for i in 0..n_k {
        let pc = p_db[i].clamp(0.03, 0.97);
        let lp = pc.ln();
        let lq = (1.0 - pc).ln();
        for s in 0..4 {
            global_ll[s] += w[i] * if k_mod[i] == s { lp } else { lq };
            global_scores[s] += emit[i][s];
        }
    }
    let mut best_global_phase = 0usize;
    for s in 1..4 {
        if global_ll[s] > global_ll[best_global_phase] {
            best_global_phase = s;
        }
    }
    let k0_global = k_lo + (best_global_phase as i64 - k_lo.rem_euclid(4)).rem_euclid(4);

    if !cfg.enable_bar_flip || n_k < cfg.bar_flip_min_bars * 8 {
        return vec![(k0_global, best_global_phase)];
    }

    let mut dp = vec![[0.0f64; 4]; n_k];
    let mut back = vec![[0usize; 4]; n_k];
    dp[0] = emit[0];
    let pen = cfg.bar_flip_penalty;

    for i in 1..n_k {
        let prev = dp[i - 1];
        let mut best_any = 0usize;
        for s in 1..4 {
            if prev[s] > prev[best_any] {
                best_any = s;
            }
        }
        let best_any_val = prev[best_any] - pen;
        for s in 0..4 {
            if prev[s] >= best_any_val {
                dp[i][s] = prev[s] + emit[i][s];
                back[i][s] = s;
            } else {
                dp[i][s] = best_any_val + emit[i][s];
                back[i][s] = best_any;
            }
        }
    }

    let mut states = vec![0usize; n_k];
    let mut best_last = 0usize;
    for s in 1..4 {
        if dp[n_k - 1][s] > dp[n_k - 1][best_last] {
            best_last = s;
        }
    }
    states[n_k - 1] = best_last;
    for i in (0..n_k - 1).rev() {
        states[i] = back[i + 1][states[i + 1]];
    }

    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut cur_s = states[0];
    let mut run_start = 0usize;
    for i in 1..n_k {
        if states[i] != cur_s {
            runs.push((run_start, i, cur_s));
            run_start = i;
            cur_s = states[i];
        }
    }
    runs.push((run_start, n_k, cur_s));

    if runs.len() == 1 {
        return vec![(k0_global, best_global_phase)];
    }

    let emit_sum = |s_i: usize, e_i: usize, ph: usize| -> f64 {
        emit[s_i..e_i].iter().map(|row| row[ph]).sum()
    };

    let seg_certainty = |s_i: usize, e_i: usize, ph: usize| -> (f64, f64) {
        let mut sums = [0.0f64; 4];
        let mut cnts = [0usize; 4];
        for i in s_i..e_i {
            if active[i] {
                let s = k_mod[i];
                sums[s] += p_db[i];
                cnts[s] += 1;
            }
        }
        let ph_means: [f64; 4] = std::array::from_fn(|s| if cnts[s] > 0 { sums[s] / cnts[s] as f64 } else { 0.0 });
        let win_p = ph_means[ph];
        let runner = (0..4).filter(|&s| s != ph).map(|s| ph_means[s]).fold(0.0f64, f64::max);
        let margin_p = win_p - runner;

        if cfg.bar_flip_fix_intro_dilution && (e_i - s_i) >= 8 {
            let bar_max = maximum_filter1d_nearest(&p_db[s_i..e_i], 5);
            let mut c_sums = [0.0f64; 4];
            let mut c_cnts = [0usize; 4];
            let mut total_core = 0usize;
            for j in 0..(e_i - s_i) {
                let i = s_i + j;
                if active[i] && bar_max[j] >= 0.45 {
                    let s = k_mod[i];
                    c_sums[s] += p_db[i];
                    c_cnts[s] += 1;
                    total_core += 1;
                }
            }
            if total_core >= cfg.bar_flip_min_bars * 4 {
                let c_means: [f64; 4] =
                    std::array::from_fn(|s| if c_cnts[s] > 0 { c_sums[s] / c_cnts[s] as f64 } else { 0.0 });
                let c_win = c_means[ph];
                let c_mar = c_win - (0..4).filter(|&s| s != ph).map(|s| c_means[s]).fold(0.0f64, f64::max);
                if c_win > win_p && c_mar > margin_p {
                    return (c_win, c_mar);
                }
            }
        }
        (win_p, margin_p)
    };

    let coalesce = |rlist: Vec<(usize, usize, usize)>| -> Vec<(usize, usize, usize)> {
        let mut merged = vec![rlist[0]];
        for r in rlist.into_iter().skip(1) {
            if r.2 == merged.last().unwrap().2 {
                merged.last_mut().unwrap().1 = r.1;
            } else {
                merged.push(r);
            }
        }
        merged
    };

    let min_active_beats = cfg.bar_flip_min_bars * 4;
    let mut changed = true;
    while changed && runs.len() > 1 {
        changed = false;
        // 1. Prune short or low-certainty runs
        for r_idx in 0..runs.len() {
            let (s_i, e_i, ph) = runs[r_idx];
            let n_act = active[s_i..e_i].iter().filter(|&&a| a).count();
            let (win_p, margin_p) = seg_certainty(s_i, e_i, ph);
            if n_act < min_active_beats || win_p < cfg.bar_flip_min_prob || margin_p < cfg.bar_flip_min_margin {
                let mut best_nb = 0usize;
                let mut best_sc = f64::NEG_INFINITY;
                if r_idx > 0 {
                    let sc = emit_sum(s_i, e_i, runs[r_idx - 1].2);
                    if sc > best_sc {
                        best_sc = sc;
                        best_nb = r_idx - 1;
                    }
                }
                if r_idx + 1 < runs.len() {
                    let sc = emit_sum(s_i, e_i, runs[r_idx + 1].2);
                    if sc > best_sc {
                        best_nb = r_idx + 1;
                    }
                }
                if best_nb < r_idx {
                    runs[best_nb].1 = e_i;
                } else {
                    runs[best_nb].0 = s_i;
                }
                runs.remove(r_idx);
                runs = coalesce(runs);
                changed = true;
                break;
            }
        }
        if changed {
            continue;
        }

        // 2. Check each remaining boundary's net log-likelihood gain
        if runs.len() > 1 {
            let mut worst_gain = f64::INFINITY;
            let mut worst_b = 0usize;
            for b_idx in 0..runs.len() - 1 {
                let (s1, e1, ph1) = runs[b_idx];
                let (s2, e2, ph2) = runs[b_idx + 1];
                let score_split = emit_sum(s1, e1, ph1) + emit_sum(s2, e2, ph2);
                let score_keep1 = emit_sum(s1, e2, ph1);
                let score_keep2 = emit_sum(s1, e2, ph2);
                let gain = score_split - score_keep1.max(score_keep2);
                if gain < worst_gain {
                    worst_gain = gain;
                    worst_b = b_idx;
                }
            }
            if worst_gain < cfg.bar_flip_min_gain {
                let (s1, _, ph1) = runs[worst_b];
                let (_, e2, ph2) = runs[worst_b + 1];
                if emit_sum(s1, e2, ph1) >= emit_sum(s1, e2, ph2) {
                    runs[worst_b].1 = e2;
                    runs.remove(worst_b + 1);
                } else {
                    runs[worst_b + 1].0 = s1;
                    runs.remove(worst_b);
                }
                runs = coalesce(runs);
                changed = true;
            }
        }
    }

    if runs.len() == 1 {
        return vec![(k0_global, best_global_phase)];
    }

    let total_split_ll: f64 = runs.iter().map(|&(s_i, e_i, ph)| emit_sum(s_i, e_i, ph)).sum();
    let max_global_sc = global_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if total_split_ll - max_global_sc < cfg.bar_flip_min_gain * (runs.len() - 1) as f64 {
        return vec![(k0_global, best_global_phase)];
    }

    let mut anchors = Vec::with_capacity(runs.len());
    let p0 = runs[0].2;
    let k0 = k_lo + (p0 as i64 - k_lo.rem_euclid(4)).rem_euclid(4);
    anchors.push((k0, p0));

    for b_idx in 1..runs.len() {
        let (prev_s, _, prev_ph) = runs[b_idx - 1];
        let (cur_s, cur_e, cur_ph) = runs[b_idx];
        let lo_s = (prev_s + 4).max(cur_s.saturating_sub(6));
        let hi_s = (cur_e - 1).min(cur_s + 6);
        let mut best_i = cur_s;
        let mut best_val = f64::NEG_INFINITY;
        for cand_i in lo_s..=hi_s {
            if ks[cand_i].rem_euclid(4) as usize != cur_ph {
                continue;
            }
            let val = emit_sum(lo_s, cand_i, prev_ph) + emit_sum(cand_i, hi_s + 1, cur_ph);
            if val > best_val {
                best_val = val;
                best_i = cand_i;
            }
        }
        while best_i + 1 < cur_e && ks[best_i].rem_euclid(4) as usize != cur_ph {
            best_i += 1;
        }
        let anchor_k = ks[best_i];
        if anchor_k > anchors.last().unwrap().0 {
            anchors.push((anchor_k, cur_ph));
        }
    }

    anchors
}

/// Repair double-triggers, isolated half-beat peaks (0.5x), and isolated missed beats (2x..6x).
fn clean_dynamic_beats(beats_in: &[f64], weights_in: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut beats = beats_in.to_vec();
    let mut beat_weights = weights_in.to_vec();
    if beats.len() < 8 {
        return (beats, beat_weights);
    }

    // 1. Greedy NMS double-peak guard (< 0.24s or < 0.45*T_med) keeping stronger beat
    let valid_ibis: Vec<f64> = beats
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| (0.24..=2.0).contains(&d))
        .collect();
    let t_glob = if valid_ibis.len() >= 4 { median(&valid_ibis) } else { 0.65 };
    let min_gap = 0.24f64.max(0.45 * t_glob);
    let mut keep = vec![0usize];
    for i in 1..beats.len() {
        let last = *keep.last().unwrap();
        if beats[i] - beats[last] < min_gap {
            if beat_weights[i] > beat_weights[last] {
                *keep.last_mut().unwrap() = i;
            }
        } else {
            keep.push(i);
        }
    }
    if keep.len() >= 6 && keep.len() < beats.len() {
        beats = keep.iter().map(|&i| beats[i]).collect();
        beat_weights = keep.iter().map(|&i| beat_weights[i]).collect();
    }

    // 2. Prune isolated double-time half-beat glitches (dt1 + dt2 ≈ T_loc)
    for _ in 0..2 {
        let n = beats.len();
        if n < 10 {
            break;
        }
        let ibis: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        let loc_t: Vec<f64> = median_filter_nearest(&ibis, 11.min(ibis.len()))
            .into_iter()
            .map(|v| v.clamp(0.28, 1.8))
            .collect();
        let mut drop = vec![false; n];
        let mut i = 0usize;
        while i + 2 < n {
            if drop[i] {
                i += 1;
                continue;
            }
            let dt1 = beats[i + 1] - beats[i];
            let dt2 = beats[i + 2] - beats[i + 1];
            let dt12 = dt1 + dt2;
            let t_ref = loc_t[i.min(loc_t.len() - 1)];
            if (dt12 - t_ref).abs() <= 0.14 * t_ref && dt1 >= 0.35 * dt12 && dt1 <= 0.65 * dt12 {
                drop[i + 1] = true;
                i += 2;
            } else {
                i += 1;
            }
        }
        let kept = drop.iter().filter(|&&d| !d).count();
        if kept < n && kept >= 6 {
            let mut nb = Vec::with_capacity(kept);
            let mut nw = Vec::with_capacity(kept);
            for idx in 0..n {
                if !drop[idx] {
                    nb.push(beats[idx]);
                    nw.push(beat_weights[idx]);
                }
            }
            beats = nb;
            beat_weights = nw;
        } else {
            break;
        }
    }

    // 3. Fill isolated missed beats (2x..6x gaps matching local rolling median IBI within ±14%)
    let n = beats.len();
    if n >= 8 {
        let ibis: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        let loc_t: Vec<f64> = median_filter_nearest(&ibis, 15.min(ibis.len()))
            .into_iter()
            .map(|v| v.clamp(0.25, 1.8))
            .collect();
        let mut out_b = Vec::with_capacity(n + 16);
        let mut out_w = Vec::with_capacity(n + 16);
        out_b.push(beats[0]);
        out_w.push(beat_weights[0]);
        for i in 0..n - 1 {
            let dt = beats[i + 1] - beats[i];
            let t_ref = loc_t[i];
            let ratio = dt / t_ref;
            let k_miss = ratio.round_ties_even() as i64;
            if (2..=6).contains(&k_miss) && (ratio - k_miss as f64).abs() <= 0.14 * k_miss as f64 {
                let step = dt / k_miss as f64;
                for m in 1..k_miss {
                    out_b.push(beats[i] + m as f64 * step);
                    out_w.push(0.50);
                }
            }
            out_b.push(beats[i + 1]);
            out_w.push(beat_weights[i + 1]);
        }
        beats = out_b;
        beat_weights = out_w;
    }

    (beats, beat_weights)
}

/// Solve the continuous piecewise-linear knot least-squares problem `min ||A x - y||_2`
/// where each observation lies on a single linear segment `[knot[m], knot[m+1]]`.
/// Because `A^T A` is symmetric positive-definite tridiagonal, the Thomas algorithm solves it in O(K).
fn solve_piecewise_linear_knots(
    sel_knot_idx: &[usize],
    beats: &[f64],
    inlier_mask: Option<&[bool]>,
) -> Option<Vec<f64>> {
    let k_cnt = sel_knot_idx.len();
    if k_cnt < 2 {
        return Some(sel_knot_idx.iter().map(|&k| beats[k]).collect());
    }
    let k_start = sel_knot_idx[0];
    let mut diag = vec![0.0f64; k_cnt];
    let mut off = vec![0.0f64; k_cnt - 1]; // symmetric off-diagonal between m and m+1
    let mut rhs = vec![0.0f64; k_cnt];

    for m in 0..k_cnt - 1 {
        let km = sel_knot_idx[m];
        let km1 = sel_knot_idx[m + 1];
        let span = (km1 - km) as f64;
        if span <= 0.0 {
            return None;
        }
        // Avoid double-counting shared interior knot km1 (assign km1 to next segment, or last segment includes end)
        let k_end_iter = if m + 1 == k_cnt - 1 { km1 } else { km1 - 1 };
        for k in km..=k_end_iter {
            if let Some(mask) = inlier_mask
                && !mask[k - k_start]
            {
                continue;
            }
            let u = (k - km) as f64 / span;
            let a0 = 1.0 - u;
            let a1 = u;
            let y = beats[k];
            diag[m] += a0 * a0;
            diag[m + 1] += a1 * a1;
            off[m] += a0 * a1;
            rhs[m] += a0 * y;
            rhs[m + 1] += a1 * y;
        }
    }

    // Thomas algorithm for symmetric tridiagonal system
    let mut c_prime = vec![0.0f64; k_cnt - 1];
    let mut d_prime = vec![0.0f64; k_cnt];

    if diag[0].abs() < 1e-12 {
        return None;
    }
    c_prime[0] = off[0] / diag[0];
    d_prime[0] = rhs[0] / diag[0];

    for i in 1..k_cnt {
        let prev_off = off[i - 1];
        let denom = diag[i] - prev_off * c_prime[i - 1];
        if denom.abs() < 1e-12 || !denom.is_finite() {
            return None;
        }
        if i + 1 < k_cnt {
            c_prime[i] = off[i] / denom;
        }
        d_prime[i] = (rhs[i] - prev_off * d_prime[i - 1]) / denom;
    }

    let mut x = vec![0.0f64; k_cnt];
    x[k_cnt - 1] = d_prime[k_cnt - 1];
    for i in (0..k_cnt - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// Fast O(1)-prefix-sum DP + continuous piecewise-linear Bar-1 spline for drifting tracks.
fn fit_dynamic_tempo_map(
    beats_in: &[f64],
    downbeats_in: &[f64],
    beat_weights_in: &[f64],
    cfg: &BeatGridConfig,
    db_prob: &[f64],
) -> (Vec<GridAnchor>, usize) {
    if beats_in.len() < 4 {
        let p0 = round_n(beats_in.first().copied().unwrap_or(0.0).max(0.0), 10_000.0);
        return (vec![GridAnchor { pos: p0, bpm: 100.0 }], 4);
    }

    // Trim leading/trailing low-confidence intro/outro blips
    let strong: Vec<usize> = beat_weights_in
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w >= 0.45).then_some(i))
        .collect();
    let (beats_trim, weights_trim, downbeats_trim): (Vec<f64>, Vec<f64>, Vec<f64>) = if strong.len() >= 8 {
        let lo_b = strong[0];
        let hi_b = *strong.last().unwrap() + 1;
        let bt = beats_in[lo_b..hi_b].to_vec();
        let wt = beat_weights_in[lo_b..hi_b].to_vec();
        let b0 = bt[0] - 0.03;
        let b1 = *bt.last().unwrap() + 0.03;
        let dt = downbeats_in.iter().copied().filter(|&d| d >= b0 && d <= b1).collect();
        (bt, wt, dt)
    } else {
        (beats_in.to_vec(), beat_weights_in.to_vec(), downbeats_in.to_vec())
    };

    let (beats, _beat_weights) = clean_dynamic_beats(&beats_trim, &weights_trim);
    let n_b = beats.len();
    let valid_ibis: Vec<f64> = beats
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| (0.24..=2.0).contains(&d))
        .collect();
    let t_med_ref = if valid_ibis.len() >= 4 { median(&valid_ibis) } else { 0.65 };

    let mut db_idx_list: Vec<usize> = Vec::new();
    if downbeats_trim.len() >= 2 {
        for &d in &downbeats_trim {
            let mut best_i = 0usize;
            let mut best_dist = f64::INFINITY;
            for (i, &b) in beats.iter().enumerate() {
                let dist = (b - d).abs();
                if dist < best_dist {
                    best_dist = dist;
                    best_i = i;
                }
            }
            if db_idx_list.is_empty() || best_i >= *db_idx_list.last().unwrap() + 2 {
                db_idx_list.push(best_i);
            }
        }
    }
    if db_idx_list.len() < 2 {
        db_idx_list = (0..n_b).step_by(4).collect();
    }

    // Detect dominant bar length (2, 3, 4, or 6 beats/bar)
    let mut bpb_dom = 4usize;
    if db_idx_list.len() >= 7 {
        let gaps: Vec<usize> = db_idx_list.windows(2).map(|w| w[1] - w[0]).collect();
        let ng = gaps.len() as f64;
        let f2 = gaps.iter().filter(|&&g| g == 2).count() as f64 / ng;
        let f3 = gaps.iter().filter(|&&g| g == 3).count() as f64 / ng;
        let f4 = gaps.iter().filter(|&&g| g == 4).count() as f64 / ng;
        let f6 = gaps.iter().filter(|&&g| g == 6).count() as f64 / ng;
        if f3 >= 0.60 && f3 > f4 {
            bpb_dom = 3;
        } else if f6 >= 0.60 && f6 > f4 {
            bpb_dom = 6;
        } else if f2 >= 0.50 && f2 > f4 {
            if !db_prob.is_empty() && db_idx_list.len() >= 8 {
                let times: Vec<f64> = db_idx_list.iter().map(|&i| beats[i] + cfg.model_offset_sec).collect();
                let scores = sample_local_max(db_prob, &times, cfg.fps, 2);
                let even_m = scores.iter().step_by(2).sum::<f64>() / scores.iter().step_by(2).count() as f64;
                let odd_m = scores.iter().skip(1).step_by(2).sum::<f64>()
                    / scores.iter().skip(1).step_by(2).count() as f64;
                if (even_m - odd_m).abs() >= 0.12 {
                    let start_p = if even_m >= odd_m { 0 } else { 1 };
                    db_idx_list = db_idx_list.into_iter().skip(start_p).step_by(2).collect();
                    bpb_dom = 4;
                } else {
                    bpb_dom = 2;
                }
            } else {
                bpb_dom = 2;
            }
        }
    }

    // Clean stray beat-3 false downbeats (2 + 2 = 4) when bpb_dom == 4
    if bpb_dom == 4 && db_idx_list.len() >= 5 {
        let mut cleaned = vec![db_idx_list[0]];
        let mut i = 1usize;
        while i < db_idx_list.len() {
            if i + 1 < db_idx_list.len()
                && db_idx_list[i] - *cleaned.last().unwrap() == 2
                && db_idx_list[i + 1] - db_idx_list[i] == 2
            {
                i += 1;
                continue;
            }
            cleaned.push(db_idx_list[i]);
            i += 1;
        }
        db_idx_list = cleaned;
    }

    let mut knots = db_idx_list;
    if *knots.last().unwrap() < n_b - 1 {
        knots.push(n_b - 1);
    }
    let n_k = knots.len();
    if n_k < 2 {
        let ibis: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        let t_med = median(&ibis);
        return (
            vec![GridAnchor {
                pos: round_n(beats[0].max(0.0), 10_000.0),
                bpm: round_n(60.0 / t_med.max(0.25), 10_000.0),
            }],
            bpb_dom,
        );
    }

    let mut bar_is_non_dom = vec![false; n_k - 1];
    for m in 0..n_k - 1 {
        if m == n_k - 2 && *knots.last().unwrap() == n_b - 1 && (knots[m + 1] - knots[m]) < bpb_dom {
            continue;
        }
        if (knots[m + 1] - knots[m]) % bpb_dom != 0 {
            bar_is_non_dom[m] = true;
        }
    }

    // Prefix sums for O(1) segment OLS SSE
    let mut p_y = vec![0.0f64; n_b + 1];
    let mut p_ky = vec![0.0f64; n_b + 1];
    let mut p_y2 = vec![0.0f64; n_b + 1];
    for k in 0..n_b {
        let y = beats[k];
        p_y[k + 1] = p_y[k] + y;
        p_ky[k + 1] = p_ky[k] + (k as f64) * y;
        p_y2[k + 1] = p_y2[k] + y * y;
    }

    let mut last_non_dom = vec![-1isize; n_k];
    let mut cur_nf = -1isize;
    for m in 0..n_k - 1 {
        last_non_dom[m] = cur_nf;
        if bar_is_non_dom[m] {
            cur_nf = m as isize;
        }
    }
    last_non_dom[n_k - 1] = cur_nf;

    let mut dp = vec![f64::INFINITY; n_k];
    let mut prev = vec![-1isize; n_k];
    dp[0] = 0.0;

    let sig_s = cfg.dyn_seg_sigma_ms / 1000.0;
    let tol_s = cfg.dyn_seg_tol_ms / 1000.0;
    let max_cap_s = cfg.dyn_seg_max_ms / 1000.0;
    let inv_sig2 = 1.0 / (sig_s * sig_s);
    let min_slope = 60.0 / cfg.dyn_max_bpm;
    let max_slope = 60.0 / cfg.dyn_min_bpm;

    let mut abs_res_buf = Vec::new();
    for j in 1..n_k {
        let kj = knots[j];
        let min_i = if j >= 2 { (last_non_dom[j - 1] + 1).max(0) as usize } else { 0 };
        for i in (min_i..j).rev() {
            let ki = knots[i];
            if kj <= ki {
                continue;
            }
            let l = (kj - ki) as f64;
            let m_pts = l + 1.0;
            let sum_y = p_y[kj + 1] - p_y[ki];
            let sum_y2 = p_y2[kj + 1] - p_y2[ki];
            let sum_xy = (p_ky[kj + 1] - p_ky[ki]) - (ki as f64) * sum_y;
            let sum_x = 0.5 * l * m_pts;
            let sum_x2 = (l * m_pts * (2.0 * l + 1.0)) / 6.0;
            let denom = m_pts * sum_x2 - sum_x * sum_x;
            if denom <= 1e-12 {
                continue;
            }
            let slope = (m_pts * sum_xy - sum_x * sum_y) / denom;
            if slope < min_slope || slope > max_slope {
                continue;
            }
            let intercept = (sum_y - slope * sum_x) / m_pts;
            let mut sse = sum_y2
                + m_pts * intercept * intercept
                + slope * slope * sum_x2
                - 2.0 * intercept * sum_y
                - 2.0 * slope * sum_xy
                + 2.0 * intercept * slope * sum_x;
            if sse < 0.0 {
                sse = 0.0;
            }
            let rms = (sse / m_pts).sqrt();

            if j - i > 1 {
                if rms > tol_s * 1.15 {
                    if rms > tol_s * 2.8 && (j - i) >= 4 {
                        break;
                    }
                    continue;
                }
                abs_res_buf.clear();
                let mut max_r = 0.0f64;
                for idx in 0..=(kj - ki) {
                    let r = (beats[ki + idx] - (intercept + slope * idx as f64)).abs();
                    if r > max_r {
                        max_r = r;
                    }
                    abs_res_buf.push(r);
                }
                if max_r > max_cap_s || percentile_mut(&mut abs_res_buf, 90.0) > tol_s {
                    continue;
                }
            }

            let cand = dp[i] + cfg.dyn_anchor_cost + sse * inv_sig2;
            if cand < dp[j] {
                dp[j] = cand;
                prev[j] = i as isize;
            }
        }
        if !dp[j].is_finite() {
            dp[j] = dp[j - 1] + cfg.dyn_anchor_cost + 50.0;
            prev[j] = (j - 1) as isize;
        }
    }

    let mut sel_knot_idx = Vec::new();
    let mut cur = (n_k - 1) as isize;
    while cur >= 0 {
        sel_knot_idx.push(knots[cur as usize]);
        cur = prev[cur as usize];
    }
    sel_knot_idx.reverse();

    let n_knots_sel = sel_knot_idx.len();
    let k_start = sel_knot_idx[0];
    let k_end = *sel_knot_idx.last().unwrap();
    let n_obs = k_end - k_start + 1;

    let knots_valid = |xk: &[f64]| -> bool {
        if xk.len() < 2 {
            return true;
        }
        for m in 0..xk.len() - 1 {
            let sb = ((sel_knot_idx[m + 1] - sel_knot_idx[m]) as f64).max(1.0);
            let per_beat = (xk[m + 1] - xk[m]) / sb;
            if per_beat < min_slope || per_beat > max_slope {
                return false;
            }
        }
        true
    };

    let mut x_knots = solve_piecewise_linear_knots(&sel_knot_idx, &beats, None)
        .unwrap_or_else(|| sel_knot_idx.iter().map(|&k| beats[k]).collect());

    // Outlier-rejected second pass on knots
    let mut inliers = vec![false; n_obs];
    let mut n_inliers = 0usize;
    for m in 0..n_knots_sel - 1 {
        let km = sel_knot_idx[m];
        let km1 = sel_knot_idx[m + 1];
        let span = (km1 - km) as f64;
        let k_end_iter = if m + 1 == n_knots_sel - 1 { km1 } else { km1 - 1 };
        for k in km..=k_end_iter {
            let u = (k - km) as f64 / span;
            let pred = (1.0 - u) * x_knots[m] + u * x_knots[m + 1];
            if (beats[k] - pred).abs() <= 0.045 {
                inliers[k - k_start] = true;
                n_inliers += 1;
            }
        }
    }
    if n_inliers >= n_knots_sel + 4
        && let Some(xk2) = solve_piecewise_linear_knots(&sel_knot_idx, &beats, Some(&inliers))
        && knots_valid(&xk2)
    {
        x_knots = xk2;
    }

    if !knots_valid(&x_knots) {
        x_knots = sel_knot_idx.iter().map(|&k| beats[k]).collect();
    }

    struct RawSeg {
        pos: f64,
        bpm: f64,
        n_beats: usize,
    }
    let mut raw_segs: Vec<RawSeg> = Vec::new();
    for m in 0..n_knots_sel - 1 {
        let n_seg_beats = sel_knot_idx[m + 1] - sel_knot_idx[m];
        let dt_seg = x_knots[m + 1] - x_knots[m];
        if n_seg_beats == 0 || dt_seg <= 0.05 {
            continue;
        }
        let mut bpm_seg = 60.0 * n_seg_beats as f64 / dt_seg;
        if bpm_seg < cfg.dyn_min_bpm || bpm_seg > cfg.dyn_max_bpm {
            if n_seg_beats <= 2 {
                continue;
            }
            bpm_seg = bpm_seg.clamp(cfg.dyn_min_bpm, cfg.dyn_max_bpm);
        }
        let mut pos_seg = x_knots[m];
        if pos_seg < 0.0 {
            let t_seg = 60.0 / bpm_seg;
            while pos_seg < 0.0 {
                pos_seg += bpb_dom as f64 * t_seg;
            }
        }
        raw_segs.push(RawSeg { pos: pos_seg, bpm: bpm_seg, n_beats: n_seg_beats });
    }

    let long_bpms: Vec<f64> = raw_segs.iter().filter(|s| s.n_beats >= 12).map(|s| s.bpm).collect();
    let ref_main_bpm = if !long_bpms.is_empty() {
        median(&long_bpms)
    } else {
        60.0 / t_med_ref.max(0.25)
    };
    if ref_main_bpm > 0.0 {
        while raw_segs.len() >= 2 {
            let s0 = &raw_segs[0];
            if s0.n_beats <= 8
                && ((s0.bpm - ref_main_bpm).abs() / ref_main_bpm > 0.12 || s0.n_beats < bpb_dom)
            {
                raw_segs.remove(0);
            } else {
                break;
            }
        }
        while raw_segs.len() >= 2 {
            let sl = raw_segs.last().unwrap();
            if sl.n_beats <= 8 && (sl.bpm - ref_main_bpm).abs() / ref_main_bpm > 0.12 {
                raw_segs.pop();
            } else {
                break;
            }
        }
    }

    let mut anchors: Vec<GridAnchor> = raw_segs
        .into_iter()
        .map(|s| GridAnchor { pos: round_n(s.pos, 10_000.0), bpm: round_n(s.bpm, 10_000.0) })
        .collect();
    if anchors.is_empty() {
        let ibis: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        let t_med = median(&ibis);
        anchors.push(GridAnchor {
            pos: round_n(beats[0].max(0.0), 10_000.0),
            bpm: round_n(60.0 / t_med.max(0.25), 10_000.0),
        });
    }

    let mut merged: Vec<GridAnchor> = vec![anchors[0]];
    for idx_a in 1..anchors.len() {
        let prev_a = *merged.last().unwrap();
        let cur_a = anchors[idx_a];
        let t_prev = 60.0 / prev_a.bpm;
        let beats_between = (cur_a.pos - prev_a.pos) / t_prev;
        let nearest_int = beats_between.round_ties_even() as i64;
        let is_same_phase =
            nearest_int.rem_euclid(bpb_dom as i64) == 0 && (beats_between - nearest_int as f64).abs() < 0.10;
        if (cur_a.bpm - prev_a.bpm).abs() < 0.50 && is_same_phase {
            if idx_a + 1 < anchors.len() {
                let next_pos = anchors[idx_a + 1].pos;
                let n_prev = ((cur_a.pos - prev_a.pos) / t_prev).round_ties_even() as i64;
                let n_cur = ((next_pos - cur_a.pos) / (60.0 / cur_a.bpm)).round_ties_even() as i64;
                if n_prev + n_cur > 0 && next_pos > prev_a.pos + 0.25 {
                    let bpm_comb = 60.0 * (n_prev + n_cur) as f64 / (next_pos - prev_a.pos);
                    let err_mid = ((prev_a.pos + n_prev as f64 * (60.0 / bpm_comb)) - cur_a.pos).abs();
                    if err_mid <= 0.020 {
                        merged.last_mut().unwrap().bpm = round_n(bpm_comb, 10_000.0);
                        continue;
                    }
                }
            } else {
                continue;
            }
        }
        merged.push(cur_a);
    }

    (merged, bpb_dom)
}

fn classify_bpm_range(bpm: f64, cfg: &BeatGridConfig) -> (String, bool) {
    if bpm > cfg.preferred_bpm_max + 1e-6 {
        return (format!("above_{}_rare", cfg.preferred_bpm_max), true);
    }
    if bpm < cfg.preferred_bpm_min - 1e-6 {
        return (format!("below_{}_rare", cfg.preferred_bpm_min), true);
    }
    ("ok".to_string(), false)
}

fn effective_dynamic_bpm(anchors: &[GridAnchor], duration_sec: f64) -> f64 {
    let (beats, _) = expand_beatgrid(anchors, duration_sec, 0.0);
    if beats.len() >= 4 {
        let valid: Vec<f64> = beats
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&d| (0.2..=2.0).contains(&d))
            .collect();
        if valid.len() >= 3 {
            return round_n(60.0 / median(&valid), 10_000.0);
        }
    }
    anchors.first().map_or(100.0, |a| a.bpm)
}

/// Compute unsupervised neural coherence metrics & v3 review doubts for a fitted beatgrid.
fn evaluate_quality_and_confidence(
    out: &BeatGridOutput,
    diag: &mut BeatGridDiag,
    beat_prob: &[f64],
    db_prob: &[f64],
    duration_sec: f64,
    cfg: &BeatGridConfig,
) -> Confidence {
    let (pb, pd) = expand_beatgrid(&out.beatgrid, duration_sec, 0.0);
    if pb.len() >= 4 {
        let shifted: Vec<f64> = pb.iter().map(|&t| t + cfg.model_offset_sec).collect();
        let b_probs = sample_local_max(beat_prob, &shifted, cfg.fps, 2);
        let d_probs = sample_local_max(db_prob, &shifted, cfg.fps, 2);

        let active: Vec<bool> = b_probs.iter().map(|&p| p >= 0.30).collect();
        let act_cnt = active.iter().filter(|&&a| a).count();
        let act_bp: Vec<f64> = if act_cnt > 0 {
            b_probs.iter().zip(active.iter()).filter_map(|(&p, &a)| a.then_some(p)).collect()
        } else {
            b_probs.clone()
        };
        diag.med_beat_prob = round_n(median(&act_bp), 10_000.0);
        diag.p10_beat_prob = round_n(percentile(&act_bp, 10.0), 10_000.0);
        diag.active_beat_frac = round_n(act_cnt as f64 / pb.len() as f64, 10_000.0);

        let mut is_db = vec![false; pb.len()];
        for &d in &pd {
            let pos = pb.partition_point(|&t| t < d);
            let best_i = if pos == 0 {
                0
            } else if pos >= pb.len() {
                pb.len() - 1
            } else if (pb[pos - 1] - d).abs() <= (pb[pos] - d).abs() {
                pos - 1
            } else {
                pos
            };
            is_db[best_i] = true;
        }

        let mut sums = [0.0f64; 4];
        let mut cnts = [0usize; 4];
        let mut cur_p = 0usize;
        for idx in 0..pb.len() {
            if is_db[idx] {
                cur_p = 0;
            }
            let slot = cur_p % 4;
            if active[idx] {
                sums[slot] += d_probs[idx];
                cnts[slot] += 1;
            }
            cur_p += 1;
        }
        let slot_means: [f64; 4] = std::array::from_fn(|s| {
            if cnts[s] > 0 { round_n(sums[s] / cnts[s] as f64, 10_000.0) } else { 0.0 }
        });
        let db_win = slot_means[0];
        let db_runner = slot_means[1].max(slot_means[2]).max(slot_means[3]);
        diag.bar_slot_means = slot_means;
        diag.db_win_prob = db_win;
        diag.db_runner_prob = db_runner;
        diag.db_phase_margin = round_n(db_win - db_runner, 10_000.0);
    }

    let fmt_mmss = |sec: f64| -> String {
        let m = (sec / 60.0).floor() as i64;
        let s = sec - 60.0 * m as f64;
        format!("{m}:{s:04.1}")
    };

    let bpm_disp = round_n(diag.effective_bpm, 100.0);
    let mut doubts: Vec<Doubt> = Vec::new();

    if diag.db_phase_margin < 0.25 {
        if diag.db_win_prob >= 0.75 && diag.db_runner_prob >= 0.65 {
            doubts.push(Doubt {
                code: "non_4_4_candidate".to_string(),
                about: "bar",
                text: format!(
                    "Possible 6/8 (2-beat) or 3/4 meter: both beat 1 ({:.2}) and runner-up ({:.2}) fire strongly (margin {:+.2})",
                    diag.db_win_prob, diag.db_runner_prob, diag.db_phase_margin
                ),
            });
        } else {
            doubts.push(Doubt {
                code: "low_bar_clarity".to_string(),
                about: "bar",
                text: format!(
                    "Low Bar-1 certainty (win {:.2}, runner-up {:.2}, margin {:+.2}): check the 1",
                    diag.db_win_prob, diag.db_runner_prob, diag.db_phase_margin
                ),
            });
        }
    } else if diag.db_phase_margin < 0.50 {
        doubts.push(Doubt {
            code: "moderate_bar_clarity".to_string(),
            about: "bar",
            text: format!(
                "Moderate Bar-1 certainty (win {:.2}, runner-up {:.2}, margin {:+.2}): spot-check the 1",
                diag.db_win_prob, diag.db_runner_prob, diag.db_phase_margin
            ),
        });
    }

    if diag.mode == GridMode::LinearBarFlip {
        let flips_str: Vec<String> = out.beatgrid.iter().skip(1).map(|a| fmt_mmss(a.pos)).collect();
        doubts.push(Doubt {
            code: "mid_song_bar_flip".to_string(),
            about: "bar",
            text: format!(
                "Mid-song bar flip detected ({} anchors at {:.2} BPM; flip at {})",
                out.beatgrid.len(),
                bpm_disp,
                flips_str.join(", ")
            ),
        });
    }

    if diag.mode == GridMode::Dynamic {
        let min_b = out.beatgrid.iter().map(|a| a.bpm).fold(f64::INFINITY, f64::min);
        let max_b = out.beatgrid.iter().map(|a| a.bpm).fold(f64::NEG_INFINITY, f64::max);
        doubts.push(Doubt {
            code: "variable_tempo".to_string(),
            about: "beat",
            text: format!(
                "Variable/drifting tempo ({} anchors, {:.1}-{:.1} BPM, linear in25={}%, drift={:.0} ms)",
                out.beatgrid.len(),
                min_b,
                max_b,
                (diag.inlier_25_frac * 100.0).round() as i64,
                diag.ptp12_ms
            ),
        });
    }

    if bpm_disp > cfg.preferred_bpm_max + 1e-6 {
        doubts.push(Doubt {
            code: "bpm_above_120_rare".to_string(),
            about: "beat",
            text: format!(
                "Rare tempo above {} BPM ({:.2} BPM): check if half-time ({:.2} BPM) fits better",
                cfg.preferred_bpm_max,
                bpm_disp,
                bpm_disp * 0.5
            ),
        });
    } else if bpm_disp < cfg.preferred_bpm_min - 1e-6 {
        doubts.push(Doubt {
            code: "bpm_below_50_rare".to_string(),
            about: "beat",
            text: format!(
                "Rare tempo below {} BPM ({:.2} BPM): verify not double-time ({:.2} BPM) or 6/8 dotted-quarter pulse",
                cfg.preferred_bpm_min,
                bpm_disp,
                bpm_disp * 2.0
            ),
        });
    }

    if diag.possible_6_8 {
        doubts.push(Doubt {
            code: "triple_subdivision_6_8".to_string(),
            about: "bar",
            text: format!(
                "Strong triple beat subdivision detected at {:.2} BPM (tri/dup={:.2}, h3/24={:.2}): likely 6/8 or 12/8 compound meter (~{:.1} BPM eighth-note pulse)",
                bpm_disp,
                diag.triple_vs_duple,
                diag.harm3_vs_24,
                bpm_disp * 3.0
            ),
        });
    }

    if diag.macro_bar1_flipped {
        doubts.push(Doubt {
            code: "macro_structure_bar1_resolved".to_string(),
            about: "bar",
            text: format!(
                "Bar 1 auto-shifted by 2 beats via full-song macro-structure alignment (post-flip c3={:+.2}): spot-check the 1",
                diag.macro_bar1_c3
            ),
        });
    } else if diag.mode == GridMode::Linear && diag.macro_bar1_c3 <= cfg.macro_bar1_flip_thresh {
        doubts.push(Doubt {
            code: "macro_structure_bar1_conflict".to_string(),
            about: "bar",
            text: format!(
                "Full-song 4/8-bar phrase boundaries disagree with predicted Bar 1 (macro c3={:+.2}): check if off by 2 beats",
                diag.macro_bar1_c3
            ),
        });
    }

    if diag.med_beat_prob < 0.85 {
        doubts.push(Doubt {
            code: "weak_beat_prob".to_string(),
            about: "beat",
            text: format!(
                "Weak/sparse beat activation (median beat prob {:.2}): verify grid stays on beat",
                diag.med_beat_prob
            ),
        });
    }

    let sure = doubts.is_empty();
    let bar_changes = if diag.mode == GridMode::LinearBarFlip {
        out.beatgrid.len().saturating_sub(1)
    } else {
        0
    };

    Confidence {
        sure,
        doubts,
        steady_share: Some(round_n(diag.inlier_25_frac, 1000.0)),
        downbeat_strength: Some(round_n(diag.db_win_prob, 1000.0)),
        bar_changes,
        bar_support: Some(diag.bar_slot_means.map(|v| round_n(v, 1000.0))),
        transient_shift_ms: diag.transient_shift_ms,
        transient_snr: diag.transient_snr,
    }
}

/// Dual-Mode Beat-Grid & BPM Engine.
///
/// Converts 50 fps neural beat/downbeat logits, decoded CASM beats/downbeats, optional mono
/// 22,050 Hz audio, and optional 50 fps 128-band log-mel spectrogram into a minimal beatgrid,
/// diagnostics, and review confidence.
pub fn fit_beatgrid(
    beats: &[f64],
    downbeats: &[f64],
    beat_logits: &[f32],
    downbeat_logits: &[f32],
    audio_22k: Option<&[f32]>,
    spect: Option<&[f32]>,
    cfg: &BeatGridConfig,
) -> (BeatGridOutput, BeatGridDiag, Confidence) {
    let beat_prob: Vec<f64> = beat_logits.iter().map(|&x| sigmoid_f64(f64::from(x))).collect();
    let db_prob: Vec<f64> = downbeat_logits.iter().map(|&x| sigmoid_f64(f64::from(x))).collect();
    fit_beatgrid_with_probs(
        beats,
        downbeats,
        beat_logits,
        downbeat_logits,
        &beat_prob,
        &db_prob,
        audio_22k,
        spect,
        cfg,
    )
}

/// Internal variant of [`fit_beatgrid`] reusing precomputed `beat_prob` and `db_prob` arrays.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_beatgrid_with_probs(
    beats: &[f64],
    downbeats: &[f64],
    beat_logits: &[f32],
    downbeat_logits: &[f32],
    beat_prob: &[f64],
    db_prob: &[f64],
    audio_22k: Option<&[f32]>,
    spect: Option<&[f32]>,
    cfg: &BeatGridConfig,
) -> (BeatGridOutput, BeatGridDiag, Confidence) {
    let n_frames = beat_logits.len();
    let duration_sec = n_frames as f64 / cfg.fps;

    if beats.len() < 6 {
        let fallback_db = round_n(downbeats.first().copied().unwrap_or(0.0).max(0.0), 10_000.0);
        let out = BeatGridOutput {
            bpm: 100.0,
            downbeat: fallback_db,
            beatgrid: vec![GridAnchor { pos: fallback_db, bpm: 100.0 }],
        };
        let mut diag = BeatGridDiag {
            mode: GridMode::FallbackShort,
            n_anchors: 1,
            effective_bpm: 100.0,
            bpm_flag: "ok".to_string(),
            ..Default::default()
        };
        let conf = evaluate_quality_and_confidence(&out, &mut diag, &beat_prob, &db_prob, duration_sec, cfg);
        return (out, diag, conf);
    }

    // Step 1: Apply calibrated model timing offset before fitting
    let beats_cal: Vec<f64> = beats.iter().map(|&b| b - cfg.model_offset_sec).collect();
    let downbeats_cal: Vec<f64> = downbeats.iter().map(|&d| d - cfg.model_offset_sec).collect();
    let beat_weights = sample_local_max(&beat_prob, beats, cfg.fps, 1);

    // Step 2: Fit candidate global linear grid & inspect coherent-drift diagnostics
    let Some(mut fit) = fit_two_pass_linear(&beats_cal, Some(&beat_weights), None) else {
        let fallback_db = round_n(downbeats_cal.first().copied().unwrap_or(0.0).max(0.0), 10_000.0);
        let out = BeatGridOutput {
            bpm: 100.0,
            downbeat: fallback_db,
            beatgrid: vec![GridAnchor { pos: fallback_db, bpm: 100.0 }],
        };
        let mut diag = BeatGridDiag {
            mode: GridMode::FallbackNofit,
            n_anchors: 1,
            effective_bpm: 100.0,
            bpm_flag: "ok".to_string(),
            ..Default::default()
        };
        let conf = evaluate_quality_and_confidence(&out, &mut diag, &beat_prob, &db_prob, duration_sec, cfg);
        return (out, diag, conf);
    };

    let mut is_dynamic = false;
    let mut rescued_from_octave_bounce = false;
    if cfg.enable_dynamic {
        let cond_coherent_drift = fit.inlier_25_frac < cfg.dyn_inlier25_max
            && fit.p90_wrapped_ms > cfg.dyn_p90_min_ms
            && fit.ptp12_ms > cfg.dyn_ptp12_min_ms;
        let cond_severe_var =
            fit.inlier_25_frac < cfg.dyn_severe_inlier25_max && fit.ibi_within_4pct < cfg.dyn_severe_ibi4_max;
        is_dynamic = cond_coherent_drift || cond_severe_var;

        // Steady master-clock guard
        if is_dynamic
            && fit.inlier_45_frac >= 0.86
            && fit.ptp24_ms <= 38.0
            && fit.ibi_within_4pct >= 0.72
        {
            is_dynamic = false;
        }

        // Octave-bounce linear rescue
        if is_dynamic && fit.frac_half_ibis >= 0.08 {
            let t2 = fit.t_fit * 0.5;
            if 60.0 / t2 <= 165.0
                && let Some(fit2) = fit_two_pass_linear(&beats_cal, Some(&beat_weights), Some(t2))
                && fit2.inlier_25_frac >= 0.85
                && fit2.p90_wrapped_ms <= 30.0
                && fit2.ptp12_ms <= 60.0
            {
                fit = fit2;
                is_dynamic = false;
                rescued_from_octave_bounce = true;
            }
        }
    }

    let mut diag = BeatGridDiag {
        linear_bpm_raw: round_n(fit.bpm, 10_000.0),
        inlier_rms_ms: round_n(fit.inlier_rms_ms, 100.0),
        wrapped_rms_ms: round_n(fit.wrapped_rms_ms, 100.0),
        p90_wrapped_ms: round_n(fit.p90_wrapped_ms, 100.0),
        ptp12_ms: round_n(fit.ptp12_ms, 100.0),
        ptp24_ms: round_n(fit.ptp24_ms, 100.0),
        inlier_25_frac: round_n(fit.inlier_25_frac, 10_000.0),
        inlier_45_frac: round_n(fit.inlier_45_frac, 10_000.0),
        ibi_within_4pct: round_n(fit.ibi_within_4pct, 10_000.0),
        rescued_octave_bounce: rescued_from_octave_bounce,
        effective_bpm: round_n(fit.bpm, 10_000.0),
        bpm_flag: "ok".to_string(),
        dynamic_bpb: 4,
        ..Default::default()
    };

    // --- BRANCH A: Dynamic Tempo-Map Mode ---
    if is_dynamic {
        let mut shift_sec = 0.0f64;
        if cfg.transient_snap
            && let Some(y) = audio_22k
            && !y.is_empty()
        {
            let (raw_off, snr) = estimate_sparse_transient_offset(y, &beats_cal, SAMPLE_RATE);
            let w_snr = ((snr - cfg.transient_snr_lo) / (cfg.transient_snr_hi - cfg.transient_snr_lo).max(1e-6))
                .clamp(0.0, 1.0);
            shift_sec = raw_off.clamp(-cfg.transient_max_shift_sec, cfg.transient_max_shift_sec) * w_snr;
            diag.transient_shift_ms = round_n(shift_sec * 1000.0, 100.0);
            diag.transient_snr = round_n(snr, 100.0);
        }

        let b_shifted: Vec<f64> = beats_cal.iter().map(|&b| b + shift_sec).collect();
        let d_shifted: Vec<f64> = downbeats_cal.iter().map(|&d| d + shift_sec).collect();
        let (anchors, dyn_bpb) = fit_dynamic_tempo_map(&b_shifted, &d_shifted, &beat_weights, cfg, &db_prob);
        let eff_bpm = effective_dynamic_bpm(&anchors, duration_sec);
        let (bpm_flag, bpm_oor) = classify_bpm_range(eff_bpm, cfg);

        if let Some(sp) = spect
            && sp.len() / N_MELS >= 64
            && !anchors.is_empty()
        {
            let (dyn_beats, _) = expand_beatgrid(&anchors, duration_sec, 0.0);
            let (td, h3) = compute_triple_subdivision_metrics(sp, &dyn_beats, cfg.fps);
            diag.triple_vs_duple = td;
            diag.harm3_vs_24 = h3;
            diag.possible_6_8 = eff_bpm < cfg.triple_bpm_max && h3 >= cfg.triple_h3_min && td >= cfg.triple_td_min;
        }

        diag.mode = GridMode::Dynamic;
        diag.dynamic_bpb = dyn_bpb;
        diag.n_anchors = anchors.len();
        diag.effective_bpm = eff_bpm;
        diag.bpm_flag = bpm_flag;
        diag.bpm_out_of_range = bpm_oor;

        let out = BeatGridOutput {
            bpm: anchors[0].bpm,
            downbeat: anchors[0].pos,
            beatgrid: anchors,
        };
        let conf = evaluate_quality_and_confidence(&out, &mut diag, &beat_prob, &db_prob, duration_sec, cfg);
        return (out, diag, conf);
    }

    // --- BRANCH B: Constant-Tempo Linear Mode (1 anchor or multi-anchor Bar-Flip) ---
    let (mut bpm_final, mut t_final, mut t_mid_final, snapped) = maybe_snap_half_bpm(&fit, cfg);
    diag.snapped_half_bpm = snapped;

    // Optional DJ-range octave folding
    if cfg.enforce_bpm_range || (rescued_from_octave_bounce && bpm_final > cfg.preferred_bpm_max + 1e-6) {
        if bpm_final > cfg.preferred_bpm_max + 1e-6 && bpm_final * 0.5 >= cfg.preferred_bpm_min - 1e-6 {
            let t_half = 2.0 * t_final;
            let mut scores_eo = [0.0f64; 2];
            for parity in 0..2usize {
                let t_ref = t_mid_final + parity as f64 * t_final;
                let k_lo_p = ((0.0 - t_ref) / t_half).ceil() as i64;
                let k_hi_p = ((duration_sec - t_ref) / t_half).floor() as i64;
                if k_hi_p >= k_lo_p {
                    let ts_p: Vec<f64> = (k_lo_p..=k_hi_p)
                        .map(|k| t_ref + k as f64 * t_half + cfg.model_offset_sec)
                        .collect();
                    let bp_p = sample_local_max(&beat_prob, &ts_p, cfg.fps, 2);
                    let dp_p = sample_local_max(&db_prob, &ts_p, cfg.fps, 2);
                    let mean_bp = bp_p.iter().sum::<f64>() / bp_p.len() as f64;
                    let mean_dp = dp_p.iter().sum::<f64>() / dp_p.len() as f64;
                    scores_eo[parity] = mean_bp + 1.5 * mean_dp;
                }
            }
            if scores_eo[1] > scores_eo[0] {
                t_mid_final += t_final;
            }
            bpm_final *= 0.5;
            t_final = t_half;
            diag.bpm_octave_folded = Some("halved_to_range");
        } else if bpm_final < cfg.preferred_bpm_min - 1e-6 && bpm_final * 2.0 <= cfg.preferred_bpm_max + 1e-6 {
            bpm_final *= 2.0;
            t_final *= 0.5;
            diag.bpm_octave_folded = Some("doubled_to_range");
        }
    }

    let mut shift_sec = 0.0f64;
    if cfg.transient_snap
        && let Some(y) = audio_22k
        && !y.is_empty()
    {
        let k_lo = ((0.0 - t_mid_final) / t_final).ceil() as i64;
        let k_hi = ((duration_sec - t_mid_final) / t_final).floor() as i64;
        if k_hi >= k_lo {
            let grid_all: Vec<f64> = (k_lo..=k_hi).map(|k| t_mid_final + k as f64 * t_final).collect();
            let grid_off: Vec<f64> = grid_all.iter().map(|&t| t + cfg.model_offset_sec).collect();
            let grid_w = sample_local_max(&beat_prob, &grid_off, cfg.fps, 2);
            let active_grid: Vec<f64> = grid_all
                .iter()
                .zip(grid_w.iter())
                .filter_map(|(&t, &w)| (w >= 0.45).then_some(t))
                .collect();
            let use_grid = if active_grid.len() >= 10 { &active_grid } else { &grid_all };
            let (raw_off, snr) = estimate_sparse_transient_offset(y, use_grid, SAMPLE_RATE);
            let w_snr = ((snr - cfg.transient_snr_lo) / (cfg.transient_snr_hi - cfg.transient_snr_lo).max(1e-6))
                .clamp(0.0, 1.0);
            shift_sec = raw_off.clamp(-cfg.transient_max_shift_sec, cfg.transient_max_shift_sec) * w_snr;
            t_mid_final += shift_sec;
            diag.transient_shift_ms = round_n(shift_sec * 1000.0, 100.0);
            diag.transient_snr = round_n(snr, 100.0);
        }
    }

    let t_mid_for_logits = t_mid_final + cfg.model_offset_sec - shift_sec;
    let bar_anchors_k = detect_linear_bar_phases(
        t_mid_for_logits,
        t_final,
        &beat_prob,
        &db_prob,
        cfg,
        downbeat_logits,
    );

    let mut beatgrid: Vec<GridAnchor> = Vec::with_capacity(bar_anchors_k.len());
    let bpm_rounded = round_n(bpm_final, 10_000.0);
    for (idx_a, &(ak, _phase)) in bar_anchors_k.iter().enumerate() {
        let mut pos_sec = t_mid_final + ak as f64 * t_final;
        if idx_a == 0 {
            while pos_sec < 0.0 {
                pos_sec += 4.0 * t_final;
            }
            while pos_sec - 4.0 * t_final >= 0.0 {
                pos_sec -= 4.0 * t_final;
            }
        } else if let Some(last) = beatgrid.last()
            && pos_sec <= last.pos + 0.5 * t_final
        {
            continue;
        }
        beatgrid.push(GridAnchor { pos: round_n(pos_sec, 10_000.0), bpm: bpm_rounded });
    }

    // Macro-structural Foote Bar-1 tie-breaker (S0 <-> S2) + triple-subdivision (6/8) flag
    if let Some(sp) = spect
        && sp.len() / N_MELS >= 64
        && !beatgrid.is_empty()
    {
        let pos0 = beatgrid[0].pos;
        let k_lo_m = ((0.0 - pos0) / t_final).ceil() as i64;
        let k_hi_m = ((duration_sec - pos0) / t_final).floor() as i64;
        if k_hi_m >= k_lo_m {
            let ks_m: Vec<i64> = (k_lo_m..=k_hi_m).collect();
            let ts_m: Vec<f64> = ks_m.iter().map(|&k| pos0 + k as f64 * t_final).collect();
            let sl_m: Vec<usize> = ks_m.iter().map(|&k| k.rem_euclid(4) as usize).collect();

            let (td, h3) = compute_triple_subdivision_metrics(sp, &ts_m, cfg.fps);
            diag.triple_vs_duple = td;
            diag.harm3_vs_24 = h3;
            diag.possible_6_8 =
                beatgrid[0].bpm < cfg.triple_bpm_max && h3 >= cfg.triple_h3_min && td >= cfg.triple_td_min;

            if beatgrid.len() == 1 {
                let (c3, r8, r16, r32) = compute_macro_structural_bar1_score(sp, &ts_m, &sl_m, t_final, cfg.fps);
                diag.macro_bar1_c3 = c3;
                diag.macro_bar1_r8 = r8;
                diag.macro_bar1_r16 = r16;
                diag.macro_bar1_r32 = r32;

                if cfg.enable_macro_bar1_resolve && !diag.possible_6_8 {
                    let ts_off: Vec<f64> = ts_m.iter().map(|&t| t + cfg.model_offset_sec - shift_sec).collect();
                    let b_m = sample_local_max(&beat_prob, &ts_off, cfg.fps, 2);
                    let d_m = sample_local_max(&db_prob, &ts_off, cfg.fps, 2);
                    let mut s_sums = [0.0f64; 4];
                    let mut s_cnts = [0usize; 4];
                    for i in 0..ts_m.len() {
                        if b_m[i] >= 0.30 {
                            let s = sl_m[i];
                            s_sums[s] += d_m[i];
                            s_cnts[s] += 1;
                        }
                    }
                    let s_means: [f64; 4] =
                        std::array::from_fn(|s| if s_cnts[s] > 0 { s_sums[s] / s_cnts[s] as f64 } else { 0.0 });
                    let s0_p = s_means[0];
                    let s2_p = s_means[2];
                    let odd_max = s_means[1].max(s_means[3]);
                    let db_mar = s0_p - s_means[1].max(s_means[2]).max(s_means[3]);

                    if db_mar >= cfg.macro_bar1_min_margin
                        && db_mar < cfg.macro_bar1_max_margin
                        && odd_max < cfg.macro_bar1_max_odd_prob
                        && s2_p >= cfg.macro_bar1_min_s2_prob
                        && c3 <= cfg.macro_bar1_flip_thresh
                        && r16 < 0.0
                    {
                        let mut new_pos = pos0 + 2.0 * t_final;
                        while new_pos < 0.0 {
                            new_pos += 4.0 * t_final;
                        }
                        while new_pos - 4.0 * t_final >= 0.0 {
                            new_pos -= 4.0 * t_final;
                        }
                        beatgrid[0].pos = round_n(new_pos, 10_000.0);
                        diag.macro_bar1_flipped = true;
                        diag.macro_bar1_c3 = round_n(-c3, 10_000.0);
                        diag.macro_bar1_r8 = round_n(-r8, 10_000.0);
                        diag.macro_bar1_r16 = round_n(-r16, 10_000.0);
                        diag.macro_bar1_r32 = round_n(-r32, 10_000.0);
                    }
                }
            }
        }
    }

    let (bpm_flag, bpm_oor) = classify_bpm_range(beatgrid[0].bpm, cfg);
    diag.mode = if beatgrid.len() > 1 { GridMode::LinearBarFlip } else { GridMode::Linear };
    diag.n_anchors = beatgrid.len();
    diag.effective_bpm = beatgrid[0].bpm;
    diag.bpm_flag = bpm_flag;
    diag.bpm_out_of_range = bpm_oor;

    let out = BeatGridOutput {
        bpm: beatgrid[0].bpm,
        downbeat: beatgrid[0].pos,
        beatgrid,
    };
    let conf = evaluate_quality_and_confidence(&out, &mut diag, &beat_prob, &db_prob, duration_sec, cfg);
    (out, diag, conf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::beat_ai::casm::{CasmConfig, casm_decode};

    fn make_steady_logits(
        bpm: f64,
        pos0: f64,
        dur_sec: f64,
        flip_at_beat: Option<usize>,
    ) -> (Vec<f32>, Vec<f32>) {
        let n_frames = (dur_sec * FPS).round() as usize;
        let mut bl = vec![-6.0f32; n_frames];
        let mut dl = vec![-6.0f32; n_frames];
        let spb = 60.0 / bpm;
        let mut k = 0usize;
        loop {
            let t = pos0 + k as f64 * spb;
            let f = (t * FPS).round() as usize;
            if f >= n_frames {
                break;
            }
            bl[f] = 6.0;
            let is_db = match flip_at_beat {
                Some(fb) if k >= fb => (k - fb) % 4 == 0,
                _ => k % 4 == 0,
            };
            if is_db {
                dl[f] = 6.0;
            }
            k += 1;
        }
        (bl, dl)
    }

    #[test]
    fn fits_steady_linear_track_and_snaps_half_bpm() {
        // 90.001 BPM over 180s (~1 ms half-span drift, tiny RMS delta) -> snaps cleanly to 90.0 BPM
        let (bl, dl) = make_steady_logits(90.001, 0.34, 180.0, None);
        let (cb, cd) = casm_decode(&bl, &dl, &CasmConfig::default());
        let (out, diag, conf) = fit_beatgrid(&cb, &cd, &bl, &dl, None, None, &BeatGridConfig::default());
        assert_eq!(diag.mode, GridMode::Linear);
        assert_eq!(out.beatgrid.len(), 1);
        assert!(diag.snapped_half_bpm);
        assert!((out.bpm - 90.0).abs() < 1e-4, "bpm={}", out.bpm);
        assert!((out.downbeat - 0.34).abs() < 0.01, "db={}", out.downbeat);
        assert!(conf.is_sure(), "doubts={:?}", conf.doubts);

        // 90.02 BPM over 180s (~20 ms half-span drift > 6 ms guard) -> preserves true 90.02 BPM
        let (bl2, dl2) = make_steady_logits(90.02, 0.34, 180.0, None);
        let (cb2, cd2) = casm_decode(&bl2, &dl2, &CasmConfig::default());
        let (out2, diag2, _) = fit_beatgrid(&cb2, &cd2, &bl2, &dl2, None, None, &BeatGridConfig::default());
        assert!(!diag2.snapped_half_bpm);
        assert!((out2.bpm - 90.02).abs() < 0.005, "bpm2={}", out2.bpm);
    }

    #[test]
    fn detects_mid_song_bar_flip_on_constant_tempo_track() {
        // 100 BPM, bar flip of 2 beats at beat 102 (~61.2 s)
        let (bl, dl) = make_steady_logits(100.0, 0.20, 180.0, Some(102));
        let (cb, cd) = casm_decode(&bl, &dl, &CasmConfig::default());
        let (out, diag, _conf) = fit_beatgrid(&cb, &cd, &bl, &dl, None, None, &BeatGridConfig::default());
        assert_eq!(diag.mode, GridMode::LinearBarFlip);
        assert_eq!(out.beatgrid.len(), 2, "anchors={:?}", out.beatgrid);
        assert!((out.beatgrid[0].bpm - 100.0).abs() < 1e-3);
        assert!((out.beatgrid[1].bpm - 100.0).abs() < 1e-3);
        let expected_flip = 0.20 + 102.0 * 0.6;
        assert!(
            (out.beatgrid[1].pos - expected_flip).abs() < 0.05,
            "flip at {} vs {}",
            out.beatgrid[1].pos,
            expected_flip
        );
    }

    #[test]
    fn fits_dynamic_tempo_ramp() {
        // 85 BPM for first 90s, 100 BPM for second 90s
        let n_frames = 180 * 50;
        let mut bl = vec![-6.0f32; n_frames];
        let mut dl = vec![-6.0f32; n_frames];
        let mut t = 0.20f64;
        let mut k = 0usize;
        while ((t * FPS).round() as usize) < n_frames {
            let f = (t * FPS).round() as usize;
            bl[f] = 6.0;
            if k % 4 == 0 {
                dl[f] = 6.0;
            }
            t += if t < 90.0 { 60.0 / 85.0 } else { 60.0 / 100.0 };
            k += 1;
        }
        let (cb, cd) = casm_decode(&bl, &dl, &CasmConfig::default());
        let (out, diag, _conf) = fit_beatgrid(&cb, &cd, &bl, &dl, None, None, &BeatGridConfig::default());
        assert_eq!(diag.mode, GridMode::Dynamic);
        assert!(out.beatgrid.len() >= 2, "anchors={:?}", out.beatgrid);
        assert!((out.beatgrid[0].bpm - 85.0).abs() < 1.0, "first bpm={}", out.beatgrid[0].bpm);
        assert!(
            (out.beatgrid.last().unwrap().bpm - 100.0).abs() < 1.0,
            "last bpm={}",
            out.beatgrid.last().unwrap().bpm
        );
    }

    #[test]
    fn tridiagonal_knot_solver_recovers_exact_piecewise_linear() {
        // 2 segments: 0..=4 at 0.5 s/beat, 4..=10 at 0.8 s/beat
        let mut beats = Vec::new();
        for k in 0..=4 {
            beats.push(1.0 + k as f64 * 0.5);
        }
        for k in 1..=6 {
            beats.push(3.0 + k as f64 * 0.8);
        }
        let x = solve_piecewise_linear_knots(&[0, 4, 10], &beats, None).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-12);
        assert!((x[1] - 3.0).abs() < 1e-12);
        assert!((x[2] - 7.8).abs() < 1e-12);
    }

    #[test]
    fn rank1_foote_matches_naive_2d_checkerboard() {
        // Synthetic 80-beat spectrogram with a sharp structural transition at beat 40
        let n_b = 80usize;
        let t_beat = 0.6f64;
        let n_f = ((n_b as f64 + 2.0) * t_beat * FPS) as usize;
        let mut spect = vec![0.0f32; n_f * N_MELS];
        for f in 0..n_f {
            let phase = if f < n_f / 2 { 0.1f32 } else { 0.9f32 };
            for m in 0..N_MELS {
                spect[f * N_MELS + m] = (((f * 13 + m * 7) % 100) as f32 / 100.0 + phase * (m as f32 / 128.0)).abs();
            }
        }
        let grid_times: Vec<f64> = (0..n_b).map(|k| k as f64 * t_beat).collect();
        let slots: Vec<usize> = (0..n_b).map(|k| k % 4).collect();
        let fast = compute_macro_structural_bar1_score(&spect, &grid_times, &slots, t_beat, FPS);

        // Reference naive O(N_b^2) S = Xn @ Xn^T + 2D checkerboard convolution
        let mut xn = vec![0.0f64; n_b * N_MELS];
        for k in 0..n_b {
            let f0 = ((grid_times[k] * FPS).round_ties_even() as isize).clamp(0, (n_f - 1) as isize) as usize;
            let f1 = (((grid_times[k] + t_beat) * FPS).round_ties_even() as isize).clamp(1, n_f as isize) as usize;
            let dst = &mut xn[k * N_MELS..(k + 1) * N_MELS];
            for f in f0..f1 {
                for m in 0..N_MELS {
                    dst[m] += f64::from(spect[f * N_MELS + m]);
                }
            }
            let inv_cnt = 1.0 / (f1 - f0).max(1) as f64;
            let mut n2 = 0.0;
            for v in dst.iter_mut() {
                *v *= inv_cnt;
                n2 += *v * *v;
            }
            let inv_n = 1.0 / (n2.sqrt() + 1e-8);
            for v in dst.iter_mut() {
                *v *= inv_n;
            }
        }
        let mut sim = vec![0.0f64; n_b * n_b];
        for i in 0..n_b {
            for j in i..n_b {
                let dot: f64 = (0..N_MELS).map(|m| xn[i * N_MELS + m] * xn[j * N_MELS + m]).sum();
                sim[i * n_b + j] = dot;
                sim[j * n_b + i] = dot;
            }
        }
        let naive_nov = |l: usize| -> Vec<f64> {
            let mut nov = vec![0.0f64; n_b];
            let sz = 2 * l;
            let half_l = 0.5 * l as f64;
            let inv_2sig2 = -0.5 / (half_l * half_l);
            let g: Vec<f64> = (0..sz).map(|i| { let d = (i as isize - l as isize) as f64 + 0.5; (inv_2sig2 * d * d).exp() }).collect();
            for k in l..(n_b - l) {
                let mut acc = 0.0;
                for r in 0..sz {
                    for c in 0..sz {
                        let sign = if (r < l) == (c < l) { 1.0 } else { -1.0 };
                        acc += sim[(k - l + r) * n_b + (k - l + c)] * sign * g[r] * g[c];
                    }
                }
                nov[k] = acc;
            }
            nov
        };
        let peak_ratio = |nov: &[f64], top_k: usize, min_dist: usize| -> f64 {
            let mut cand: Vec<(f64, usize)> = (2..n_b - 2)
                .filter(|&k| nov[k] > nov[k - 1] && nov[k] >= nov[k + 1] && nov[k] > 0.0)
                .map(|k| (nov[k], k))
                .collect();
            cand.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            let mut picked = Vec::new();
            for (v, k) in cand {
                if picked.iter().all(|&(_, pk): &(f64, usize)| k.abs_diff(pk) >= min_dist) {
                    picked.push((v, k));
                    if picked.len() >= top_k { break; }
                }
            }
            let (mut s0, mut s2) = (0.0, 0.0);
            for (v, k) in picked {
                if slots[k] == 0 { s0 += v; } else if slots[k] == 2 { s2 += v; }
            }
            if s0 + s2 > 1e-9 { (s0 - s2) / (s0 + s2) } else { 0.0 }
        };
        let r8 = peak_ratio(&naive_nov(8), 10, 6);
        let r16 = peak_ratio(&naive_nov(16), 8, 8);
        let r32 = peak_ratio(&naive_nov(32), 5, 12);
        let c3 = 0.25 * r8 + 0.45 * r16 + 0.30 * r32;
        assert!((fast.0 - round_n(c3, 10_000.0)).abs() < 1e-9, "{:?} vs {c3}", fast);
        assert!((fast.1 - round_n(r8, 10_000.0)).abs() < 1e-9);
        assert!((fast.2 - round_n(r16, 10_000.0)).abs() < 1e-9);
        assert!((fast.3 - round_n(r32, 10_000.0)).abs() < 1e-9);
    }

    #[test]
    fn linear_percentile_matches_sorted() {
        let data = [7.2, -1.5, 3.3, 9.8, 0.1, 4.4, 2.2, 8.9, -0.5, 5.5, 6.1];
        let mut sorted = data.to_vec();
        sorted.sort_by(f64::total_cmp);
        for q in [0.0, 3.0, 5.0, 10.0, 50.0, 90.0, 95.0, 97.0, 100.0] {
            let pos = (q / 100.0) * (sorted.len() - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            let want = sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo]);
            let got = percentile(&data, q);
            assert!((got - want).abs() < 1e-12, "q={q}: {got} vs {want}");
        }
    }
}
