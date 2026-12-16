//! Standalone pure-Rust minimal peak-picker and CASM (30-300 BPM) beat/downbeat decoder.
//!
//! Contents:
//! - [`minimal_peak_pick`]: exact match to Beat This! minimal peak-picking postprocessor.
//! - [`casm_decode`]: Context-Aware Semi-Markov (CASM) 30-300 BPM beat decoder + beat-synchronous
//!   2..7-beat Viterbi downbeat decoder with deterministic fallback guards.
//! - Optional sub-frame parabolic peak refinement on the 50 fps beat logits.

use super::mel::FPS;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::sync::{Arc, OnceLock};

/// Parameters for [`casm_decode`].
#[derive(Clone, Copy, Debug)]
pub struct CasmConfig {
    pub fps: f64,
    pub min_bpm: f64,
    pub max_bpm: f64,
    pub lam: f64,
    pub sigma0: f64,
    pub sigma_u: f64,
    pub min_cand_logit: f32,
    pub subframe_refine: bool,
}

impl Default for CasmConfig {
    fn default() -> Self {
        Self {
            fps: FPS,
            min_bpm: 30.0,
            max_bpm: 300.0,
            lam: 2.0,
            sigma0: 0.08,
            sigma_u: 0.35,
            min_cand_logit: -2.0,
            subframe_refine: true,
        }
    }
}

#[inline]
pub(crate) fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

/// Exact match to `beat_this.model.postprocessor.deduplicate_peaks`.
fn deduplicate_peaks_mean(peaks: &[usize], width: usize) -> Vec<f64> {
    if peaks.is_empty() {
        return Vec::new();
    }
    let mut result = Vec::with_capacity(peaks.len());
    let mut p = peaks[0] as f64;
    let mut c = 1.0f64;
    let w = width as f64;
    for &p2_raw in &peaks[1..] {
        let p2 = p2_raw as f64;
        if p2 - p <= w {
            c += 1.0;
            p += (p2 - p) / c;
        } else {
            result.push(p);
            p = p2;
            c = 1.0;
        }
    }
    result.push(p);
    result
}

/// Exact two-pointer ±`tol` F1 for sorted timestamp arrays (matches `casm.py:_f_measure_70ms`).
fn f_measure_tol(ref_t: &[f64], est_t: &[f64], tol: f64) -> f64 {
    let nr = ref_t.len();
    let ne = est_t.len();
    if nr == 0 || ne == 0 {
        return 0.0;
    }
    let (mut i, mut j, mut hits) = (0usize, 0usize, 0usize);
    while i < nr && j < ne {
        let diff = est_t[j] - ref_t[i];
        if diff.abs() <= tol {
            hits += 1;
            i += 1;
            j += 1;
        } else if diff < -tol {
            j += 1;
        } else {
            i += 1;
        }
    }
    if hits == 0 {
        0.0
    } else {
        (2.0 * hits as f64) / (nr + ne) as f64
    }
}

/// Exact equivalent of `torch.nn.functional.max_pool1d(x, kernel_size=7, stride=1, padding=3)`
/// (constant `-inf` padding at boundaries).
fn max_pool1d_7(x: &[f32]) -> Vec<f32> {
    let n = x.len();
    let mut out = vec![f32::NEG_INFINITY; n];
    for i in 0..n {
        let lo = i.saturating_sub(3);
        let hi = (i + 3).min(n - 1);
        let mut m = f32::NEG_INFINITY;
        for &v in &x[lo..=hi] {
            if v > m {
                m = v;
            }
        }
        out[i] = m;
    }
    out
}

/// Exact equivalent of `scipy.ndimage.median_filter(x, size, mode="nearest")`.
pub(crate) fn median_filter_nearest(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || size <= 1 {
        return x.to_vec();
    }
    // SciPy origin=0 convention: window offsets are -(size/2) .. +(size - 1 - size/2).
    // For odd size=5: -2..=+2. For even size=12: -6..=+5; size=24: -12..=+11.
    // Wait: scipy.ndimage median_filter with origin=0 uses [-(size//2) .. +(size - 1 - size//2)]
    // and for even sizes takes the upper-middle element? Actually SciPy's C implementation
    // picks `buf[size / 2]` on 0-indexed sorted buffer (which for even size=12 is index 6,
    // wait: SciPy 1.x `median_filter` takes rank `size / 2` (upper median), NOT average of two!).
    // Let's match SciPy's exact `rank = size / 2` behavior!
    let half_left = (size / 2) as isize;
    let half_right = (size - 1 - size / 2) as isize;
    let rank = size / 2;
    let last = (n - 1) as isize;
    let mut win = vec![0.0f64; size];
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let ic = i as isize;
        let mut idx = 0usize;
        for off in -half_left..=half_right {
            let p = (ic + off).clamp(0, last) as usize;
            win[idx] = x[p];
            idx += 1;
        }
        win.select_nth_unstable_by(rank, f64::total_cmp);
        out[i] = win[rank];
    }
    out
}

/// Sub-frame parabolic interpolation of peak frame positions using adjacent 50 fps logits.
pub fn refine_frame_parabolic(frames: &[i64], logits: &[f32], fps: f64) -> Vec<f64> {
    let n = logits.len();
    let mut out = Vec::with_capacity(frames.len());
    for &f_raw in frames {
        let mut refined = f_raw as f64;
        if f_raw > 0 && (f_raw as usize) + 1 < n {
            let f = f_raw as usize;
            let y_m = f64::from(logits[f - 1]);
            let y_0 = f64::from(logits[f]);
            let y_p = f64::from(logits[f + 1]);
            if y_0 >= y_m && y_0 >= y_p {
                let denom = y_m - 2.0 * y_0 + y_p;
                if denom < -1e-9 {
                    let delta = (0.5 * (y_m - y_p) / denom).clamp(-0.5, 0.5);
                    refined = f as f64 + delta;
                }
            }
        }
        out.push(refined / fps);
    }
    out
}

/// Exact standalone equivalent of Beat This! minimal peak-picking postprocessor.
pub fn minimal_peak_pick(
    beat_logits: &[f32],
    downbeat_logits: &[f32],
    fps: f64,
) -> (Vec<f64>, Vec<f64>) {
    if beat_logits.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let b_max = max_pool1d_7(beat_logits);
    minimal_peak_pick_with_bmax(beat_logits, &b_max, downbeat_logits, fps)
}

fn minimal_peak_pick_with_bmax(
    beat_logits: &[f32],
    b_max: &[f32],
    downbeat_logits: &[f32],
    fps: f64,
) -> (Vec<f64>, Vec<f64>) {
    let d_max = max_pool1d_7(downbeat_logits);

    let b_raw: Vec<usize> = (0..beat_logits.len())
        .filter(|&i| beat_logits[i] == b_max[i] && beat_logits[i] > 0.0)
        .collect();
    let d_raw: Vec<usize> = (0..downbeat_logits.len())
        .filter(|&i| downbeat_logits[i] == d_max[i] && downbeat_logits[i] > 0.0)
        .collect();

    let beat_times: Vec<f64> = deduplicate_peaks_mean(&b_raw, 1)
        .into_iter()
        .map(|f| f / fps)
        .collect();
    let mut downbeat_times: Vec<f64> = deduplicate_peaks_mean(&d_raw, 1)
        .into_iter()
        .map(|f| f / fps)
        .collect();

    if !beat_times.is_empty() && !downbeat_times.is_empty() {
        let mut snapped: Vec<f64> = downbeat_times
            .iter()
            .map(|&dt_val| nearest_sorted(&beat_times, dt_val).1)
            .collect();
        snapped.sort_by(f64::total_cmp);
        snapped.dedup();
        downbeat_times = snapped;
    }

    (beat_times, downbeat_times)
}

/// Return `(index, value)` of the element in sorted slice `xs` closest to `target`
/// (breaking exact ties toward the smaller index, matching `np.argmin`).
#[inline]
fn nearest_sorted(xs: &[f64], target: f64) -> (usize, f64) {
    let pos = xs.partition_point(|&v| v < target);
    if pos == 0 {
        (0, xs[0])
    } else if pos >= xs.len() {
        let last = xs.len() - 1;
        (last, xs[last])
    } else {
        let d_lo = (target - xs[pos - 1]).abs();
        let d_hi = (xs[pos] - target).abs();
        if d_lo <= d_hi {
            (pos - 1, xs[pos - 1])
        } else {
            (pos, xs[pos])
        }
    }
}

/// Cached forward/inverse 1024-point `f64` FFT plans for interior 8-second (400-frame) autocorrelation.
struct AcFft1024 {
    fwd: Arc<dyn Fft<f64>>,
    inv: Arc<dyn Fft<f64>>,
    scratch_len: usize,
}

fn ac_fft_1024() -> &'static AcFft1024 {
    static PLAN: OnceLock<AcFft1024> = OnceLock::new();
    PLAN.get_or_init(|| {
        let mut planner = FftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(1024);
        let inv = planner.plan_fft_inverse(1024);
        let scratch_len = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
        AcFft1024 { fwd, inv, scratch_len }
    })
}

/// Compute local autocorrelation tau (in frames) and peak margin in `[0, 1]` over `seg`.
fn local_autocorr_tau_margin(
    seg: &[f64],
    min_lag: usize,
    max_lag: usize,
    fps: f64,
    fft_buf: &mut Vec<Complex<f64>>,
    fft_scratch: &mut Vec<Complex<f64>>,
) -> (f64, f64) {
    let seg_len = seg.len();
    if seg_len <= min_lag + 2 {
        return (0.65 * fps, 0.0);
    }
    let mean = seg.iter().sum::<f64>() / seg_len as f64;
    let mut energy = 0.0f64;
    for &v in seg {
        let d = v - mean;
        energy += d * d;
    }
    if energy < 1e-8 {
        return (0.65 * fps, 0.0);
    }

    let n_fft = (2 * seg_len - 1).next_power_of_two();
    fft_buf.clear();
    fft_buf.resize(n_fft, Complex::new(0.0, 0.0));
    for (i, &v) in seg.iter().enumerate() {
        fft_buf[i] = Complex::new(v - mean, 0.0);
    }

    if n_fft == 1024 {
        let plan = ac_fft_1024();
        if fft_scratch.len() < plan.scratch_len {
            fft_scratch.resize(plan.scratch_len, Complex::new(0.0, 0.0));
        }
        plan.fwd.process_with_scratch(fft_buf, fft_scratch);
        for c in fft_buf.iter_mut() {
            *c = Complex::new(c.re * c.re + c.im * c.im, 0.0);
        }
        plan.inv.process_with_scratch(fft_buf, fft_scratch);
    } else {
        let mut planner = FftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(n_fft);
        let inv = planner.plan_fft_inverse(n_fft);
        let slen = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
        if fft_scratch.len() < slen {
            fft_scratch.resize(slen, Complex::new(0.0, 0.0));
        }
        fwd.process_with_scratch(fft_buf, fft_scratch);
        for c in fft_buf.iter_mut() {
            *c = Complex::new(c.re * c.re + c.im * c.im, 0.0);
        }
        inv.process_with_scratch(fft_buf, fft_scratch);
    }

    let ac0 = fft_buf[0].re;
    let inv_ac0 = if ac0 > 0.0 { 1.0 / ac0 } else { 1.0 / n_fft as f64 };
    let hi_lag = max_lag.min(seg_len - 1);
    if hi_lag < min_lag + 2 {
        return (0.65 * fps, 0.0);
    }
    let slice_len = hi_lag - min_lag + 1;

    let mut best_rel = 0usize;
    let mut q_star = f64::NEG_INFINITY;
    for r in 0..slice_len {
        let val = fft_buf[min_lag + r].re * inv_ac0;
        if val > q_star {
            q_star = val;
            best_rel = r;
        }
    }

    let mut q_alt = f64::NEG_INFINITY;
    let mut has_comp = false;
    for r in 0..slice_len {
        if r.abs_diff(best_rel) > 2 {
            let val = fft_buf[min_lag + r].re * inv_ac0;
            if val > q_alt {
                q_alt = val;
            }
            has_comp = true;
        }
    }
    if !has_comp {
        q_alt = 0.0;
    }

    let tau = (min_lag + best_rel) as f64;
    let margin = ((q_star - q_alt.max(0.0)) / q_star.max(1e-6)).clamp(0.0, 1.0);
    (tau, margin)
}

#[inline]
fn extract_tau_margin_from_ac<F>(
    seg_len: usize,
    min_lag: usize,
    max_lag: usize,
    fps: f64,
    ac0: f64,
    n_fft: usize,
    ac_at: F,
) -> (f64, f64)
where
    F: Fn(usize) -> f64,
{
    let inv_ac0 = if ac0 > 0.0 { 1.0 / ac0 } else { 1.0 / n_fft as f64 };
    let hi_lag = max_lag.min(seg_len - 1);
    if hi_lag < min_lag + 2 {
        return (0.65 * fps, 0.0);
    }
    let slice_len = hi_lag - min_lag + 1;

    let mut best_rel = 0usize;
    let mut q_star = f64::NEG_INFINITY;
    for r in 0..slice_len {
        let val = ac_at(min_lag + r) * inv_ac0;
        if val > q_star {
            q_star = val;
            best_rel = r;
        }
    }

    let mut q_alt = f64::NEG_INFINITY;
    let mut has_comp = false;
    for r in 0..slice_len {
        if r.abs_diff(best_rel) > 2 {
            let val = ac_at(min_lag + r) * inv_ac0;
            if val > q_alt {
                q_alt = val;
            }
            has_comp = true;
        }
    }
    if !has_comp {
        q_alt = 0.0;
    }

    let tau = (min_lag + best_rel) as f64;
    let margin = ((q_star - q_alt.max(0.0)) / q_star.max(1e-6)).clamp(0.0, 1.0);
    (tau, margin)
}

/// Compute local autocorrelation tau and margin for TWO real segments of length `<= 512` using
/// ONE 1024-point forward FFT and ONE 1024-point inverse FFT (`z = x + i*y`), halving FFT work.
fn local_autocorr_pair_1024(
    seg_a: &[f64],
    seg_b: &[f64],
    min_lag: usize,
    max_lag: usize,
    fps: f64,
    fft_buf: &mut Vec<Complex<f64>>,
    fft_scratch: &mut Vec<Complex<f64>>,
) -> ((f64, f64), (f64, f64)) {
    const N_FFT: usize = 1024;
    let len_a = seg_a.len();
    let len_b = seg_b.len();
    let mean_a = seg_a.iter().sum::<f64>() / len_a as f64;
    let mean_b = seg_b.iter().sum::<f64>() / len_b as f64;
    let mut en_a = 0.0f64;
    for &v in seg_a {
        let d = v - mean_a;
        en_a += d * d;
    }
    let mut en_b = 0.0f64;
    for &v in seg_b {
        let d = v - mean_b;
        en_b += d * d;
    }
    let ok_a = len_a > min_lag + 2 && en_a >= 1e-8;
    let ok_b = len_b > min_lag + 2 && en_b >= 1e-8;
    if !ok_a && !ok_b {
        return ((0.65 * fps, 0.0), (0.65 * fps, 0.0));
    }

    fft_buf.clear();
    fft_buf.resize(N_FFT, Complex::new(0.0, 0.0));
    let common = len_a.min(len_b);
    for i in 0..common {
        fft_buf[i] = Complex::new(seg_a[i] - mean_a, seg_b[i] - mean_b);
    }
    for i in common..len_a {
        fft_buf[i].re = seg_a[i] - mean_a;
    }
    for i in common..len_b {
        fft_buf[i].im = seg_b[i] - mean_b;
    }

    let plan = ac_fft_1024();
    if fft_scratch.len() < plan.scratch_len {
        fft_scratch.resize(plan.scratch_len, Complex::new(0.0, 0.0));
    }
    plan.fwd.process_with_scratch(fft_buf, fft_scratch);

    // Unpack |X[k]|^2 + i*|Y[k]|^2 (both real & even -> IFFT real part is ac_a, imag part is ac_b!).
    let z0 = fft_buf[0];
    fft_buf[0] = Complex::new(z0.re * z0.re, z0.im * z0.im);
    let zn = fft_buf[N_FFT / 2];
    fft_buf[N_FFT / 2] = Complex::new(zn.re * zn.re, zn.im * zn.im);
    for k in 1..N_FFT / 2 {
        let a = fft_buf[k];
        let b = fft_buf[N_FFT - k];
        let xa_re = 0.5 * (a.re + b.re);
        let xa_im = 0.5 * (a.im - b.im);
        let xb_re = 0.5 * (a.im + b.im);
        let xb_im = 0.5 * (b.re - a.re);
        let p = Complex::new(xa_re * xa_re + xa_im * xa_im, xb_re * xb_re + xb_im * xb_im);
        fft_buf[k] = p;
        fft_buf[N_FFT - k] = p;
    }

    plan.inv.process_with_scratch(fft_buf, fft_scratch);

    let res_a = if ok_a {
        extract_tau_margin_from_ac(len_a, min_lag, max_lag, fps, fft_buf[0].re, N_FFT, |l| fft_buf[l].re)
    } else {
        (0.65 * fps, 0.0)
    };
    let res_b = if ok_b {
        extract_tau_margin_from_ac(len_b, min_lag, max_lag, fps, fft_buf[0].im, N_FFT, |l| fft_buf[l].im)
    } else {
        (0.65 * fps, 0.0)
    };
    (res_a, res_b)
}

/// Context-Aware Semi-Markov (CASM) decoder (30-300 BPM) with deterministic fallback guards.
///
/// Returns `(beats_sec, downbeats_sec)`.
pub fn casm_decode(
    beat_logits: &[f32],
    downbeat_logits: &[f32],
    cfg: &CasmConfig,
) -> (Vec<f64>, Vec<f64>) {
    let n_frames = beat_logits.len();
    if n_frames < 10 {
        return (Vec::new(), Vec::new());
    }
    let beat_prob: Vec<f64> = beat_logits.iter().map(|&x| sigmoid_f64(f64::from(x))).collect();
    let db_prob: Vec<f64> = downbeat_logits.iter().map(|&x| sigmoid_f64(f64::from(x))).collect();
    casm_decode_with_probs(beat_logits, downbeat_logits, &beat_prob, &db_prob, cfg)
}

/// Internal variant of [`casm_decode`] reusing precomputed `beat_prob` and `db_prob` arrays.
pub(crate) fn casm_decode_with_probs(
    beat_logits: &[f32],
    downbeat_logits: &[f32],
    beat_prob: &[f64],
    db_prob: &[f64],
    cfg: &CasmConfig,
) -> (Vec<f64>, Vec<f64>) {
    let n_frames = beat_logits.len();
    if n_frames < 10 {
        return (Vec::new(), Vec::new());
    }

    // 1. Candidate max-pool computed once and shared with minimal peak-picking fallback reference.
    let b_max = max_pool1d_7(beat_logits);
    let (direct_beats, direct_downbeats) =
        minimal_peak_pick_with_bmax(beat_logits, &b_max, downbeat_logits, cfg.fps);

    // 2. Candidate beat peaks (local max in +-3 frames / +-60 ms above candidate threshold)
    let raw_cands: Vec<usize> = (0..n_frames)
        .filter(|&i| beat_logits[i] == b_max[i] && beat_logits[i] > cfg.min_cand_logit)
        .collect();
    if raw_cands.len() < 4 {
        return (direct_beats, direct_downbeats);
    }

    // Deduplicate flat ties within 2 frames, keeping the stronger logit
    let mut cand_frames: Vec<i64> = Vec::with_capacity(raw_cands.len());
    cand_frames.push(raw_cands[0] as i64);
    for &f in &raw_cands[1..] {
        let fi = f as i64;
        let last = *cand_frames.last().unwrap();
        if fi - last <= 2 {
            if beat_logits[f] > beat_logits[last as usize] {
                *cand_frames.last_mut().unwrap() = fi;
            }
        } else {
            cand_frames.push(fi);
        }
    }
    let n_c = cand_frames.len();
    if n_c < 4 {
        return (direct_beats, direct_downbeats);
    }

    // 3. Local 8-second normalized autocorrelation on beat probabilities for tau_i and margin c_i
    let min_lag = ((cfg.fps * 60.0 / cfg.max_bpm).round() as usize).max(2);
    let max_lag = (cfg.fps * 60.0 / cfg.min_bpm).round() as usize;
    let half_win = (4.0 * cfg.fps).round() as usize;

    let mut taus = vec![0.0f64; n_c];
    let mut margins = vec![0.0f64; n_c];
    let mut fft_buf: Vec<Complex<f64>> = Vec::with_capacity(1024);
    let mut fft_scratch: Vec<Complex<f64>> = Vec::with_capacity(1024);

    let mut idx = 0usize;
    while idx < n_c {
        let cf_a = cand_frames[idx] as usize;
        let sa = cf_a.saturating_sub(half_win);
        let ea = (cf_a + half_win).min(n_frames);
        let len_a = ea - sa;
        if idx + 1 < n_c && len_a <= 512 && (2 * len_a - 1).next_power_of_two() == 1024 {
            let cf_b = cand_frames[idx + 1] as usize;
            let sb = cf_b.saturating_sub(half_win);
            let eb = (cf_b + half_win).min(n_frames);
            let len_b = eb - sb;
            if len_b <= 512 && (2 * len_b - 1).next_power_of_two() == 1024 {
                let ((ta, ma), (tb, mb)) = local_autocorr_pair_1024(
                    &beat_prob[sa..ea],
                    &beat_prob[sb..eb],
                    min_lag,
                    max_lag,
                    cfg.fps,
                    &mut fft_buf,
                    &mut fft_scratch,
                );
                taus[idx] = ta;
                margins[idx] = ma;
                taus[idx + 1] = tb;
                margins[idx + 1] = mb;
                idx += 2;
                continue;
            }
        }
        let (tau, mar) = local_autocorr_tau_margin(
            &beat_prob[sa..ea],
            min_lag,
            max_lag,
            cfg.fps,
            &mut fft_buf,
            &mut fft_scratch,
        );
        taus[idx] = tau;
        margins[idx] = mar;
        idx += 1;
    }

    // Median-filter margins over 5 candidates
    if n_c >= 5 {
        margins = median_filter_nearest(&margins, 5);
    }

    // 4. Semi-Markov dynamic programming over candidate peaks
    let e_scores: Vec<f64> = cand_frames
        .iter()
        .map(|&f| f64::from(beat_logits[f as usize]).clamp(-6.0, 6.0))
        .collect();
    let mut dp = e_scores.clone();
    let mut prev = vec![-1isize; n_c];

    let sqrt_taus: Vec<f64> = taus.iter().map(|&t| t.max(1.0).sqrt()).collect();
    let sqrt_margins: Vec<f64> = margins.iter().map(|&m| m.max(0.0).sqrt()).collect();

    let min_lag_i64 = min_lag as i64;
    let max_lag_i64 = max_lag as i64;

    for j in 1..n_c {
        let fj = cand_frames[j];
        let slice = &cand_frames[..j];
        let lo_i = slice.partition_point(|&f| f < fj - max_lag_i64);
        let hi_i = slice.partition_point(|&f| f <= fj - min_lag_i64);
        if lo_i >= hi_i {
            continue;
        }
        let st_j = sqrt_taus[j];
        let sm_j = sqrt_margins[j];
        let ej = e_scores[j];
        let mut best_val = dp[j];
        let mut best_i = -1isize;
        for i in lo_i..hi_i {
            let delta = (fj - cand_frames[i]) as f64;
            let tau_ij = (sqrt_taus[i] * st_j).max(1.0);
            let c_ij = sqrt_margins[i] * sm_j;
            let sigma = cfg.sigma0 + (1.0 - c_ij) * cfg.sigma_u;
            let log_ratio = (delta / tau_ij).log2();
            let d_ij = c_ij * (cfg.lam / (2.0 * sigma * sigma)) * (log_ratio * log_ratio);
            let val = dp[i] + ej - d_ij;
            if val > best_val {
                best_val = val;
                best_i = i as isize;
            }
        }
        if best_i >= 0 {
            dp[j] = best_val;
            prev[j] = best_i;
        }
    }

    // Backtrack optimal beat path
    let mut end_idx = 0usize;
    let mut best_end = f64::NEG_INFINITY;
    for (i, &v) in dp.iter().enumerate() {
        if v > best_end {
            best_end = v;
            end_idx = i;
        }
    }
    let mut casm_frames: Vec<i64> = Vec::new();
    let mut cur = end_idx as isize;
    while cur >= 0 {
        let ci = cur as usize;
        casm_frames.push(cand_frames[ci]);
        cur = prev[ci];
    }
    casm_frames.reverse();
    let mut casm_beats: Vec<f64> = casm_frames.iter().map(|&f| f as f64 / cfg.fps).collect();

    // Deterministic fallback guard #1: beat count ratio in [0.85, 1.8]
    if !direct_beats.is_empty() {
        let ratio = casm_beats.len() as f64 / direct_beats.len() as f64;
        if !(0.85..=1.8).contains(&ratio) {
            casm_beats = direct_beats;
            casm_frames = casm_beats.iter().map(|&t| (t * cfg.fps).round() as i64).collect();
        }
    }

    // 5. Beat-synchronous downbeat decoding across 2..7 beat bars
    let n_b = casm_frames.len();
    if n_b < 4 {
        let beats_out = if cfg.subframe_refine {
            refine_frame_parabolic(&casm_frames, beat_logits, cfg.fps)
        } else {
            casm_beats
        };
        return (beats_out, direct_downbeats);
    }

    let eps = 1e-6f64;
    let mut log_db = vec![0.0f64; n_b];
    let mut log_ndb = vec![0.0f64; n_b];
    for (k, &bf) in casm_frames.iter().enumerate() {
        let lo = (bf - 2).max(0) as usize;
        let hi = ((bf + 3).min(n_frames as i64)).max(lo as i64) as usize;
        let mut mx = 0.0f64;
        for &p in &db_prob[lo..hi] {
            if p > mx {
                mx = p;
            }
        }
        log_db[k] = mx.clamp(eps, 1.0 - eps).ln();
        log_ndb[k] = (1.0 - mx).clamp(eps, 1.0 - eps).ln();
    }

    // 27 states: (m, p) for m in 2..=7, p in 0..m
    const N_S: usize = 27;
    let mut prev_state_idx = [0usize; N_S];
    let mut is_db_state = [false; N_S];
    let mut state_meter = [0usize; N_S];
    let mut db_state_indices = [0usize; 6];
    {
        let mut s_i = 0usize;
        let mut db_i = 0usize;
        for m in 2..=7usize {
            let base = s_i;
            for p in 0..m {
                prev_state_idx[s_i] = base + if p == 0 { m - 1 } else { p - 1 };
                is_db_state[s_i] = p == 0;
                state_meter[s_i] = m;
                if p == 0 {
                    db_state_indices[db_i] = s_i;
                    db_i += 1;
                }
                s_i += 1;
            }
        }
    }

    let mut v_prev = [0.0f64; N_S];
    let mut v_cur = [0.0f64; N_S];
    let mut v_back = vec![0u8; n_b * N_S];
    for s in 0..N_S {
        v_prev[s] = if is_db_state[s] { log_db[0] } else { log_ndb[0] };
    }

    let switch_pen = 6.0f64;
    let meter_pen = 8.0f64;
    for k in 1..n_b {
        let mut best_prev_all = 0usize;
        let mut best_prev_all_val = f64::NEG_INFINITY;
        for s in 0..N_S {
            if v_prev[s] > best_prev_all_val {
                best_prev_all_val = v_prev[s];
                best_prev_all = s;
            }
        }
        let best_prev_m = state_meter[best_prev_all];

        let mut best_v = [0.0f64; N_S];
        let mut best_p = [0u8; N_S];
        for s in 0..N_S {
            let ps = prev_state_idx[s];
            best_v[s] = v_prev[ps];
            best_p[s] = ps as u8;
        }
        for &si in &db_state_indices {
            let pen = if state_meter[si] == best_prev_m { switch_pen } else { meter_pen };
            let alt_v = best_prev_all_val - pen;
            if alt_v > best_v[si] {
                best_v[si] = alt_v;
                best_p[si] = best_prev_all as u8;
            }
        }
        let ld = log_db[k];
        let ln = log_ndb[k];
        let row = &mut v_back[k * N_S..(k + 1) * N_S];
        for s in 0..N_S {
            v_cur[s] = best_v[s] + if is_db_state[s] { ld } else { ln };
            row[s] = best_p[s];
        }
        v_prev = v_cur;
    }

    let mut cur_s = 0usize;
    let mut best_final = f64::NEG_INFINITY;
    for s in 0..N_S {
        if v_prev[s] > best_final {
            best_final = v_prev[s];
            cur_s = s;
        }
    }
    let mut db_indices = Vec::new();
    for k in (0..n_b).rev() {
        if is_db_state[cur_s] {
            db_indices.push(k);
        }
        cur_s = v_back[k * N_S + cur_s] as usize;
    }
    db_indices.reverse();

    let casm_beats_out = if cfg.subframe_refine {
        refine_frame_parabolic(&casm_frames, beat_logits, cfg.fps)
    } else {
        casm_beats.clone()
    };

    let casm_downbeats_raw: Vec<f64> = db_indices.iter().map(|&i| casm_beats[i]).collect();

    // Deterministic fallback guard #2: if agreement with direct downbeats F1 < 0.6, snap direct peaks
    if direct_downbeats.len() >= 2 && casm_downbeats_raw.len() >= 2 {
        let agree_f1 = f_measure_tol(&direct_downbeats, &casm_downbeats_raw, 0.07);
        if agree_f1 < 0.60 {
            let mut snapped: Vec<f64> = direct_downbeats
                .iter()
                .map(|&dt_val| {
                    let (j, _) = nearest_sorted(&casm_beats, dt_val);
                    casm_beats_out[j]
                })
                .collect();
            snapped.sort_by(f64::total_cmp);
            snapped.dedup();
            return (casm_beats_out, snapped);
        }
    }

    let casm_downbeats_out: Vec<f64> = db_indices.iter().map(|&i| casm_beats_out[i]).collect();
    (casm_beats_out, casm_downbeats_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_logits(n_frames: usize, period: usize, first: usize, bpb: usize) -> (Vec<f32>, Vec<f32>) {
        let mut b = vec![-6.0f32; n_frames];
        let mut d = vec![-6.0f32; n_frames];
        let mut f = first;
        let mut idx = 0usize;
        while f < n_frames {
            b[f] = 6.0;
            if f > 0 {
                b[f - 1] = 1.0;
            }
            if f + 1 < n_frames {
                b[f + 1] = 1.0;
            }
            if idx % bpb == 0 {
                d[f] = 6.0;
            }
            f += period;
            idx += 1;
        }
        (b, d)
    }

    #[test]
    fn casm_tracks_steady_4_4_beats_and_downbeats() {
        // 100 BPM = 30 frames/beat at 50 fps
        let (b, d) = synthetic_logits(3000, 30, 15, 4);
        let (beats, dbs) = casm_decode(&b, &d, &CasmConfig::default());
        assert!(beats.len() >= 98, "got {} beats", beats.len());
        assert!(dbs.len() >= 24, "got {} downbeats", dbs.len());
        for (i, &t) in beats.iter().enumerate() {
            let want = (15 + 30 * i) as f64 / 50.0;
            assert!((t - want).abs() < 1e-4, "beat {i}: {t} vs {want}");
        }
        for (i, &t) in dbs.iter().enumerate() {
            let want = (15 + 120 * i) as f64 / 50.0;
            assert!((t - want).abs() < 1e-4, "db {i}: {t} vs {want}");
        }
    }

    #[test]
    fn parabolic_refinement_shifts_toward_higher_neighbor() {
        let mut b = vec![-5.0f32; 20];
        b[9] = 2.0;
        b[10] = 5.0;
        b[11] = 4.0; // right neighbor higher -> peak shifts slightly > 10.0
        let refined = refine_frame_parabolic(&[10], &b, 50.0);
        // delta = 0.5 * (2 - 4) / (2 - 10 + 4) = -1 / -4 = +0.25 -> 10.25 / 50 = 0.205
        assert!((refined[0] - 0.205).abs() < 1e-9, "got {}", refined[0]);
    }

    #[test]
    fn median_filter_matches_scipy_nearest() {
        let x = [10.0, 2.0, 8.0, 4.0, 6.0, 1.0];
        let m = median_filter_nearest(&x, 3);
        assert_eq!(m, vec![10.0, 8.0, 4.0, 6.0, 4.0, 1.0]);
    }
}
