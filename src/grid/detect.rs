//! Tempo and beat-phase detection from decoded audio (constant tempo). Runs on a loader thread, never on the audio
//! thread. Our own onset-envelope + autocorrelation + comb-filter design.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Onset envelope frame rate (frames per second of audio).
pub const ENVELOPE_RATE: f64 = 200.0;
/// Tempo search range in BPM; detections are folded into this range by octaves.
pub const MIN_BPM: f64 = 70.0;
pub const MAX_BPM: f64 = 180.0;

// ---- Tuning constants (the ones the brief marks tunable, plus the calibrated phase offset). ----
/// Baseline phase correction in envelope frames, added before converting to seconds. Calibrated by the tests.
const OFFSET: f64 = 0.0;
/// Relative width of the coarse-tempo log-normal weighting around 120 BPM.
const WEIGHT_SIGMA: f64 = 0.8;
/// Half-width in frames of the centred local-mean window that flattens the novelty envelope.
const LOCAL_MEAN_HALF: usize = 25;
/// Longest audio considered (20 minutes).
const MAX_SECONDS: f64 = 20.0 * 60.0;
/// Lowest confidence that still yields a detection.
const MIN_CONFIDENCE: f64 = 0.05;

/// Result of a detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    /// Seconds per beat.
    pub spb: f64,
    /// Time in seconds of a beat in 0..spb.
    pub phase: f64,
    /// Which beat (0..4) after `phase` the strongest bass onsets fall on, i.e. the first downbeat is at
    /// phase + downbeat * spb (heuristic).
    pub downbeat: u8,
    /// 0..=1: how clearly the winning period stands out (peak-to-mean of the comb score).
    pub confidence: f32,
}

/// A direct-form-I RBJ biquad in f64, used only for the two analysis filters.
#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn new(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Biquad {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// RBJ low-pass at `f0` Hz with quality factor `q` for sample rate `fs`.
    fn lowpass(fs: f64, f0: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * f0 / fs;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Biquad::new(
            (1.0 - cw) * 0.5,
            1.0 - cw,
            (1.0 - cw) * 0.5,
            1.0 + alpha,
            -2.0 * cw,
            1.0 - alpha,
        )
    }

    /// RBJ high-pass at `f0` Hz with quality factor `q` for sample rate `fs`.
    fn highpass(fs: f64, f0: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * f0 / fs;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Biquad::new(
            (1.0 + cw) * 0.5,
            -(1.0 + cw),
            (1.0 + cw) * 0.5,
            1.0 + alpha,
            -2.0 * cw,
            1.0 - alpha,
        )
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Subtract the mean over a centred window of +-`half` frames (shrunk at the edges) and clamp at 0.
fn flatten(v: &mut [f32], half: usize) {
    let n = v.len();
    let mut prefix: Vec<f32> = Vec::with_capacity(n + 1);
    prefix.push(0.0);
    let mut acc = 0.0f32;
    for &x in v.iter() {
        acc += x;
        prefix.push(acc);
    }
    for (k, slot) in v.iter_mut().enumerate() {
        let a = k.saturating_sub(half);
        let b = (k + half + 1).min(n);
        let mean = (prefix[b] - prefix[a]) / (b - a) as f32;
        *slot = (*slot - mean).max(0.0);
    }
}

/// Full analysis: the flattened onset envelope plus the flattened low-band novelty (for the downbeat step).
fn analyse(samples: &[f32], sample_rate: u32) -> (Vec<f32>, Vec<f32>) {
    let rate = sample_rate as f64;
    let hop = rate / ENVELOPE_RATE;
    let cap = (MAX_SECONDS * rate) as usize;
    let frames_total = (samples.len() / 2).min(cap);
    if frames_total == 0 {
        return (Vec::new(), Vec::new());
    }
    let n_frames = ((frames_total as f64) / hop).floor() as usize;
    if n_frames == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut e_low = vec![0.0f32; n_frames];
    let mut e_full = vec![0.0f32; n_frames];
    let mut e_high = vec![0.0f32; n_frames];
    let mut lp = Biquad::lowpass(rate, 150.0, FRAC_1_SQRT_2);
    let mut hp = Biquad::highpass(rate, 3000.0, FRAC_1_SQRT_2);
    for k in 0..n_frames {
        let start = (k as f64 * hop).round() as usize;
        let end = (((k + 1) as f64) * hop).round() as usize;
        let end = end.min(frames_total);
        let mut al = 0.0f64;
        let mut af = 0.0f64;
        let mut ah = 0.0f64;
        for i in start..end {
            let l = samples[2 * i] as f64;
            let r = samples[2 * i + 1] as f64;
            let m = 0.5 * (l + r);
            let lo = lp.process(m);
            let hi = hp.process(m);
            al += lo * lo;
            af += m * m;
            ah += hi * hi;
        }
        let cnt = (end - start).max(1) as f64;
        e_low[k] = (1e-6 + al / cnt).ln() as f32;
        e_full[k] = (1e-6 + af / cnt).ln() as f32;
        e_high[k] = (1e-6 + ah / cnt).ln() as f32;
    }
    let mut onset = vec![0.0f32; n_frames];
    let mut low_nov = vec![0.0f32; n_frames];
    for k in 1..n_frames {
        let dl = (e_low[k] - e_low[k - 1]).max(0.0);
        let df = (e_full[k] - e_full[k - 1]).max(0.0);
        let dh = (e_high[k] - e_high[k - 1]).max(0.0);
        low_nov[k] = dl;
        onset[k] = dl + 0.6 * df + 0.4 * dh;
    }
    flatten(&mut onset, LOCAL_MEAN_HALF);
    flatten(&mut low_nov, LOCAL_MEAN_HALF);
    (onset, low_nov)
}

/// Onset strength envelope at ENVELOPE_RATE from interleaved stereo `samples` at `sample_rate`; see detect().
pub fn onset_envelope(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    analyse(samples, sample_rate).0
}

/// Highest autocorrelation lag considered (4 x the lag of MIN_BPM at 200 fps).
const MAX_LAG: usize = 720;

/// Autocorrelation A(L) = sum o[k]o[k+L] / (N-L) for L in 1..=max_lag; A(0) = 0.
fn autocorrelation(o: &[f32], max_lag: usize) -> Vec<f64> {
    let n = o.len();
    let mut a = vec![0.0f64; max_lag + 1];
    for l in 1..=max_lag {
        if l >= n {
            break;
        }
        let mut s = 0.0f64;
        for k in 0..n - l {
            s += o[k] as f64 * o[k + l] as f64;
        }
        a[l] = s / (n - l) as f64;
    }
    a
}

/// Linear interpolation of the lag-sampled autocorrelation at fractional lag `x`.
fn interp(a: &[f64], x: f64) -> f64 {
    let last = a.len() - 1;
    if x <= 0.0 {
        return 0.0;
    }
    if x >= last as f64 {
        return a[last];
    }
    let i = x.floor() as usize;
    let f = x - i as f64;
    a[i] * (1.0 - f) + a[i + 1] * f
}

/// Log-normal coarse-tempo weighting maximised at 120 BPM.
fn weight(bpm: f64) -> f64 {
    let z = (bpm / 120.0).log2() / WEIGHT_SIGMA;
    (-0.5 * z * z).exp()
}

/// Coarse tempo (BPM) from the onset envelope by weighted autocorrelation.
fn coarse_bpm(o: &[f32]) -> f64 {
    let ac = autocorrelation(o, MAX_LAG);
    let steps = ((MAX_BPM - MIN_BPM) / 0.5).round() as i32;
    let mut best_b = MIN_BPM;
    let mut best_s = f64::NEG_INFINITY;
    for i in 0..=steps {
        let b = MIN_BPM + 0.5 * i as f64;
        let l = ENVELOPE_RATE * 60.0 / b;
        let s = weight(b) * (interp(&ac, l) + 0.5 * interp(&ac, 2.0 * l) + 0.25 * interp(&ac, 4.0 * l));
        if s > best_s {
            best_s = s;
            best_b = b;
        }
    }
    best_b
}

/// Linear interpolation of the onset envelope at fractional frame `x`.
fn sample(o: &[f32], x: f64) -> f64 {
    let last = o.len() - 1;
    if x <= 0.0 {
        return o[0] as f64;
    }
    if x >= last as f64 {
        return o[last] as f64;
    }
    let i = x.floor() as usize;
    let f = x - i as f64;
    o[i] as f64 * (1.0 - f) + o[i + 1] as f64 * f
}

/// Comb score for one tempo: (best comb value, mean comb value). Fills `buf` with every phase's value
/// (phase 0, 0.5, 1.0, ... frames) so the caller can refine and measure confidence.
fn comb(o: &[f32], bpm: f64, buf: &mut Vec<f64>) -> (f64, f64) {
    let p = ENVELOPE_RATE * 60.0 / bpm;
    let step = 0.5;
    let nphi = ((p / step).ceil() as usize).max(1);
    let limit = o.len() as f64 - 1.0;
    buf.clear();
    let mut best = 0.0f64;
    let mut sum = 0.0f64;
    for i in 0..nphi {
        let phi = i as f64 * step;
        let mut acc = 0.0f64;
        let mut count = 0u32;
        let mut x = phi;
        while x < limit {
            acc += sample(o, x);
            count += 1;
            x += p;
        }
        let c = if count > 0 { acc / count as f64 } else { 0.0 };
        buf.push(c);
        sum += c;
        if c > best {
            best = c;
        }
    }
    (best, sum / nphi as f64)
}

/// Parabolic refinement of the best phase in `buf` (sampled every `step` frames), wrapped into 0..period.
fn refine_phase(buf: &[f64], period: f64, step: f64) -> f64 {
    let n = buf.len();
    let mut m = 0usize;
    for i in 1..n {
        if buf[i] > buf[m] {
            m = i;
        }
    }
    let y0 = buf[m];
    let ym = buf[(m + n - 1) % n];
    let yp = buf[(m + 1) % n];
    let denom = ym - 2.0 * y0 + yp;
    let mut phi = m as f64 * step;
    if denom.abs() > 1e-12 {
        let delta = 0.5 * (ym - yp) / denom;
        phi += delta.clamp(-0.5, 0.5) * step;
    }
    phi.rem_euclid(period)
}

/// Fine tempo search window, as a fraction of the coarse tempo on either side.
const FINE_RANGE: f64 = 0.03;
/// Weight of the bass-band comb when choosing the beat phase (kicks mark the beat; hi-hats often sit between).
const LOW_WEIGHT: f64 = 2.0;

/// Fine tempo and phase. Tempo: the full-band comb over b0 +- FINE_RANGE in 0.01 BPM steps. Phase: the phase that
/// maximises the full-band comb plus LOW_WEIGHT x the bass-band comb (each normalised to its maximum), refined by
/// parabolic interpolation. Confidence comes from the full-band comb.
fn fine_search(o: &[f32], low: &[f32], b0: f64, buf: &mut Vec<f64>) -> (f64, f64, f64) {
    let lo = (b0 * (1.0 - FINE_RANGE)).max(1.0);
    let hi = b0 * (1.0 + FINE_RANGE);
    let steps = ((hi - lo) / 0.01).round() as i32;
    let mut best_b = lo;
    let mut best_score = f64::NEG_INFINITY;
    for i in 0..=steps {
        let b = lo + 0.01 * i as f64;
        let (best, _) = comb(o, b, buf);
        if best > best_score {
            best_score = best;
            best_b = b;
        }
    }
    let mut low_buf = Vec::new();
    let (low_best, _) = comb(low, best_b, &mut low_buf);
    let (best, mean) = comb(o, best_b, buf);
    let conf = if best > 0.0 { ((best - mean) / best).clamp(0.0, 1.0) } else { 0.0 };
    if best > 0.0 && low_best > 0.0 && low_buf.len() == buf.len() {
        for (f, l) in buf.iter_mut().zip(&low_buf) {
            *f = *f / best + LOW_WEIGHT * *l / low_best;
        }
    }
    let period = ENVELOPE_RATE * 60.0 / best_b;
    let phi = refine_phase(buf, period, 0.5);
    (best_b, phi, conf)
}

/// Detect tempo and phase. None for silence, for audio shorter than 10 s, or when no period stands out
/// (confidence < 0.05).
pub fn detect(samples: &[f32], sample_rate: u32) -> Option<Detection> {
    let rate = sample_rate as f64;
    let total = samples.len() / 2;
    if total == 0 || (total as f64) / rate < 10.0 {
        return None;
    }
    let mut sum_sq = 0.0f64;
    for pair in samples.as_chunks::<2>().0 {
        let m = 0.5 * (pair[0] as f64 + pair[1] as f64);
        sum_sq += m * m;
    }
    if sum_sq / (total as f64) < 1e-8 {
        return None;
    }
    let (onset, low_nov) = analyse(samples, sample_rate);
    let n = onset.len();
    if n < 2000 {
        return None;
    }
    let b0 = coarse_bpm(&onset);
    let mut buf: Vec<f64> = Vec::new();
    let (bpm, phi, conf) = fine_search(&onset, &low_nov, b0, &mut buf);
    if conf < MIN_CONFIDENCE {
        return None;
    }
    let spb = 60.0 / bpm;
    let phase = ((phi + OFFSET) / ENVELOPE_RATE).rem_euclid(spb);
    let dur = n as f64 / ENVELOPE_RATE;
    let mut sums = [0.0f64; 4];
    for (k, slot) in sums.iter_mut().enumerate() {
        let mut j: i64 = 0;
        loop {
            let t = phase + (4 * j + k as i64) as f64 * spb;
            if t >= dur {
                break;
            }
            let f = (t * ENVELOPE_RATE).round() as isize;
            if f >= 0 && (f as usize) < n {
                *slot += low_nov[f as usize] as f64;
            }
            j += 1;
        }
    }
    let mut downbeat = 0usize;
    for k in 1..4 {
        if sums[k] > sums[downbeat] {
            downbeat = k;
        }
    }
    Some(Detection {
        spb,
        phase,
        downbeat: downbeat as u8,
        confidence: conf as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// (bpm, offset s, rate, hats) for the synthetic cases in the brief.
    const CASES: [(f64, f64, u32, bool); 6] = [
        (120.0, 0.30, 44100, true),
        (128.0, 0.05, 44100, true),
        (93.5, 1.10, 44100, true),
        (140.0, 0.00, 48000, true),
        (174.0, 0.20, 44100, true),
        (75.0, 0.60, 48000, false),
    ];

    /// Build an interleaved-stereo click track: kicks at offset + j*60/bpm, hi-hats halfway between beats.
    fn click_track(bpm: f64, offset_s: f64, secs: f64, rate: u32, accent: bool, hats: bool) -> Vec<f32> {
        let rate_f = rate as f64;
        let n = (secs * rate_f) as usize;
        let mut mono = vec![0.0f32; n];
        let period = 60.0 / bpm;
        let kick_len = (0.25 * rate_f) as usize;
        let hat_len = (0.05 * rate_f) as usize;
        let mut state: u32 = 0x9E37_79B9;
        let mut j: i64 = 0;
        loop {
            let t = offset_s + j as f64 * period;
            if t >= secs {
                break;
            }
            let start = (t * rate_f).round() as isize;
            let amp = if accent && j % 4 == 0 { 1.0 } else { 0.6 };
            for s in 0..kick_len {
                let tau = s as f64 / rate_f;
                let v = (2.0 * PI * 55.0 * tau).sin() * (-tau / 0.06).exp() * amp;
                let idx = start + s as isize;
                if idx >= 0 && (idx as usize) < n {
                    mono[idx as usize] += v as f32;
                }
            }
            if hats {
                let hs = ((t + period * 0.5) * rate_f).round() as isize;
                for s in 0..hat_len {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let noise = (state as f64 / u32::MAX as f64) * 2.0 - 1.0;
                    let tau = s as f64 / rate_f;
                    let v = noise * (-tau / 0.01).exp() * 0.15;
                    let idx = hs + s as isize;
                    if idx >= 0 && (idx as usize) < n {
                        mono[idx as usize] += v as f32;
                    }
                }
            }
            j += 1;
        }
        let mut out = vec![0.0f32; n * 2];
        for i in 0..n {
            let v = mono[i].clamp(-1.0, 1.0);
            out[2 * i] = v;
            out[2 * i + 1] = v;
        }
        out
    }

    /// Detect one synthetic case, asserting the brief's bpm / phase / downbeat tolerances.
    fn check_case(i: usize, case: (f64, f64, u32, bool)) {
        let (bpm, off, rate, hats) = case;
        let s = click_track(bpm, off, 60.0, rate, true, hats);
        let d = detect(&s, rate).expect("case should be detected");
        let det_bpm = 60.0 / d.spb;
        let bpm_err = (det_bpm - bpm).abs();
        let dd = (d.phase - off).rem_euclid(d.spb);
        let perr = dd.min(d.spb - dd);
        let dt = d.phase + d.downbeat as f64 * d.spb;
        let db = (dt - off).rem_euclid(4.0 * d.spb);
        let dberr = db.min(4.0 * d.spb - db);
        println!(
            "case {i} ({bpm}@{rate}): bpm={det_bpm:.4} err={bpm_err:.5} phase_err={perr:.5} downbeat_err={dberr:.5} db={} conf={:.3}",
            d.downbeat, d.confidence
        );
        assert!(bpm_err <= 0.05, "case {i}: bpm error {bpm_err}");
        assert!(perr <= 0.010, "case {i}: phase error {perr}");
        assert!(dberr <= 0.010, "case {i}: downbeat error {dberr}");
    }

    #[test]
    fn synthetic_cases() {
        for (i, case) in CASES.iter().enumerate() {
            check_case(i, *case);
        }
    }

    #[test]
    fn silence_returns_none() {
        let s = vec![0.0f32; 60 * 44100 * 2];
        assert!(detect(&s, 44100).is_none());
    }

    #[test]
    fn short_track_returns_none() {
        let s = click_track(120.0, 0.10, 5.0, 44100, true, true);
        assert!(detect(&s, 44100).is_none());
    }

    #[test]
    fn envelope_frame_count() {
        let s = click_track(120.0, 0.30, 10.0, 44100, true, true);
        let e = onset_envelope(&s, 44100);
        assert!((1999..=2001).contains(&e.len()), "got {} frames", e.len());
    }
}