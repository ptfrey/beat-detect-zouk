//! Log-mel front end of the Beat This! network (`LogMelSpect`): mono at 22 050 Hz, 1024-point
//! Hann STFT with hop 441 (50 frames/s) centred with reflect padding, magnitude divided by
//! sqrt(1024), 128 Slaney mel bands over 30..11 000 Hz (unnormalised triangles), then
//! `ln(1 + 1000 x)`.

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

pub const SAMPLE_RATE: u32 = 22_050;
pub const N_FFT: usize = 1024;
pub const HOP: usize = 441;
pub const N_MELS: usize = 128;
/// Spectrogram frames per second (22 050 / 441).
pub const FPS: f64 = 50.0;
const N_BINS: usize = N_FFT / 2 + 1;
const F_MIN: f64 = 30.0;
const F_MAX: f64 = 11_000.0;
const LOG_MULTIPLIER: f32 = 1000.0;

/// Log-mel spectrogram of interleaved stereo `samples` at `sample_rate`: `frames * N_MELS` values, frame-major.
pub fn log_mel(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    spectrogram(&decimate(samples, sample_rate))
}

/// [`log_mel`] of samples that are already mono (one stem, say).
pub fn log_mel_mono(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    spectrogram(&decimate_mono(samples, sample_rate))
}

/// Fast mono decimation to 22 050 Hz (without a band-limiting filter):
/// 44 100 Hz averages each pair of stereo frames; any other rate takes the frame at floor(n * rate / 22 050).
pub fn decimate(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    resample(samples.len() / 2, sample_rate, |i| 0.5 * (samples[2 * i] + samples[2 * i + 1]))
}

/// [`decimate`] for samples that are already mono.
pub fn decimate_mono(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    resample(samples.len(), sample_rate, |i| samples[i])
}

/// The rate change of [`decimate`], over `frames` mono frames read through `mono`.
fn resample(frames: usize, sample_rate: u32, mono: impl Fn(usize) -> f32) -> Vec<f32> {
    match sample_rate {
        SAMPLE_RATE => (0..frames).map(mono).collect(),
        44_100 => (0..frames / 2).map(|n| 0.5 * (mono(2 * n) + mono(2 * n + 1))).collect(),
        0 => Vec::new(),
        rate => {
            let out = (frames as u64 * SAMPLE_RATE as u64 / rate as u64) as usize;
            (0..out).map(|n| mono((n as u64 * rate as u64 / SAMPLE_RATE as u64) as usize)).collect()
        }
    }
}

/// Low-band level per frame of a [`log_mel`] spectrogram: the mean of its 10 lowest mel bands (about 30-200 Hz,
/// where kick and bass sit).
pub fn low_band(spect: &[f32]) -> Vec<f32> {
    spect.as_chunks::<N_MELS>().0.iter().map(|frame| frame[..10].iter().sum::<f32>() / 10.0).collect()
}

/// Number of spectrogram frames for `len` samples at 22 050 Hz (centred STFT).
pub fn frame_count(len: usize) -> usize {
    if len == 0 { 0 } else { 1 + len / HOP }
}

/// Slaney mel scale: linear below 1 kHz, logarithmic above.
fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 { 3.0 * f / 200.0 } else { 15.0 + 27.0 * (f / 1000.0).ln() / 6.4f64.ln() }
}

fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 { 200.0 * m / 3.0 } else { 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp() }
}

/// The filters as each band's nonzero span: (first bin, weights from there). Summing only the span gives the very
/// same energies as the full rows (the skipped terms are exact zeros) at a fraction of the work.
fn sparse_filters() -> Vec<(usize, Vec<f32>)> {
    let filters = mel_filters();
    let (rows, _) = filters.as_chunks::<N_BINS>();
    rows.iter()
        .map(|row| {
            let first = row.iter().position(|&w| w > 0.0).unwrap_or(0);
            let end = row.iter().rposition(|&w| w > 0.0).map_or(first, |last| last + 1);
            (first, row[first..end].to_vec())
        })
        .collect()
}

/// Triangular filters, `N_MELS` rows of `N_BINS` weights (torchaudio `melscale_fbanks`, norm None, Slaney scale).
fn mel_filters() -> Vec<f32> {
    let m_min = hz_to_mel(F_MIN);
    let m_max = hz_to_mel(F_MAX);
    let points: Vec<f64> = (0..N_MELS + 2)
        .map(|i| mel_to_hz(m_min + (m_max - m_min) * i as f64 / (N_MELS + 1) as f64))
        .collect();
    let mut fb = vec![0.0f32; N_MELS * N_BINS];
    for b in 0..N_BINS {
        let f = b as f64 * (SAMPLE_RATE as f64 / 2.0) / (N_BINS - 1) as f64;
        for m in 0..N_MELS {
            let down = (f - points[m]) / (points[m + 1] - points[m]);
            let up = (points[m + 2] - f) / (points[m + 2] - points[m + 1]);
            fb[m * N_BINS + b] = down.min(up).max(0.0) as f32;
        }
    }
    fb
}

/// Precomputed FFT plan, periodic Hann window, and flattened sparse mel filterbank shared across
/// all spectrogram calls.
struct SpectPlan {
    window: [f32; N_FFT],
    /// Hann window pre-scaled by `0.5` for paired 2-in-1 real FFT frames (eliminates per-bin `0.5 *`).
    window_half: [f32; N_FFT],
    fft: Arc<dyn Fft<f32>>,
    scratch_len: usize,
    filter_first: [usize; N_MELS],
    filter_ranges: [(usize, usize); N_MELS],
    /// Sparse triangular mel weights pre-scaled by `LOG_MULTIPLIER` (1000.0).
    filter_weights_scaled: Vec<f32>,
}

fn spect_plan() -> &'static SpectPlan {
    static PLAN: OnceLock<SpectPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        // Periodic Hann window, scaled by 1 / sqrt(N_FFT) (matches torchaudio normalized="frame_length").
        let scale = 1.0 / (N_FFT as f64).sqrt();
        let window: [f32; N_FFT] = std::array::from_fn(|n| {
            ((0.5 - 0.5 * (2.0 * PI * n as f64 / N_FFT as f64).cos()) * scale) as f32
        });
        let window_half = std::array::from_fn(|n| 0.5 * window[n]);
        let fft = FftPlanner::<f32>::new().plan_fft_forward(N_FFT);
        let scratch_len = fft.get_inplace_scratch_len();
        let sparse = sparse_filters();
        let mut filter_first = [0usize; N_MELS];
        let mut filter_ranges = [(0usize, 0usize); N_MELS];
        let mut filter_weights_scaled = Vec::with_capacity(N_BINS * 2);
        for (m, (first, weights)) in sparse.into_iter().enumerate() {
            let start = filter_weights_scaled.len();
            filter_weights_scaled.extend(weights.into_iter().map(|w| w * LOG_MULTIPLIER));
            filter_first[m] = first;
            filter_ranges[m] = (start, filter_weights_scaled.len());
        }
        SpectPlan {
            window,
            window_half,
            fft,
            scratch_len,
            filter_first,
            filter_ranges,
            filter_weights_scaled,
        }
    })
}

#[inline]
fn reflect_sample(audio: &[f32], i: isize) -> f32 {
    let len = audio.len() as isize;
    if len == 1 {
        return audio[0];
    }
    let mut j = i;
    while j < 0 || j >= len {
        if j < 0 {
            j = -j;
        }
        if j >= len {
            j = 2 * (len - 1) - j;
        }
    }
    audio[j as usize]
}

#[inline]
fn apply_mel_row(plan: &SpectPlan, mag: &[f32; N_BINS], row: &mut [f32]) {
    let weights_all = &plan.filter_weights_scaled;
    let row = &mut row[..N_MELS];
    for m in 0..N_MELS {
        let first = plan.filter_first[m];
        let (ws, we) = plan.filter_ranges[m];
        let w = &weights_all[ws..we];
        let x = &mag[first..first + w.len()];
        let mut energy = 0.0f32;
        for (&wi, &xi) in w.iter().zip(x.iter()) {
            energy += wi * xi;
        }
        row[m] = energy.ln_1p();
    }
}

/// Log-mel spectrogram of mono `audio` at 22 050 Hz.
///
/// Packs two real STFT frames per complex FFT (`z = x + i*y`) to halve FFT work, uses direct slice
/// indexing on interior frames, and caches the FFT plan, pre-scaled Hann windows, and flat sparse
/// filterbank.
pub fn spectrogram(audio: &[f32]) -> Vec<f32> {
    let frames = frame_count(audio.len());
    if frames == 0 {
        return Vec::new();
    }
    let plan = spect_plan();
    let window = &plan.window;
    let window_half = &plan.window_half;
    let pad = N_FFT / 2;
    let len = audio.len() as isize;

    let mut buf = [Complex::new(0.0f32, 0.0); N_FFT];
    let mut scratch = vec![Complex::new(0.0f32, 0.0); plan.scratch_len];
    let mut mag_a = [0.0f32; N_BINS];
    let mut mag_b = [0.0f32; N_BINS];
    let mut out = vec![0.0f32; frames * N_MELS];

    let mut f = 0usize;
    while f + 1 < frames {
        let start_a = (f * HOP) as isize - pad as isize;
        let start_b = ((f + 1) * HOP) as isize - pad as isize;
        if start_a >= 0 && start_b + N_FFT as isize <= len {
            let sa = &audio[start_a as usize..start_a as usize + N_FFT];
            let sb = &audio[start_b as usize..start_b as usize + N_FFT];
            for n in 0..N_FFT {
                let w = window_half[n];
                buf[n] = Complex::new(sa[n] * w, sb[n] * w);
            }
        } else {
            for n in 0..N_FFT {
                let w = window_half[n];
                let a = if start_a >= 0 && start_a + N_FFT as isize <= len {
                    audio[start_a as usize + n]
                } else {
                    reflect_sample(audio, start_a + n as isize)
                };
                let b = if start_b >= 0 && start_b + N_FFT as isize <= len {
                    audio[start_b as usize + n]
                } else {
                    reflect_sample(audio, start_b + n as isize)
                };
                buf[n] = Complex::new(a * w, b * w);
            }
        }

        plan.fft.process_with_scratch(&mut buf, &mut scratch);

        mag_a[0] = 2.0 * buf[0].re.abs();
        mag_b[0] = 2.0 * buf[0].im.abs();
        mag_a[N_FFT / 2] = 2.0 * buf[N_FFT / 2].re.abs();
        mag_b[N_FFT / 2] = 2.0 * buf[N_FFT / 2].im.abs();
        let fwd = &buf[1..N_FFT / 2];
        let rev = &buf[N_FFT / 2 + 1..N_FFT];
        let ma = &mut mag_a[1..N_FFT / 2];
        let mb = &mut mag_b[1..N_FFT / 2];
        for ((&a, &b), (da, db)) in fwd.iter().zip(rev.iter().rev()).zip(ma.iter_mut().zip(mb.iter_mut())) {
            let xa_re = a.re + b.re;
            let xa_im = a.im - b.im;
            let xb_re = a.im + b.im;
            let xb_im = b.re - a.re;
            *da = (xa_re * xa_re + xa_im * xa_im).sqrt();
            *db = (xb_re * xb_re + xb_im * xb_im).sqrt();
        }

        apply_mel_row(plan, &mag_a, &mut out[f * N_MELS..(f + 1) * N_MELS]);
        apply_mel_row(plan, &mag_b, &mut out[(f + 1) * N_MELS..(f + 2) * N_MELS]);
        f += 2;
    }

    if f < frames {
        let start = (f * HOP) as isize - pad as isize;
        if start >= 0 && start + N_FFT as isize <= len {
            let sa = &audio[start as usize..start as usize + N_FFT];
            for n in 0..N_FFT {
                buf[n] = Complex::new(sa[n] * window[n], 0.0);
            }
        } else {
            for n in 0..N_FFT {
                buf[n] = Complex::new(reflect_sample(audio, start + n as isize) * window[n], 0.0);
            }
        }
        plan.fft.process_with_scratch(&mut buf, &mut scratch);
        for k in 0..N_BINS {
            let c = buf[k];
            mag_a[k] = (c.re * c.re + c.im * c.im).sqrt();
        }
        apply_mel_row(plan, &mag_a, &mut out[f * N_MELS..(f + 1) * N_MELS]);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_counts_follow_the_centred_stft() {
        assert_eq!(frame_count(0), 0);
        assert_eq!(frame_count(1), 1);
        assert_eq!(frame_count(441), 2);
        assert_eq!(spectrogram(&vec![0.0; 22_050]).len(), 51 * N_MELS);
    }

    #[test]
    fn decimation_handles_common_sample_rates() {
        // stereo frames (l, r) = (n, -n / 2): mono = n / 4
        let stereo: Vec<f32> = (0..8).flat_map(|n| [n as f32, -(n as f32) / 2.0]).collect();
        assert_eq!(decimate(&stereo, 22_050), vec![0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]);
        // 44.1 kHz: mean of each pair of frames
        assert_eq!(decimate(&stereo, 44_100), vec![0.125, 0.625, 1.125, 1.625]);
        // 48 kHz: frame floor(n * 48000 / 22050), no filtering
        assert_eq!(decimate(&stereo, 48_000), vec![0.0, 0.5, 1.0]);
        assert!(decimate(&stereo, 0).is_empty());
    }

    #[test]
    fn mono_decimation_matches_the_stereo_one() {
        // A stem arrives as mono (l + r) / 2; decimating it must give the very values the stereo path gives.
        let stereo: Vec<f32> = (0..1000).flat_map(|n| [(n as f32 * 0.37).sin(), (n as f32 * 0.11).cos()]).collect();
        let mono: Vec<f32> = stereo.chunks(2).map(|f| 0.5 * (f[0] + f[1])).collect();
        for rate in [22_050, 44_100, 48_000, 0] {
            assert_eq!(decimate_mono(&mono, rate), decimate(&stereo, rate), "{rate} Hz");
        }
    }

    /// Reference values from Beat This!'s `LogMelSpect` (torchaudio) for the same 2 s test signal.
    #[test]
    fn matches_the_torchaudio_reference() {
        let n = 44_100;
        let mut x: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 22_050.0;
                0.3 * (2.0 * PI * 220.0 * t).sin() + 0.1 * (2.0 * PI * 3000.0 * t).sin()
            })
            .collect();
        for k in (0..n).step_by(11_025) {
            for j in 0..200.min(n - k) {
                x[k + j] += 0.5 * (-(j as f64) / 30.0).exp();
            }
        }
        let x: Vec<f32> = x.iter().map(|v| *v as f32).collect();
        let s = spectrogram(&x);
        assert_eq!(s.len(), 101 * N_MELS);
        let expected = [
            (0, [7.14206, 5.42306, 2.11992, 6.1508, 3.00293]),
            (10, [0.70371, 2.24735, 0.01237, 3.09393, 0.00034]),
            (50, [6.20515, 5.29193, 4.18431, 4.36017, 4.65582]),
            (100, [5.93425, 5.89571, 2.37019, 5.73481, 2.84071]),
        ];
        for (frame, values) in expected {
            for (m, want) in [0, 10, 40, 80, 127].into_iter().zip(values) {
                let got = s[frame * N_MELS + m];
                assert!((got - want).abs() < 2e-3, "frame {frame} mel {m}: {got} vs {want}");
            }
        }
        let sum: f32 = s.iter().sum();
        assert!((sum - 10_622.739).abs() < 1.0, "sum {sum}");
    }

    #[test]
    fn sparse_filters_sum_like_the_full_rows() {
        let dense = mel_filters();
        let mag: Vec<f32> = (0..N_BINS).map(|b| ((b * 7919) % 1000) as f32 / 37.0).collect();
        for (m, (first, weights)) in sparse_filters().iter().enumerate() {
            assert!(!weights.is_empty(), "band {m} is empty");
            let full: f32 = dense[m * N_BINS..(m + 1) * N_BINS].iter().zip(&mag).map(|(w, x)| w * x).sum();
            let span: f32 = weights.iter().zip(&mag[*first..]).map(|(w, x)| w * x).sum();
            assert_eq!(full.to_bits(), span.to_bits(), "band {m}: {full} vs {span}");
        }
    }

    #[test]
    fn slaney_mel_scale_round_trips() {
        for f in [30.0, 500.0, 999.0, 1000.0, 4000.0, 11_000.0] {
            assert!((mel_to_hz(hz_to_mel(f)) - f).abs() < 1e-6 * f);
        }
        assert!((hz_to_mel(1000.0) - 15.0).abs() < 1e-12);
    }
}
