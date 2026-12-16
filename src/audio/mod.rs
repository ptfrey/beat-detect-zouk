use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::{Path, PathBuf};

use symphonia::core::audio::conv::FromSample;
use symphonia::core::audio::sample::Sample;
use symphonia::core::audio::{Audio, AudioBuffer, GenericAudioBufferRef};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::FormatOptions;
use symphonia::core::formats::TrackType;
use symphonia::core::formats::probe::Hint;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Target sample rate for beat analysis (matches [`crate::grid::beat_ai::mel::SAMPLE_RATE`]).
const ANALYSIS_SAMPLE_RATE: u32 = 22_050;

/// Decoded interleaved stereo audio (`[L0, R0, L1, R1, ...]`).
pub struct TrackAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Decoded audio reduced directly to mono at 22 050 Hz for neural beat analysis, avoiding the
/// intermediate full-rate stereo allocation (4x smaller memory footprint).
pub struct AnalysisAudio {
    pub mono_22k: Vec<f32>,
    pub sample_rate: u32,
    pub frames: usize,
}

impl AnalysisAudio {
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frames as f64 / f64::from(self.sample_rate)
        }
    }
}

impl TrackAudio {
    pub fn frames(&self) -> usize {
        self.samples.len() / 2
    }

    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frames() as f64 / f64::from(self.sample_rate)
        }
    }
}

/// Basic metadata read from an audio file's tags.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct TrackInfo {
    pub path: PathBuf,
    pub artist: String,
    pub title: String,
    pub duration_secs: f64,
    #[serde(default)]
    pub tag_bpm: Option<f64>,
    #[serde(default)]
    pub tag_key: String,
}

/// Decode any audio file supported by `symphonia` into interleaved stereo `f32` samples.
pub fn decode_file(path: &Path) -> Result<TrackAudio, String> {
    let file = File::open(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }

    let fmt_opts: FormatOptions = Default::default();
    let meta_opts: MetadataOptions = Default::default();

    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, fmt_opts, meta_opts)
        .map_err(|e| format!("{}: {}", path.display(), e))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| format!("{}: no audio track", path.display()))?;

    let track_id = track.id;
    let cp = track
        .codec_params
        .as_ref()
        .ok_or_else(|| format!("{}: missing codec parameters", path.display()))?;
    let audio_cp = cp
        .audio()
        .ok_or_else(|| format!("{}: not an audio track", path.display()))?;

    let mut sample_rate: Option<u32> = audio_cp.sample_rate;

    let dec_opts: AudioDecoderOptions = Default::default();
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_cp, &dec_opts)
        .map_err(|e| format!("{}: {}", path.display(), e))?;

    let mut samples: Vec<f32> = Vec::new();
    if let Some(frames) = track.num_frames {
        samples.reserve((frames as usize).saturating_mul(2));
    }

    let mut scratch: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::ResetRequired) => break,
            Err(e) => return Err(format!("{}: {}", path.display(), e)),
        };

        if packet.track_id != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let frames = audio_buf.frames();
                if frames == 0 {
                    continue;
                }
                let channels = audio_buf.spec().channels().count().max(1);
                if sample_rate.is_none() {
                    sample_rate = Some(audio_buf.spec().rate());
                }

                if channels == 2 {
                    let old_len = samples.len();
                    samples.resize(old_len + frames * 2, 0.0f32);
                    audio_buf.copy_to_slice_interleaved::<f32, _>(&mut samples[old_len..]);
                } else {
                    let needed = audio_buf.samples_interleaved();
                    scratch.resize(needed, 0.0f32);
                    audio_buf.copy_to_slice_interleaved::<f32, _>(&mut scratch);
                    samples.reserve(frames * 2);
                    if channels == 1 {
                        for &l in &scratch[..frames] {
                            samples.push(l);
                            samples.push(l);
                        }
                    } else {
                        for frame in 0..frames {
                            let base = frame * channels;
                            samples.push(scratch[base]);
                            samples.push(scratch[base + 1]);
                        }
                    }
                }
            }
            Err(Error::DecodeError(_)) => continue,
            Err(Error::IoError(_)) => continue,
            Err(Error::ResetRequired) => break,
            Err(e) => return Err(format!("{}: {}", path.display(), e)),
        }
    }

    let sample_rate =
        sample_rate.ok_or_else(|| format!("{}: unknown sample rate", path.display()))?;

    if samples.is_empty() {
        return Err(format!("{}: no decoded frames", path.display()));
    }

    Ok(TrackAudio { samples, sample_rate })
}

/// Stream planar samples from a `symphonia` `AudioBuffer<S>` directly into `mono_22k` in a single
/// pass without intermediate interleaved or per-packet mono allocations, bit-identical to
/// `mel::decimate(&decode_file(path)?.samples, sample_rate)`.
#[inline]
fn ingest_planar<S>(
    buf: &AudioBuffer<S>,
    rate: u32,
    mono_22k: &mut Vec<f32>,
    pending_44k: &mut Option<f32>,
    total_frames: &mut u64,
    next_out_n: &mut u64,
) where
    S: Sample,
    f32: FromSample<S>,
{
    let channels = buf.spec().channels().count().max(1);
    if channels == 1 {
        let Some(p0) = buf.plane(0) else { return };
        let frames = p0.len();
        if frames == 0 {
            return;
        }
        match rate {
            ANALYSIS_SAMPLE_RATE => {
                mono_22k.reserve(frames);
                for &s in p0 {
                    mono_22k.push(f32::from_sample(s));
                }
            }
            44_100 => {
                let mut idx = 0usize;
                if let Some(prev) = pending_44k.take() {
                    mono_22k.push(0.5 * (prev + f32::from_sample(p0[0])));
                    idx = 1;
                }
                let rem = &p0[idx..];
                let (pairs, tail) = rem.as_chunks::<2>();
                mono_22k.reserve(pairs.len());
                for &[a, b] in pairs {
                    mono_22k.push(0.5 * (f32::from_sample(a) + f32::from_sample(b)));
                }
                if let Some(&last) = tail.first() {
                    *pending_44k = Some(f32::from_sample(last));
                }
            }
            other_rate => {
                let base = *total_frames;
                let end = base + frames as u64;
                let rate_u64 = u64::from(other_rate);
                let target_u64 = u64::from(ANALYSIS_SAMPLE_RATE);
                loop {
                    let src = *next_out_n * rate_u64 / target_u64;
                    if src >= end {
                        break;
                    }
                    mono_22k.push(f32::from_sample(p0[(src - base) as usize]));
                    *next_out_n += 1;
                }
            }
        }
        *total_frames += frames as u64;
    } else if let (Some(l), Some(r)) = (buf.plane(0), buf.plane(1)) {
        let frames = l.len().min(r.len());
        if frames == 0 {
            return;
        }
        let l = &l[..frames];
        let r = &r[..frames];
        match rate {
            ANALYSIS_SAMPLE_RATE => {
                mono_22k.reserve(frames);
                for (&a, &b) in l.iter().zip(r.iter()) {
                    mono_22k.push(0.5 * (f32::from_sample(a) + f32::from_sample(b)));
                }
            }
            44_100 => {
                let mut idx = 0usize;
                if let Some(prev) = pending_44k.take() {
                    let m0 = 0.5 * (f32::from_sample(l[0]) + f32::from_sample(r[0]));
                    mono_22k.push(0.5 * (prev + m0));
                    idx = 1;
                }
                let (lp, lt) = l[idx..].as_chunks::<2>();
                let (rp, rt) = r[idx..].as_chunks::<2>();
                mono_22k.reserve(lp.len());
                for (&[l0, l1], &[r0, r1]) in lp.iter().zip(rp.iter()) {
                    let m0 = 0.5 * (f32::from_sample(l0) + f32::from_sample(r0));
                    let m1 = 0.5 * (f32::from_sample(l1) + f32::from_sample(r1));
                    mono_22k.push(0.5 * (m0 + m1));
                }
                if let (Some(&ll), Some(&rl)) = (lt.first(), rt.first()) {
                    *pending_44k = Some(0.5 * (f32::from_sample(ll) + f32::from_sample(rl)));
                }
            }
            other_rate => {
                let base = *total_frames;
                let end = base + frames as u64;
                let rate_u64 = u64::from(other_rate);
                let target_u64 = u64::from(ANALYSIS_SAMPLE_RATE);
                loop {
                    let src = *next_out_n * rate_u64 / target_u64;
                    if src >= end {
                        break;
                    }
                    let i = (src - base) as usize;
                    mono_22k.push(0.5 * (f32::from_sample(l[i]) + f32::from_sample(r[i])));
                    *next_out_n += 1;
                }
            }
        }
        *total_frames += frames as u64;
    }
}

/// Decode any audio file supported by `symphonia` directly into mono `f32` samples at 22 050 Hz,
/// bit-identical to `mel::decimate(&decode_file(path)?.samples, sample_rate)`.
pub fn decode_for_analysis(path: &Path) -> Result<AnalysisAudio, String> {
    let file = File::open(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| format!("{}: {}", path.display(), e))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| format!("{}: no audio track", path.display()))?;

    let track_id = track.id;
    let cp = track
        .codec_params
        .as_ref()
        .ok_or_else(|| format!("{}: missing codec parameters", path.display()))?;
    let audio_cp = cp
        .audio()
        .ok_or_else(|| format!("{}: not an audio track", path.display()))?;

    let mut sample_rate: Option<u32> = audio_cp.sample_rate;

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_cp, &AudioDecoderOptions::default())
        .map_err(|e| format!("{}: {}", path.display(), e))?;

    let mut mono_22k: Vec<f32> = Vec::new();
    if let (Some(frames), Some(rate)) = (track.num_frames, sample_rate)
        && rate > 0
    {
        let est = (frames.saturating_mul(u64::from(ANALYSIS_SAMPLE_RATE)) / u64::from(rate)) as usize;
        mono_22k.reserve(est + 1024);
    }

    let mut scratch: Vec<f32> = Vec::new();
    let mut pkt_mono: Vec<f32> = Vec::new();
    let mut total_frames: u64 = 0;
    let mut pending_44k: Option<f32> = None;
    let mut next_out_n: u64 = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::ResetRequired) => break,
            Err(e) => return Err(format!("{}: {}", path.display(), e)),
        };

        if packet.track_id != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let frames = audio_buf.frames();
                if frames == 0 {
                    continue;
                }
                let rate = *sample_rate.get_or_insert_with(|| audio_buf.spec().rate());
                if rate == 0 {
                    total_frames += frames as u64;
                    continue;
                }

                // Single-pass zero-copy planar fast paths covering MP3, FLAC, WAV, AAC, Vorbis, ALAC.
                match audio_buf {
                    GenericAudioBufferRef::F32(buf) => ingest_planar(
                        buf,
                        rate,
                        &mut mono_22k,
                        &mut pending_44k,
                        &mut total_frames,
                        &mut next_out_n,
                    ),
                    GenericAudioBufferRef::S16(buf) => ingest_planar(
                        buf,
                        rate,
                        &mut mono_22k,
                        &mut pending_44k,
                        &mut total_frames,
                        &mut next_out_n,
                    ),
                    GenericAudioBufferRef::S24(buf) => ingest_planar(
                        buf,
                        rate,
                        &mut mono_22k,
                        &mut pending_44k,
                        &mut total_frames,
                        &mut next_out_n,
                    ),
                    GenericAudioBufferRef::S32(buf) => ingest_planar(
                        buf,
                        rate,
                        &mut mono_22k,
                        &mut pending_44k,
                        &mut total_frames,
                        &mut next_out_n,
                    ),
                    GenericAudioBufferRef::F64(buf) => ingest_planar(
                        buf,
                        rate,
                        &mut mono_22k,
                        &mut pending_44k,
                        &mut total_frames,
                        &mut next_out_n,
                    ),
                    other => {
                        let channels = other.spec().channels().count().max(1);
                        let needed = other.samples_interleaved();
                        scratch.resize(needed, 0.0f32);
                        other.copy_to_slice_interleaved::<f32, _>(&mut scratch);
                        pkt_mono.clear();
                        if channels == 1 {
                            pkt_mono.extend_from_slice(&scratch[..frames]);
                        } else {
                            pkt_mono.reserve(frames);
                            for frame in 0..frames {
                                let base = frame * channels;
                                pkt_mono.push(0.5 * (scratch[base] + scratch[base + 1]));
                            }
                        }
                        let mono_slice = pkt_mono.as_slice();
                        match rate {
                            ANALYSIS_SAMPLE_RATE => mono_22k.extend_from_slice(mono_slice),
                            44_100 => {
                                let mut idx = 0usize;
                                if let Some(prev) = pending_44k.take() {
                                    mono_22k.push(0.5 * (prev + mono_slice[0]));
                                    idx = 1;
                                }
                                let (pairs, tail) = mono_slice[idx..].as_chunks::<2>();
                                mono_22k.reserve(pairs.len());
                                for &[a, b] in pairs {
                                    mono_22k.push(0.5 * (a + b));
                                }
                                if let Some(&last) = tail.first() {
                                    pending_44k = Some(last);
                                }
                            }
                            other_rate => {
                                let base = total_frames;
                                let end = base + mono_slice.len() as u64;
                                let rate_u64 = u64::from(other_rate);
                                let target_u64 = u64::from(ANALYSIS_SAMPLE_RATE);
                                loop {
                                    let src = next_out_n * rate_u64 / target_u64;
                                    if src >= end {
                                        break;
                                    }
                                    mono_22k.push(mono_slice[(src - base) as usize]);
                                    next_out_n += 1;
                                }
                            }
                        }
                        total_frames += mono_slice.len() as u64;
                    }
                }
            }
            Err(Error::DecodeError(_)) => continue,
            Err(Error::IoError(_)) => continue,
            Err(Error::ResetRequired) => break,
            Err(e) => return Err(format!("{}: {}", path.display(), e)),
        }
    }

    let sample_rate =
        sample_rate.ok_or_else(|| format!("{}: unknown sample rate", path.display()))?;

    if total_frames == 0 {
        return Err(format!("{}: no decoded frames", path.display()));
    }

    if sample_rate != ANALYSIS_SAMPLE_RATE && sample_rate != 44_100 && sample_rate > 0 {
        let exact_out = (total_frames * u64::from(ANALYSIS_SAMPLE_RATE) / u64::from(sample_rate)) as usize;
        mono_22k.truncate(exact_out);
    }

    Ok(AnalysisAudio { mono_22k, sample_rate, frames: total_frames as usize })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{WavSpec, WavWriter};

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("beat_detect_audio_{}_{}.wav", name, std::process::id()))
    }

    #[test]
    fn mono_16bit_sine() {
        let path = temp_path("mono16");
        let spec = WavSpec {
            channels: 1,
            sample_rate: 44100,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let n = 2000usize;
        let mut w = WavWriter::create(&path, spec).unwrap();
        for i in 0..n {
            let s = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44100.0).sin() * 0.5;
            w.write_sample((s * i16::MAX as f32) as i16).unwrap();
        }
        w.finalize().unwrap();

        let audio = decode_file(&path).unwrap();
        assert_eq!(audio.sample_rate, 44100);
        assert_eq!(audio.frames(), n);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn missing_file_errors() {
        let path = std::env::temp_dir().join("beat_detect_does_not_exist_12345.wav");
        assert!(decode_file(&path).is_err());
    }

    #[test]
    fn decode_for_analysis_matches_decode_and_decimate_bit_identically() {
        use crate::grid::beat_ai::mel;
        for (rate, channels, n) in [
            (22_050u32, 1u16, 1500usize),
            (22_050, 2, 1501),
            (44_100, 1, 5003), // odd frame count crossing packet boundaries
            (44_100, 2, 5003),
            (48_000, 2, 5003),
        ] {
            let path = temp_path(&format!("ana_{rate}_{channels}"));
            let spec = WavSpec {
                channels,
                sample_rate: rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut w = WavWriter::create(&path, spec).unwrap();
            for i in 0..n {
                let l = (i as f32 * 0.13).sin() * 0.6;
                w.write_sample(l).unwrap();
                if channels == 2 {
                    let r = (i as f32 * 0.29).cos() * 0.4;
                    w.write_sample(r).unwrap();
                }
            }
            w.finalize().unwrap();

            let full = decode_file(&path).unwrap();
            let want = mel::decimate(&full.samples, full.sample_rate);
            let fast = decode_for_analysis(&path).unwrap();
            assert_eq!(fast.sample_rate, full.sample_rate, "{rate}/{channels}");
            assert_eq!(fast.frames, full.frames(), "{rate}/{channels}");
            assert_eq!(fast.mono_22k.len(), want.len(), "{rate}/{channels}");
            for (k, (&a, &b)) in fast.mono_22k.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{rate}/{channels} sample {k}: {a} vs {b}");
            }
            let _ = std::fs::remove_file(&path);
        }
        // Also verify 16-bit and 24-bit integer planar fast paths match decode_file + decimate bit-identically.
        for bits in [16u16, 24u16] {
            let path = temp_path(&format!("ana_int{bits}"));
            let spec = WavSpec {
                channels: 2,
                sample_rate: 44_100,
                bits_per_sample: bits,
                sample_format: hound::SampleFormat::Int,
            };
            let max_v = ((1i64 << (bits - 1)) - 1) as f64;
            let mut w = WavWriter::create(&path, spec).unwrap();
            for i in 0..4099usize {
                let l = ((i as f64 * 0.13).sin() * 0.6 * max_v) as i32;
                let r = ((i as f64 * 0.29).cos() * 0.4 * max_v) as i32;
                if bits == 16 {
                    w.write_sample(l as i16).unwrap();
                    w.write_sample(r as i16).unwrap();
                } else {
                    w.write_sample(l).unwrap();
                    w.write_sample(r).unwrap();
                }
            }
            w.finalize().unwrap();
            let full = decode_file(&path).unwrap();
            let want = mel::decimate(&full.samples, full.sample_rate);
            let fast = decode_for_analysis(&path).unwrap();
            assert_eq!(fast.mono_22k.len(), want.len(), "int{bits}");
            for (k, (&a, &b)) in fast.mono_22k.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "int{bits} sample {k}: {a} vs {b}");
            }
            let _ = std::fs::remove_file(&path);
        }
    }
}
