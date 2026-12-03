pub mod stems;

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::{Path, PathBuf};

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::FormatOptions;
use symphonia::core::formats::TrackType;
use symphonia::core::formats::probe::Hint;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Decoded interleaved stereo audio (`[L0, R0, L1, R1, ...]`).
pub struct TrackAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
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
                let channels = audio_buf.spec().channels().count().max(1);
                let needed = audio_buf.samples_interleaved();
                scratch.resize(needed, 0.0f32);
                audio_buf.copy_to_slice_interleaved::<f32, _>(&mut scratch);

                if sample_rate.is_none() {
                    sample_rate = Some(audio_buf.spec().rate());
                }

                for frame in 0..frames {
                    let base = frame * channels;
                    let l = scratch[base];
                    let r = if channels >= 2 { scratch[base + 1] } else { l };
                    samples.push(l);
                    samples.push(r);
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
}
