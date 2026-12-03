//! VirtualDJ stems files (`<track>.vdjstems`, "Stems 2.0").
//!
//! VirtualDJ caches the stems it separates in a Matroska file next to the track, named after the full track file
//! name plus `.vdjstems` (`Song.mp3` -> `Song.mp3.vdjstems`). The file holds five stereo AAC-LC tracks at the track's
//! sample rate, titled `vocal`, `hihat`, `bass`, `instruments` and `kick`; adding them back up gives the original
//! track. Each track starts with the AAC encoder delay, which the container's CodecDelay shifts to negative
//! timestamps, so frames are placed by timestamp and everything before 0 is dropped.

use std::fs::File;
use std::path::{Path, PathBuf};

use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Number of stems in a Stems 2.0 file.
pub const STEMS: usize = 5;

/// One stem, in VirtualDJ's file order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stem {
    Vocal = 0,
    HiHat = 1,
    Bass = 2,
    Instru = 3,
    Kick = 4,
}

impl Stem {
    pub const ALL: [Stem; STEMS] = [Stem::Vocal, Stem::HiHat, Stem::Bass, Stem::Instru, Stem::Kick];

    pub fn index(self) -> usize {
        self as usize
    }

    /// Pad label, as VirtualDJ shows it.
    pub fn label(self) -> &'static str {
        match self {
            Stem::Vocal => "Vocal",
            Stem::HiHat => "HiHat",
            Stem::Bass => "Bass",
            Stem::Instru => "Instru",
            Stem::Kick => "Kick",
        }
    }
}

/// Decoded stems: `samples` holds `STEMS` stereo pairs per frame, `[v.l, v.r, hh.l, hh.r, ..., kick.r]`, so one
/// read position touches one contiguous run of memory. Stored as i16 to halve the memory of a long track
/// (a 4-minute track is about 210 MB); the source is lossy AAC, so nothing audible is lost.
pub struct StemAudio {
    pub samples: Vec<i16>,
    pub sample_rate: u32,
}

/// Values per frame in `StemAudio::samples`.
pub const STRIDE: usize = STEMS * 2;

impl StemAudio {
    pub fn frames(&self) -> usize {
        self.samples.len() / STRIDE
    }
}

/// The stems file VirtualDJ would use for `track`: the full file name plus `.vdjstems`, in the same folder.
pub fn stems_path(track: &Path) -> PathBuf {
    let mut name = track.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".vdjstems");
    track.with_file_name(name)
}

/// The stems file next to `track`, if there is one.
pub fn find_stems(track: &Path) -> Option<PathBuf> {
    let p = stems_path(track);
    p.is_file().then_some(p)
}

/// Which stem a track title names (VirtualDJ writes lower-case titles).
fn stem_for_title(title: &str) -> Option<Stem> {
    match title.trim().to_ascii_lowercase().as_str() {
        "vocal" | "vocals" => Some(Stem::Vocal),
        "hihat" | "hi-hat" => Some(Stem::HiHat),
        "bass" => Some(Stem::Bass),
        "instruments" | "instrument" | "instru" | "melody" => Some(Stem::Instru),
        "kick" => Some(Stem::Kick),
        _ => None,
    }
}

/// Decode a `.vdjstems` file. `expected_rate` is the track's sample rate (a stems file at another rate is refused
/// rather than played out of time); `frames_hint` is the track's length in frames, used to size the buffer once.
pub fn decode_stems(path: &Path, expected_rate: u32, frames_hint: usize) -> Result<StemAudio, String> {
    let mut samples: Vec<i16> = Vec::with_capacity((frames_hint + expected_rate as usize).saturating_mul(STRIDE));
    let frames = decode_with(path, expected_rate, [true; STEMS], |stem, frame, l, r| {
        let o = frame * STRIDE + stem * 2;
        if samples.len() < o + 2 {
            samples.resize((frame + 1) * STRIDE, 0);
        }
        samples[o] = to_i16(l);
        samples[o + 1] = to_i16(r);
    })?;
    if frames == 0 {
        return Err(format!("{}: no decoded frames", path.display()));
    }
    samples.shrink_to_fit();
    Ok(StemAudio { samples, sample_rate: expected_rate })
}

/// One stem of a `.vdjstems` file as mono samples (the mean of its two channels) at the track's rate. Only that
/// stem is decoded, so this is the cheap way to get one stem for analysis. `expected_rate` and `frames_hint` as in
/// [`decode_stems`].
pub fn decode_stem_mono(path: &Path, stem: Stem, expected_rate: u32, frames_hint: usize) -> Result<Vec<f32>, String> {
    let mut wanted = [false; STEMS];
    wanted[stem.index()] = true;
    let mut mono: Vec<f32> = Vec::with_capacity(frames_hint + expected_rate as usize);
    let frames = decode_with(path, expected_rate, wanted, |_, frame, l, r| {
        if mono.len() <= frame {
            mono.resize(frame + 1, 0.0);
        }
        mono[frame] = 0.5 * (l + r);
    })?;
    if frames == 0 {
        return Err(format!("{}: no decoded frames", path.display()));
    }
    Ok(mono)
}

/// Decode the `wanted` stems of a `.vdjstems` file, handing every decoded stereo frame to `put(stem index, frame,
/// left, right)`, frame 0 being the start of the track. Packets of the other stems are skipped undecoded. Returns
/// the length of the longest decoded stem, in frames.
fn decode_with(
    path: &Path,
    expected_rate: u32,
    wanted: [bool; STEMS],
    mut put: impl FnMut(usize, usize, f32, f32),
) -> Result<usize, String> {
    let err = |e: &dyn std::fmt::Display| format!("{}: {}", path.display(), e);
    let codec_delay_ns = read_codec_delay_ns(path).unwrap_or(0);
    let delay_frames = (codec_delay_ns as f64 * expected_rate as f64 / 1e9).round() as usize;

    let file = File::open(path).map_err(|e| err(&e))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    hint.with_extension("mka");
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| err(&e))?;

    // Stem titles come from the per-track metadata when the demuxer exposes them; otherwise use the file order.
    let titles = track_titles(format.as_mut());
    let audio_tracks: Vec<_> =
        format.tracks().iter().filter(|t| t.codec_params.as_ref().and_then(|c| c.audio()).is_some()).cloned().collect();
    if audio_tracks.len() < STEMS {
        return Err(err(&format!("{} audio tracks, expected {}", audio_tracks.len(), STEMS)));
    }

    /// One stem track being decoded. Frames are appended back to back (the Matroska timestamps are only
    /// millisecond-accurate), after dropping the codec delay.
    struct Lane {
        track_id: u32,
        stem: usize,
        decoder: Box<dyn AudioDecoder>,
        /// Codec-delay frames still to drop.
        skip: usize,
        /// Frames written so far.
        written: usize,
        /// Frames in the last decoded packet, used to keep time across a packet that fails to decode.
        last_frames: usize,
    }
    let mut lanes: Vec<Lane> = Vec::with_capacity(STEMS);
    let mut used = [false; STEMS];
    for (i, t) in audio_tracks.iter().take(STEMS).enumerate() {
        let stem = titles
            .iter()
            .find(|(id, _)| *id == t.id)
            .and_then(|(_, title)| stem_for_title(title))
            .map(|s| s.index())
            .filter(|&s| !used[s])
            .unwrap_or(i);
        if used[stem] {
            return Err(err(&"duplicate stem tracks"));
        }
        used[stem] = true;
        if !wanted[stem] {
            continue;
        }
        let acp = t.codec_params.as_ref().and_then(|c| c.audio()).expect("filtered above");
        if let Some(rate) = acp.sample_rate
            && rate != expected_rate
        {
            return Err(err(&format!("stems at {} Hz, track at {} Hz", rate, expected_rate)));
        }
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(acp, &AudioDecoderOptions::default())
            .map_err(|e| err(&e))?;
        lanes.push(Lane { track_id: t.id, stem, decoder, skip: delay_frames, written: 0, last_frames: 1024 });
    }

    let mut scratch: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::ResetRequired) => break,
            Err(e) => return Err(err(&e)),
        };
        let Some(lane) = lanes.iter_mut().find(|l| l.track_id == packet.track_id) else { continue };
        let channels = match lane.decoder.decode(&packet) {
            Ok(buf) => {
                lane.last_frames = buf.frames();
                scratch.resize(buf.samples_interleaved(), 0.0);
                buf.copy_to_slice_interleaved::<f32, _>(&mut scratch);
                buf.spec().channels().count().max(1)
            }
            Err(Error::DecodeError(_)) | Err(Error::IoError(_)) => {
                // Keep the lane in time with silence for the lost packet.
                scratch.clear();
                scratch.resize(lane.last_frames * 2, 0.0);
                2
            }
            Err(e) => return Err(err(&e)),
        };
        let frames = scratch.len() / channels;
        let first = lane.skip.min(frames);
        lane.skip -= first;
        let n = frames - first;
        if n == 0 {
            continue;
        }
        for f in first..frames {
            let l = scratch[f * channels];
            let r = if channels >= 2 { scratch[f * channels + 1] } else { l };
            put(lane.stem, lane.written + f - first, l, r);
        }
        lane.written += n;
    }
    Ok(lanes.iter().map(|l| l.written).max().unwrap_or(0))
}

/// The Matroska CodecDelay (ns) of the first track entry: the AAC priming the decoder outputs before the music
/// starts. Symphonia only applies it to timestamps, so it is read here from the Tracks header.
fn read_codec_delay_ns(path: &Path) -> Option<u64> {
    use std::io::Read;
    let mut head = Vec::new();
    File::open(path).ok()?.take(1 << 20).read_to_end(&mut head).ok()?;
    find_codec_delay(&head)
}

/// Scan an EBML byte range for the Tracks element and the first CodecDelay (ID 0x56AA) inside it.
fn find_codec_delay(head: &[u8]) -> Option<u64> {
    const TRACKS: [u8; 4] = [0x16, 0x54, 0xAE, 0x6B];
    let tracks = head.windows(4).position(|w| w == TRACKS)?;
    let body = &head[tracks + 4..];
    let at = body.windows(2).position(|w| w == [0x56, 0xAA])?;
    let size_byte = *body.get(at + 2)?;
    // One-byte size vint (0x81..=0x88) is what writers use for an unsigned integer element.
    if !(0x81..=0x88).contains(&size_byte) {
        return None;
    }
    let len = (size_byte & 0x7F) as usize;
    let bytes = body.get(at + 3..at + 3 + len)?;
    Some(bytes.iter().fold(0u64, |v, &b| (v << 8) | b as u64))
}

fn to_i16(v: f32) -> i16 {
    (v * 32767.0).round().clamp(-32768.0, 32767.0) as i16
}

/// (track id, title) pairs from the container's per-track tags. Symphonia does not read the Matroska track Name
/// that VirtualDJ writes, so this is often empty and the caller falls back to the file order.
fn track_titles(format: &mut dyn symphonia::core::formats::FormatReader) -> Vec<(u32, String)> {
    use symphonia::core::meta::StandardTag;
    let Some(rev) = format.metadata().current().cloned() else { return Vec::new() };
    rev.per_track
        .iter()
        .filter_map(|t| {
            let tag = t.metadata.tags.iter().find(|tag| {
                matches!(tag.std, Some(StandardTag::TrackTitle(_))) || tag.raw.key.eq_ignore_ascii_case("title")
            })?;
            Some((t.track_id as u32, tag.raw.value.to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stems_path_appends_to_the_full_file_name() {
        let p = stems_path(Path::new(r"C:\Music\Alte - Calypso.mp3"));
        assert_eq!(p, PathBuf::from(r"C:\Music\Alte - Calypso.mp3.vdjstems"));
    }

    #[test]
    fn codec_delay_is_read_from_the_tracks_header() {
        // Tracks ID, a size byte, then a track entry fragment holding CodecDelay = 46_439_909 ns (4 bytes).
        let head = [0x00, 0x16, 0x54, 0xAE, 0x6B, 0x41, 0xC7, 0x56, 0xAA, 0x84, 0x02, 0xC4, 0x9D, 0xE5];
        assert_eq!(find_codec_delay(&head), Some(46_439_909));
        assert_eq!(find_codec_delay(&head[5..]), None, "no Tracks element");
    }

    #[test]
    fn titles_map_to_stems() {
        assert_eq!(stem_for_title("vocal"), Some(Stem::Vocal));
        assert_eq!(stem_for_title("instruments"), Some(Stem::Instru));
        assert_eq!(stem_for_title("KICK"), Some(Stem::Kick));
        assert_eq!(stem_for_title("drums"), None);
    }
}
