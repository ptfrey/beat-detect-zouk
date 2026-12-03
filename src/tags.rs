use crate::audio::TrackInfo;
use lofty::file::{AudioFile, TaggedFileExt};
use lofty::read_from_path;
use lofty::tag::{Accessor, ItemKey, Tag};
use std::fs;
use std::path::{Path, PathBuf};

pub const AUDIO_EXTENSIONS: &[&str] = &[
    "mp3", "flac", "wav", "aif", "aiff", "m4a", "mp4", "aac", "ogg", "oga", "caf", "mkv",
];

pub fn is_audio_file(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    AUDIO_EXTENSIONS.contains(&ext.as_str())
}

fn trim_or_fallback(value: Option<String>, fallback: &str) -> String {
    let v = value.unwrap_or_default().trim().to_string();
    if v.is_empty() { fallback.to_string() } else { v }
}

/// Parses a tag BPM ("128", "127.95", "128,5"); None unless it is a plausible tempo.
pub fn parse_tag_bpm(raw: &str) -> Option<f64> {
    let v: f64 = raw.trim().replace(',', ".").parse().ok()?;
    (v.is_finite() && (20.0..=400.0).contains(&v)).then_some(v)
}

fn tag_bpm(tag: &Tag) -> Option<f64> {
    [ItemKey::Bpm, ItemKey::IntegerBpm]
        .into_iter()
        .find_map(|k| tag.get_string(k).and_then(parse_tag_bpm))
}

fn tag_key(tag: &Tag) -> String {
    tag.get_string(ItemKey::InitialKey)
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

pub fn read_tags(path: &Path) -> TrackInfo {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    let (artist, title, duration, bpm, key) = match read_from_path(path) {
        Ok(tagged) => {
            let tag = tagged.primary_tag().or_else(|| tagged.first_tag());
            let artist_raw = tag.map(|t| t.artist().map(|c| c.to_string()));
            let title_raw = tag.map(|t| t.title().map(|c| c.to_string()));
            let artist = trim_or_fallback(artist_raw.flatten(), "");
            let title = trim_or_fallback(title_raw.flatten(), &stem);
            let duration = tagged.properties().duration().as_secs_f64();
            let mut tags = tag.into_iter().chain(tagged.tags());
            let bpm = tags.clone().find_map(tag_bpm);
            let key = tags
                .find_map(|t| Some(tag_key(t)).filter(|k| !k.is_empty()))
                .unwrap_or_default();
            (artist, title, duration, bpm, key)
        }
        Err(_) => (String::new(), stem.clone(), 0.0, None, String::new()),
    };

    let title = if title.is_empty() { stem } else { title };

    TrackInfo {
        path: path.to_path_buf(),
        artist,
        title,
        duration_secs: duration,
        tag_bpm: bpm,
        tag_key: key,
    }
}

/// Collect audio file paths from any mix of files and directories (sorted deterministically).
pub fn collect_audio_files(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for p in paths {
        if p.is_file() {
            if is_audio_file(p) {
                out.push(p.clone());
            }
        } else if p.is_dir() {
            collect_dir(p, &mut out);
        }
    }
    out
}

fn collect_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.path());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            collect_dir(&path, out);
        } else if path.is_file() && is_audio_file(&path) {
            out.push(path);
        }
    }
}
