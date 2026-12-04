//! From network logits to a beat grid, as VirtualDJ's `beatgrid_engine_publish_result` (0x1410b3510) does it:
//! 1. musical region: first frame in the first quarter / last frame in the last quarter whose beat logit exceeds
//!    10 % of the maximum logit;
//! 2. sigmoid, DBN beat tracking ([`super::dbn`]) with the `fluidRange` tempo limits (VirtualDJ's default is
//!    60-180 BPM). RustDJ deviation: the range is [`crate::grid::TEMPO_RANGE_BPM`], 50-130. The tracker still follows
//!    up to 180 BPM, and [`fold_fast_beats`] then halves anything above 130, keeping the beats the downbeats fall on;
//! 3. drop beats more than 0.1 s outside the region (only when at least 4 beats remain). RustDJ addition: a track
//!    at one steady tempo gets evenly spaced beats instead ([`steady_grid`]);
//! 4. downbeats: downbeat-logit peaks (local maxima over +-3 frames above 0, neighbours merged) snapped to the
//!    nearest beat within 0.1 s; bar phases (beat index mod 4) smoothed so that no run of equal phase is shorter
//!    than `fluidDownbeatSensitivity` (8) downbeats; the leading beats before the first downbeat are dropped and
//!    every later phase change becomes a bar mark (`FUN_1410b1b20`). RustDJ addition: where the downbeat model is
//!    unsure between two phases, the groove's first kick decides ([`kick_tiebreak`]). RustDJ deviation: a steady
//!    track skips all of this and gets one bar phase for the whole song ([`steady_bar_phase`]); mid-song bar
//!    changes were mostly wrong on songs the user gridded by hand;
//! 5. a smoothed local beat period per beat (`FUN_1410b27f0`);
//! 6. one grid point per beat, merged into constant-tempo segments that stay within 10 ms of every beat
//!    (`FUN_1410b17e0`, tolerance min(`fluidSensitivity` ms, 10 ms)).
//!
//! Not ported: `FUN_1410b11a0`. It runs only for a song fully decoded on a deck. It snaps each beat to the nearest
//! entry within 0.03 s of the transient list at `CSong+0x460`, then refits runs of snapped beats to straight lines
//! within `fluidSensitivity` ms. That is why VirtualDJ's first beats fall between 20 ms frames (0.16739 against our
//! 0.160). It never changes which beat is the downbeat. The code that fills the list was not found (VDJ Decode
//! SYNC_BEATGRID.md 4.1.1).

use super::dbn;
use super::mel::FPS;
use super::model::Logits;
use crate::grid::model::{Anchor, BeatGrid, MAX_SPB, MIN_SPB};

/// VirtualDJ's analyzer settings (`fluidRange`, `fluidSensitivity`, `fluidDownbeatSensitivity`). The defaults are
/// VirtualDJ's, except the tempo range, which is RustDJ's [`crate::grid::TEMPO_RANGE_BPM`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Slowest and fastest tempo the beat tracker may follow (`fluidRange`).
    pub min_bpm: f32,
    pub max_bpm: f32,
    /// Beat fit tolerance in milliseconds (capped at 10 ms by the segment merge).
    pub sensitivity_ms: i32,
    /// Shortest run of downbeats with the same bar phase; 0 marks every detected downbeat.
    pub downbeat_sensitivity: usize,
}

impl Default for Settings {
    fn default() -> Self {
        let (min_bpm, max_bpm) = crate::grid::TEMPO_RANGE_BPM;
        Settings { min_bpm: min_bpm as f32, max_bpm: max_bpm as f32, sensitivity_ms: 30, downbeat_sensitivity: 8 }
    }
}

/// Fraction of the maximum beat logit that marks the musical region.
const REGION_FRACTION: f32 = 0.1;
/// Slack around the region and the downbeat-to-beat snapping distance, seconds.
const NEAR: f32 = 0.1;
/// Downbeat peak picking window half-width, frames.
const PEAK_HALF: usize = 3;

/// Musical region in seconds from the raw beat logits.
pub fn region(beat_logits: &[f32]) -> (f32, f32) {
    let n = beat_logits.len();
    let max = beat_logits.iter().fold(0.0f32, |m, &v| if v <= m { m } else { v });
    let level = max * REGION_FRACTION;
    let start = (0..n / 4).find(|&f| beat_logits[f] > level).unwrap_or(0);
    let end = (n * 3 / 4 + 1..=n).rev().find(|&k| beat_logits[k - 1] > level).unwrap_or(n);
    (start as f32 / FPS as f32, end as f32 / FPS as f32)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / ((-x).exp() + 1.0)
}

/// Drop beats more than NEAR outside `start..end`, unless fewer than 4 would remain.
pub fn trim_to_region(beats: &mut Vec<f32>, start: f32, end: f32) {
    let first = beats.iter().position(|&b| start - NEAR <= b).unwrap_or(beats.len());
    let mut last = beats.len();
    while last > 0 && beats[last - 1] > end + NEAR {
        last -= 1;
    }
    if first + 4 <= last {
        beats.truncate(last);
        beats.drain(..first);
    }
}

/// Downbeat frames: local maxima over +-PEAK_HALF frames with a positive logit; peaks less than 2 frames after the
/// running mean of the current group join that group, each group yields its (truncated) mean.
pub fn downbeat_peaks(logits: &[f32]) -> Vec<i64> {
    let n = logits.len() as i64;
    let mut peaks = Vec::new();
    for f in 0..n {
        let mut max = f32::NEG_INFINITY;
        for k in (f - PEAK_HALF as i64).max(0)..=(f + PEAK_HALF as i64).min(n - 1) {
            max = max.max(logits[k as usize]);
        }
        let v = logits[f as usize];
        if v == max && v > 0.0 {
            peaks.push(f);
        }
    }
    let mut out = Vec::new();
    let Some(&first) = peaks.first() else {
        return out;
    };
    let mut mean = first as f64;
    let mut count = 1.0f64;
    for &p in &peaks[1..] {
        if p - (mean.round() as i64) < 2 {
            count += 1.0;
            mean += (p as f64 - mean) / count;
        } else {
            out.push(mean as i64);
            mean = p as f64;
            count = 1.0;
        }
    }
    out.push(mean as i64);
    out
}

/// One run of downbeats with the same bar phase: positions `start..=end` in the downbeat list.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PhaseRun {
    start: usize,
    end: usize,
    phase: i64,
}

impl PhaseRun {
    fn len(&self) -> usize {
        self.end - self.start + 1
    }
}

/// Bar marks from downbeat frames. May drop leading beats from `beats` so that beat 0 is a downbeat; returns the
/// beat indices (after the drop) that start a new bar phase.
pub fn assign_downbeats(beats: &mut Vec<f32>, peaks: &[i64], sensitivity: usize) -> Vec<usize> {
    let mut beat_of: Vec<i64> = Vec::new();
    for &p in peaks {
        let t = p as f32 / FPS as f32;
        let mut best = -1i64;
        let mut best_d = NEAR;
        for (k, &b) in beats.iter().enumerate() {
            let d = (b - t).abs();
            if d < best_d {
                best = k as i64;
                best_d = d;
            }
            if b > t + NEAR {
                break;
            }
        }
        if best >= 0 {
            beat_of.push(best);
        }
    }
    if sensitivity == 0 {
        return beat_of.into_iter().map(|b| b as usize).collect();
    }
    // Keep only downbeats 3..=5 beats before the next one.
    let mut i = 0;
    while i + 1 < beat_of.len() {
        let gap = beat_of[i + 1] - beat_of[i];
        if (3..=5).contains(&gap) {
            i += 1;
        } else {
            beat_of.remove(i);
            if i + 1 == beat_of.len() {
                beat_of.remove(i);
            }
        }
    }
    if beat_of.len() < sensitivity {
        return Vec::new();
    }
    let phases: Vec<i64> = beat_of.iter().map(|b| b & 3).collect();
    let mut runs: Vec<PhaseRun> = Vec::new();
    let mut start = 0;
    for k in 1..phases.len() {
        if phases[k] != phases[start] {
            runs.push(PhaseRun { start, end: k - 1, phase: phases[start] });
            start = k;
        }
    }
    runs.push(PhaseRun { start, end: phases.len() - 1, phase: phases[start] });
    // Fold the shortest run (below `sensitivity`) into a neighbour until none is left.
    while runs.len() > 1 {
        let mut shortest: Option<usize> = None;
        let mut min_len = sensitivity;
        for (k, run) in runs.iter().enumerate() {
            if run.len() < min_len {
                shortest = Some(k);
                min_len = run.len();
            }
        }
        let Some(k) = shortest else {
            break;
        };
        let last = runs.len() - 1;
        if k == 0 {
            runs[1].start = runs[0].start;
        } else if k == last {
            runs[last - 1].end = runs[last].end;
        } else if runs[k - 1].len() < runs[k + 1].len() {
            runs[k + 1].start = runs[k].start;
        } else {
            runs[k - 1].end = runs[k].end;
        }
        runs.remove(k);
        let mut j = 1;
        while j < runs.len() {
            if runs[j].phase == runs[j - 1].phase {
                runs[j - 1].end = runs[j].end;
                runs.remove(j);
            } else {
                j += 1;
            }
        }
    }
    let lead = runs[0].phase as usize;
    if lead != 0 {
        beats.drain(..lead.min(beats.len()));
    }
    runs[1..]
        .iter()
        .map(|run| {
            let k = (run.start..=run.end).find(|&k| phases[k] == run.phase).unwrap_or(run.start);
            (beat_of[k] - lead as i64).max(0) as usize
        })
        .collect()
}

/// Fit tolerance (s) for a stretch of `dt` seconds: 20 ms, shrinking to 2 ms between 30 s and 60 s.
fn tempo_tolerance(dt: f32) -> f32 {
    0.02 - (dt - 30.0).clamp(0.0, 30.0) * 0.018 / 30.0
}

/// Smoothed beat period per beat: constant-tempo stretches of at least 8 intervals get their fitted period,
/// other beats the mean interval of the 5 around them. Entry k describes the interval before beat k.
pub fn local_periods(t: &[f32]) -> Vec<f32> {
    let n = t.len();
    if n < 2 {
        let v = if n == 0 { 0.0 } else { (t[n - 1] - t[0]) / n as f32 };
        return vec![v; n];
    }
    let m = n - 1;
    let last_interval = n - 2;
    let median: Vec<f32> = (0..m)
        .map(|i| {
            let lo = i.saturating_sub(2);
            let hi = (i + 2).min(last_interval);
            let mut v: Vec<f32> = (lo..=hi).map(|k| t[k + 1] - t[k]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        })
        .collect();

    let mut seg_of = vec![usize::MAX; m];
    let mut segs: Vec<(f32, f32)> = Vec::new(); // (period, duration)
    let mut i = 0;
    while i < m {
        let w = (i + 2).min(last_interval);
        let mut j = i;
        loop {
            if (median[j] - median[w]).abs() > tempo_tolerance(t[j] - t[i]) {
                break;
            }
            j += 1;
            if j >= m {
                break;
            }
        }
        if j - i > 7 {
            let mut slope = (t[j] - t[i]) / (j - i) as f32;
            let mut a = i;
            while a + 1 < j {
                if (median[a] - slope).abs() <= tempo_tolerance(t[j] - t[a]) {
                    break;
                }
                a += 1;
                slope = (t[j] - t[a]) / (j - a) as f32;
            }
            let mut e = j;
            if a + 1 < j {
                loop {
                    if (median[e - 1] - slope).abs() <= tempo_tolerance(t[e] - t[a]) {
                        break;
                    }
                    slope = (t[e - 1] - t[a]) / (e - 1 - a) as f32;
                    e -= 1;
                    if a + 1 >= e {
                        break;
                    }
                }
            }
            if e - a > 7 {
                for s in &mut seg_of[a..e] {
                    *s = segs.len();
                }
                segs.push((slope, t[e] - t[a]));
            }
        }
        i = j.max(i + 1);
    }

    // Merge each segment with the one before it when their periods agree and the merged fit holds.
    let mut s = 1;
    while s < segs.len() {
        let p = s - 1;
        if (segs[s].0 - segs[p].0).abs() <= tempo_tolerance(segs[p].1 + segs[s].1) {
            let lo = seg_of.iter().position(|&x| x == p);
            let last = seg_of.iter().rposition(|&x| x == s);
            if let (Some(lo), Some(last)) = (lo, last) {
                let hi = last + 1;
                let duration = t[hi] - t[lo];
                let slope = duration / (hi - lo) as f32;
                let tolerance = tempo_tolerance(duration);
                if (lo..hi).all(|k| (median[k] - slope).abs() <= tolerance) {
                    segs[p] = (slope, duration);
                    segs[s] = (slope, duration);
                    for x in &mut seg_of[lo..hi] {
                        *x = p;
                    }
                }
            }
        }
        s += 1;
    }

    let mut out = vec![0.0f32; n];
    for i in 0..m {
        out[i + 1] = if seg_of[i] != usize::MAX {
            segs[seg_of[i]].0
        } else {
            let lo = i.saturating_sub(2);
            let hi = (i + 2).min(last_interval);
            (t[hi + 1] - t[lo]) / (hi - lo + 1) as f32
        };
    }
    out[0] = out[1];
    out
}

/// A grid point: one per beat before merging, one per segment after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub time: f64,
    /// Smoothed beat period from [`local_periods`].
    pub display_spb: f32,
    /// Beat period of the segment that starts here.
    pub spb: f32,
    pub beat: i64,
    /// Downbeat mark (VirtualDJ `1/4`).
    pub downbeat: bool,
}

/// Merge per-beat points into segments: a segment runs on while one beat period keeps every beat within
/// `tolerance` seconds, and stops at a downbeat mark or a change of display period. A segment that crosses a bar
/// line ends on a multiple of 4 beats.
pub fn merge_segments(points: &[Point], tolerance: f32) -> Vec<Point> {
    let n = points.len();
    if n < 2 {
        return points.to_vec();
    }
    let tolerance = tolerance as f64;
    let mut out = Vec::new();
    let mut s = 0;
    while s < n - 1 {
        let mut end = s + 1;
        let mut last_good = s + 1;
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut j = s + 1;
        while j < n {
            end = j;
            if points[j].downbeat || points[j].display_spb != points[j - 1].display_spb {
                break;
            }
            let beats = (points[j].beat - points[s].beat) as f64;
            let dt = points[j].time - points[s].time;
            lo = lo.max((dt - tolerance) / beats);
            hi = hi.min((dt + tolerance) / beats);
            end = last_good;
            last_good = j;
            if hi < lo {
                break;
            }
            end = j;
            j += 1;
        }
        if !points[end].downbeat
            && points[s].beat.div_euclid(4) < points[end].beat.div_euclid(4)
            && points[end].display_spb == points[end - 1].display_spb
        {
            end &= !3;
        }
        let spb = ((points[end].time - points[s].time) / (points[end].beat - points[s].beat) as f64) as f32;
        out.push(Point { spb, ..points[s] });
        s = end;
    }
    out
}

/// Fastest tempo the beat tracker follows (VirtualDJ's default `fluidRange` top). Faster than `Settings::max_bpm`
/// is then halved by [`fold_fast_beats`]: tracking the fast pulse and dropping every other beat keeps the beats on
/// the right half, where a tracker limited to `max_bpm` must guess between the two halves and sometimes lands on
/// the off-beats.
const TRACK_MAX_BPM: f32 = 180.0;

/// Highest probability within +-2 frames of `time` in a logit track (0 past its end).
fn peak_probability(logits: &[f32], time: f32) -> f32 {
    let f = (time * FPS as f32).round() as i64;
    let mut best = 0.0f32;
    for k in (f - 2).max(0)..=(f + 2).min(logits.len() as i64 - 1) {
        best = best.max(sigmoid(logits[k as usize]));
    }
    best
}

/// Highest downbeat probability within +-2 frames of `time`.
fn downbeat_probability(downbeat_logits: &[f32], time: f32) -> f32 {
    peak_probability(downbeat_logits, time)
}

/// Highest beat probability within +-2 frames of `time`.
fn beat_probability(beat_logits: &[f32], time: f32) -> f32 {
    peak_probability(beat_logits, time)
}

/// Strongest rise of the low band (kick, bass) within +-2 frames of `time`; 0 without low-band data.
fn low_onset(low_band: &[f32], time: f32) -> f32 {
    let f = (time * FPS as f32).round() as i64;
    let mut best = 0.0f32;
    for k in (f - 2).max(1)..=(f + 2).min(low_band.len() as i64 - 1) {
        best = best.max(low_band[k as usize] - low_band[k as usize - 1]);
    }
    best
}

/// Halve every stretch of beats faster than `max_bpm` (local median interval of the 4 around a beat), keeping
/// every other beat. Each stretch keeps the alternate set where the kick lands: the stronger mean rise of the low
/// band (`low_band`, one level per frame). The downbeat probability decides only when the low band does not (no
/// data, or less than 5 % apart). Tested on 4 real songs, the kick picked the right set every time and the downbeat
/// model in 2 of 3. A kept beat that ends up closer than 0.7 of the typical interval to a neighbour (where a stretch
/// meets slower beats) is dropped.
pub fn fold_fast_beats(beats: &[f32], downbeat_logits: &[f32], low_band: &[f32], max_bpm: f32) -> Vec<f32> {
    let n = beats.len();
    if n < 3 {
        return beats.to_vec();
    }
    let limit = 60.0 / max_bpm;
    let intervals: Vec<f32> = beats.windows(2).map(|w| w[1] - w[0]).collect();
    let fast: Vec<bool> = (0..n)
        .map(|i| {
            let mut v: Vec<f32> = intervals[i.saturating_sub(2)..(i + 2).min(n - 1)].to_vec();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2] < limit
        })
        .collect();
    if !fast.contains(&true) {
        return beats.to_vec();
    }
    let mut keep = vec![true; n];
    let mut s = 0;
    while s < n {
        if !fast[s] {
            s += 1;
            continue;
        }
        let mut e = s;
        while e + 1 < n && fast[e + 1] {
            e += 1;
        }
        let (mut kick, mut down) = ([0.0f32; 2], [0.0f32; 2]);
        for i in s..=e {
            kick[(i - s) % 2] += low_onset(low_band, beats[i]);
            down[(i - s) % 2] += downbeat_probability(downbeat_logits, beats[i]);
        }
        let kick_decides = (kick[0] - kick[1]).abs() > 0.05 * kick[0].max(kick[1]);
        let parity = if kick_decides { usize::from(kick[1] > kick[0]) } else { usize::from(down[1] > down[0]) };
        for (i, k) in keep.iter_mut().enumerate().take(e + 1).skip(s) {
            *k = (i - s) % 2 == parity;
        }
        s = e + 1;
    }
    let kept: Vec<(f32, bool)> = (0..n).filter(|&i| keep[i]).map(|i| (beats[i], fast[i])).collect();
    let mut gaps: Vec<f32> = kept.windows(2).map(|w| w[1].0 - w[0].0).collect();
    if gaps.is_empty() {
        return kept.into_iter().map(|(t, _)| t).collect();
    }
    gaps.sort_by(f32::total_cmp);
    let typical = gaps[gaps.len() / 2];
    let mut out: Vec<f32> = Vec::with_capacity(kept.len());
    for (k, &(t, from_fast)) in kept.iter().enumerate() {
        let too_close = |a: f32, b: f32| (b - a).abs() < 0.7 * typical;
        let near_prev = out.last().is_some_and(|&p| too_close(p, t));
        let near_next = kept.get(k + 1).is_some_and(|&(u, _)| too_close(t, u));
        if from_fast && (near_prev || near_next) {
            continue;
        }
        out.push(t);
    }
    out
}

/// Intervals within this fraction of each other count as the same tempo in [`common_period`].
const COMMON_TOLERANCE: f64 = 0.025;

/// The beat interval most of the track agrees on: of the `sorted` intervals, take the one with the most others within
/// 2.5 % of it, and return the median of that group. A plain median gets pulled off by stretches where the tracker
/// wanders. On Haux - Heartbeat (62.5 BPM, with two breakdowns tracked at 75-87 BPM) it gave 63.8 BPM, outside the
/// steady fit's 1.5 % search, so the song came out variable. Searching from this start as well makes it steady at
/// 62.5, as the user confirmed.
fn common_period(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    let (mut best, mut group) = (0usize, (0usize, n));
    let (mut lo, mut hi) = (0usize, 0usize);
    for &v in sorted {
        while lo < n && sorted[lo] < v * (1.0 - COMMON_TOLERANCE) {
            lo += 1;
        }
        while hi < n && sorted[hi] <= v * (1.0 + COMMON_TOLERANCE) {
            hi += 1;
        }
        if hi.saturating_sub(lo) > best {
            (best, group) = (hi - lo, (lo, hi));
        }
    }
    let g = &sorted[group.0..group.1];
    match g.len() {
        0 => 0.0,
        len if len % 2 == 1 => g[len / 2],
        len => (g[len / 2 - 1] + g[len / 2]) / 2.0,
    }
}

/// Window for the steadiness test, seconds.
const STEADY_WINDOW: f32 = 20.0;
/// Share of the beats (counted window by window) that must follow the straight line for a track to count as steady.
const STEADY_SHARE: f32 = 0.85;
/// Largest typical distance (in beats) of a window's beats from the line, or from the line shifted by half a beat.
const STEADY_TOLERANCE: f32 = 0.12;

/// Steady-tempo grid (RustDJ's own step, not VirtualDJ's). Most dance and pop tracks run at one exact tempo, yet
/// the beat tracker can slide half a beat off for a while (onto the "&") or wobble around the beat; a fluid grid
/// then drifts in and out of sync. When one straight line explains the whole track, return evenly spaced beats on
/// it from the first to the last tracked beat; None when the tempo really changes.
///
/// 1. Fit: period within +-1.5 % of the median interval or of the most common one ([`common_period`]) and an
///    anchor beat, maximising the beats within 25 ms of the line; then least squares over the beats within 0.12
///    beat of the line (three rounds).
/// 2. Steady when the 20 s windows whose beats sit (median) within 0.12 beat of the line, or of the line shifted by
///    half a beat, hold at least 85 % of the beats. A half-beat stretch counts as steady: it is the tracker's error,
///    not the music's. Windows count by their beats, so the few beats of a fade-out's short last window cannot
///    outweigh a full window (Camilo - El Mismo Aire: 87.5 % of the beats on the line, VirtualDJ's grid constant;
///    Kali Uchis - After The Storm, whose band really speeds up from 2:30: 78.6 %).
/// 3. Which half: the one the network's beat output (`beat_logits`) favours over the whole track. When it is
///    undecided (the halves within 1.5x), the downbeat output (`downbeat_logits`, if given) decides when one half
///    exceeds 1.5x the other (prevents off-beat syncopated kicks from overriding clear downbeats, e.g. ønewin - frozy
///    kompa); only when both are undecided does the kick decide (the larger total rise of `low_band`).
/// 4. A beat jump, an edit that moves the beat for good ([`find_jump`]): the same period on both sides, the beats
///    after it moved by the jump.
pub fn steady_grid(beats: &[f32], beat_logits: &[f32], low_band: &[f32]) -> Option<SteadyLine> {
    steady_fit(beats, beat_logits, &[], low_band).0
}

/// [`steady_grid`], plus the share of the beats on the best straight line (step 2), also when it is too low for a
/// steady grid; None when no line could be fitted (fewer than 32 beats, too few near any line).
fn steady_fit(
    beats: &[f32],
    beat_logits: &[f32],
    downbeat_logits: &[f32],
    low_band: &[f32],
) -> (Option<SteadyLine>, Option<f32>) {
    let n = beats.len();
    if n < 32 {
        return (None, None);
    }
    let x: Vec<f64> = beats.iter().map(|&b| f64::from(b)).collect();
    let mut intervals: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    intervals.sort_by(f64::total_cmp);
    let median = intervals[intervals.len() / 2];
    if median <= 0.0 {
        return (None, None);
    }
    // Search around the median interval and, when it lies further off, around the most common one too; the line
    // that puts the most beats within 25 ms wins. Either start alone fails somewhere: the median on a tracker that
    // wanders for long stretches, the most common interval on one that alternates between two frame steps.
    //
    // For each candidate period `p`, compute fractional phases `u[i] = (x[i] / p) mod 1` once, sort them with a
    // circular wrap tail, and score all candidate anchors in one O(n) two-pointer sweep (preserving exact
    // tie-breaking order).
    let common = common_period(&intervals);
    let starts = if (common / median - 1.0).abs() > 0.015 { vec![median, common] } else { vec![median] };
    let wrap = |v: f64| (v + 0.5).rem_euclid(1.0) - 0.5;
    let step = (n / 48).max(1);
    let n_anchors = n.div_ceil(step);
    let mut u = vec![0.0f64; n];
    let mut su = Vec::with_capacity(n + 64);
    let mut anchors: Vec<(f64, usize)> = Vec::with_capacity(n_anchors);
    let (mut best, mut period, mut anchor) = (0usize, median, x[0]);
    for p0 in starts {
        let mut p = p0 * 0.985;
        while p < p0 * 1.015 {
            let inv_p = 1.0 / p;
            let tol = 0.025 * inv_p;
            if 2.0 * tol >= 1.0 {
                if n > best {
                    (best, period, anchor) = (n, p, x[0]);
                }
                p += 0.00002;
                continue;
            }
            for (dst, &t) in u.iter_mut().zip(&x) {
                let q = t * inv_p;
                let f = q - q.floor();
                *dst = if f >= 1.0 { 0.0 } else { f };
            }
            su.clear();
            su.extend_from_slice(&u);
            su.sort_unstable_by(f64::total_cmp);
            // Append wrapped copies of phases near 0 so any query window `(c - tol, c + tol)` is contiguous.
            let wrap_limit = 2.0 * tol;
            let base_len = su.len();
            for i in 0..base_len {
                let v = su[i];
                if v >= wrap_limit {
                    break;
                }
                su.push(v + 1.0);
            }
            anchors.clear();
            for idx in (0..n).step_by(step) {
                let ui = u[idx];
                anchors.push((if ui < tol { ui + 1.0 } else { ui }, idx));
            }
            anchors.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let slen = su.len();
            let (mut lo, mut hi) = (0usize, 0usize);
            let (mut p_best, mut p_best_idx) = (0usize, usize::MAX);
            for &(c, idx) in &anchors {
                let low = c - tol;
                let high = c + tol;
                while lo < slen && su[lo] <= low {
                    lo += 1;
                }
                while hi < slen && su[hi] < high {
                    hi += 1;
                }
                let count = hi - lo;
                if count > p_best || (count == p_best && idx < p_best_idx) {
                    p_best = count;
                    p_best_idx = idx;
                }
            }
            if p_best > best {
                (best, period, anchor) = (p_best, p, x[p_best_idx]);
            }
            p += 0.00002;
        }
    }
    // Least squares, time = phase + k * period, over the beats within 0.12 beat of the current line; twice, so a
    // line that started on one side of a wobble settles in its middle. Half-beat slips stay out.
    let mut phase = anchor; // time of beat k = 0 (the anchor beat)
    for _ in 0..3 {
        let (mut sk, mut st, mut skk, mut skt, mut m) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &t in &x {
            let k = ((t - phase) / period).round();
            if (t - phase - k * period).abs() < 0.12 * period {
                (sk, st, skk, skt, m) = (sk + k, st + t, skk + k * k, skt + k * t, m + 1.0);
            }
        }
        let det = m * skk - sk * sk;
        if m < 8.0 || det.abs() < 1e-9 {
            return (None, None);
        }
        period = (m * skt - sk * st) / det;
        phase = (st - period * sk) / m;
    }
    // Steadiness, window by window, each window weighted by its beats (a short last window counts little).
    let (first, last) = (x[0], x[n - 1]);
    let (mut counted, mut on_line) = (0usize, 0usize);
    let mut w0 = first;
    while w0 < last {
        let mut d: Vec<f64> = x
            .iter()
            .filter(|&&t| t >= w0 && t < w0 + f64::from(STEADY_WINDOW))
            .map(|&t| {
                let r = wrap((t - phase) / period).abs();
                r.min((r - 0.5).abs())
            })
            .collect();
        if d.len() >= 4 {
            d.sort_by(f64::total_cmp);
            counted += d.len();
            if d[d.len() / 2] < f64::from(STEADY_TOLERANCE) {
                on_line += d.len();
            }
        }
        w0 += f64::from(STEADY_WINDOW);
    }
    if counted == 0 {
        return (None, None);
    }
    let share = on_line as f32 / counted as f32;
    if share < STEADY_SHARE {
        return (None, Some(share));
    }
    // An edit can move the beat for good: then one period with two offsets ([`find_jump`]).
    let jump = find_jump(&x, period, phase);
    let (period, phase, after) = jump.as_ref().map_or((period, phase, None), |j| (j.period, j.before, Some(j)));
    // The grid from the first to the last tracked beat, on the half where the kick lands; past a jump, on the
    // line after it (from the grid beat nearest the first tracked beat after the jump).
    let k0 = ((first - phase) / period).round() as i64;
    let k1 = ((last - phase) / period).round() as i64;
    let k_jump = after.map(|j| ((j.at - j.after) / period).round() as i64);
    let time_of = |k: i64| match (after, k_jump) {
        (Some(j), Some(kj)) if k >= kj => j.after + k as f64 * period,
        _ => phase + k as f64 * period,
    };
    let grid = |shift: f64| -> Vec<f32> { (k0..=k1).map(|k| (time_of(k) + shift) as f32).collect() };
    let on = grid(0.0);
    let off = grid(period / 2.0);
    let net = |g: &[f32]| g.iter().map(|&t| beat_probability(beat_logits, t)).sum::<f32>();
    let down = |g: &[f32]| g.iter().map(|&t| downbeat_probability(downbeat_logits, t)).sum::<f32>();
    let kick = |g: &[f32]| g.iter().map(|&t| low_onset(low_band, t)).sum::<f32>();
    let (n_on, n_off) = (net(&on), net(&off));
    let off_wins = if n_off > 1.5 * n_on {
        true
    } else if n_on > 1.5 * n_off {
        false
    } else {
        let (d_on, d_off) = (down(&on), down(&off));
        if d_off > 1.5 * d_on {
            true
        } else if d_on > 1.5 * d_off {
            false
        } else {
            kick(&off) > kick(&on) * 1.05
        }
    };
    let shift = if off_wins { period / 2.0 } else { 0.0 };
    let jump = match (after, k_jump) {
        (Some(j), Some(kj)) if kj > k0 && kj <= k1 => Some(((kj - k0) as usize, j.after - j.before)),
        _ => None,
    };
    let (chosen, other) = if off_wins { (n_off, n_on) } else { (n_on, n_off) };
    let line = SteadyLine {
        period,
        first: phase + shift + k0 as f64 * period,
        beats: if off_wins { off } else { on },
        jump,
        share,
        half_ratio: chosen / other.max(1e-6),
    };
    (Some(line), Some(share))
}

/// A steady-tempo grid line from [`steady_grid`]: exact period and first beat (f64), and its beats (f32, for the
/// steps that work on beat lists).
#[derive(Clone, Debug, PartialEq)]
pub struct SteadyLine {
    pub period: f64,
    pub first: f64,
    pub beats: Vec<f32>,
    /// A beat jump ([`find_jump`]): the index into `beats` of the first beat after it, and how far it moves the
    /// beat (seconds, + = later). Beats from there on are already moved; `first` is on the line before the jump.
    pub jump: Option<(usize, f64)>,
    /// Share of the beats on the line (step 2 of [`steady_grid`]), at least [`STEADY_SHARE`].
    pub share: f32,
    /// The network's beat support of the chosen half of the beat over the other half (step 3). Below 1.5 the
    /// network was undecided and the kick picked the half; below 1 the kick overruled it.
    pub half_ratio: f32,
}

/// A jump must put this share of the tracked beats back on the line.
const JUMP_GAIN: f32 = 0.15;
/// Smallest jump, seconds. Below it the tracker's 20 ms frame steps can fake one.
const JUMP_MIN: f64 = 0.040;
/// Largest jump, in beats. Beyond it the tracker has slid onto the "&", which the steadiness test already accepts.
const JUMP_MAX: f64 = 0.3;
/// Beats on each side of a jump, at least (8 bars).
const JUMP_SIDE: usize = 32;
/// Share of each side's beats that must sit on that side's line: a jump leaves two clean lines, a wobble does not.
const JUMP_FIT: f32 = 0.9;
/// A beat is on the line within this, seconds (as in the fine search of [`steady_grid`]).
const ON_LINE: f64 = 0.025;

/// One period, two offsets: the line before a beat jump and the one after it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Jump {
    period: f64,
    /// Time of beat 0 on the line before the jump.
    before: f64,
    /// Time of beat 0 on the line after it (same beat numbering).
    after: f64,
    /// Time of the first tracked beat after the jump.
    at: f64,
}

/// Of the `sorted` residuals (seconds), the most that fit in a window of +-[`ON_LINE`], and the window's centre.
fn densest(sorted: &[f64]) -> (usize, f64) {
    let (mut best, mut centre, mut lo) = (0usize, 0.0, 0usize);
    for hi in 0..sorted.len() {
        while sorted[hi] - sorted[lo] > 2.0 * ON_LINE {
            lo += 1;
        }
        if hi + 1 - lo > best {
            (best, centre) = (hi + 1 - lo, (sorted[hi] + sorted[lo]) / 2.0);
        }
    }
    (best, centre)
}

/// A beat jump in a steady track (RustDJ's own step): an edit that moves the beat by a fraction of a beat for good.
/// Atim - Number One is 86.00 BPM, but from a record scratch at 1:47 on, the beat lands about 80 ms later (the
/// user heard it). One straight line splits the difference there (85.95 BPM, up to 30 ms off on both sides).
///
/// The tracked beats `x` are fitted with one period (within +-0.2 % of `period`) and two offsets, split at every
/// 4th beat and then refined to the beat; the split that puts the most beats within 25 ms of the line wins. It is a
/// jump when it puts at least 15 % more of the beats on the line and moves the beat by 40 ms to 0.3 beat. Then a
/// least-squares fit over the beats within 0.12 beat of either line settles the period and both offsets, and each
/// side must keep 90 % of its beats on its own line.
///
/// On 342 songs the user had gridded by hand in VirtualDJ this finds Atim and nothing else (96 % and 99 % of the
/// beats on the two lines). The other large gains were the tracker sliding half a beat (0.46-0.49 beat), jumps of
/// 36 ms and less (frame noise: Kelly Krow - Gimme The Night fits its constant VirtualDJ grid within 30 ms all
/// through), and wobbles that come back (Victony - Soweto swings between -45 and +15 ms: 83 % and 57 %).
fn find_jump(x: &[f64], period: f64, phase: f64) -> Option<Jump> {
    let n = x.len();
    if n < 2 * JUMP_SIDE || period <= 0.0 {
        return None;
    }
    let residuals = |p: f64| -> Vec<f64> {
        x.iter()
            .map(|&t| {
                let v = (t - phase) / p;
                (v - v.round()) * p
            })
            .collect()
    };
    let sorted = |r: &[f64]| -> Vec<f64> {
        let mut s = r.to_vec();
        s.sort_by(f64::total_cmp);
        s
    };
    let split = |r: &[f64], k: usize| -> (usize, f64) {
        let (c1, o1) = densest(&sorted(&r[..k]));
        let (c2, o2) = densest(&sorted(&r[k..]));
        (c1 + c2, o2 - o1)
    };
    let single = residuals(period).iter().filter(|r| r.abs() < ON_LINE).count();
    // (count, split, offset change, period)
    // Maintain sorted `left = r[..k]` and `right = r[k..]` incrementally as `k` advances by 4, avoiding
    // ~1,300 allocations and full re-sorts per track while staying bit-identical.
    let mut best = (single, 0usize, 0.0f64, period);
    let mut left: Vec<f64> = Vec::with_capacity(n);
    let mut right: Vec<f64> = Vec::with_capacity(n);
    for step in -4..=4 {
        let p = period * (1.0 + 0.0005 * f64::from(step));
        let r = residuals(p);
        let mut k = JUMP_SIDE;
        left.clear();
        left.extend_from_slice(&r[..k]);
        left.sort_unstable_by(f64::total_cmp);
        right.clear();
        right.extend_from_slice(&r[k..]);
        right.sort_unstable_by(f64::total_cmp);
        loop {
            let (c1, o1) = densest(&left);
            let (c2, o2) = densest(&right);
            let count = c1 + c2;
            if count > best.0 {
                best = (count, k, o2 - o1, p);
            }
            if k + 4 > n - JUMP_SIDE {
                break;
            }
            for &val in &r[k..k + 4] {
                let lp = left.partition_point(|&v| v < val);
                left.insert(lp, val);
                let rp = right.partition_point(|&v| v < val);
                right.remove(rp);
            }
            k += 4;
        }
    }
    let (count, mut k, _, p) = best;
    if k == 0 || ((count - single) as f32) < JUMP_GAIN * n as f32 {
        return None;
    }
    // To the beat: the split within 3 beats of the coarse one.
    let r = residuals(p);
    let mut top = 0;
    for kk in k.saturating_sub(3).max(JUMP_SIDE)..=(k + 3).min(n - JUMP_SIDE) {
        let (c, _) = split(&r, kk);
        if c > top {
            (top, k) = (c, kk);
        }
    }
    let (_, o1) = densest(&sorted(&r[..k]));
    let (_, o2) = densest(&sorted(&r[k..]));
    let (mut before, mut after, mut period) = (phase + o1, phase + o2, p);
    // One period, two offsets, least squares over the beats within 0.12 beat of their line; three rounds.
    for _ in 0..3 {
        let mut sides = [(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); 2]; // (m, sk, st, skk, skt)
        for (i, &t) in x.iter().enumerate() {
            let (side, offset) = if i < k { (0, before) } else { (1, after) };
            let kk = ((t - offset) / period).round();
            if (t - offset - kk * period).abs() < 0.12 * period {
                let s = &mut sides[side];
                *s = (s.0 + 1.0, s.1 + kk, s.2 + t, s.3 + kk * kk, s.4 + kk * t);
            }
        }
        if sides.iter().any(|s| s.0 < 8.0) {
            return None;
        }
        // Common slope: sum over both sides of the centred cross products over the centred squares.
        let (num, den) = sides.iter().fold((0.0, 0.0), |(num, den), s| {
            (num + s.4 - s.1 * s.2 / s.0, den + s.3 - s.1 * s.1 / s.0)
        });
        if den.abs() < 1e-9 {
            return None;
        }
        period = num / den;
        before = (sides[0].2 - period * sides[0].1) / sides[0].0;
        after = (sides[1].2 - period * sides[1].1) / sides[1].0;
    }
    let change = after - before;
    if change.abs() < JUMP_MIN || change.abs() > JUMP_MAX * period {
        return None;
    }
    let on_line = |side: &[f64], offset: f64| {
        side.iter().filter(|&&t| (t - offset - ((t - offset) / period).round() * period).abs() < ON_LINE).count()
    };
    let clean = |side: &[f64], offset: f64| on_line(side, offset) as f32 >= JUMP_FIT * side.len() as f32;
    if !clean(&x[..k], before) || !clean(&x[k..], after) {
        return None;
    }
    Some(Jump { period, before, after, at: x[k] })
}

/// How far below the loud beats (90th percentile of the beat levels) a low hit may be and still count as a kick:
/// 6 dB, ln 2 in the log-magnitude spectrogram.
const KICK_RANGE: f32 = std::f32::consts::LN_2;
/// The kick decides the bar phase when the downbeat model gives the kick's phase at least this share of the support
/// of the phase it picked.
const KICK_TIEBREAK: f32 = 0.5;

/// Highest low-band level within +-2 frames of `time` (negative infinity past its end).
fn low_level(low_band: &[f32], time: f32) -> f32 {
    let f = (time * FPS as f32).round() as i64;
    ((f - 2).max(0)..=(f + 2).min(low_band.len() as i64 - 1))
        .map(|k| low_band[k as usize])
        .fold(f32::NEG_INFINITY, f32::max)
}

/// Kick-stem hits this far below the stem's loud beats (ln 4 = 12 dB) still count as kicks. The stem is close to
/// silent between kicks, so the range leaves out only bleed and bass, and takes in the softer kicks of an intro.
const STEM_KICK_RANGE: f32 = 2.0 * std::f32::consts::LN_2;

/// The groove's first kick: the first beat with a loud low hit (within 6 dB of the loud beats) that comes back one
/// and two bars (4 and 8 beats) later. A lone pickup, a fill or an off-beat bass note before the drop does not
/// repeat on the beat, so it is passed over. With VirtualDJ's kick stem (`kick_stem`: its low band, may be empty)
/// the three hits must be kicks there too, so a run of bass notes in the mix cannot pass for the groove.
/// None without low-band data or without such a beat.
///
/// The stem only vetoes: its own levels would make a poor kick finder. In a groove with kicks on 1 and 3, the loud
/// ones swap between the two, and the first that passes the 6 dB test can be a 3 (Branko - Reserva Pra Dois:
/// 1 is right, the stem alone puts it on beat 3). On 384 truth songs, swapping the mix's low band for the stem's in
/// every kick test broke 3 songs and fixed 1 by 0.01 of a level; this veto changed 1 song, for the worse (Marcia -
/// Vida: past a soft intro, the groove kick lands where the lead-in test fires). Detection leaves the stem out
/// (`grid::USE_KICK_STEM`).
pub fn groove_kick(beats: &[f32], low_band: &[f32], kick_stem: &[f32]) -> Option<usize> {
    if low_band.is_empty() || beats.len() < 9 {
        return None;
    }
    let strong = loud_hits(beats, low_band, KICK_RANGE)?;
    let kicks = if kick_stem.is_empty() { vec![true; beats.len()] } else { loud_hits(beats, kick_stem, STEM_KICK_RANGE)? };
    let hit = |i: usize| strong[i] && kicks[i];
    (0..beats.len() - 8).find(|&i| hit(i) && hit(i + 4) && hit(i + 8))
}

/// Which `beats` carry a loud hit in `band`: a level ([`low_level`]) within `range` of the 90th percentile of the
/// beats' levels. None when no beat has a level (all past the band's end).
fn loud_hits(beats: &[f32], band: &[f32], range: f32) -> Option<Vec<bool>> {
    let levels: Vec<f32> = beats.iter().map(|&t| low_level(band, t)).collect();
    let mut sorted: Vec<f32> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f32::total_cmp);
    let loud = sorted[(sorted.len() - 1) * 9 / 10];
    Some(levels.iter().map(|&v| v > loud - range).collect())
}

/// The kick breaks a downbeat tie (RustDJ's own step, after [`assign_downbeats`]). The downbeat model sometimes
/// cannot tell two bar phases apart, typically beats 1 and 3. When it gives the phase of the groove's first kick
/// ([`groove_kick`]) at least half the support of the phase it picked there (support: the downbeat probability
/// summed over all beats of a phase), the bar that holds the kick is moved so that the kick is its 1. When the model
/// is sure, the kick is ignored: drums can start on beat 3, and pickups can come back on the beat.
///
/// `beats` is the full beat list, `lead` the beats [`assign_downbeats`] dropped and `marks` its bar marks;
/// `kick_stem` as in [`groove_kick`]. Returns the new lead and marks, or None to keep them. On 60 test songs the
/// model put the 1 on the user's kick mark 58 times; the kick alone 54 times. Where the kick was wrong the model
/// gave its phase at most 0.07 of the support; on the two songs where the model was wrong it gave the kick's phase
/// 0.73 and 1.04.
fn kick_tiebreak(
    beats: &[f32],
    lead: usize,
    marks: &[usize],
    downbeat_logits: &[f32],
    low_band: &[f32],
    kick_stem: &[f32],
) -> Option<(usize, Vec<usize>)> {
    let kick = groove_kick(beats, low_band, kick_stem)?;
    // Bar starts as indices into `beats`; the bar phase at the kick comes from the last start at or before it.
    let mut starts: Vec<usize> =
        std::iter::once(lead).chain(marks.iter().filter(|&&m| m > 0).map(|&m| m + lead)).collect();
    let r = starts.iter().rposition(|&s| s <= kick).unwrap_or(0);
    let off = (kick as i64 - starts[r] as i64).rem_euclid(4) as usize;
    if off == 0 {
        return None;
    }
    let support = phase_support(beats, downbeat_logits);
    if support[kick % 4] < KICK_TIEBREAK * support[starts[r] % 4] {
        return None;
    }
    if r == 0 {
        // The first downbeat is the earliest beat in the kick's phase that is not before the start of the track.
        starts[0] = kick % 4;
        while starts[0] < kick && beats[starts[0]] < 0.0 {
            starts[0] += 4;
        }
    } else {
        starts[r] += off;
    }
    let lead = starts[0];
    Some((lead, starts[1..].iter().filter(|&&s| s > lead).map(|&s| s - lead).collect()))
}

/// Downbeat support of each bar phase: the downbeat probability summed over the beats `k` with `k % 4 == phase`.
fn phase_support(beats: &[f32], downbeat_logits: &[f32]) -> [f32; 4] {
    let mut support = [0.0f32; 4];
    for (k, &t) in beats.iter().enumerate() {
        support[k % 4] += downbeat_probability(downbeat_logits, t);
    }
    support
}

/// Share of the best phase's support the kick's phase needs before the kick settles beat 1 against beat 3.
/// Raised from 0.25 to 0.40 on 5-fold held-out CV of the 949-song fine-tuned model (`beat_this_ft.onnx`, WiSE-FT
/// alpha=0.75, 2026-12-01): below 0.40 all non-lead-in overrides were wrong (C4 Pedro - Não Estamos Bem 0.32,
/// Tiana Major9 - Collide 0.24, Pablo Cepeda - Con Calma 0.23), while right overrides start at 0.409 (Elizio -
/// Make Love On Tempo), lifting 949-song held-out full-grid accuracy to 940/949 (99.05 %) with 0 regressions.
const BAR_KICK_SHARE: f32 = 0.40;
/// Below this share of the best phase's support, a kick that leads in ([`is_lead_in`]) leaves the 1 to the model.
/// On 5-fold held-out CV of the fine-tuned model (`beat_this_ft.onnx`, WiSE-FT alpha=0.60, 556 steady truth songs,
/// 2026-12-01), wrong-kick lead-ins reach 0.68 (Yola Araujo - Quadradinha) while right-kick lead-ins above it start
/// at 0.935 (Bad Bunny - Ojitos Lindos); 0.80 sits in the middle of that plateau (552/556 bar, 553/558 full grid).
/// It was 0.56 for `final0` (0.65 earlier).
const LEAD_IN_SHARE: f32 = 0.80;

/// True when the kick at `beats[kick]` leads in to harder hits two beats later: over its first 4 bars, the beats
/// 2 after it have the larger total rise of the low band ([`low_onset`]). The kick is then a pickup into the drop,
/// and the drop is where the 1 is (Yola Araujo - Quadradinha: the user heard a weak hit at 0:19.5 and the strong
/// kick at the drop, 2 beats later).
fn is_lead_in(beats: &[f32], low_band: &[f32], kick: usize) -> bool {
    let rise: f32 = (0..4)
        .map(|bar| kick + 4 * bar)
        .filter(|&k| k + 2 < beats.len())
        .map(|k| low_onset(low_band, beats[k + 2]) - low_onset(low_band, beats[k]))
        .sum();
    rise > 0.0
}

/// Bar phase of a steady track (RustDJ's own rule, in place of VirtualDJ's phase runs): which beats are the 1s,
/// one choice for the whole song. It is the phase with the most downbeat support ([`phase_support`]) over the
/// whole song. The groove's first kick ([`groove_kick`]) overrules it only between beats 1 and 3: when the kick is
/// two beats from that phase and its phase has at least a quarter of the support, and not when the kick only leads
/// in to harder hits two beats later ([`is_lead_in`]) while the model gives its phase less than [`LEAD_IN_SHARE`]
/// of the support.
/// Without any downbeat support the kick decides alone. Returns 0-3, an index into `beats`.
///
/// Measured on 199 steady songs the user had gridded by hand in VirtualDJ (constant grids, cues on the 1s):
/// - VirtualDJ's phase runs with their mid-song bar changes, plus [`kick_tiebreak`]: 177 songs right all through.
///   The user's own cues contradicted the mid-song changes 25 times and agreed with them 3 times.
/// - This rule: 197. One miss is a song whose own VDJ grid disagrees with a later cue of the user's.
/// - Kick 1 or 3 beats from the support's choice: the kick was wrong all 27 times.
/// - It is also right on all 60 songs whose first kick the user marked.
///
/// With 140 more steady songs (the user's Lambada library), the kick overrules the model on 14: right on 12, and
/// wrong on 2 where it leads in to the drop (Yola Araujo - Quadradinha, share 0.38; Sahara Rose - Be The Vibe,
/// 0.55). The lead-in test sorts all 14. Two kicks that are right also lead in by this test (Quatro - Danca Ma
/// Mi, Yola Semedo - Volta Amor), but the model is nearly undecided there (0.78, 0.85), hence [`LEAD_IN_SHARE`].
/// A friend's library (272 steady songs) added two more right kicks that lead in, at 0.59 and 0.64.
///
/// `kick_stem` (may be empty) is VirtualDJ's kick stem, which [`groove_kick`] uses to pass over bass notes.
pub fn steady_bar_phase(beats: &[f32], downbeat_logits: &[f32], low_band: &[f32], kick_stem: &[f32]) -> usize {
    bar_call(beats, downbeat_logits, low_band, kick_stem).phase
}

/// What the groove's first kick ([`groove_kick`]) did in [`steady_bar_phase`]. `share` is the downbeat support of
/// the kick's phase over that of the model's best phase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KickCall {
    /// No groove kick: no low band, or no loud low hit that comes back one and two bars later.
    NoKick,
    /// The kick is on the model's 1.
    Agrees,
    /// The kick is `offset` beats (1-3) after the model's 1 and was not followed: 1 or 3 beats away it never is,
    /// 2 beats away when its share is under [`BAR_KICK_SHARE`].
    Ignored { offset: usize, share: f32 },
    /// The kick moved the 1 two beats from the model's choice. `leads_in`: the lead-in test ([`is_lead_in`]) fired
    /// too, but the share was at least [`LEAD_IN_SHARE`], so the kick won anyway.
    Overruled { share: f32, leads_in: bool },
    /// The kick would have moved the 1, but it leads in to harder hits two beats later ([`is_lead_in`]), so the
    /// model's 1 stays.
    LeadIn { share: f32 },
    /// The downbeat model gave no support at all; the kick alone set the 1.
    KickAlone,
}

/// The bar phase [`steady_bar_phase`] picks, with what it was picked from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarCall {
    /// 0-3, an index into `beats`: the first 1.
    pub phase: usize,
    /// Downbeat support ([`phase_support`]) of the four phases, by index into `beats` mod 4.
    pub support: [f32; 4],
    pub kick: KickCall,
}

/// [`steady_bar_phase`] with its reasons.
pub fn bar_call(beats: &[f32], downbeat_logits: &[f32], low_band: &[f32], kick_stem: &[f32]) -> BarCall {
    let support = phase_support(beats, downbeat_logits);
    let best = (1..4).fold(0, |b, k| if support[k] > support[b] { k } else { b });
    let (phase, kick) = match groove_kick(beats, low_band, kick_stem) {
        None => (best, KickCall::NoKick),
        Some(kick) if support[best] <= 0.0 => (kick % 4, KickCall::KickAlone),
        Some(kick) => {
            let offset = (kick + 4 - best) % 4;
            let share = support[kick % 4] / support[best];
            if offset == 0 {
                (best, KickCall::Agrees)
            } else if offset == 2 && share >= BAR_KICK_SHARE {
                let leads_in = is_lead_in(beats, low_band, kick);
                if share < LEAD_IN_SHARE && leads_in {
                    (best, KickCall::LeadIn { share })
                } else {
                    (kick % 4, KickCall::Overruled { share, leads_in })
                }
            } else {
                (best, KickCall::Ignored { offset, share })
            }
        }
    };
    BarCall { phase, support, kick }
}

/// Full post-processing. None when no grid can be built (fewer than 2 beats), and - unlike VirtualDJ, which grids
/// anything - when no frame reaches beat probability 0.5 (silence, noise, beatless audio).
/// `low_band` is [`super::mel::low_band`] of the same spectrogram, `kick_stem` that of VirtualDJ's kick stem of the
/// track (see [`super::analyze_with_kick`]); either may be empty.
pub fn grid_from_logits(logits: &Logits, low_band: &[f32], kick_stem: &[f32], settings: &Settings) -> Option<BeatGrid> {
    analyze_logits(logits, low_band, kick_stem, settings).0
}

/// Why a grid may be wrong: a song whose analysis was a close call, or took a path that has gone wrong before.
/// Measured on the user's hand-gridded truth songs (see each variant); a grid without doubts is very likely right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Doubt {
    /// The tempo really changes (no straight line holds 85 % of the beats): a fluid grid, check it by ear.
    VariableTempo,
    /// Steady, but only just: fewer than [`NEARLY_VARIABLE`] of the beats on the line.
    NearlyVariable,
    /// A beat jump: the beat moves by a fraction of a beat for good somewhere ([`find_jump`]).
    BeatJump,
    /// The network could not tell the beat from the "&" (its two halves within 1.5x); the kick picked one.
    HalfBeatByKick,
    /// A variable grid with stretches tracked faster than the tempo range and halved ([`fold_fast_beats`]), whose
    /// alternate set the kick picked. In a steady grid the line's own half test ([`Doubt::HalfBeatByKick`]) decides
    /// again, so halving alone is no doubt there.
    FastHalved,
    /// Another beat of the bar has nearly as much downbeat support as the chosen 1 ([`CLOSE_PHASE`]).
    BarPhaseClose,
    /// The kick moved the 1 two beats from the model's choice while the model gave the kick's beat under
    /// [`LEAD_IN_SHARE`] of its support (the band where both bar-phase misses of the truth songs sat), or while the
    /// lead-in test fired too (Quatro - Danca Ma Mi, KVN LOPES - Ca Nu Dexa: right only by the [`LEAD_IN_SHARE`]
    /// line).
    KickOverruled,
    /// The lead-in rule kept the model's 1 against the kick ([`is_lead_in`]): a pickup into the drop, or not.
    KickLeadIn,
    /// No groove kick confirms the 1 (drumless, or no steady kick on the beat): the downbeat model alone.
    NoKick,
    /// The downbeat model hardly fires on the chosen 1s (mean probability under [`WEAK_DOWNBEATS`]).
    WeakDownbeats,
    /// A variable grid with bar changes in mid-song: on the truth songs these were mostly wrong.
    BarChanges,
}

impl Doubt {
    pub const ALL: [Doubt; 11] = [
        Doubt::VariableTempo,
        Doubt::NearlyVariable,
        Doubt::BeatJump,
        Doubt::HalfBeatByKick,
        Doubt::FastHalved,
        Doubt::BarPhaseClose,
        Doubt::KickOverruled,
        Doubt::KickLeadIn,
        Doubt::NoKick,
        Doubt::WeakDownbeats,
        Doubt::BarChanges,
    ];

    /// The doubt with this [`Doubt::code`]; None for a code this version does not know.
    pub fn from_code(code: &str) -> Option<Doubt> {
        Doubt::ALL.into_iter().find(|d| d.code() == code)
    }

    /// Short stable name, for exports and the grid cache.
    pub fn code(self) -> &'static str {
        match self {
            Doubt::VariableTempo => "variable_tempo",
            Doubt::NearlyVariable => "nearly_variable",
            Doubt::BeatJump => "beat_jump",
            Doubt::HalfBeatByKick => "half_beat_by_kick",
            Doubt::FastHalved => "fast_halved",
            Doubt::BarPhaseClose => "bar_phase_close",
            Doubt::KickOverruled => "kick_overruled",
            Doubt::KickLeadIn => "kick_lead_in",
            Doubt::NoKick => "no_kick",
            Doubt::WeakDownbeats => "weak_downbeats",
            Doubt::BarChanges => "bar_changes",
        }
    }

    /// One line for a person: what to listen for.
    pub fn explain(self) -> &'static str {
        match self {
            Doubt::VariableTempo => "tempo changes: check the grid stays on the beat all through",
            Doubt::NearlyVariable => "tempo only just steady: check the end and the breaks stay in sync",
            Doubt::BeatJump => "the beat moves once in the song (an edit): check both sides of the jump",
            Doubt::HalfBeatByKick => "network unsure beat vs off-beat; the kick decided: check the beats are on the kick",
            Doubt::FastHalved => "a stretch was tracked double time and halved: check it is not on the off-beats",
            Doubt::BarPhaseClose => "another beat of the bar looks almost as much like the 1: check the 1",
            Doubt::KickOverruled => "the kick moved the 1 against the downbeat model: check the 1 is not a pickup",
            Doubt::KickLeadIn => "the 1 is 2 beats from the first kick (taken as a pickup): check the 1",
            Doubt::NoKick => "no steady kick to confirm the 1: the downbeat model alone",
            Doubt::WeakDownbeats => "the downbeat model is weak on this song: check the 1",
            Doubt::BarChanges => "the bar position changes in mid-song: check each change",
        }
    }

    /// True for the doubts about which beat is the 1 (bar phase), false for those about the beats themselves.
    pub fn is_about_bar(self) -> bool {
        matches!(
            self,
            Doubt::BarPhaseClose
                | Doubt::KickOverruled
                | Doubt::KickLeadIn
                | Doubt::NoKick
                | Doubt::WeakDownbeats
                | Doubt::BarChanges
        )
    }
}

/// Below this share of the beats on the line, a steady grid is [`Doubt::NearlyVariable`].
const NEARLY_VARIABLE: f32 = 0.9;
/// The network's half-beat choice is undecided below this ratio (as in [`steady_grid`] step 3).
const HALF_UNDECIDED: f32 = 1.5;
/// Halved beats ([`fold_fast_beats`]) from this many on (2 bars) are [`Doubt::FastHalved`].
const HALVED_MIN: usize = 8;
/// Another bar phase with at least this share of the chosen 1's downbeat support is [`Doubt::BarPhaseClose`].
const CLOSE_PHASE: f32 = 0.8;
/// Mean downbeat probability on the chosen 1s below which the model counts as weak.
const WEAK_DOWNBEATS: f32 = 0.3;

/// How sure the analysis is of its grid (RustDJ's own report): the numbers its close calls were made on, and the
/// [`Doubt`]s they add up to. Empty `doubts`: nothing about the song was a close call.
///
/// On the 342 songs the user gridded by hand (Zouk 200, Lambada 142) it flags 25 (7 %), among them every song a
/// rule was written for (Sahara Rose, Yola Araujo, Atim, Quatro, Yola Semedo, Marcia - Vida, Branko, Alan Walker,
/// Neyna). It cannot see J. Balvin - MOJAITA, where the model and the kick agree on a drum roll two beats before
/// the 1 (beat 3 at 0.47 of the 1's support; flagging that would flag 15 % of all songs).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Confidence {
    /// One exact tempo ([`steady_grid`]).
    pub steady: bool,
    /// Share of the beats on the best straight line; None when none could be fitted.
    pub steady_share: Option<f32>,
    /// Steady: [`SteadyLine::half_ratio`].
    pub half_ratio: Option<f32>,
    /// Beats dropped by halving stretches tracked faster than the tempo range.
    pub halved_beats: usize,
    /// Steady: a beat jump.
    pub jump: bool,
    /// Steady: downbeat support of the four beats of the bar, the chosen 1 first, each over the largest.
    pub bar_support: Option<[f32; 4]>,
    /// Steady: mean downbeat probability on the chosen 1s.
    pub downbeat_strength: Option<f32>,
    /// Steady: what the groove's first kick did.
    pub kick: Option<KickCall>,
    /// Variable: bar changes after the first 1.
    pub bar_changes: usize,
    pub doubts: Vec<Doubt>,
}

impl Confidence {
    /// No doubts: nothing about the song was a close call.
    pub fn is_sure(&self) -> bool {
        self.doubts.is_empty()
    }

    fn judge(&mut self) {
        let mut d = Vec::new();
        if !self.steady {
            d.push(Doubt::VariableTempo);
        } else if self.steady_share.is_some_and(|s| s < NEARLY_VARIABLE) {
            d.push(Doubt::NearlyVariable);
        }
        if self.jump {
            d.push(Doubt::BeatJump);
        }
        if self.half_ratio.is_some_and(|r| r < HALF_UNDECIDED) {
            d.push(Doubt::HalfBeatByKick);
        }
        if !self.steady && self.halved_beats >= HALVED_MIN {
            d.push(Doubt::FastHalved);
        }
        if let Some(s) = self.bar_support
            && s[1..].iter().any(|&v| v >= CLOSE_PHASE * s[0])
            && !matches!(self.kick, Some(KickCall::Overruled { .. }))
        {
            d.push(Doubt::BarPhaseClose);
        }
        match self.kick {
            Some(KickCall::Overruled { share, leads_in }) if share < LEAD_IN_SHARE || leads_in => {
                d.push(Doubt::KickOverruled)
            }
            Some(KickCall::LeadIn { .. }) => d.push(Doubt::KickLeadIn),
            Some(KickCall::NoKick | KickCall::KickAlone) => d.push(Doubt::NoKick),
            _ => {}
        }
        if self.downbeat_strength.is_some_and(|s| s < WEAK_DOWNBEATS) {
            d.push(Doubt::WeakDownbeats);
        }
        if !self.steady && self.bar_changes > 0 {
            d.push(Doubt::BarChanges);
        }
        self.doubts = d;
    }
}

/// [`grid_from_logits`], with how sure it is of the grid ([`Confidence`]).
pub fn analyze_logits(
    logits: &Logits,
    low_band: &[f32],
    kick_stem: &[f32],
    settings: &Settings,
) -> (Option<BeatGrid>, Confidence) {
    let mut conf = Confidence::default();
    let grid = grid_and_confidence(logits, low_band, kick_stem, settings, &mut conf);
    if grid.is_some() {
        conf.judge();
    }
    (grid, conf)
}

fn grid_and_confidence(
    logits: &Logits,
    low_band: &[f32],
    kick_stem: &[f32],
    settings: &Settings,
    conf: &mut Confidence,
) -> Option<BeatGrid> {
    if !logits.beat.iter().any(|&x| x > 0.0) {
        return None;
    }
    let (start, end) = region(&logits.beat);
    let activations: Vec<f32> = logits.beat.iter().map(|&x| sigmoid(x)).collect();
    let tracked = dbn::track(&activations, settings.min_bpm, settings.max_bpm.max(TRACK_MAX_BPM));
    let mut beats = fold_fast_beats(&tracked, &logits.downbeat, low_band, settings.max_bpm);
    conf.halved_beats = tracked.len() - beats.len();
    trim_to_region(&mut beats, start, end);
    let (steady, share) = steady_fit(&beats, &logits.beat, &logits.downbeat, low_band);
    conf.steady_share = share;
    if let Some(line) = steady {
        // An exactly constant grid with one bar phase throughout: a single anchor on the line, at the first 1 that
        // is not before the start of the track.
        let beats = &line.beats;
        let call = bar_call(beats, &logits.downbeat, low_band, kick_stem);
        let mut lead = call.phase;
        let top = call.support.iter().copied().fold(0.0f32, f32::max);
        let ones = (beats.len() + 3 - call.phase) / 4;
        conf.steady = true;
        conf.half_ratio = Some(line.half_ratio);
        conf.jump = line.jump.is_some();
        conf.bar_support = (top > 0.0).then(|| std::array::from_fn(|k| call.support[(call.phase + k) % 4] / top));
        conf.downbeat_strength = (ones > 0).then(|| call.support[call.phase] / ones as f32);
        conf.kick = Some(call.kick);
        while lead + 4 < beats.len() && beats[lead] < 0.0 {
            lead += 4;
        }
        if lead + 2 > beats.len() {
            return None;
        }
        let mut t0 = line.first + lead as f64 * line.period;
        let mut anchors = vec![Anchor { time: t0, beat: 0, bar: Some(0) }];
        match line.jump {
            // A beat jump after the first 1: the beat before it and the first one after it are anchors, so the one
            // beat between them takes up the jump and the tempo stays exact on both sides.
            Some((at, shift)) if at > lead => {
                let before = (at - 1 - lead) as i64;
                anchors.push(Anchor { time: t0 + before as f64 * line.period, beat: before, bar: None });
                let time = t0 + (before + 1) as f64 * line.period + shift;
                anchors.push(Anchor { time, beat: before + 1, bar: None });
            }
            Some((_, shift)) => {
                t0 += shift;
                anchors[0].time = t0;
            }
            None => {}
        }
        return BeatGrid::from_anchors(anchors, line.period);
    }
    let peaks = downbeat_peaks(&logits.downbeat);
    let all = beats.clone();
    let mut marks = assign_downbeats(&mut beats, &peaks, settings.downbeat_sensitivity);
    if settings.downbeat_sensitivity > 0
        && let Some((lead, kick_marks)) =
            kick_tiebreak(&all, all.len() - beats.len(), &marks, &logits.downbeat, low_band, kick_stem)
    {
        beats = all[lead..].to_vec();
        marks = kick_marks;
    }
    conf.bar_changes = marks.iter().filter(|&&m| m > 0).count();
    if beats.len() < 2 {
        return None;
    }
    let display = local_periods(&beats);
    let mut points: Vec<Point> = beats
        .iter()
        .enumerate()
        .map(|(k, &b)| Point {
            time: b as f64,
            display_spb: display[k],
            spb: beats.get(k + 1).map_or(0.0, |next| next - b),
            beat: k as i64,
            downbeat: false,
        })
        .collect();
    if let Some(last) = points.len().checked_sub(2).map(|k| points[k].spb) {
        let n = points.len();
        points[n - 1].spb = last;
    }
    for &m in &marks {
        if let Some(p) = points.get_mut(m) {
            p.downbeat = true;
        }
    }
    let tolerance = (settings.sensitivity_ms as f32 * 0.001).min(0.01);
    let segments = merge_segments(&points, tolerance);
    to_grid(&segments, &beats)
}

/// Segments to a [`BeatGrid`]: an anchor per segment start (bar 0 on the first anchor and on downbeat marks), the
/// last segment's period as the tail. Falls back to a constant grid at the median beat interval.
fn to_grid(segments: &[Point], beats: &[f32]) -> Option<BeatGrid> {
    let anchors: Vec<Anchor> = segments
        .iter()
        .enumerate()
        .map(|(k, p)| Anchor { time: p.time, beat: p.beat, bar: (k == 0 || p.downbeat).then_some(0) })
        .collect();
    let tail = segments.last().map(|p| p.spb as f64)?;
    if let Some(grid) = BeatGrid::from_anchors(anchors, tail) {
        return Some(grid);
    }
    let mut intervals: Vec<f32> = beats.windows(2).map(|w| w[1] - w[0]).collect();
    intervals.sort_by(f32::total_cmp);
    let spb = (*intervals.get(intervals.len() / 2)? as f64).clamp(MIN_SPB, MAX_SPB);
    Some(BeatGrid::constant(spb, beats[0] as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steady(n: usize, spb: f32, t0: f32) -> Vec<f32> {
        (0..n).map(|k| t0 + k as f32 * spb).collect()
    }

    #[test]
    fn region_finds_the_first_and_last_strong_frames() {
        let mut logits = vec![-5.0f32; 400];
        logits[30] = 4.0;
        logits[50] = 10.0;
        logits[350] = 3.0;
        let (start, end) = region(&logits);
        assert_eq!(start, 30.0 / 50.0);
        assert_eq!(end, 351.0 / 50.0);
        assert_eq!(region(&[-1.0; 100]), (0.0, 2.0));
    }

    #[test]
    fn trim_keeps_beats_near_the_region() {
        let mut beats = steady(20, 0.5, 0.0);
        trim_to_region(&mut beats, 2.05, 6.0);
        assert_eq!(beats.first(), Some(&2.0));
        assert_eq!(beats.last(), Some(&6.0));
        let mut few = steady(5, 0.5, 0.0);
        trim_to_region(&mut few, 1.5, 1.6);
        assert_eq!(few.len(), 5, "fewer than 4 left: untouched");
    }

    #[test]
    fn downbeat_peaks_merge_neighbours() {
        let mut logits = vec![-3.0f32; 60];
        logits[10] = 2.0;
        logits[20] = 1.0;
        logits[21] = 1.0;
        logits[40] = -0.5;
        assert_eq!(downbeat_peaks(&logits), vec![10, 20]);
    }

    #[test]
    fn downbeats_shift_beat_zero_and_mark_phase_changes() {
        // beats every 0.5 s; downbeats on beats 2, 6, 10, ... then from beat 61 on 61, 65, ...
        let mut beats = steady(120, 0.5, 0.0);
        let mut peaks: Vec<i64> = (2..60).step_by(4).map(|b| (b as f32 * 0.5 * 50.0) as i64).collect();
        peaks.extend((61..120).step_by(4).map(|b| (b as f32 * 0.5 * 50.0) as i64));
        let marks = assign_downbeats(&mut beats, &peaks, 8);
        assert_eq!(beats[0], 1.0, "two leading beats dropped");
        assert_eq!(marks, vec![61 - 2]);
    }

    #[test]
    fn short_phase_runs_are_absorbed() {
        let mut beats = steady(200, 0.5, 0.0);
        let mut downbeat_beats: Vec<i64> = (0..80).step_by(4).collect();
        downbeat_beats.extend([81, 85]); // a 2-bar hiccup
        downbeat_beats.extend((88..200).step_by(4));
        let peaks: Vec<i64> = downbeat_beats.iter().map(|&b| (b as f32 * 25.0) as i64).collect();
        let marks = assign_downbeats(&mut beats, &peaks, 8);
        assert!(marks.is_empty(), "{marks:?}");
        assert_eq!(beats[0], 0.0);
    }

    /// Downbeat logits with a peak at each of `times`.
    fn downbeat_logits(frames: usize, times: &[f32]) -> Vec<f32> {
        let mut v = vec![-6.0f32; frames];
        for &t in times {
            v[(t * FPS as f32).round() as usize] = 6.0;
        }
        v
    }

    #[test]
    fn fast_beats_fold_onto_the_downbeat_half() {
        // 150 BPM, downbeats on beats 1, 5, 9, ... (odd ones): the odd beats survive, at 75 BPM.
        let beats = steady(60, 0.4, 1.0);
        let downs: Vec<f32> = beats.iter().skip(1).step_by(4).copied().collect();
        let out = fold_fast_beats(&beats, &downbeat_logits(2000, &downs), &[], 130.0);
        assert_eq!(out.len(), 30);
        assert!((out[0] - 1.4).abs() < 1e-5, "{:?}", &out[..3]);
        assert!(out.windows(2).all(|w| (w[1] - w[0] - 0.8).abs() < 1e-4));
        // in range already: untouched
        let slow = steady(40, 0.6, 0.0);
        assert_eq!(fold_fast_beats(&slow, &downbeat_logits(2000, &[]), &[], 130.0), slow);
    }

    #[test]
    fn the_kick_outvotes_the_downbeat_model() {
        // 150 BPM; the downbeat model points at the even beats, but the kick (a low-band rise) hits the odd ones.
        let beats = steady(60, 0.4, 1.0);
        let downs: Vec<f32> = beats.iter().step_by(4).copied().collect();
        let mut low = vec![0.0f32; 2000];
        for &t in beats.iter().skip(1).step_by(2) {
            let f = (t * FPS as f32).round() as usize;
            low[f..f + 5].fill(3.0);
        }
        let out = fold_fast_beats(&beats, &downbeat_logits(2000, &downs), &low, 130.0);
        assert!((out[0] - 1.4).abs() < 1e-5, "{:?}", &out[..3]);
    }

    #[test]
    fn a_steady_track_with_a_half_beat_slip_gets_a_straight_grid() {
        // 91 BPM for 3 minutes; the tracker slides half a beat late between 90 s and 110 s, and wobbles +-15 ms.
        let spb = 60.0 / 91.0;
        let beats: Vec<f32> = (0..270)
            .map(|k| {
                let t = 0.25 + k as f32 * spb;
                let wobble = if k % 2 == 0 { 0.015 } else { -0.015 };
                if (90.0..110.0).contains(&t) { t + spb / 2.0 } else { t + wobble }
            })
            .collect();
        let grid = steady_grid(&beats, &[], &[]).expect("steady").beats;
        assert!((grid[1] - grid[0] - spb).abs() < 1e-4);
        assert!((grid[0] - 0.25).abs() < 0.005, "first beat {}", grid[0]);
        let near = |t: f32| grid.iter().map(|g| (g - t).abs()).fold(f32::MAX, f32::min);
        assert!(near(0.25 + 150.0 * spb) < 0.005, "the slipped stretch is back on the beat");
    }

    #[test]
    fn the_kick_picks_the_half_of_a_steady_grid() {
        // Tracked beats sit on the "&"; the kick rises halfway between them.
        let spb = 0.6f32;
        let beats = steady(200, spb, 0.3);
        let mut low = vec![0.0f32; 7000];
        for k in 0..200 {
            let f = ((k as f32 * spb) * FPS as f32).round() as usize;
            low[f..f + 3].fill(4.0);
        }
        let grid = steady_grid(&beats, &[], &low).expect("steady").beats;
        assert!(grid[0].abs() < 0.005 || (grid[0] - spb).abs() < 0.005, "kick half, got {}", grid[0]);
    }

    #[test]
    fn the_common_period_ignores_a_wandering_tracker() {
        // 60 intervals around 0.96 s (frame steps 0.94 / 0.96 / 0.98) and 70 wandering ones spread over 0.70-0.84 s:
        // the plain median (0.83) is a wander value, the most common interval is 0.96.
        let mut iv: Vec<f64> = (0..60).map(|k| [0.94, 0.96, 0.98][k % 3]).collect();
        iv.extend((0..70).map(|k| 0.70 + 0.002 * k as f64));
        iv.sort_by(f64::total_cmp);
        assert!(iv[iv.len() / 2] < 0.9, "the median is pulled off");
        assert!((common_period(&iv) - 0.96).abs() < 1e-9, "got {}", common_period(&iv));
        assert_eq!(common_period(&[]), 0.0);
    }

    #[test]
    fn a_short_wander_and_a_fade_out_stay_steady() {
        // 75 BPM for 3 minutes; the tracker wanders a quarter beat off from 152 s to 175 s and again in the last 3 s.
        // By window that is 2 of 10 windows off the line; by beat 29 of 229.
        let spb = 0.8f32;
        let beats: Vec<f32> = (0..229)
            .map(|k| {
                let t = 0.4 + k as f32 * spb;
                if (152.0..175.0).contains(&t) || t >= 180.0 { t + spb / 4.0 } else { t }
            })
            .collect();
        let line = steady_grid(&beats, &[], &[]).expect("steady");
        assert!((line.period - f64::from(spb)).abs() < 1e-4, "period {}", line.period);
    }

    #[test]
    fn a_real_tempo_change_is_left_alone() {
        // 100 BPM for 60 s, then 110 BPM for 60 s.
        let mut beats = steady(100, 0.6, 0.0);
        let t = *beats.last().unwrap();
        beats.extend((1..=110).map(|k| t + k as f32 * 60.0 / 110.0));
        assert!(steady_grid(&beats, &[], &[]).is_none());
    }

    #[test]
    fn a_fast_stretch_joins_the_slow_beats_without_a_jump() {
        // 20 beats at 75 BPM, then the tracker doubles to 150 BPM; downbeats every 4 slow beats throughout.
        let mut beats = steady(20, 0.8, 0.0);
        let t = *beats.last().unwrap();
        beats.extend((1..=40).map(|k| t + k as f32 * 0.4));
        let downs: Vec<f32> = (0..15).map(|k| k as f32 * 3.2).collect();
        let out = fold_fast_beats(&beats, &downbeat_logits(3000, &downs), &[], 130.0);
        assert!(out.windows(2).all(|w| (w[1] - w[0] - 0.8).abs() < 1e-4), "{out:?}");
        assert!((out.last().unwrap() - (t + 16.0)).abs() < 1e-4);
    }

    #[test]
    fn steady_beats_get_one_period() {
        let beats = steady(64, 0.5, 1.0);
        let periods = local_periods(&beats);
        assert!(periods.iter().all(|p| (p - 0.5).abs() < 1e-5), "{periods:?}");
    }

    #[test]
    fn steady_grid_merges_into_one_segment() {
        let beats = steady(64, 0.5, 1.0);
        let display = local_periods(&beats);
        let points: Vec<Point> = beats
            .iter()
            .enumerate()
            .map(|(k, &b)| Point { time: b as f64, display_spb: display[k], spb: 0.5, beat: k as i64, downbeat: false })
            .collect();
        let segs = merge_segments(&points, 0.01);
        // the first segment stops on the last bar line (beat 60), as in VirtualDJ
        assert_eq!(segs.iter().map(|s| s.beat).collect::<Vec<_>>(), vec![0, 60]);
        assert!(segs.iter().all(|s| (s.spb - 0.5).abs() < 1e-5), "{segs:?}");
        let grid = to_grid(&segs, &beats).unwrap();
        assert!((grid.time_at(10.0) - 6.0).abs() < 1e-4);
    }

    #[test]
    fn tempo_change_splits_segments_on_a_bar() {
        let mut beats = steady(40, 0.5, 0.0);
        let t = *beats.last().unwrap();
        beats.extend((1..41).map(|k| t + k as f32 * 0.45));
        let display = local_periods(&beats);
        let points: Vec<Point> = beats
            .iter()
            .enumerate()
            .map(|(k, &b)| Point { time: b as f64, display_spb: display[k], spb: 0.0, beat: k as i64, downbeat: false })
            .collect();
        let segs = merge_segments(&points, 0.01);
        assert!(segs.len() >= 2, "{segs:?}");
        // Display period k describes the interval before beat k, so the change shows at beat 40 and, as in
        // VirtualDJ, the first segment runs to beat 40 including the first short interval: its inner beats sit on
        // the chord from beat 0 to beat 40. Every later beat is exact.
        assert_eq!(segs[1].beat, 40, "{segs:?}");
        let grid = to_grid(&segs, &beats).unwrap();
        for (k, b) in beats.iter().enumerate() {
            let tolerance = if k < 40 { 0.05 } else { 1e-4 };
            assert!((grid.time_at(k as f64) - *b as f64).abs() < tolerance, "beat {k}");
        }
    }

    /// Low band with a loud hit (3.0 over 3 frames) at each of `times`.
    fn kicks(frames: usize, times: &[f32]) -> Vec<f32> {
        let mut v = vec![0.0f32; frames];
        for &t in times {
            let f = (t * FPS as f32).round() as usize;
            v[f..f + 3].fill(3.0);
        }
        v
    }

    #[test]
    fn the_groove_kick_skips_a_lone_pickup() {
        // A lone hit on beat 3, then the groove: kicks on beats 8, 12, 16, ...
        let beats = steady(64, 0.5, 1.0);
        let mut times = vec![beats[3]];
        times.extend(beats.iter().skip(8).step_by(4));
        assert_eq!(groove_kick(&beats, &kicks(2000, &times), &[]), Some(8));
        assert_eq!(groove_kick(&beats, &[], &[]), None);
    }

    #[test]
    fn the_kick_stem_passes_over_bass_notes() {
        // In the mix's low band, bass notes on beats 4, 8 and 12 look like a groove; the drums come in on beat 14
        // (kicks on 14, 18, 22, ...). The kick stem has only the kicks.
        let beats = steady(64, 0.5, 1.0);
        let drums: Vec<f32> = beats.iter().skip(14).step_by(4).copied().collect();
        let mut low_times = vec![beats[4], beats[8], beats[12]];
        low_times.extend(&drums);
        let mix = kicks(2000, &low_times);
        assert_eq!(groove_kick(&beats, &mix, &[]), Some(4), "the mix alone takes the bass notes");
        assert_eq!(groove_kick(&beats, &mix, &kicks(2000, &drums)), Some(14));
    }

    #[test]
    fn the_kick_breaks_a_downbeat_tie() {
        // The downbeat model hears beat 0 as the 1 for the first half and beat 2 for the second, so its first run
        // starts on beat 0. The kick hits beats 6, 10, 14, ...: the 1 moves to beat 2.
        let beats = steady(128, 0.5, 1.0);
        let downs: Vec<f32> =
            (0..128).filter(|k| if *k < 64 { k % 4 == 0 } else { k % 4 == 2 }).map(|k| beats[k]).collect();
        let logits = downbeat_logits(4000, &downs);
        let low = kicks(4000, &beats.iter().skip(6).step_by(4).copied().collect::<Vec<_>>());
        let mut kept = beats.clone();
        let marks = assign_downbeats(&mut kept, &downbeat_peaks(&logits), 8);
        assert_eq!((beats.len() - kept.len(), marks.clone()), (0, vec![66]));
        assert_eq!(kick_tiebreak(&beats, 0, &marks, &logits, &low, &[]), Some((2, vec![64])));
    }

    #[test]
    fn a_sure_downbeat_ignores_the_kick() {
        // The model hears beat 0 as the 1 throughout; the drums come in on beat 2 (kicks on 2, 6, 10, ...).
        let beats = steady(128, 0.5, 1.0);
        let downs: Vec<f32> = beats.iter().step_by(4).copied().collect();
        let logits = downbeat_logits(4000, &downs);
        let low = kicks(4000, &beats.iter().skip(2).step_by(4).copied().collect::<Vec<_>>());
        assert_eq!(kick_tiebreak(&beats, 0, &[], &logits, &low, &[]), None);
    }

    #[test]
    fn the_kick_settles_beat_one_against_beat_three() {
        // The downbeat model leans to beats 2, 6, 10, ... (probability ~1) over 0, 4, 8, ... (0.5).
        let beats = steady(128, 0.5, 1.0);
        let mut logits = vec![-6.0f32; 4000];
        for (k, &t) in beats.iter().enumerate() {
            let f = (t * FPS as f32).round() as usize;
            logits[f] = match k % 4 {
                2 => 6.0,
                0 => 0.0,
                _ => -6.0,
            };
        }
        let kicks_on = |phase: usize| kicks(4000, &beats.iter().skip(phase).step_by(4).copied().collect::<Vec<_>>());
        assert_eq!(steady_bar_phase(&beats, &logits, &[], &[]), 2, "no kick: the model's phase");
        assert_eq!(steady_bar_phase(&beats, &logits, &kicks_on(0), &[]), 0, "kick two beats away, half the support");
        assert_eq!(steady_bar_phase(&beats, &logits, &kicks_on(3), &[]), 2, "a kick one beat away is ignored");
        // What the kick did, for the confidence report.
        assert_eq!(bar_call(&beats, &logits, &[], &[]).kick, KickCall::NoKick);
        assert_eq!(bar_call(&beats, &logits, &kicks_on(2), &[]).kick, KickCall::Agrees);
        let over = bar_call(&beats, &logits, &kicks_on(0), &[]).kick;
        assert!(matches!(over, KickCall::Overruled { share, leads_in: false } if (share - 0.5).abs() < 0.05), "{over:?}");
        let one_off = bar_call(&beats, &logits, &kicks_on(3), &[]).kick;
        assert!(matches!(one_off, KickCall::Ignored { offset: 1, .. }), "{one_off:?}");
        // Below BAR_KICK_SHARE (0.40): a kick two beats away is ignored (sigmoid(-1.0) ≈ 0.27).
        let mut strong_logits = vec![-6.0f32; 4000];
        for (k, &t) in beats.iter().enumerate() {
            let f = (t * FPS as f32).round() as usize;
            strong_logits[f] = match k % 4 {
                2 => 6.0,
                0 => -1.0,
                _ => -6.0,
            };
        }
        assert_eq!(steady_bar_phase(&beats, &strong_logits, &kicks_on(0), &[]), 2, "share 0.27: ignored below 0.40");
        assert!(matches!(bar_call(&beats, &strong_logits, &kicks_on(0), &[]).kick, KickCall::Ignored { offset: 2, .. }));
    }

    #[test]
    fn downbeats_break_a_half_beat_tie_before_the_kick() {
        // 120 BPM (period 0.5 s = 25 frames): beat logits fire equally on both halves (on-beat and "&"), low-band
        // kicks fire on the off-beat (syncopated "&"), but downbeat logits clearly favour the true on-beat half.
        let beats = steady(64, 0.5, 1.0);
        let frames = 2000;
        let mut beat_logits = vec![-6.0f32; frames];
        let mut db_logits = vec![-6.0f32; frames];
        let mut off_kicks = Vec::new();
        for (k, &t) in beats.iter().enumerate() {
            let f_on = (t * FPS as f32).round() as usize;
            let f_off = ((t + 0.25) * FPS as f32).round() as usize;
            beat_logits[f_on] = 4.0;
            beat_logits[f_off] = 4.0;
            if k % 4 == 0 {
                db_logits[f_on] = 4.0;
            }
            off_kicks.push(t + 0.25);
        }
        let low = kicks(frames, &off_kicks);
        let line = steady_fit(&beats, &beat_logits, &db_logits, &low).0.expect("steady");
        assert!((line.first - 1.0).abs() < 0.02, "expected on-beat 1.0 s, got {}", line.first);
    }

    #[test]
    fn the_confidence_names_the_close_calls() {
        // 120 BPM; the downbeat model hears beat 1 as the 1 for 15 bars, then beat 3 for 13: nearly a tie.
        let frames = 3000;
        let mut beat = vec![-6.0f32; frames];
        let mut downbeat = vec![-6.0f32; frames];
        for k in 0..115 {
            let f = 50 + 25 * k;
            beat[f] = 6.0;
            if (k < 60 && k % 4 == 1) || (k >= 60 && k % 4 == 3) {
                downbeat[f] = 6.0;
            }
        }
        let (grid, conf) = analyze_logits(&Logits { beat, downbeat }, &[], &[], &Settings::default());
        assert!(grid.is_some());
        assert!(conf.steady && !conf.jump && conf.halved_beats == 0, "{conf:?}");
        assert_eq!(conf.doubts, vec![Doubt::BarPhaseClose, Doubt::NoKick], "{conf:?}");
        let s = conf.bar_support.expect("support");
        assert!((s[0] - 1.0).abs() < 1e-6 && (s[2] - 13.0 / 15.0).abs() < 0.01, "{s:?}");
        assert!(!conf.is_sure());
    }

    #[test]
    fn a_kick_that_leads_in_leaves_the_one_to_the_model() {
        // The model leans to beats 2, 6, 10, ...; kicks on 0, 4, 8, ... are loud enough to count, but the hits two
        // beats later (on the model's phase) are harder: the kick only leads in to them.
        let beats = steady(128, 0.5, 1.0);
        let logits_with = |other: f32| {
            let mut logits = vec![-6.0f32; 4000];
            for (k, &t) in beats.iter().enumerate() {
                let f = (t * FPS as f32).round() as usize;
                logits[f] = match k % 4 {
                    2 => 6.0,
                    0 => other,
                    _ => -6.0,
                };
            }
            logits
        };
        let mut low = vec![0.0f32; 4000];
        for (k, &t) in beats.iter().enumerate() {
            let level = match k % 4 {
                0 => 3.5,
                2 => 4.0,
                _ => continue,
            };
            let f = (t * FPS as f32).round() as usize;
            low[f..f + 3].fill(level);
        }
        assert!(is_lead_in(&beats, &low, 0));
        assert_eq!(steady_bar_phase(&beats, &logits_with(0.0), &low, &[]), 2, "share 0.50: the model's phase");
        assert_eq!(steady_bar_phase(&beats, &logits_with(0.75), &low, &[]), 2, "share 0.68: still the model's phase");
        assert_eq!(steady_bar_phase(&beats, &logits_with(1.5), &low, &[]), 0, "share 0.82: the kick decides");
    }

    /// Beat and downbeat logits for beats at `frames` (one beat per entry, a downbeat every 4 from the first).
    fn beats_at(frames: &[usize], len: usize) -> Logits {
        let (mut beat, mut downbeat) = (vec![-6.0f32; len], vec![-6.0f32; len]);
        for (k, &f) in frames.iter().enumerate() {
            beat[f] = 6.0;
            if k % 4 == 0 {
                downbeat[f] = 6.0;
            }
        }
        Logits { beat, downbeat }
    }

    #[test]
    fn a_beat_jump_keeps_the_tempo_on_both_sides() {
        // 86 BPM, 300 beats; from beat 150 on the beat lands 80 ms (4 frames) later, as in Atim - Number One.
        let spb = 60.0 / 86.0;
        let frames: Vec<usize> = (0..300)
            .map(|k| (25.0 + k as f64 * spb * FPS).round() as usize + if k >= 150 { 4 } else { 0 })
            .collect();
        let logits = beats_at(&frames, 10_600);
        let (grid, conf) = analyze_logits(&logits, &[], &[], &Settings::default());
        let grid = grid.expect("grid");
        assert!(conf.doubts.contains(&Doubt::BeatJump), "{conf:?}");
        assert_eq!(grid.anchors().len(), 3, "{:?}", grid.anchors());
        for t in [30.0, 80.0, 130.0, 190.0] {
            assert!((grid.spb_at(t) - spb).abs() < 2e-4, "{} BPM at {t} s", grid.bpm_at(t));
        }
        // Every beat within a frame of the grid, on both sides of the jump; the 1s stay on the downbeats.
        for (k, &f) in frames.iter().enumerate() {
            let t = f as f64 / FPS;
            let b = grid.beat_at(t);
            assert!((b - b.round()).abs() * spb < 0.012, "beat {k} at {t:.3} s is {:.0} ms off", (b - b.round()) * spb * 1e3);
            assert_eq!(grid.bar_beat(b.round() as i64), (k % 4) as u8, "beat {k}");
        }
    }

    #[test]
    fn noise_slips_and_wobbles_are_no_jump() {
        let spb = 60.0f32 / 86.0;
        // A 20 ms step: the size of the tracker's frame noise.
        let small: Vec<f32> = (0..300).map(|k| 0.5 + k as f32 * spb + if k >= 150 { 0.02 } else { 0.0 }).collect();
        assert_eq!(steady_grid(&small, &[], &[]).expect("steady").jump, None);
        // 60 ms off for beats 40-119 and back again, as Victony - Soweto: a wobble, not an edit.
        let wobble: Vec<f32> =
            (0..300).map(|k| 0.5 + k as f32 * spb + if (40..120).contains(&k) { 0.06 } else { 0.0 }).collect();
        assert_eq!(steady_grid(&wobble, &[], &[]).expect("steady").jump, None);
        // The tracker on the "&" for the last 60 beats: steady, but not a jump.
        let slip: Vec<f32> = (0..300).map(|k| 0.5 + k as f32 * spb + if k >= 240 { spb / 2.0 } else { 0.0 }).collect();
        assert_eq!(steady_grid(&slip, &[], &[]).expect("steady").jump, None);
    }

    #[test]
    fn a_steady_song_keeps_one_bar_phase() {
        // 120 BPM; the downbeat model hears beat 1 as the 1 for 18 bars, then beat 3 for 11 bars. VirtualDJ would
        // put a bar change there; a steady track keeps the better supported phase throughout.
        let frames = 3000;
        let mut beat = vec![-6.0f32; frames];
        let mut downbeat = vec![-6.0f32; frames];
        for k in 0..115 {
            let f = 50 + 25 * k;
            beat[f] = 6.0;
            if (k < 72 && k % 4 == 1) || (k >= 72 && k % 4 == 3) {
                downbeat[f] = 6.0;
            }
        }
        let grid = grid_from_logits(&Logits { beat, downbeat }, &[], &[], &Settings::default()).unwrap();
        assert_eq!(grid.anchors().len(), 1, "no bar change");
        assert!((grid.time_at(0.0) - 1.5).abs() < 1e-4, "beat 0 at {}", grid.time_at(0.0));
        assert_eq!(grid.bar_beat(100), 0);
    }

    #[test]
    fn no_confident_beat_gives_no_grid() {
        let logits = Logits { beat: vec![-2.0; 3000], downbeat: vec![-2.0; 3000] };
        assert!(grid_from_logits(&logits, &[], &[], &Settings::default()).is_none());
    }

    #[test]
    fn grid_from_clean_logits() {
        // 120 BPM from 1 s, downbeat every 4th beat starting at beat 1 (2 s... phase 1)
        let frames = 3000;
        let mut beat = vec![-6.0f32; frames];
        let mut downbeat = vec![-6.0f32; frames];
        for k in 0..115 {
            let f = 50 + 25 * k;
            beat[f] = 6.0;
            if k % 4 == 1 {
                downbeat[f] = 6.0;
            }
        }
        let grid = grid_from_logits(&Logits { beat, downbeat }, &[], &[], &Settings::default()).unwrap();
        assert!((grid.bpm() - 120.0).abs() < 0.01, "bpm {}", grid.bpm());
        assert!((grid.time_at(0.0) - 1.5).abs() < 1e-4, "beat 0 at {}", grid.time_at(0.0));
        assert_eq!(grid.bar_beat(0), 0);
        assert_eq!(grid.bar_beat(4), 0);
        assert!(grid.is_constant(), "a steady track gets an exactly constant grid");
        assert!(grid.tempo_deviations().is_empty());
    }
}
