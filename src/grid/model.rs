//! Beat grid model: a piecewise-linear map between track time (seconds) and beat index.
//!
//! A grid is a sorted list of [`Anchor`]s. Between two anchors the beats are evenly spaced, so the beat period of
//! that segment is `(t[i+1] - t[i]) / (beat[i+1] - beat[i])`. After the last anchor the grid continues with
//! `tail_spb`. Before the first anchor it continues with the first segment's period (or `tail_spb` when there is only
//! one anchor). A grid with one anchor is a constant grid. Tempo is stored as seconds per beat (spb), not BPM.
//!
//! Bars: an anchor can fix its bar position (`bar = Some(p)`, 0 = downbeat). A beat's bar position counts on from the
//! last anchor at or before it that has a bar mark; beats before the first bar mark count backwards from it; with no
//! bar mark at all, beat 0 is a downbeat.

use serde::{Deserialize, Serialize};

pub const BEATS_PER_BAR: i64 = 4;
/// Fastest allowed beat period (300 BPM).
pub const MIN_SPB: f64 = 0.2;
/// Slowest allowed beat period (30 BPM).
pub const MAX_SPB: f64 = 2.0;
/// Upper bound on the number of beats one `beats_in` call returns.
const BEATS_IN_LIMIT: usize = 100_000;
/// Relative tempo difference from the main tempo that counts as a deviation (0.5 %: about 0.5 BPM at 100 BPM).
pub const DEVIATION_TOLERANCE: f64 = 0.005;
/// Shortest deviation reported, in beats (4 bars).
pub const DEVIATION_BEATS: i64 = 16;
/// Window over which the local tempo is averaged, and its step, in beats.
const WINDOW_BEATS: i64 = 16;
const WINDOW_STEP: i64 = 4;

/// A stretch of a variable grid whose tempo differs from the grid's main tempo ([`BeatGrid::tempo_deviations`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TempoDeviation {
    /// Seconds.
    pub start: f64,
    pub end: f64,
    /// Average tempo over the stretch.
    pub bpm: f64,
}

/// One fixed point of the grid.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Anchor {
    /// Seconds from the start of the track (may be negative: a beat extrapolated before 0).
    pub time: f64,
    /// Beat index of the beat at `time`.
    pub beat: i64,
    /// Position of this beat in its bar (0..BEATS_PER_BAR, 0 = downbeat), or None to keep counting.
    pub bar: Option<u8>,
}

/// Where a grid came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GridSource {
    #[default]
    Detected,
    VirtualDj,
    Edited,
}

/// Invariants: at least one anchor; times strictly increasing; beats strictly increasing; every segment period and
/// `tail_spb` within MIN_SPB..=MAX_SPB.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeatGrid {
    anchors: Vec<Anchor>,
    tail_spb: f64,
}

/// True when `spb` is a finite beat period inside MIN_SPB..=MAX_SPB.
fn in_spb_range(spb: f64) -> bool {
    spb.is_finite() && (MIN_SPB..=MAX_SPB).contains(&spb)
}

/// Beat period of the segment that runs from anchor `a` to anchor `b`.
fn period_of(a: &Anchor, b: &Anchor) -> f64 {
    (b.time - a.time) / (b.beat - a.beat) as f64
}

impl BeatGrid {
    /// Constant grid: one anchor {time: beat0_time, beat: 0, bar: Some(0)}; spb clamped to MIN_SPB..=MAX_SPB.
    pub fn constant(spb: f64, beat0_time: f64) -> BeatGrid {
        BeatGrid {
            anchors: vec![Anchor { time: beat0_time, beat: 0, bar: Some(0) }],
            tail_spb: spb.clamp(MIN_SPB, MAX_SPB),
        }
    }

    /// Build from anchors in any order: sort by time; drop an anchor whose time or beat is not strictly greater than
    /// the previous kept one; `bar` values >= BEATS_PER_BAR are reduced modulo BEATS_PER_BAR. None if no anchor is
    /// left, if tail_spb or any segment period is outside MIN_SPB..=MAX_SPB, or if any value is not finite.
    pub fn from_anchors(anchors: Vec<Anchor>, tail_spb: f64) -> Option<BeatGrid> {
        if !in_spb_range(tail_spb) || anchors.iter().any(|a| !a.time.is_finite()) {
            return None;
        }
        let mut sorted = anchors;
        sorted.sort_by(|a, b| a.time.total_cmp(&b.time));
        let mut kept: Vec<Anchor> = Vec::with_capacity(sorted.len());
        for mut anchor in sorted {
            if let Some(last) = kept.last()
                && (anchor.time <= last.time || anchor.beat <= last.beat)
            {
                continue;
            }
            anchor.bar = anchor.bar.map(|p| i64::from(p).rem_euclid(BEATS_PER_BAR) as u8);
            kept.push(anchor);
        }
        if kept.is_empty() {
            return None;
        }
        let segments_ok = kept.windows(2).all(|w| in_spb_range(period_of(&w[0], &w[1])));
        if !segments_ok {
            return None;
        }
        Some(BeatGrid { anchors: kept, tail_spb })
    }

    pub fn anchors(&self) -> &[Anchor] {
        &self.anchors
    }

    pub fn tail_spb(&self) -> f64 {
        self.tail_spb
    }

    /// True for one anchor, or when every segment period equals tail_spb within 1e-6 relative.
    pub fn is_constant(&self) -> bool {
        if self.anchors.len() < 2 {
            return true;
        }
        let tolerance = 1e-6 * self.tail_spb.abs();
        self.anchors
            .windows(2)
            .all(|w| (period_of(&w[0], &w[1]) - self.tail_spb).abs() <= tolerance)
    }

    /// Period of the segment that starts at anchor `i`; `tail_spb` when `i` is the last anchor.
    fn segment_spb(&self, i: usize) -> f64 {
        match (self.anchors.get(i), self.anchors.get(i + 1)) {
            (Some(a), Some(b)) => period_of(a, b),
            _ => self.tail_spb,
        }
    }

    /// Period used before the first anchor: the first segment's period, or `tail_spb` for a single anchor.
    fn lead_spb(&self) -> f64 {
        if self.anchors.len() >= 2 {
            self.segment_spb(0)
        } else {
            self.tail_spb
        }
    }

    /// Fractional beat index at `time` (continuous and strictly increasing). Never allocates.
    pub fn beat_at(&self, time: f64) -> f64 {
        let Some(first) = self.anchors.first() else {
            return 0.0;
        };
        let i = self.anchors.partition_point(|a| a.time <= time);
        if i == 0 {
            return first.beat as f64 + (time - first.time) / self.lead_spb();
        }
        let anchor = &self.anchors[i - 1];
        anchor.beat as f64 + (time - anchor.time) / self.segment_spb(i - 1)
    }

    /// Inverse of `beat_at`: time of fractional beat `beat`. Never allocates.
    pub fn time_at(&self, beat: f64) -> f64 {
        let Some(first) = self.anchors.first() else {
            return 0.0;
        };
        let i = self.anchors.partition_point(|a| (a.beat as f64) <= beat);
        if i == 0 {
            return first.time + (beat - first.beat as f64) * self.lead_spb();
        }
        let anchor = &self.anchors[i - 1];
        anchor.time + (beat - anchor.beat as f64) * self.segment_spb(i - 1)
    }

    /// Time of the beat nearest to `time` (VirtualDJ's cue quantize with a 1-beat quantum). Never allocates.
    pub fn snap_to_beat(&self, time: f64) -> f64 {
        self.time_at(self.beat_at(time).round())
    }

    /// Local beat period at `time` (the period of the segment containing it). Never allocates.
    pub fn spb_at(&self, time: f64) -> f64 {
        let i = self.anchors.partition_point(|a| a.time <= time);
        if i == 0 {
            return self.lead_spb();
        }
        self.segment_spb(i - 1)
    }

    /// 60 / spb_at(time).
    pub fn bpm_at(&self, time: f64) -> f64 {
        60.0 / self.spb_at(time)
    }

    /// Beat-weighted median of the segment periods (weight = beats in the segment); tail_spb for a single anchor.
    /// The "main" tempo shown for a variable grid.
    pub fn main_spb(&self) -> f64 {
        if self.anchors.len() < 2 {
            return self.tail_spb;
        }
        let mut segments: Vec<(f64, i64)> = self
            .anchors
            .windows(2)
            .map(|w| (period_of(&w[0], &w[1]), w[1].beat - w[0].beat))
            .collect();
        let total: i64 = segments.iter().map(|&(_, beats)| beats).sum();
        segments.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut weighted = 0_i64;
        for (spb, beats) in segments {
            weighted += beats;
            if weighted * 2 >= total {
                return spb;
            }
        }
        self.tail_spb
    }

    /// 60 / main_spb().
    pub fn bpm(&self) -> f64 {
        60.0 / self.main_spb()
    }

    /// Where the tempo leaves the track's typical tempo: stretches of at least [`DEVIATION_BEATS`] beats whose
    /// average tempo, measured over a moving 16-beat window, differs by more than [`DEVIATION_TOLERANCE`] from the
    /// median of those window tempos. Empty for a constant grid. A steady tempo is the norm; this is what a variable
    /// grid reports instead. The window averages out beat-to-beat wobble, so only real tempo changes (and long
    /// drifts) show. Allocates: call it from the UI or a loader thread, not the audio thread.
    pub fn tempo_deviations(&self) -> Vec<TempoDeviation> {
        let mut out: Vec<TempoDeviation> = Vec::new();
        if self.is_constant() {
            return out;
        }
        let first = self.anchors[0].beat;
        let last = self.anchors[self.anchors.len() - 1].beat.max(first + WINDOW_BEATS);
        let window_spb =
            |b: i64| (self.time_at((b + WINDOW_BEATS) as f64) - self.time_at(b as f64)) / WINDOW_BEATS as f64;
        let mut typical: Vec<f64> =
            (first..=last - WINDOW_BEATS).step_by(WINDOW_STEP as usize).map(window_spb).collect();
        typical.sort_by(f64::total_cmp);
        let Some(&main) = typical.get(typical.len() / 2) else {
            return out;
        };
        let mut run: Option<(i64, i64)> = None; // first and last beat of the deviating stretch
        let mut b = first;
        while b + WINDOW_BEATS <= last {
            let spb = window_spb(b);
            if (spb / main - 1.0).abs() > DEVIATION_TOLERANCE {
                run = Some(run.map_or((b, b + WINDOW_BEATS), |(s, _)| (s, b + WINDOW_BEATS)));
            } else if let Some((s, e)) = run.take() {
                self.push_deviation(&mut out, s, e);
            }
            b += WINDOW_STEP;
        }
        if let Some((s, e)) = run {
            self.push_deviation(&mut out, s, e);
        }
        out
    }

    fn push_deviation(&self, out: &mut Vec<TempoDeviation>, first: i64, last: i64) {
        // Windows overlap, so a stretch may begin before the previous one ends: start it where that one ends.
        let first = out.last().map_or(first, |prev| first.max(self.beat_at(prev.end).round() as i64));
        if last - first < DEVIATION_BEATS {
            return;
        }
        let (start, end) = (self.time_at(first as f64), self.time_at(last as f64));
        out.push(TempoDeviation { start, end, bpm: 60.0 * (last - first) as f64 / (end - start) });
    }

    /// Bar position (0..BEATS_PER_BAR, 0 = downbeat) of integer beat `beat`, see the module docs. Never allocates.
    pub fn bar_beat(&self, beat: i64) -> u8 {
        let marked = self
            .anchors
            .iter()
            .rev()
            .find(|a| a.bar.is_some() && a.beat <= beat)
            .and_then(|a| a.bar.map(|bar| (a.beat, bar)))
            .or_else(|| self.anchors.iter().find_map(|a| a.bar.map(|bar| (a.beat, bar))));
        match marked {
            Some((anchor_beat, bar)) => {
                (i64::from(bar) + (beat - anchor_beat)).rem_euclid(BEATS_PER_BAR) as u8
            }
            None => beat.rem_euclid(BEATS_PER_BAR) as u8,
        }
    }

    /// Integer beats with t0 <= time < t1 as (time, beat), in order. Clears `out` first; stops after 100_000 beats.
    pub fn beats_in(&self, t0: f64, t1: f64, out: &mut Vec<(f64, i64)>) {
        out.clear();
        if t1 <= t0 || t0.is_nan() || t1.is_nan() {
            return;
        }
        let mut beat = self.beat_at(t0).ceil() as i64;
        for _ in 0..BEATS_IN_LIMIT {
            let time = self.time_at(beat as f64);
            if time >= t1 {
                break;
            }
            out.push((time, beat));
            beat = beat.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anchor(time: f64, beat: i64, bar: Option<u8>) -> Anchor {
        Anchor { time, beat, bar }
    }

    fn constant_grid() -> BeatGrid {
        BeatGrid::constant(0.5, 1.0)
    }

    #[test]
    fn tempo_deviations_report_real_changes_only() {
        assert!(constant_grid().tempo_deviations().is_empty());
        // 100 BPM for 64 beats, 110 BPM for 32 beats, back to 100 BPM for 64 beats.
        let a = |beat: i64, time: f64| anchor(time, beat, None);
        let t1 = 64.0 * 0.6;
        let t2 = t1 + 32.0 * 60.0 / 110.0;
        let grid = BeatGrid::from_anchors(vec![a(0, 0.0), a(64, t1), a(96, t2), a(160, t2 + 64.0 * 0.6)], 0.6).unwrap();
        let dev = grid.tempo_deviations();
        assert_eq!(dev.len(), 1, "{dev:?}");
        assert!(dev[0].start <= t1 + 0.01 && dev[0].end >= t2 - 0.01, "{dev:?}");
        assert!(dev[0].bpm > 103.0 && dev[0].bpm < 110.5, "{dev:?}");
        // Beat-to-beat wobble of +-2 % around a steady tempo: no deviation.
        let wobble: Vec<Anchor> = (0..200)
            .scan(0.0, |t, k| {
                let here = *t;
                *t += 0.6 * if k % 2 == 0 { 1.02 } else { 0.98 };
                Some(a(k, here))
            })
            .collect();
        assert!(BeatGrid::from_anchors(wobble, 0.6).unwrap().tempo_deviations().is_empty());
    }

    fn variable_grid() -> BeatGrid {
        BeatGrid::from_anchors(
            vec![
                anchor(0.0, 0, Some(0)),
                anchor(10.0, 20, None),
                anchor(20.0, 30, None),
            ],
            0.5,
        )
        .expect("the variable grid is valid")
    }

    fn times(out: &[(f64, i64)]) -> Vec<f64> {
        out.iter().map(|&(time, _)| time).collect()
    }

    fn beats(out: &[(f64, i64)]) -> Vec<i64> {
        out.iter().map(|&(_, beat)| beat).collect()
    }

    #[test]
    fn constant_grid_maps_time_and_beats() {
        let grid = constant_grid();
        assert_eq!(grid.beat_at(1.0), 0.0);
        assert_eq!(grid.beat_at(2.0), 2.0);
        assert_eq!(grid.beat_at(0.0), -2.0);
        assert_eq!(grid.time_at(-2.0), 0.0);
        for x in [-100.0, -1.0, 0.0, 1.0, 1.5, 7.0, 100.0] {
            assert_eq!(grid.spb_at(x), 0.5);
        }
        assert_eq!(grid.bpm(), 120.0);
        assert_eq!(grid.bar_beat(0), 0);
        assert_eq!(grid.bar_beat(5), 1);
        assert_eq!(grid.bar_beat(-1), 3);
        assert!(grid.is_constant());
    }

    #[test]
    fn variable_grid_uses_each_segment_period() {
        let grid = variable_grid();
        assert_eq!(grid.spb_at(5.0), 0.5);
        assert_eq!(grid.spb_at(15.0), 1.0);
        assert_eq!(grid.spb_at(25.0), 0.5);
        assert_eq!(grid.spb_at(-3.0), 0.5);
        assert_eq!(grid.beat_at(15.0), 25.0);
        assert_eq!(grid.time_at(25.0), 15.0);
        assert_eq!(grid.beat_at(-1.0), -2.0);
        assert_eq!(grid.beat_at(22.0), 34.0);
        assert_eq!(grid.bpm_at(15.0), 60.0);
        assert!(!grid.is_constant());

        // 20 beats at 0.5 s against 10 beats at 1.0 s: the median period is the fast one
        assert_eq!(grid.main_spb(), 0.5);

        // stretching the second segment to 40 beats flips the median to its period
        let long_second = BeatGrid::from_anchors(
            vec![
                anchor(0.0, 0, Some(0)),
                anchor(10.0, 20, None),
                anchor(50.0, 60, None),
            ],
            0.5,
        )
        .expect("the stretched grid is valid");
        assert_eq!(long_second.spb_at(4.0), 0.5);
        assert_eq!(long_second.spb_at(40.0), 1.0);
        assert_eq!(long_second.main_spb(), 1.0);
        assert_eq!(long_second.beat_at(50.0), 60.0);
    }

    #[test]
    fn time_and_beat_round_trip() {
        let negative = BeatGrid::from_anchors(
            vec![
                anchor(-4.0, 0, Some(0)),
                anchor(6.0, 20, None),
                anchor(16.0, 40, None),
            ],
            0.5,
        )
        .expect("the grid with a negative first anchor is valid");
        for grid in [constant_grid(), variable_grid(), negative] {
            let mut previous = f64::NEG_INFINITY;
            let mut t = -5.0;
            while t <= 30.0 {
                let beat = grid.beat_at(t);
                assert!(beat > previous, "beat_at({t}) must strictly increase");
                previous = beat;
                let back = grid.time_at(beat);
                assert!((back - t).abs() <= 1e-9, "time_at(beat_at({t})) is {back}");
                t += 0.37;
            }
        }
    }

    #[test]
    fn from_anchors_sorts_drops_and_validates() {
        // unsorted input comes back sorted
        let grid = BeatGrid::from_anchors(vec![anchor(10.0, 20, None), anchor(0.0, 0, Some(0))], 0.5)
            .expect("two anchors");
        assert_eq!(grid.anchors().len(), 2);
        assert_eq!(grid.anchors()[0], anchor(0.0, 0, Some(0)));
        assert_eq!(grid.anchors()[1], anchor(10.0, 20, None));
        assert_eq!(grid.tail_spb(), 0.5);

        // a duplicate time is dropped, the earlier anchor is kept
        let grid = BeatGrid::from_anchors(
            vec![
                anchor(0.0, 0, Some(0)),
                anchor(0.0, 4, None),
                anchor(5.0, 5, None),
            ],
            0.5,
        )
        .expect("duplicate times");
        assert_eq!(grid.anchors().len(), 2);
        assert_eq!(grid.anchors()[0].beat, 0);
        assert_eq!(grid.anchors()[1].beat, 5);

        // a non-increasing beat is dropped
        let grid = BeatGrid::from_anchors(vec![anchor(0.0, 0, Some(0)), anchor(5.0, 0, None)], 0.5)
            .expect("non-increasing beat");
        assert_eq!(grid.anchors().len(), 1);

        // 0.1 s per beat is too fast, a 3.0 s tail too slow, no anchors at all, a NaN time
        let too_fast = vec![anchor(0.0, 0, Some(0)), anchor(10.0, 100, None)];
        assert!(BeatGrid::from_anchors(too_fast, 0.5).is_none());
        assert!(BeatGrid::from_anchors(vec![anchor(0.0, 0, Some(0))], 3.0).is_none());
        assert!(BeatGrid::from_anchors(Vec::new(), 0.5).is_none());
        assert!(BeatGrid::from_anchors(vec![anchor(f64::NAN, 0, Some(0))], 0.5).is_none());
        assert!(BeatGrid::from_anchors(vec![anchor(0.0, 0, Some(0))], f64::NAN).is_none());

        // bar marks are reduced modulo BEATS_PER_BAR
        let grid = BeatGrid::from_anchors(vec![anchor(0.0, 0, Some(6))], 0.5).expect("bar mark");
        assert_eq!(grid.anchors()[0].bar, Some(2));
    }

    #[test]
    fn bar_beat_follows_bar_marks() {
        let grid = BeatGrid::from_anchors(vec![anchor(0.0, 0, None), anchor(5.0, 10, Some(2))], 0.5)
            .expect("the marked grid is valid");
        assert_eq!(grid.bar_beat(10), 2);
        assert_eq!(grid.bar_beat(11), 3);
        assert_eq!(grid.bar_beat(12), 0);
        assert_eq!(grid.bar_beat(9), 1);
        assert_eq!(grid.bar_beat(0), 0);
        assert_eq!(grid.bar_beat(13), 1);

        // a later bar mark restarts the count
        let restarted = BeatGrid::from_anchors(
            vec![
                anchor(0.0, 0, None),
                anchor(5.0, 10, Some(2)),
                anchor(10.0, 20, Some(0)),
            ],
            0.5,
        )
        .expect("the restarted grid is valid");
        assert_eq!(restarted.bar_beat(19), 3);
        assert_eq!(restarted.bar_beat(20), 0);
        assert_eq!(restarted.bar_beat(21), 1);

        // with no bar mark at all, beat 0 is a downbeat
        let unmarked = BeatGrid::from_anchors(vec![anchor(0.0, 0, None)], 0.5).expect("valid");
        assert_eq!(unmarked.bar_beat(0), 0);
        assert_eq!(unmarked.bar_beat(6), 2);
        assert_eq!(unmarked.bar_beat(-2), 2);
    }

    #[test]
    fn beats_in_lists_integer_beats() {
        let grid = BeatGrid::constant(0.5, 0.25);
        let mut out = Vec::new();
        grid.beats_in(0.0, 2.0, &mut out);
        assert_eq!(times(&out), vec![0.25, 0.75, 1.25, 1.75]);
        assert_eq!(beats(&out), vec![0, 1, 2, 3]);

        let variable = variable_grid();
        variable.beats_in(9.0, 12.0, &mut out);
        assert_eq!(beats(&out), vec![18, 19, 20, 21]);
        assert_eq!(times(&out), vec![9.0, 9.5, 10.0, 11.0]);

        // the buffer is cleared, and a non-positive span yields nothing
        variable.beats_in(9.0, 9.0, &mut out);
        assert!(out.is_empty());
        variable.beats_in(3.0, 2.0, &mut out);
        assert!(out.is_empty());

        // a huge span is capped
        grid.beats_in(-1.0e9, 1.0e9, &mut out);
        assert_eq!(out.len(), 100_000);
        assert_eq!(out[0], (-999_999_999.75, -2_000_000_000));
        assert_eq!(out[99_999].1, -1_999_900_001);
    }

    #[test]
    fn serde_round_trip() {
        let grid = variable_grid();
        let json = serde_json::to_string(&grid).expect("the grid serializes");
        let back: BeatGrid = serde_json::from_str(&json).expect("the grid deserializes");
        assert_eq!(grid, back);
        assert_eq!(back.anchors(), grid.anchors());
        assert_eq!(back.tail_spb(), grid.tail_spb());
    }
}