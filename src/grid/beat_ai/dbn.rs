//! Beat tracker over the network's beat activations: a dynamic Bayesian network decoded with Viterbi, the madmom
//! `DBNBeatTrackingProcessor` design as VirtualDJ implements it (`FUN_1410b0660` and helpers):
//! - state space: one chain of `interval` states per beat interval round(3000/max_bpm) ..= round(3000/min_bpm) frames;
//! - transitions: along a chain with probability 1; from the last state of interval i to the first state of
//!   interval j with p = exp(-100 |j/i - 1|), kept when p > 1e-5 (not renormalised, as VirtualDJ);
//! - observations: states whose position in the beat is < 1/16 are "beat" states, log(a); the others
//!   log((1 - a) / 15), with a clamped to 1e-10..=1;
//! - beats: for every run of beat states on the best path, the frame of the highest activation in that run.

use super::mel::FPS;
use std::sync::{Arc, Mutex, OnceLock};

/// Frames per minute at 50 fps: interval (frames) = FRAMES_PER_MINUTE / bpm.
const FRAMES_PER_MINUTE: f32 = 3000.0;
const TRANSITION_LAMBDA: f32 = 100.0;
const TRANSITION_THRESHOLD: f32 = 1e-5;
const OBSERVATION_LAMBDA: f32 = 16.0;
const MIN_ACTIVATION: f32 = 1e-10;

/// VirtualDJ's `roundf`: half away from zero.
fn round_half_away(x: f32) -> i32 {
    x.round() as i32
}

struct StateSpace {
    /// Interval in frames of each chain.
    intervals: Vec<i32>,
    /// First state of each chain.
    first: Vec<usize>,
    /// Number of beat states at the start of each chain (`k < beat_len[c]`).
    beat_len: Vec<usize>,
    /// Total number of states across all chains.
    total_states: usize,
    /// Predecessors of each chain's first state: `(from_chain, log_prob)` in flat CSR layout.
    trans_ranges: Vec<(usize, usize)>,
    trans_entries: Vec<(usize, f32)>,
}

impl StateSpace {
    fn new(min_bpm: f32, max_bpm: f32) -> StateSpace {
        let lo = round_half_away(FRAMES_PER_MINUTE / max_bpm).max(1);
        let hi = round_half_away(FRAMES_PER_MINUTE / min_bpm).max(lo);
        let intervals: Vec<i32> = (lo..=hi).collect();
        let n_chains = intervals.len();
        let mut first = Vec::with_capacity(n_chains);
        let mut beat_len = Vec::with_capacity(n_chains);
        let mut total_states = 0usize;
        for &interval in &intervals {
            first.push(total_states);
            let mut b = 0usize;
            for k in 0..interval {
                if (k as f32 / interval as f32) < 1.0 / OBSERVATION_LAMBDA {
                    b += 1;
                } else {
                    break;
                }
            }
            beat_len.push(b);
            total_states += interval as usize;
        }
        let mut trans_ranges = Vec::with_capacity(n_chains);
        let mut trans_entries = Vec::new();
        for &to_interval in &intervals {
            let start = trans_entries.len();
            for (from_chain, &from_interval) in intervals.iter().enumerate() {
                let ratio = to_interval as f32 / from_interval as f32;
                let p = (-(ratio - 1.0).abs() * TRANSITION_LAMBDA).exp();
                if p > TRANSITION_THRESHOLD {
                    trans_entries.push((from_chain, p.ln()));
                }
            }
            trans_ranges.push((start, trans_entries.len()));
        }
        StateSpace { intervals, first, beat_len, total_states, trans_ranges, trans_entries }
    }

    fn len(&self) -> usize {
        self.total_states
    }
}

/// Cache `StateSpace` by `(min_bpm, max_bpm)` so repeated tracks reuse the precomputed transition table.
fn cached_space(min_bpm: f32, max_bpm: f32) -> Arc<StateSpace> {
    static CACHE: OnceLock<Mutex<Vec<((u32, u32), Arc<StateSpace>)>>> = OnceLock::new();
    let key = (min_bpm.to_bits(), max_bpm.to_bits());
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((_, sp)) = guard.iter().find(|(k, _)| *k == key) {
        return Arc::clone(sp);
    }
    let sp = Arc::new(StateSpace::new(min_bpm, max_bpm));
    if guard.len() < 16 {
        guard.push((key, Arc::clone(&sp)));
    }
    sp
}

/// Beat times in seconds for `activations` (sigmoid of the beat logits, 50 fps) with tempo limited to
/// min_bpm..=max_bpm. Empty when there are no frames or the path never enters a beat state.
///
/// Exploits the chain structure of the DBN: each tempo chain shifts right by 1 via an O(1) ring-buffer
/// origin rotation (zero data movement), only the `beat_len` (~1-4) beat states per chain receive the
/// observation difference `obs_beat - obs_other`, and backpointers are stored only for chain starts
/// (`n_chains` entries per frame instead of `total_states`, ~38x less memory).
pub fn track(activations: &[f32], min_bpm: f32, max_bpm: f32) -> Vec<f32> {
    let frames = activations.len();
    if frames == 0 {
        return Vec::new();
    }
    let space = cached_space(min_bpm, max_bpm);
    let n_chains = space.intervals.len();
    let states = space.len();

    // Flat ring buffer holding all chains (~6.8 KB for 50-180 BPM -> stays in L1 cache).
    let mut buf = vec![0.0f32; states];
    let mut origin = vec![0usize; n_chains];
    let mut last_scores = vec![0.0f32; n_chains];
    let mut back = vec![0u16; frames * n_chains];

    let intervals = &space.intervals;
    let first = &space.first;
    let beat_len = &space.beat_len;
    let trans_ranges = &space.trans_ranges;
    let trans_entries = &space.trans_entries;

    for (t, &a) in activations.iter().enumerate() {
        let a = a.min(1.0).max(MIN_ACTIVATION);
        let obs_beat = a.ln();
        let obs_other = ((1.0 - a) / (OBSERVATION_LAMBDA - 1.0)).ln();
        let finite_other = obs_other.is_finite();
        let obs_diff = if finite_other { obs_beat - obs_other } else { 0.0 };

        // Snapshot each chain's current last state before rotating origins.
        for c in 0..n_chains {
            let len = intervals[c] as usize;
            let orig = origin[c];
            let last_pos = if orig == 0 { len - 1 } else { orig - 1 };
            last_scores[c] = buf[first[c] + last_pos];
        }

        let row = &mut back[t * n_chains..(t + 1) * n_chains];
        for c in 0..n_chains {
            let len = intervals[c] as usize;
            let base = first[c];
            let orig = origin[c];
            let new_orig = if orig == 0 { len - 1 } else { orig - 1 };
            origin[c] = new_orig;

            let (ts, te) = trans_ranges[c];
            let mut best = f32::NEG_INFINITY;
            let mut arg = 0u16;
            for &(from_c, logp) in &trans_entries[ts..te] {
                let v = last_scores[from_c] + logp;
                if best < v {
                    best = v;
                    arg = from_c as u16;
                }
            }
            row[c] = arg;

            let blen = beat_len[c];
            if finite_other {
                buf[base + new_orig] = best + obs_diff;
                for k in 1..blen {
                    let pos = new_orig + k;
                    let pos = if pos >= len { pos - len } else { pos };
                    buf[base + pos] += obs_diff;
                }
            } else {
                // a == 1.0: obs_other == -inf, so every non-beat state becomes -inf.
                buf[base + new_orig] = best + obs_beat;
                for k in 1..blen {
                    let pos = new_orig + k;
                    let pos = if pos >= len { pos - len } else { pos };
                    buf[base + pos] += obs_beat;
                }
                for k in blen..len {
                    let pos = new_orig + k;
                    let pos = if pos >= len { pos - len } else { pos };
                    buf[base + pos] = f32::NEG_INFINITY;
                }
            }
        }
    }

    // Backtrack from the first best final state (in chain-then-position order, matching 0..states).
    let mut best_val = f32::NEG_INFINITY;
    let mut best_c = 0usize;
    let mut best_k = 0usize;
    for c in 0..n_chains {
        let len = intervals[c] as usize;
        let base = first[c];
        let orig = origin[c];
        for k in 0..len {
            let pos = orig + k;
            let pos = if pos >= len { pos - len } else { pos };
            let v = buf[base + pos];
            if v > best_val {
                best_val = v;
                best_c = c;
                best_k = k;
            }
        }
    }

    let mut beat_flags = vec![false; frames];
    let (mut c, mut k) = (best_c, best_k);
    for t in (0..frames).rev() {
        beat_flags[t] = k < beat_len[c];
        if k > 0 {
            k -= 1;
        } else {
            let prev_c = back[t * n_chains + c] as usize;
            c = prev_c;
            k = intervals[prev_c] as usize - 1;
        }
    }

    // Runs of beat states: [start, end) pairs from the change points.
    let mut edges = Vec::new();
    if beat_flags[0] {
        edges.push(0);
    }
    for t in 1..frames {
        if beat_flags[t] != beat_flags[t - 1] {
            edges.push(t);
        }
    }
    if beat_flags[frames - 1] {
        edges.push(frames);
    }
    edges
        .chunks_exact(2)
        .map(|run| {
            let mut best = run[0];
            for t in run[0] + 1..run[1].min(frames) {
                if activations[t] > activations[best] {
                    best = t;
                }
            }
            (best as f64 / FPS) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic activations: peaks of `height` every `period` frames from `offset`, `floor` elsewhere.
    fn pulses(frames: usize, period: f64, offset: f64, height: f32, floor: f32) -> Vec<f32> {
        let mut a = vec![floor; frames];
        let mut t = offset;
        while (t.round() as usize) < frames {
            a[t.round() as usize] = height;
            t += period;
        }
        a
    }

    #[test]
    fn state_space_matches_virtualdj_defaults() {
        let space = StateSpace::new(60.0, 180.0);
        assert_eq!(space.intervals.first(), Some(&17));
        assert_eq!(space.intervals.last(), Some(&50));
        assert_eq!(space.len(), (17..=50).sum::<i32>() as usize);
        // interval 17: positions 0 and 1/17 are < 1/16
        assert_eq!(space.beat_len[0], 2);
    }

    #[test]
    fn handles_saturated_activations_cleanly() {
        let a = pulses(2000, 25.0, 10.0, 1.0, 0.0);
        let beats = track(&a, 60.0, 180.0);
        assert!(beats.len() >= 78, "{} beats", beats.len());
    }

    #[test]
    fn tracks_a_steady_pulse() {
        // 120 BPM = 25 frames per beat, first beat at frame 12
        let a = pulses(3000, 25.0, 12.0, 0.95, 0.01);
        let beats = track(&a, 60.0, 180.0);
        assert!(beats.len() >= 118, "{} beats", beats.len());
        for (k, b) in beats.iter().enumerate() {
            let want = (12.0 + 25.0 * k as f64) / FPS;
            assert!((*b as f64 - want).abs() < 1e-5, "beat {k}: {b} vs {want}");
        }
    }

    #[test]
    fn follows_a_tempo_change() {
        let mut a = pulses(1500, 25.0, 0.0, 0.95, 0.01);
        a.extend(pulses(1500, 24.0, 0.0, 0.95, 0.01));
        let beats = track(&a, 60.0, 180.0);
        let late: Vec<f32> = beats.iter().copied().filter(|b| *b > 33.0).collect();
        for w in late.windows(2) {
            assert!(((w[1] - w[0]) as f64 - 24.0 / FPS).abs() < 1e-4, "interval {}", w[1] - w[0]);
        }
    }

    #[test]
    fn empty_input_gives_no_beats() {
        assert!(track(&[], 60.0, 180.0).is_empty());
    }
}
