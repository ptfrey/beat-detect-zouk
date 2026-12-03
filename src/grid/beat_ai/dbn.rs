//! Beat tracker over the network's beat activations: a dynamic Bayesian network decoded with Viterbi, the madmom
//! `DBNBeatTrackingProcessor` design as VirtualDJ implements it (`FUN_1410b0660` and helpers):
//! - state space: one chain of `interval` states per beat interval round(3000/max_bpm) ..= round(3000/min_bpm) frames;
//! - transitions: along a chain with probability 1; from the last state of interval i to the first state of
//!   interval j with p = exp(-100 |j/i - 1|), kept when p > 1e-5 (not renormalised, as VirtualDJ);
//! - observations: states whose position in the beat is < 1/16 are "beat" states, log(a); the others
//!   log((1 - a) / 15), with a clamped to 1e-10..=1;
//! - beats: for every run of beat states on the best path, the frame of the highest activation in that run.

use super::mel::FPS;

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
    /// Chain of each state.
    chain_of: Vec<usize>,
    /// True for the beat states (position in the beat < 1/16).
    is_beat: Vec<bool>,
}

impl StateSpace {
    fn new(min_bpm: f32, max_bpm: f32) -> StateSpace {
        let lo = round_half_away(FRAMES_PER_MINUTE / max_bpm).max(1);
        let hi = round_half_away(FRAMES_PER_MINUTE / min_bpm).max(lo);
        let intervals: Vec<i32> = (lo..=hi).collect();
        let mut first = Vec::with_capacity(intervals.len());
        let mut chain_of = Vec::new();
        let mut is_beat = Vec::new();
        for (c, &interval) in intervals.iter().enumerate() {
            first.push(chain_of.len());
            for k in 0..interval {
                chain_of.push(c);
                is_beat.push((k as f32 / interval as f32) < 1.0 / OBSERVATION_LAMBDA);
            }
        }
        StateSpace { intervals, first, chain_of, is_beat }
    }

    fn len(&self) -> usize {
        self.chain_of.len()
    }
}

/// Predecessors of each first state: (from state, log probability).
fn tempo_transitions(space: &StateSpace) -> Vec<Vec<(usize, f32)>> {
    let mut into_first = vec![Vec::new(); space.intervals.len()];
    for (from_chain, &from_interval) in space.intervals.iter().enumerate() {
        let last = space.first[from_chain] + from_interval as usize - 1;
        for (to_chain, &to_interval) in space.intervals.iter().enumerate() {
            let ratio = to_interval as f32 / from_interval as f32;
            let p = (-(ratio - 1.0).abs() * TRANSITION_LAMBDA).exp();
            if p > TRANSITION_THRESHOLD {
                into_first[to_chain].push((last, p.ln()));
            }
        }
    }
    into_first
}

/// Beat times in seconds for `activations` (sigmoid of the beat logits, 50 fps) with tempo limited to
/// min_bpm..=max_bpm. Empty when there are no frames or the path never enters a beat state.
pub fn track(activations: &[f32], min_bpm: f32, max_bpm: f32) -> Vec<f32> {
    let frames = activations.len();
    if frames == 0 {
        return Vec::new();
    }
    let space = StateSpace::new(min_bpm, max_bpm);
    let states = space.len();
    let into_first = tempo_transitions(&space);
    let mut is_first = vec![usize::MAX; states];
    for (c, &s) in space.first.iter().enumerate() {
        is_first[s] = c;
    }

    let mut delta = vec![(1.0 / states as f32).ln(); states];
    let mut next = vec![f32::NEG_INFINITY; states];
    let mut back = vec![0u16; frames * states];
    for (t, &a) in activations.iter().enumerate() {
        let a = a.min(1.0).max(MIN_ACTIVATION);
        let obs_beat = a.ln();
        let obs_other = ((1.0 - a) / (OBSERVATION_LAMBDA - 1.0)).ln();
        let row = &mut back[t * states..(t + 1) * states];
        for s in 0..states {
            let obs = if space.is_beat[s] { obs_beat } else { obs_other };
            let (mut best, mut arg) = (f32::NEG_INFINITY, 0usize);
            if is_first[s] != usize::MAX {
                for &(from, logp) in &into_first[is_first[s]] {
                    let v = delta[from] + logp + obs;
                    if best < v {
                        best = v;
                        arg = from;
                    }
                }
            } else {
                best = delta[s - 1] + obs;
                arg = s - 1;
            }
            next[s] = best;
            row[s] = arg as u16;
        }
        std::mem::swap(&mut delta, &mut next);
    }

    // Backtrack from the first best final state.
    let mut state = 0usize;
    for s in 1..states {
        if delta[s] > delta[state] {
            state = s;
        }
    }
    let mut beat_flags = vec![false; frames];
    for t in (0..frames).rev() {
        beat_flags[t] = space.is_beat[state];
        state = back[t * states + state] as usize;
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
        assert_eq!(space.is_beat[..3], [true, true, false]);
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
