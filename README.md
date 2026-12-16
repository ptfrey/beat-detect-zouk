# beat-detect

Standalone, cross-platform neural beat & downbeat detection pipeline (Beat This! Zouk v3) with a built-in web review interface.

Works on **macOS (Apple Silicon & Intel)**, **Windows**, and **Linux**.

## What's inside

- **`src/`** — Pure-Rust single-pass audio decoding (`symphonia`), 50 fps 128-band Slaney log-mel spectrogram (`rustfft`), windowed Beat This! ONNX inference (`ort` with backend-tailored in-memory graph fusion via [`onnx_fuse`](src/grid/beat_ai/onnx_fuse.rs)), **CASM (30–300 BPM)** beat/downbeat decoder with parabolic sub-frame peak refinement, and **Dual-Mode BeatGrid** post-processing:
  - Constant-tempo linear fitting (circular-phase-anchored two-pass outlier-rejected least squares) with audio-verified `0.5`-BPM snapping.
  - High-certainty **mid-song bar-flip** detection (4-state logit Viterbi + two-sided certainty validation + exact boundary refinement).
  - **Dynamic tempo map** mode for drifting/live tracks (coherent-drift routing + O(1) prefix-sum DP + continuous piecewise-linear tridiagonal spline).
  - **Kick-weighted sparse sub-frame transient snapping** (±8 ms, SNR-gated).
  - **Full-song 3-scale Rank-1 Foote checkerboard macro-structural Bar-1 tie-breaker** (`S0` ↔ `S2`) and fast **6/8 / 12/8 triple-subdivision** detection.
  - Unsupervised neural coherence & plain-English confidence/doubt reporting.
- **`models/beat_this_zouk_v3_full.onnx`** — Beat This! Zouk v3 ONNX model (pure standard opset 17, 652 nodes with pre-folded RoPE/scale constants and static `[1, 1500, 128]` shapes for full CoreML MLProgram + DirectML single-node fusion).
- **`web/`** — Interactive waveform & beatgrid review UI (`index.html` + zero-dependency Python 3 `server.py` with HTTP `Range` streaming and cached marks) with playback, metronome, grid shifting, mid-song bar-flip markers/jumps, steady-BPM override testing toolbar, kick marking, CSV export, and automatic persistence to `web/marks.json`.

### Hardware acceleration
- **macOS**: Uses ONNX Runtime **CoreML** execution provider automatically (falls back to CPU if unavailable).
- **Windows**: Uses ONNX Runtime **DirectML** execution provider automatically with in-memory FP16 zero-transpose MHA + `SimplifiedLayerNormalization` single-node fusion and cross-track `B=4` batching (falls back to FP32 DirectML or CPU if unavailable; set `BEAT_DETECT_FP32=1` to force FP32 on DirectML).
- **Linux**: Uses ONNX Runtime **CPU** execution provider with in-memory fused `QKV+Gates` + `RotaryEmbedding` + `MultiHeadAttention` + `SkipSimplifiedLayerNormalization` + `BiasGelu` and window-level multi-session scheduling.
- Pass `--cpu` (or set `BEAT_DETECT_CPU=1`) on any OS to force CPU inference.

## Requirements

- [Rust toolchain](https://rustup.rs/) (`cargo`, edition 2024 / Rust 1.85+)
- Python 3 (only needed to run the `web/server.py` review UI; uses stdlib only, no `pip install`)

## Quick start

### 1. Build

```bash
cargo build --release
```

### 2. Analyze audio files or folders

```bash
# macOS / Linux
./target/release/beat-detect --out web/grids.json /path/to/music/folder

# Windows (PowerShell)
.\target\release\beat-detect.exe --out web\grids.json "C:\path\to\music\folder"

# Minimal { "bpm", "downbeat", "beatgrid": [{ "pos", "bpm" }] } JSON to stdout
./target/release/beat-detect --minimal --pretty --out - song.mp3
```

You can pass any mix of individual audio files (`.mp3`, `.flac`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.aiff`, ...) and directories.

#### CLI options
- `-o, --out <PATH>` — Output JSON path (default: `web/grids.json`; pass `-` for stdout)
- `-m, --model <PATH>` — Custom `.onnx` model path (default: auto-discovers `models/beat_this_zouk_v3_full.onnx` or `BEAT_DETECT_MODEL`)
- `-j, --jobs <N>` — Parallel worker count (default: auto)
- `--cpu` — Force CPU inference
- `--minimal` — Emit minimal `{ "bpm", "downbeat", "beatgrid" }` JSON instead of `web/grids.json`
- `--pretty` — Pretty-print JSON output
- `--prefer-50-120` — Auto-fold steady linear tracks outside `[--min-bpm, --max-bpm]` by `/2` or `*2`
- `--min-bpm <BPM>` / `--max-bpm <BPM>` — Preferred DJ tempo range (default: `50.0`–`120.0`)
- `--no-transient-snap` — Disable sub-frame kick/transient snapping
- `--no-snap-bpm` — Disable audio-verified `0.5`-BPM snapping
- `--no-bar-flip` — Disable mid-song bar-flip detection
- `--no-dynamic` — Force single-tempo linear mode
- `--no-macro-bar1` — Disable full-song macro-structural Bar-1 tie-breaker

### 3. Open the web review interface

```bash
python3 web/server.py --open
```

Then open `http://127.0.0.1:8765/`.

- Audio is streamed directly from the original file paths recorded in `web/grids.json` (no need to copy your music into `web/audio/`).
- Manual adjustments, verdicts, bar flips, steady overrides, kick marks, and notes auto-save to `web/marks.json`.
- Click **Export CSV** in the sidebar to export your review table.

## Using as a Rust library

```rust
use std::path::Path;
use beat_detect::{BeatGridConfig, audio, grid::beat_ai};

let decoded = audio::decode_file(Path::new("track.mp3"))?;
beat_ai::init_model(None, true)?; // auto-find model, use CoreML / DirectML when available
let analysis = beat_ai::analyze_full(&decoded.samples, decoded.sample_rate, &BeatGridConfig::default());
if let Some(out) = analysis.output {
    println!("BPM: {:.2}, downbeat: {:.4}s, mode: {}", out.bpm, out.downbeat, analysis.diag.mode.as_str());
}
```

## Third-party licences

The bundled model is a modified version of [Beat This!](https://github.com/CPJKU/beat_this) (MIT). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
