# beat-detect

Standalone, cross-platform neural beat & downbeat detection pipeline with a built-in web review interface.

Works on **macOS (Apple Silicon & Intel)**, **Windows**, and **Linux**.

## What's inside

- **`src/`** — Pure-Rust audio decoding (`symphonia`), 128-band log-mel spectrogram (`rustfft`), windowed Beat This! ONNX inference (`ort`), madmom-style DBN beat tracker, and steady/variable beatgrid + downbeat post-processing with confidence/doubt reporting.
- **`models/beat_this_ft949_wise75.onnx`** — Fine-tuned Beat This! ONNX model (WiSE-FT alpha=0.75, 949 tracks).
- **`web/`** — Interactive waveform & beatgrid review UI (`index.html` + zero-dependency Python 3 `server.py`) with playback, metronome, grid shifting, kick marking, CSV export, and automatic persistence to `web/marks.json`.

### Hardware acceleration
- **macOS**: Uses ONNX Runtime **CoreML** execution provider automatically (falls back to CPU if unavailable).
- **Windows**: Uses ONNX Runtime **DirectML** execution provider automatically (falls back to CPU if unavailable).
- **Linux**: Uses ONNX Runtime **CPU** execution provider.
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
```

You can pass any mix of individual audio files (`.mp3`, `.flac`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.aiff`, ...) and directories.

#### CLI options
- `-o, --out <PATH>` — Output JSON path (default: `web/grids.json`)
- `-m, --model <PATH>` — Custom `.onnx` model path (default: auto-discovers `models/beat_this_ft949_wise75.onnx` or `BEAT_DETECT_MODEL`)
- `-j, --jobs <N>` — Parallel worker count (default: auto)
- `--cpu` — Force CPU inference
- `--stems` / `--no-stems` — Optionally check VirtualDJ `.vdjstems` kick stems when present next to a track (off by default)

### 3. Open the web review interface

```bash
python3 web/server.py --open
```

Then open `http://127.0.0.1:8765/`.

- Audio is streamed directly from the original file paths recorded in `web/grids.json` (no need to copy your music into `web/audio/`).
- Manual adjustments, verdicts, kick marks, and notes auto-save to `web/marks.json`.
- Click **Export CSV** in the sidebar to export your review table.

## Using as a Rust library

```rust
use std::path::Path;
use beat_detect::{audio, grid::beat_ai};

let decoded = audio::decode_file(Path::new("track.mp3"))?;
beat_ai::init_model(None, true)?; // auto-find model, use CoreML / DirectML when available
let analysis = beat_ai::analyze_full(&decoded.samples, decoded.sample_rate, || None);
if let Some(grid) = analysis.grid {
    println!("BPM: {:.2}, first downbeat: {:.3}s", grid.bpm(), grid.time_at(0.0));
}
```
