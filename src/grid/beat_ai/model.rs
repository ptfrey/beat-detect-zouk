//! The beat network (Beat This!, CPJKU, MIT licence) run with ONNX Runtime, windowed the way
//! VirtualDJ's `beatgrid_worker_process_audio_block` / `beatgrid_engine_flush_window` stream it:
//! the spectrogram is preceded by 6 zero frames and cut into 1500-frame windows that overlap by 12;
//! each window contributes its outputs 6..1494. When the track fits one window it is zero padded;
//! otherwise the last window holds the final 1488 real frames followed by 12 zero frames and
//! supplies whatever frames are still missing.

use super::mel::N_MELS;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Frames per network window.
pub const WINDOW: usize = 1500;
/// Frames dropped at each window edge.
pub const BORDER: usize = 6;
/// New frames per full window.
const STEP: usize = WINDOW - 2 * BORDER;
/// File name of the default model (fine-tuned Beat This! final0, WiSE-FT alpha=0.75 on 949 tracks).
pub const MODEL_FILE: &str = "beat_this_ft949_wise75.onnx";
/// Fallback model filenames checked when the default file is absent.
pub const FALLBACK_MODEL_FILES: &[&str] = &["beat_this_ft.onnx", "beat_this_final0.onnx"];

/// Per-frame logits for the whole track.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Logits {
    pub beat: Vec<f32>,
    pub downbeat: Vec<f32>,
}

/// Where to look for the model: `BEAT_DETECT_MODEL` (or `RUSTDJ_BEAT_MODEL`), then
/// `models/beat_this_ft949_wise75.onnx` (falling back to `beat_this_ft.onnx` /
/// `beat_this_final0.onnx`) next to the executable and its parents, then `models/` under the
/// working directory.
pub fn find_model() -> Option<PathBuf> {
    for var in ["BEAT_DETECT_MODEL", "RUSTDJ_BEAT_MODEL"] {
        if let Some(path) = std::env::var_os(var).map(PathBuf::from)
            && path.is_file()
        {
            return Some(path);
        }
    }
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        dirs.extend(exe.ancestors().skip(1).take(4).map(Path::to_path_buf));
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd);
    }
    std::iter::once(MODEL_FILE)
        .chain(FALLBACK_MODEL_FILES.iter().copied())
        .find_map(|file| dirs.iter().map(|d| d.join("models").join(file)).find(|p| p.is_file()))
}

/// True when the environment requests CPU-only inference.
pub fn cpu_forced_by_env() -> bool {
    std::env::var_os("BEAT_DETECT_CPU").is_some() || std::env::var_os("RUSTDJ_BEAT_CPU").is_some()
}

/// A loaded network session.
pub struct BeatModel {
    session: Session,
    backend: &'static str,
}

/// ONNX Runtime allows one environment per process; every session shares it.
fn environment() -> Result<&'static ort::environment::Environment, String> {
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| ort::init().with_name("beat-detect").build().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

impl BeatModel {
    /// Load with hardware acceleration when available (DirectML on Windows, CoreML on macOS),
    /// unless `BEAT_DETECT_CPU` / `RUSTDJ_BEAT_CPU` is set.
    pub fn load(path: &Path) -> Result<BeatModel, String> {
        BeatModel::load_on(path, !cpu_forced_by_env())
    }

    /// Name of the active execution backend (`"DirectML"`, `"CoreML"`, or `"CPU"`).
    pub fn backend(&self) -> &'static str {
        self.backend
    }

    /// Load on CPU, or with the platform's native hardware execution provider when `gpu` is true.
    pub fn load_on(path: &Path, gpu: bool) -> Result<BeatModel, String> {
        let env = environment()?;
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());

        let build_cpu = || -> Result<BeatModel, String> {
            let mut builder = Session::builder(env)
                .map_err(|e| fail(&e))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| fail(&e))?
                .with_intra_threads(threads)
                .map_err(|e| fail(&e))?;
            let session = builder.commit_from_file(path).map_err(|e| fail(&e))?;
            Ok(BeatModel { session, backend: "CPU" })
        };

        if !gpu {
            return build_cpu();
        }

        #[cfg(target_os = "windows")]
        {
            let mut builder = Session::builder(env)
                .map_err(|e| fail(&e))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| fail(&e))?
                .with_intra_threads(threads)
                .map_err(|e| fail(&e))?
                // DirectML needs memory patterns off and sequential execution.
                .with_memory_pattern(false)
                .map_err(|e| fail(&e))?
                .with_parallel_execution(false)
                .map_err(|e| fail(&e))?
                .with_execution_providers([ort::ep::DirectML::default().build()])
                .map_err(|e| fail(&e))?;
            match builder.commit_from_file(path) {
                Ok(session) => Ok(BeatModel { session, backend: "DirectML" }),
                Err(e) => {
                    eprintln!("beat-detect: DirectML init failed ({e}), falling back to CPU");
                    build_cpu()
                }
            }
        }

        #[cfg(target_os = "macos")]
        {
            let mut builder = Session::builder(env)
                .map_err(|e| fail(&e))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| fail(&e))?
                .with_intra_threads(threads)
                .map_err(|e| fail(&e))?
                .with_execution_providers([ort::ep::CoreML::default().build()])
                .map_err(|e| fail(&e))?;
            match builder.commit_from_file(path) {
                Ok(session) => Ok(BeatModel { session, backend: "CoreML" }),
                Err(e) => {
                    eprintln!("beat-detect: CoreML init failed ({e}), falling back to CPU");
                    build_cpu()
                }
            }
        }

        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            build_cpu()
        }
    }

    /// Run one window (`WINDOW * N_MELS` values) and return its (beat, downbeat) logits.
    fn infer(&mut self, window: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let input =
            TensorRef::from_array_view(([1usize, WINDOW, N_MELS], window)).map_err(|e| e.to_string())?;
        let outputs = self.session.run(ort::inputs!["spect" => input]).map_err(|e| e.to_string())?;
        let beat = outputs["beat"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1.to_vec();
        let downbeat =
            outputs["downbeat"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1.to_vec();
        if beat.len() != WINDOW || downbeat.len() != WINDOW {
            return Err(format!("unexpected output length {} / {}", beat.len(), downbeat.len()));
        }
        Ok((beat, downbeat))
    }

    /// Logits for every frame of `spect` (`frames * N_MELS` values).
    pub fn logits(&mut self, spect: &[f32]) -> Result<Logits, String> {
        let mut infer = |w: &[f32]| self.infer(w);
        run_windows(spect, &mut infer)
    }
}

/// The windowing, independent of the network so it can be tested with a stand-in.
pub fn run_windows(
    spect: &[f32],
    infer: &mut dyn FnMut(&[f32]) -> Result<(Vec<f32>, Vec<f32>), String>,
) -> Result<Logits, String> {
    let frames = spect.len() / N_MELS;
    let mut out = Logits { beat: vec![0.0; frames], downbeat: vec![0.0; frames] };
    if frames == 0 {
        return Ok(out);
    }
    let fill = |start: isize, window: &mut Vec<f32>| {
        window.clear();
        window.resize(WINDOW * N_MELS, 0.0);
        for r in 0..WINDOW {
            let f = start + r as isize;
            if f >= 0 && (f as usize) < frames {
                let f = f as usize;
                window[r * N_MELS..(r + 1) * N_MELS]
                    .copy_from_slice(&spect[f * N_MELS..(f + 1) * N_MELS]);
            }
        }
    };
    let mut window = Vec::new();
    let mut done = 0usize;
    while done + WINDOW - BORDER <= frames {
        fill(done as isize - BORDER as isize, &mut window);
        let (beat, downbeat) = infer(&window)?;
        out.beat[done..done + STEP].copy_from_slice(&beat[BORDER..BORDER + STEP]);
        out.downbeat[done..done + STEP].copy_from_slice(&downbeat[BORDER..BORDER + STEP]);
        done += STEP;
    }
    if done < frames {
        let buffered = frames - done + BORDER;
        let start = if done == 0 || buffered >= STEP {
            done as isize - BORDER as isize
        } else {
            frames as isize - STEP as isize
        };
        fill(start, &mut window);
        let (beat, downbeat) = infer(&window)?;
        for f in done..frames {
            let r = (f as isize - start) as usize;
            out.beat[f] = beat[r];
            out.downbeat[f] = downbeat[r];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_every_frame_once() {
        let frames = 3100usize;
        let mut spect = vec![0.0f32; frames * N_MELS];
        for f in 0..frames {
            spect[f * N_MELS] = f as f32;
        }
        let mut infer = |w: &[f32]| -> Result<(Vec<f32>, Vec<f32>), String> {
            let b: Vec<f32> = (0..WINDOW).map(|r| w[r * N_MELS]).collect();
            let d = b.iter().map(|v| v * 2.0).collect();
            Ok((b, d))
        };
        let out = run_windows(&spect, &mut infer).unwrap();
        assert_eq!(out.beat.len(), frames);
        for f in 0..frames {
            assert_eq!(out.beat[f], f as f32);
            assert_eq!(out.downbeat[f], (f * 2) as f32);
        }
    }
}
