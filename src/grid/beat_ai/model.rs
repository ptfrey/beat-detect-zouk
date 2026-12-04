//! The beat network (Beat This!, CPJKU, MIT licence) run with ONNX Runtime, windowed the way
//! VirtualDJ's `beatgrid_worker_process_audio_block` / `beatgrid_engine_flush_window` stream it:
//! the spectrogram is preceded by 6 zero frames and cut into 1500-frame windows that overlap by 12;
//! each window contributes its outputs 6..1494. When the track fits one window it is zero padded;
//! otherwise the last window holds the final 1488 real frames followed by 12 zero frames and
//! supplies whatever frames are still missing.

use super::mel::N_MELS;
use super::onnx_fuse;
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
    window_buf: Vec<f32>,
}

/// Optional pre-fused ONNX bytes shared across multiple worker sessions so the file is read and
/// fused lazily at most once per run.
pub struct PreparedModelBytes {
    path: PathBuf,
    fused: OnceLock<Option<Vec<u8>>>,
}

impl PreparedModelBytes {
    /// Prepare a handle for `path`. In-memory SDPA -> MultiHeadAttention fusion runs lazily on
    /// backends that benefit from it (DirectML and CPU), so macOS CoreML never pays the read/copy cost.
    pub fn from_path(path: &Path) -> Self {
        Self { path: path.to_path_buf(), fused: OnceLock::new() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn fused(&self) -> Option<&[u8]> {
        self.fused
            .get_or_init(|| {
                std::fs::read(&self.path)
                    .ok()
                    .and_then(|raw| onnx_fuse::fuse_sdpa_to_mha(&raw))
                    .map(|(bytes, _)| bytes)
            })
            .as_deref()
    }
}

/// ONNX Runtime allows one environment per process; every session shares it.
fn environment() -> Result<&'static ort::environment::Environment, String> {
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| ort::init().with_name("beat-detect").build().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

fn commit_maybe_fused(
    mut builder: ort::session::builder::SessionBuilder,
    path: &Path,
    fused: Option<&[u8]>,
) -> ort::Result<Session> {
    if let Some(bytes) = fused {
        builder.commit_from_memory(bytes)
    } else {
        builder.commit_from_file(path)
    }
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
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
        let prepared = PreparedModelBytes::from_path(path);
        Self::load_prepared(&prepared, gpu, threads)
    }

    /// Load a session from pre-prepared model bytes with an explicit intra-op thread count.
    pub fn load_prepared(
        prepared: &PreparedModelBytes,
        gpu: bool,
        intra_threads: usize,
    ) -> Result<BeatModel, String> {
        let path = &prepared.path;
        let env = environment()?;
        let threads = intra_threads.max(1);
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());

        let build_cpu = || -> Result<BeatModel, String> {
            let fused = prepared.fused();
            let make_builder = || -> Result<ort::session::builder::SessionBuilder, String> {
                Session::builder(env)
                    .map_err(|e| fail(&e))?
                    .with_optimization_level(GraphOptimizationLevel::All)
                    .map_err(|e| fail(&e))?
                    .with_intra_threads(threads)
                    .map_err(|e| fail(&e))?
                    .with_inter_threads(1)
                    .map_err(|e| fail(&e))
            };
            let session = if fused.is_some() {
                match commit_maybe_fused(make_builder()?, path, fused) {
                    Ok(s) => s,
                    Err(_) => make_builder()?.commit_from_file(path).map_err(|e| fail(&e))?,
                }
            } else {
                make_builder()?.commit_from_file(path).map_err(|e| fail(&e))?
            };
            Ok(BeatModel { session, backend: "CPU", window_buf: Vec::new() })
        };

        if !gpu {
            return build_cpu();
        }

        #[cfg(target_os = "windows")]
        {
            let fused = prepared.fused();
            let make_dml = || -> Result<ort::session::builder::SessionBuilder, String> {
                Session::builder(env)
                    .map_err(|e| fail(&e))?
                    .with_optimization_level(GraphOptimizationLevel::All)
                    .map_err(|e| fail(&e))?
                    .with_intra_threads(threads)
                    .map_err(|e| fail(&e))?
                    // DirectML needs memory patterns off and sequential execution.
                    .with_memory_pattern(false)
                    .map_err(|e| fail(&e))?
                    .with_parallel_execution(false)
                    .map_err(|e| fail(&e))?
                    .with_execution_providers([ort::ep::DirectML::default()
                        .with_performance_preference(
                            ort::ep::directml::PerformancePreference::HighPerformance,
                        )
                        .build()])
                    .map_err(|e| fail(&e))
            };
            let dml_res = if fused.is_some() {
                match commit_maybe_fused(make_dml()?, path, fused) {
                    Ok(s) => Ok(s),
                    Err(_) => make_dml()?.commit_from_file(path),
                }
            } else {
                make_dml()?.commit_from_file(path)
            };
            match dml_res {
                Ok(session) => Ok(BeatModel { session, backend: "DirectML", window_buf: Vec::new() }),
                Err(e) => {
                    eprintln!("beat-detect: DirectML init failed ({e}), falling back to CPU");
                    build_cpu()
                }
            }
        }

        #[cfg(target_os = "macos")]
        {
            // Keep standard ONNX ops for CoreML (do not inject com.microsoft contrib ops).
            let cache_dir = std::env::temp_dir().join("beat-detect-coreml-cache");
            let _ = std::fs::create_dir_all(&cache_dir);
            let mut ep = ort::ep::CoreML::default()
                .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
                .with_specialization_strategy(ort::ep::coreml::SpecializationStrategy::FastPrediction)
                .with_static_input_shapes(true);
            if let Some(dir_str) = cache_dir.to_str() {
                ep = ep.with_model_cache_dir(dir_str);
            }
            let tuned = Session::builder(env)
                .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::All))
                .and_then(|b| b.with_intra_threads(threads))
                .and_then(|b| b.with_execution_providers([ep.build()]))
                .and_then(|mut b| b.commit_from_file(path));
            if let Ok(session) = tuned {
                return Ok(BeatModel { session, backend: "CoreML", window_buf: Vec::new() });
            }
            let fallback = Session::builder(env)
                .map_err(|e| fail(&e))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| fail(&e))?
                .with_intra_threads(threads)
                .map_err(|e| fail(&e))?
                .with_execution_providers([ort::ep::CoreML::default().build()])
                .map_err(|e| fail(&e))?
                .commit_from_file(path);
            match fallback {
                Ok(session) => Ok(BeatModel { session, backend: "CoreML", window_buf: Vec::new() }),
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

    /// Logits for every frame of `spect` (`frames * N_MELS` values), reusing the window buffer and
    /// copying output tensors directly without intermediate `Vec` allocations.
    pub fn logits(&mut self, spect: &[f32]) -> Result<Logits, String> {
        let frames = spect.len() / N_MELS;
        let mut out = Logits { beat: vec![0.0; frames], downbeat: vec![0.0; frames] };
        if frames == 0 {
            return Ok(out);
        }
        let window_buf = &mut self.window_buf;
        let session = &mut self.session;

        let mut done = 0usize;
        while done + WINDOW - BORDER <= frames {
            fill_window(spect, frames, done as isize - BORDER as isize, window_buf);
            let input = TensorRef::from_array_view(([1usize, WINDOW, N_MELS], window_buf.as_slice()))
                .map_err(|e| e.to_string())?;
            let outputs = session.run(ort::inputs!["spect" => input]).map_err(|e| e.to_string())?;
            let beat = outputs["beat"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1;
            let downbeat = outputs["downbeat"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1;
            if beat.len() != WINDOW || downbeat.len() != WINDOW {
                return Err(format!("unexpected output length {} / {}", beat.len(), downbeat.len()));
            }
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
            fill_window(spect, frames, start, window_buf);
            let input = TensorRef::from_array_view(([1usize, WINDOW, N_MELS], window_buf.as_slice()))
                .map_err(|e| e.to_string())?;
            let outputs = session.run(ort::inputs!["spect" => input]).map_err(|e| e.to_string())?;
            let beat = outputs["beat"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1;
            let downbeat = outputs["downbeat"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1;
            if beat.len() != WINDOW || downbeat.len() != WINDOW {
                return Err(format!("unexpected output length {} / {}", beat.len(), downbeat.len()));
            }
            let r0 = (done as isize - start) as usize;
            let count = frames - done;
            out.beat[done..frames].copy_from_slice(&beat[r0..r0 + count]);
            out.downbeat[done..frames].copy_from_slice(&downbeat[r0..r0 + count]);
        }
        Ok(out)
    }
}

#[inline]
fn fill_window(spect: &[f32], frames: usize, start: isize, window: &mut Vec<f32>) {
    let total = WINDOW * N_MELS;
    if window.len() != total {
        window.resize(total, 0.0);
    }
    let valid_r_start = (-start).max(0) as usize;
    let valid_r_end = ((frames as isize - start).clamp(0, WINDOW as isize)) as usize;
    if valid_r_start > 0 {
        window[..valid_r_start * N_MELS].fill(0.0);
    }
    if valid_r_start < valid_r_end {
        let src_start = (start + valid_r_start as isize) as usize;
        let count = valid_r_end - valid_r_start;
        window[valid_r_start * N_MELS..valid_r_end * N_MELS]
            .copy_from_slice(&spect[src_start * N_MELS..(src_start + count) * N_MELS]);
    }
    if valid_r_end < WINDOW {
        window[valid_r_end * N_MELS..].fill(0.0);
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
