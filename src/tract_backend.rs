//! tract engines.
//!
//! - tract, Sonos's ONNX engine, is part of the plugin: there is no runtime
//!   library to find or load, and models run as published (external
//!   weights, PyTorch's GroupNorm exports, fixed or dynamic batches).
//! - CUDA (tract-cuda, on Linux and Windows x86_64) is optional and located
//!   lazily, only when a CUDA engine is requested: nothing GPU-related is
//!   loaded for CPU inference. tract-cuda opens the NVIDIA libraries at run
//!   time; eovae first preloads any it finds in `EOVAE_CUDA_LIB_DIR`,
//!   `EOVAE_CUDNN_LIB_DIR` or the toolkit `CUDA_PATH` or `CUDA_HOME` names.
//!   With `Auto`, any CUDA problem (no driver, a missing library, no toolkit
//!   headers for the first kernel build, a failed warm-up) falls back to the
//!   CPU and says why (VAE-8).
//! - Engines are prepared on a helper thread, so a stop or a timeout
//!   returns at once (VAE-11, VAE-15), and cached by the caller. CUDA
//!   engines are warmed up with a real run. Runs check the stop flags
//!   between operators. Inputs are fed by name; float16 models are
//!   supported.

use crate::engine::{
    Backend, Device, DevicePreference, EngineError, EngineInfo, EngineOutput, EngineRequest,
    InferenceEngine, no_cuda_support,
};
use crate::message::{Message, cancelled};
use crate::model::{ModelInfo, TensorType};
use eov_plugin_api::i18n::{self, tr};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use tract_core::runtime::{RunOptions, Runnable, State, runtime_for_name};
use tract_core::tract_data::internal::{DimLike, TractErrorContext, bail, format_err};
use tract_core::tract_linalg::multithread::Executor;
use tract_onnx::prelude::*;
use tract_onnx::tract_core;
// Linking tract-cuda registers its "cuda" runtime.
#[cfg(any(
    target_os = "linux",
    all(target_os = "windows", target_arch = "x86_64")
))]
use tract_cuda as _;

/// The tract release compiled in: Cargo.toml pins it, and a test checks
/// that Cargo.lock agrees.
pub const TRACT_VERSION: &str = "0.23.11";

/// Directories holding the CUDA runtime and cuDNN libraries (optional).
pub const CUDA_LIB_ENV: &str = "EOVAE_CUDA_LIB_DIR";
pub const CUDNN_LIB_ENV: &str = "EOVAE_CUDNN_LIB_DIR";

/// Whether this build has CUDA: tract-cuda is a dependency on Linux and
/// Windows x86_64 (the target table in Cargo.toml).
const CUDA_BUILT: bool = cfg!(any(
    target_os = "linux",
    all(target_os = "windows", target_arch = "x86_64")
));

/// The CUDA major version tract-cuda is bound to (its `cuda-13000` feature
/// in Cargo.toml), and cuDNN's.
const CUDA_MAJOR: u32 = 13;
const CUDNN_MAJOR: u32 = 9;

/// The NVIDIA libraries tract-cuda opens, each after those it needs.
const CUDA_LIBRARIES: &[(&str, u32)] = &[
    ("cudart", CUDA_MAJOR),
    ("cublasLt", CUDA_MAJOR),
    ("cublas", CUDA_MAJOR),
    ("nvrtc-builtins", CUDA_MAJOR),
    ("nvrtc", CUDA_MAJOR),
    ("cudnn_graph", CUDNN_MAJOR),
    ("cudnn_engines_precompiled", CUDNN_MAJOR),
    ("cudnn_engines_runtime_compiled", CUDNN_MAJOR),
    ("cudnn_heuristic", CUDNN_MAJOR),
    ("cudnn_ops", CUDNN_MAJOR),
    ("cudnn_cnn", CUDNN_MAJOR),
    ("cudnn_adv", CUDNN_MAJOR),
    ("cudnn", CUDNN_MAJOR),
];

const CPU_BUILD_TIMEOUT: Duration = Duration::from_secs(90);
/// The first CUDA engine on a machine compiles tract-cuda's kernels (about
/// 30 s); later ones read them from the user's cache folder.
const CUDA_BUILD_TIMEOUT: Duration = Duration::from_secs(300);

/// tract-cuda reads its TF32 switch from process-wide state, so CUDA work
/// that depends on it takes turns.
static CUDA_TURN: Mutex<()> = Mutex::new(());

/// Runs `work` with TF32 convolutions allowed or not.
fn with_tf32<T>(tf32: bool, work: impl FnOnce() -> T) -> T {
    let _turn = CUDA_TURN.lock().unwrap_or_else(|e| e.into_inner());
    tract_core::knobs::set_str("TRACT_CUDA_ALLOW_TF32", if tf32 { "true" } else { "false" });
    work()
}

/// A reason tract (or another library) gives, as it is: English, with the
/// causes tract chains to it.
fn library_reason(error: impl std::fmt::Display) -> Message {
    Message::plain(format!("{error:#}"))
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown error".to_string())
}

fn any_set(flags: &[Arc<AtomicBool>]) -> bool {
    flags.iter().any(|flag| flag.load(Ordering::SeqCst))
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Whether `name` is the library `stem` of major version `major`, as
/// Windows (`cudnn64_9.dll`, `nvrtc64_130_0.dll`) or Linux
/// (`libcudnn.so.9`, `libnvrtc-builtins.so.13.2`) names it.
fn is_library(name: &str, stem: &str, major: u32, windows: bool) -> bool {
    if windows {
        name.strip_prefix(&format!("{stem}64_{major}"))
            .is_some_and(|rest| {
                rest.strip_suffix(".dll")
                    .is_some_and(|tail| tail.chars().all(|c| c.is_ascii_digit() || c == '_'))
            })
    } else {
        let soname = format!("lib{stem}.so.{major}");
        name == soname
            || name
                .strip_prefix(&format!("{soname}."))
                .is_some_and(|tail| tail.chars().all(|c| c.is_ascii_digit() || c == '.'))
    }
}

/// The files among `names` to preload, in load order: one per library,
/// the shortest name (the soname rather than the full version).
fn libraries_to_preload(names: &[String], windows: bool) -> Vec<String> {
    CUDA_LIBRARIES
        .iter()
        .filter_map(|(stem, major)| {
            names
                .iter()
                .filter(|name| is_library(name, stem, *major, windows))
                .min_by_key(|name| name.len())
                .cloned()
        })
        .collect()
}

/// The folders the CUDA and cuDNN libraries are preloaded from.
fn cuda_library_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(dir) = env_path(CUDA_LIB_ENV) {
        dirs.push(dir);
    } else if let Some(home) = env_path("CUDA_PATH").or_else(|| env_path("CUDA_HOME")) {
        dirs.push(home.join(if cfg!(target_os = "windows") {
            "bin"
        } else {
            "lib64"
        }));
    }
    if let Some(dir) = env_path(CUDNN_LIB_ENV) {
        dirs.push(dir);
    }
    dirs
}

/// Preloads the CUDA and cuDNN libraries found in the configured folders,
/// so that tract-cuda, which opens them by name, finds them. Missing
/// folders are fine: the system loader may still find the libraries.
fn preload_cuda_libraries() -> Vec<Message> {
    let mut notes = Vec::new();
    for dir in cuda_library_dirs() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let names: Vec<String> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| entry.file_name().into_string().ok())
            .collect();
        for name in libraries_to_preload(&names, cfg!(target_os = "windows")) {
            let path = dir.join(name);
            // SAFETY: opening a library runs its initialisers, as
            // tract-cuda's own loading would. The handle is never closed,
            // so the library stays loaded for tract-cuda to find.
            match unsafe { libloading::Library::new(&path) } {
                Ok(library) => {
                    std::mem::forget(library);
                    notes.push(Message::new(move || {
                        // Translators: a library that was loaded, as a note after an error
                        tr!("loaded {}", i18n::isolate(path.display()))
                    }));
                }
                Err(error) => notes.push(Message::plain(format!("{}: {error}", path.display()))),
            }
        }
    }
    notes
}

/// `error`, followed by the libraries preloaded for CUDA.
fn with_notes(error: Message, notes: &[Message]) -> Message {
    if notes.is_empty() {
        return error;
    }
    let notes = notes.to_vec();
    Message::new(move || {
        let notes = notes
            .iter()
            .map(Message::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!("{error} ({notes})")
    })
}

/// What the one CUDA check of this process found.
#[derive(Clone)]
struct CudaCheck {
    /// Why CUDA cannot be used, if it cannot.
    problem: Option<Message>,
    /// The libraries preloaded from configured folders.
    notes: Vec<Message>,
}

/// The per-item input shape for `model`'s layout.
fn item_dims(model: &ModelInfo) -> [usize; 3] {
    let tile = model.tile_size as usize;
    match model.layout {
        crate::contract::Layout::Nchw => [3, tile, tile],
        crate::contract::Layout::Nhwc => [tile, tile, 3],
    }
}

/// Loads `model` and prepares it for `device`, computing only `outputs`.
fn prepare(
    model: &ModelInfo,
    outputs: &[String],
    device: Device,
    threads: usize,
    tf32: bool,
) -> TractResult<Box<dyn Runnable>> {
    let mut graph = tract_onnx::onnx().model_for_path(&model.path)?;
    let input = graph
        .input_outlets()?
        .iter()
        .position(|outlet| graph.node(outlet.node).name == model.input.name)
        .ok_or_else(|| format_err!("tract does not see input '{}'", model.input.name))?;
    let batch: TDim = match model.fixed_batch {
        Some(batch) => batch.into(),
        None => graph.symbols.sym("N").into(),
    };
    let mut shape: TVec<TDim> = tvec![batch];
    shape.extend(item_dims(model).iter().map(|d| TDim::from(*d)));
    let datum_type = match model.input_elem {
        TensorType::F32 => f32::datum_type(),
        TensorType::F16 => f16::datum_type(),
    };
    graph.set_input_fact(input, InferenceFact::dt_shape(datum_type, shape))?;
    graph.select_outputs_by_name(outputs)?;
    let typed = graph.into_typed()?.into_decluttered()?;
    match device {
        Device::Cpu => {
            let options = RunOptions {
                executor: (threads > 1).then(|| Executor::multithread_with_name(threads, "eovae")),
                ..RunOptions::default()
            };
            runtime_for_name("cpu")?
                .context("tract has no CPU runtime")?
                .prepare_with_options(typed, &options)
        }
        Device::Cuda => with_tf32(tf32, || {
            runtime_for_name("cuda")?
                .context("this build has no CUDA runtime")?
                .prepare(typed)
        }),
    }
}

/// Runs `work` on a helper thread and gives up on it (it finishes on its
/// own) once a stop flag is set or `timeout` has passed.
fn on_helper<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, Message> + Send + 'static,
    timeout: Duration,
    stop: &[Arc<AtomicBool>],
) -> Result<T, Message> {
    if any_set(stop) {
        return Err(cancelled());
    }
    let (done, wait) = mpsc::channel();
    std::thread::Builder::new()
        .name("eovae-prepare".into())
        .spawn(move || {
            let result = catch_unwind(AssertUnwindSafe(work))
                .unwrap_or_else(|payload| Err(Message::plain(panic_text(payload.as_ref()))));
            let _ = done.send(result);
        })
        .map_err(library_reason)?;
    let started = Instant::now();
    loop {
        match wait.recv_timeout(Duration::from_millis(50)) {
            Ok(_) if any_set(stop) => return Err(cancelled()),
            Ok(result) => return result,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(Message::plain(
                    "the preparing thread ended without a result",
                ));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        if any_set(stop) {
            return Err(cancelled());
        }
        if started.elapsed() >= timeout {
            return Err(Message::new(move || {
                tr!(
                    "building the session took longer than {} s",
                    timeout.as_secs()
                )
            }));
        }
    }
}

pub struct TractBackend {
    cuda: Mutex<Option<CudaCheck>>,
}

impl TractBackend {
    /// Checks once per process whether CUDA can be used.
    fn check_cuda(&self) -> CudaCheck {
        let mut slot = self.cuda.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(check) = slot.as_ref() {
            return check.clone();
        }
        let check = if CUDA_BUILT {
            // Before tract-cuda first looks for the libraries: it keeps
            // what it found for the rest of the process.
            let notes = preload_cuda_libraries();
            // Finding the runtime checks its driver and libraries.
            let problem = match catch_unwind(|| runtime_for_name("cuda")) {
                Ok(Ok(Some(_))) => None,
                Ok(Ok(None)) => Some(no_cuda_support()),
                Ok(Err(error)) => Some(library_reason(error)),
                Err(payload) => Some(Message::plain(panic_text(payload.as_ref()))),
            };
            CudaCheck { problem, notes }
        } else {
            CudaCheck {
                problem: Some(no_cuda_support()),
                notes: Vec::new(),
            }
        };
        *slot = Some(check.clone());
        check
    }

    fn engine_for(
        &self,
        request: &EngineRequest,
        device: Device,
        status: &dyn Fn(&str),
        stop: &[Arc<AtomicBool>],
    ) -> Result<TractEngine, Message> {
        let model = Arc::clone(&request.model);
        status(&match device {
            Device::Cpu => tr!("Building CPU session…"),
            Device::Cuda => tr!("Building CUDA session…"),
        });
        let output = model
            .output(&request.output)
            .ok_or_else(|| {
                let output = request.output.clone();
                Message::new(move || tr!("unknown output '{}'", i18n::isolate(&output)))
            })?
            .clone();
        let latent = request
            .latent
            .as_ref()
            .and_then(|name| model.latent.as_ref().filter(|l| &l.name == name))
            .cloned();
        let mut outputs = vec![output.name.clone()];
        outputs.extend(latent.iter().map(|l| l.name.clone()));
        // In English, for batch summaries (`EngineInfo::text` is the
        // sidebar's).
        let threads = match device {
            Device::Cpu => request.threads.max(1),
            Device::Cuda => 0,
        };
        let precision = match (device, model.input_elem, request.tf32) {
            (_, TensorType::F16, _) => "fp16",
            (Device::Cuda, TensorType::F32, true) => "tf32",
            _ => "fp32",
        };
        let tf32 = precision == "tf32";
        let timeout = match device {
            Device::Cpu => CPU_BUILD_TIMEOUT,
            Device::Cuda => CUDA_BUILD_TIMEOUT,
        };
        let runnable = {
            let model = Arc::clone(&model);
            on_helper(
                move || prepare(&model, &outputs, device, threads, tf32).map_err(library_reason),
                timeout,
                stop,
            )?
        };
        let label = match device {
            Device::Cpu => format!("CPU · {threads} threads"),
            Device::Cuda if tf32 => "CUDA · TF32".to_string(),
            Device::Cuda => "CUDA".to_string(),
        };
        let mut engine = TractEngine {
            runnable,
            state: None,
            info: EngineInfo {
                device,
                precision: precision.to_string(),
                label,
                threads,
                fallback: None,
                fixed_batch: model.fixed_batch,
                item_len: model.item_len(),
                latent_dim: latent.as_ref().map(|l| l.dim),
            },
            input_elem: model.input_elem,
            item_dims: item_dims(&model),
            output_elem: output.elem,
            latent: latent.map(|l| l.elem),
            tf32,
        };
        let batch = model.fixed_batch.unwrap_or(request.batch_size.clamp(1, 4));
        match device {
            // A real run builds the kernels' launch plans and the cuDNN
            // descriptors here, not in the first job, and finds CUDA
            // problems while `Auto` can still fall back to the CPU.
            Device::Cuda => {
                status(&tr!("Warming up CUDA…"));
                let probe = vec![0.25f32; batch * model.item_len()];
                engine
                    .run_watched(&probe, batch, stop)
                    .map_err(|e| Message::new(move || tr!("test run failed: {}", e)))?;
            }
            // tract checked the shapes while preparing; a CPU run of a
            // whole batch can take many seconds, so only the output size is
            // checked here.
            Device::Cpu => {
                status(&tr!("Checking the model…"));
                if let Some(per_item) = engine.output_values_per_item()
                    && per_item != model.item_len()
                {
                    return Err(wrong_size(
                        batch,
                        batch * per_item,
                        batch * model.item_len(),
                    ));
                }
            }
        }
        Ok(engine)
    }
}

impl Backend for TractBackend {
    fn new(_plugin_root: &Path) -> Self {
        Self {
            cuda: Mutex::new(None),
        }
    }

    fn create(
        &self,
        request: &EngineRequest,
        status: &dyn Fn(&str),
        stop: &[Arc<AtomicBool>],
    ) -> Result<Box<dyn InferenceEngine>, Message> {
        let mut fallback = None;
        if request.device != DevicePreference::Cpu {
            status(&tr!("Building CUDA session…"));
            let check = self.check_cuda();
            let attempt = match check.problem {
                Some(problem) => Err(with_notes(problem, &check.notes)),
                None => catch_unwind(AssertUnwindSafe(|| {
                    self.engine_for(request, Device::Cuda, status, stop)
                }))
                .unwrap_or_else(|payload| Err(Message::plain(panic_text(payload.as_ref()))))
                .map_err(|error| with_notes(error, &check.notes)),
            };
            match attempt {
                Ok(engine) => return Ok(Box::new(engine)),
                Err(error) if request.device == DevicePreference::Cuda => {
                    return Err(Message::new(move || tr!("CUDA is unavailable: {}", error)));
                }
                Err(error) if any_set(stop) => return Err(error),
                Err(error) => fallback = Some(error),
            }
        }
        let mut engine = catch_unwind(AssertUnwindSafe(|| {
            self.engine_for(request, Device::Cpu, status, stop)
        }))
        .unwrap_or_else(|payload| Err(Message::plain(panic_text(payload.as_ref()))))?;
        engine.info.fallback = fallback;
        Ok(Box::new(engine))
    }

    fn runtime_label(&self) -> String {
        format!("tract {TRACT_VERSION}")
    }

    fn runtime_version(&self) -> Option<String> {
        Some(format!("tract {TRACT_VERSION}"))
    }
}

/// The model returned `returned` values for `n` items instead of `expected`.
fn wrong_size(n: usize, returned: usize, expected: usize) -> Message {
    Message::new(move || {
        tr!(
            // Translators: the model's output has the wrong size;
            // {returned} and {expected} are bare numbers of values.
            "the model returned the wrong number of values for {n} tile: {returned} instead of {expected}"
                | "the model returned the wrong number of values for {n} tiles: {returned} instead of {expected}"
                    % n,
            returned = returned,
            expected = expected
        )
    })
}

/// A prepared model on one device.
struct TractEngine {
    runnable: Box<dyn Runnable>,
    /// Kept between runs; dropped after a failed or stopped one.
    state: Option<Box<dyn State>>,
    info: EngineInfo,
    input_elem: TensorType,
    item_dims: [usize; 3],
    output_elem: TensorType,
    /// The latent output's type, when the plan's second output is read.
    latent: Option<TensorType>,
    tf32: bool,
}

fn extract(value: &TValue, elem: TensorType) -> Result<Vec<f32>, Message> {
    match elem {
        TensorType::F32 => value
            .to_plain_array_view::<f32>()
            .map(|view| view.iter().copied().collect()),
        TensorType::F16 => value
            .to_plain_array_view::<f16>()
            .map(|view| view.iter().map(|v| v.to_f32()).collect()),
    }
    .map_err(library_reason)
}

/// Runs `state`, checking `stop` before each operator.
fn run_state(
    state: &mut Box<dyn State>,
    inputs: TVec<TValue>,
    stop: &[Arc<AtomicBool>],
) -> TractResult<TVec<TValue>> {
    match state.downcast_mut::<TypedSimpleState>() {
        Some(simple) => simple.run_plan_with_eval(inputs, |context, op_state, node, input| {
            if any_set(stop) {
                bail!("stopped");
            }
            tract_core::plan::eval(context, op_state, node, input)
        }),
        None => state.run(inputs),
    }
}

impl InferenceEngine for TractEngine {
    fn info(&self) -> &EngineInfo {
        &self.info
    }

    fn run(
        &mut self,
        input: &[f32],
        batch: usize,
        stop: &Arc<AtomicBool>,
    ) -> Result<EngineOutput, EngineError> {
        self.run_watched(input, batch, std::slice::from_ref(stop))
    }
}

impl TractEngine {
    /// Values per item of the reconstruction, when the plan's output shape
    /// says (it does for every model with fixed item dimensions).
    fn output_values_per_item(&self) -> Option<usize> {
        let model = self.runnable.typed_model()?;
        let outlet = *model.output_outlets().ok()?.first()?;
        let fact = model.outlet_fact(outlet).ok()?;
        fact.shape
            .iter()
            .skip(1)
            .map(|d| d.to_usize().ok())
            .product::<Option<usize>>()
    }

    fn run_watched(
        &mut self,
        input: &[f32],
        batch: usize,
        stop: &[Arc<AtomicBool>],
    ) -> Result<EngineOutput, EngineError> {
        if any_set(stop) {
            return Err(EngineError::Stopped);
        }
        let failed = |e: Message| {
            if any_set(stop) {
                EngineError::Stopped
            } else {
                EngineError::Failed(e)
            }
        };
        let [a, b, c] = self.item_dims;
        let shape = [batch, a, b, c];
        let tensor = match self.input_elem {
            TensorType::F32 => Tensor::from_shape(&shape, input),
            TensorType::F16 => {
                let converted: Vec<f16> = input.iter().map(|v| f16::from_f32(*v)).collect();
                Tensor::from_shape(&shape, &converted)
            }
        }
        .map_err(|e| failed(library_reason(e)))?;
        let mut state = match self.state.take() {
            Some(state) => state,
            None => self
                .runnable
                .spawn()
                .map_err(|e| failed(library_reason(e)))?,
        };
        let inputs = tvec![tensor.into_tvalue()];
        let outputs = match self.info.device {
            Device::Cuda => with_tf32(self.tf32, || run_state(&mut state, inputs, stop)),
            Device::Cpu => run_state(&mut state, inputs, stop),
        }
        .map_err(|e| failed(library_reason(e)))?;
        self.state = Some(state);
        let recon = outputs
            .first()
            .ok_or_else(|| failed(Message::plain("the model produced no output")))
            .and_then(|value| extract(value, self.output_elem).map_err(failed))?;
        let expected = batch * self.info.item_len;
        if recon.len() != expected {
            return Err(failed(wrong_size(batch, recon.len(), expected)));
        }
        let latent = self
            .latent
            .and_then(|elem| outputs.get(1).and_then(|value| extract(value, elem).ok()));
        Ok(EngineOutput { recon, latent })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx_scan::encode::{field_bytes, field_varint, value_info};

    #[test]
    fn the_compiled_tract_is_the_one_cargo_lock_pins() {
        let lock =
            std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock"))
                .unwrap();
        for name in ["tract-core", "tract-onnx", "tract-linalg", "tract-cuda"] {
            let entry = format!("name = \"{name}\"\nversion = \"{TRACT_VERSION}\"");
            assert!(
                lock.contains(&entry),
                "{name} {TRACT_VERSION} in Cargo.lock"
            );
        }
    }

    #[test]
    fn preloads_one_file_per_library_in_dependency_order() {
        let names = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let linux = names(&[
            "libcudnn.so",
            "libcudnn.so.9",
            "libcudnn.so.9.19.0",
            "libcudnn_cnn.so.9",
            "libcublas.so.13",
            "libcublasLt.so.13",
            "libcublas.so.12",
            "libnvrtc-builtins.so.13.2",
            "libnvrtc.so.13",
            "libcudart.so.13",
            "libcufft.so.12",
        ]);
        assert_eq!(
            libraries_to_preload(&linux, false),
            [
                "libcudart.so.13",
                "libcublasLt.so.13",
                "libcublas.so.13",
                "libnvrtc-builtins.so.13.2",
                "libnvrtc.so.13",
                "libcudnn_cnn.so.9",
                "libcudnn.so.9",
            ]
        );
        let windows = names(&[
            "cudnn64_9.dll",
            "cudnn_graph64_9.dll",
            "cublas64_13.dll",
            "cublasLt64_13.dll",
            "nvrtc64_130_0.dll",
            "nvrtc-builtins64_130.dll",
            "cudart64_12.dll",
            "cudart64_13.dll",
        ]);
        assert_eq!(
            libraries_to_preload(&windows, true),
            [
                "cudart64_13.dll",
                "cublasLt64_13.dll",
                "cublas64_13.dll",
                "nvrtc-builtins64_130.dll",
                "nvrtc64_130_0.dll",
                "cudnn_graph64_9.dll",
                "cudnn64_9.dll",
            ]
        );
        assert!(!is_library("libcudnn.so.9.bak", "cudnn", 9, false));
        assert!(!is_library("cudnn64_9.dll.old", "cudnn", 9, true));
    }

    /// A `NodeProto`.
    fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        for input in inputs {
            field_bytes(1, input.as_bytes(), &mut out);
        }
        for output in outputs {
            field_bytes(2, output.as_bytes(), &mut out);
        }
        field_bytes(4, op.as_bytes(), &mut out);
        out
    }

    /// A float scalar initializer.
    fn scalar(name: &str, value: f32) -> Vec<u8> {
        let mut tensor = Vec::new();
        field_varint(2, 1, &mut tensor);
        field_bytes(8, name.as_bytes(), &mut tensor);
        field_bytes(9, &value.to_le_bytes(), &mut tensor);
        tensor
    }

    /// Writes a model tract can run: `reconstruction = input · 0.5` for
    /// float32 (`elem` 1), `reconstruction = input` for float16 (10), and
    /// `mu = Flatten(input)`. A negative first dimension is a dynamic batch.
    fn write_runnable(dir: &Path, name: &str, elem: i32, dims: &[i64]) -> PathBuf {
        let mut graph = Vec::new();
        if elem == 1 {
            field_bytes(
                1,
                &node("Mul", &["input", "half"], &["reconstruction"]),
                &mut graph,
            );
            field_bytes(5, &scalar("half", 0.5), &mut graph);
        } else {
            field_bytes(
                1,
                &node("Identity", &["input"], &["reconstruction"]),
                &mut graph,
            );
        }
        field_bytes(1, &node("Flatten", &["input"], &["mu"]), &mut graph);
        field_bytes(11, &value_info("input", elem, dims), &mut graph);
        field_bytes(12, &value_info("reconstruction", elem, dims), &mut graph);
        let item: i64 = dims[1..].iter().product();
        field_bytes(12, &value_info("mu", elem, &[dims[0], item]), &mut graph);
        let mut model = Vec::new();
        field_varint(1, 10, &mut model);
        field_bytes(2, b"test", &mut model);
        let mut opset = Vec::new();
        field_bytes(1, b"", &mut opset);
        field_varint(2, 18, &mut opset);
        field_bytes(8, &opset, &mut model);
        field_bytes(7, &graph, &mut model);
        let path = dir.join(name);
        std::fs::write(&path, model).unwrap();
        path
    }

    fn request_for(path: &Path, device: DevicePreference, batch_size: usize) -> EngineRequest {
        let model = Arc::new(crate::model::inspect(path, &AtomicBool::new(false)).unwrap());
        EngineRequest {
            output: model.default_output_name().to_string(),
            latent: model.latent.as_ref().map(|l| l.name.clone()),
            model,
            device,
            threads: 2,
            tf32: false,
            batch_size,
        }
    }

    fn ramp(len: usize) -> Vec<f32> {
        (0..len).map(|i| (i % 251) as f32 / 251.0 - 0.5).collect()
    }

    #[test]
    fn cpu_engines_run_dynamic_batches_and_read_the_latent() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_runnable(dir.path(), "vae.onnx", 1, &[-1, 3, 32, 32]);
        let backend = TractBackend::new(dir.path());
        let request = request_for(&path, DevicePreference::Cpu, 3);
        assert_eq!(request.model.fixed_batch, None);
        let mut engine = backend.create(&request, &|_| {}, &[]).unwrap();
        let info = engine.info().clone();
        assert_eq!(info.device, Device::Cpu);
        assert_eq!((info.precision.as_str(), info.threads), ("fp32", 2));
        assert_eq!(info.latent_dim, Some(3 * 32 * 32));
        let stop = Arc::new(AtomicBool::new(false));
        for batch in [3, 5, 1] {
            let input = ramp(batch * info.item_len);
            let output = engine.run(&input, batch, &stop).unwrap();
            let halved: Vec<f32> = input.iter().map(|v| v * 0.5).collect();
            assert_eq!(output.recon, halved, "batch {batch}");
            assert_eq!(output.latent.as_deref(), Some(input.as_slice()));
        }
        stop.store(true, Ordering::SeqCst);
        let input = ramp(info.item_len);
        assert_eq!(engine.run(&input, 1, &stop), Err(EngineError::Stopped));
        stop.store(false, Ordering::SeqCst);
        assert!(
            engine.run(&input, 1, &stop).is_ok(),
            "runs again after a stop"
        );
    }

    #[test]
    fn runs_check_the_stop_flags_between_operators() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_runnable(dir.path(), "vae.onnx", 1, &[2, 3, 32, 32]);
        let request = request_for(&path, DevicePreference::Cpu, 2);
        let mut devices = vec![Device::Cpu];
        // And on CUDA where this machine has it.
        if TractBackend::new(dir.path()).check_cuda().problem.is_none() {
            devices.push(Device::Cuda);
        }
        let input = || {
            let values = ramp(2 * request.model.item_len());
            tvec![
                Tensor::from_shape(&[2, 3, 32, 32], &values)
                    .unwrap()
                    .into_tvalue()
            ]
        };
        for device in devices {
            let outputs = std::slice::from_ref(&request.output);
            let runnable = prepare(&request.model, outputs, device, 1, false).unwrap();
            // The state is tract's own, so the stop flags reach each operator.
            let mut state = runnable.spawn().unwrap();
            let stopped = run_state(&mut state, input(), &[Arc::new(AtomicBool::new(true))]);
            assert!(
                format!("{:#}", stopped.unwrap_err()).contains("stopped"),
                "{device:?}"
            );
            let mut state = runnable.spawn().unwrap();
            assert!(run_state(&mut state, input(), &[Arc::new(AtomicBool::new(false))]).is_ok());
        }
    }

    #[test]
    fn float16_and_channels_last_models_run() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_runnable(dir.path(), "vae16.onnx", 10, &[2, 32, 32, 3]);
        let backend = TractBackend::new(dir.path());
        let request = request_for(&path, DevicePreference::Cpu, 8);
        assert_eq!(request.model.layout, crate::contract::Layout::Nhwc);
        assert_eq!(request.model.fixed_batch, Some(2));
        let mut engine = backend.create(&request, &|_| {}, &[]).unwrap();
        assert_eq!(engine.info().precision, "fp16");
        let input = ramp(2 * engine.info().item_len);
        let output = engine
            .run(&input, 2, &Arc::new(AtomicBool::new(false)))
            .unwrap();
        for (got, want) in output.recon.iter().zip(&input) {
            assert!((got - want).abs() <= 1e-3, "{got} vs {want}");
        }
    }

    #[test]
    fn auto_says_why_it_runs_on_the_cpu() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_runnable(dir.path(), "vae.onnx", 1, &[-1, 3, 32, 32]);
        let backend = TractBackend::new(dir.path());
        let engine = backend
            .create(&request_for(&path, DevicePreference::Auto, 2), &|_| {}, &[])
            .unwrap();
        let info = engine.info();
        match backend.check_cuda().problem {
            // CUDA on this machine: Auto uses it.
            None => assert_eq!((info.device, info.fallback.is_none()), (Device::Cuda, true)),
            Some(problem) => {
                assert_eq!(info.device, Device::Cpu);
                let fallback = info.fallback.as_ref().expect("a reason");
                assert!(fallback.english.contains(&problem.english), "{fallback}");
                let refused = backend
                    .create(&request_for(&path, DevicePreference::Cuda, 2), &|_| {}, &[])
                    .err()
                    .expect("CUDA is refused");
                assert!(
                    refused.english.starts_with("CUDA is unavailable: "),
                    "{refused}"
                );
            }
        }
    }

    #[test]
    fn a_stopped_build_returns_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_runnable(dir.path(), "vae.onnx", 1, &[-1, 3, 32, 32]);
        let backend = TractBackend::new(dir.path());
        let stop = Arc::new(AtomicBool::new(true));
        let error = backend
            .create(
                &request_for(&path, DevicePreference::Cpu, 2),
                &|_| {},
                &[stop],
            )
            .err()
            .expect("stopped");
        assert_eq!(error.english, "cancelled");
    }

    /// Compares the full pipeline with PyTorch on real tiles. Needs
    /// `EOVAE_REFERENCE_TILES` (a folder written by
    /// `scripts/reference_mae.py`, see the README), so it is opt-in;
    /// `EOVAE_REFERENCE_DEVICE` picks `cuda` (the default) or `cpu`.
    #[test]
    #[ignore = "needs reference tiles"]
    fn matches_the_pytorch_reference() {
        use crate::contract::{is_background, prepare, score_output, write_input};
        let Some(dir) = std::env::var_os("EOVAE_REFERENCE_TILES").map(PathBuf::from) else {
            return;
        };
        let device = match std::env::var("EOVAE_REFERENCE_DEVICE").as_deref() {
            Ok("cpu") => DevicePreference::Cpu,
            _ => DevicePreference::Cuda,
        };
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("HistoVAE/pretrained/HistoVae_reconstruct.onnx");
        let model = Arc::new(crate::model::inspect(&model_path, &AtomicBool::new(false)).unwrap());
        let reference: Vec<serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("ref.json")).unwrap()).unwrap();
        let backend = TractBackend::new(Path::new("."));
        let request = EngineRequest {
            output: model.default_output_name().to_string(),
            latent: None,
            model: Arc::clone(&model),
            device,
            threads: std::thread::available_parallelism().map_or(8, |n| n.get()),
            tf32: false,
            batch_size: 32,
        };
        let mut engine = backend.create(&request, &|_| {}, &[]).unwrap();
        let contract = model.contract.clone();
        let mut input = vec![0f32; 32 * model.item_len()];
        let mut tiles = Vec::new();
        for (i, slot) in input.chunks_exact_mut(model.item_len()).enumerate() {
            let rgba = std::fs::read(dir.join(format!("tile_{i:02}.rgba"))).unwrap();
            let tile = prepare(&rgba, 256, (256, 256), &contract).unwrap();
            assert!(!is_background(&tile), "tile {i} is tissue");
            write_input(&tile, &contract, model.layout, slot);
            tiles.push(tile);
        }
        let output = engine
            .run(&input, 32, &Arc::new(AtomicBool::new(false)))
            .unwrap();
        let mut worst = 0f64;
        for (i, tile) in tiles.iter().enumerate() {
            let scored = score_output(
                tile,
                &output.recon[i * model.item_len()..(i + 1) * model.item_len()],
                &contract,
                model.layout,
            );
            let expected = reference[i]["mae"].as_f64().unwrap();
            worst = worst.max((f64::from(scored.mae) - expected).abs() / expected);
        }
        // tract's CPU GroupNorm sums each group in single precision, one
        // value after another, so its errors drift from PyTorch's by up to
        // a few percent on HistoVAE; CUDA reduces in parallel and agrees.
        let tolerance = match engine.info().device {
            Device::Cuda => 1e-3,
            Device::Cpu => 5e-2,
        };
        assert!(worst < tolerance, "worst relative MAE difference {worst}");
        println!(
            "{} on {}: worst relative difference {worst:.2e}",
            backend.runtime_label(),
            engine.info().label
        );
    }
}
