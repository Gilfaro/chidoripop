//! PP-OCRv6_manga (Kellenok/PP-OCRv6_manga) on ONNX Runtime.
//!
//! Pipeline follows the model's `examples/onnx_openvino.py`:
//! det (DB) → axis-aligned crops (tall crops rotated 90° CCW) → rec (CTC)
//! → optional character LM rescoring (`lm.rs`, v0.3's `ctc_lm.py`).
//! Differences: no `OpenCV` (contours via imageproc), batched recognition,
//! and CTC timesteps are kept to place each character inside its line.

mod db;
mod lm;
mod meiki;
mod mida;
mod textspot;
mod vocr;

pub use meiki::{MIDA_MODEL, Meiki, MeikiConfig, MeikiDetector, MeikiRecognizer};
pub use vocr::{VocrConfig, VocrDetector, VocrVertical};

use anyhow::{Context, Result, anyhow, bail};
use chidoripop_core::text::{glyph_count, has_kanji, is_japanese_text};
use chidoripop_core::{BgraImage, Glyph, Line, OcrEngine, OcrResult, Quad, Rect};
use ndarray::{Array4, ArrayViewD, Axis};
use ort::session::{RunOptions, Session, builder::GraphOptimizationLevel};
use ort::value::{Tensor, TensorElementType};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[allow(clippy::struct_excessive_bools, reason = "independent config switches")]
pub struct PpOcrConfig {
    /// Folder with det/, rec/ and the dictionary. Default: `models/ppocr`
    /// next to the exe, in the working dir, or in %APPDATA%\popup.
    pub model_dir: Option<PathBuf>,
    pub det_model: String,
    pub rec_model: String,
    pub dict: String,
    /// v0.3's character n-gram LM, which rescores lines with kana.
    pub lm_model: String,
    /// Use the LM (and download it with the models).
    pub lm: bool,
    /// `chidoripop_onnxruntime.dll`. Default: `runtime/` next to the exe or in the working dir.
    pub runtime: Option<PathBuf>,
    /// Detector long side (reference: 960). Smaller is faster.
    pub det_limit: u32,
    /// Never upscale the detector input (faster on small textbox crops).
    pub det_no_upscale: bool,
    pub det_thresh: f32,
    pub box_thresh: f32,
    pub unclip_ratio: f32,
    /// Crops taller than wide by this factor are read as vertical text.
    pub vertical_ratio: f32,
    /// Most crops read in one batch. Only crops of the same width share one.
    pub rec_batch: usize,
    /// ONNX Runtime intra-op threads (0 = number of cores).
    pub threads: usize,
    /// Use the `WebGPU` execution provider (D3D12 via Dawn; default on).
    /// Falls back to CPU when the `WebGPU` runtime or GPU adapter is unavailable.
    pub webgpu: bool,
    /// Legacy `DirectML` flag from older configs; migrated away on startup.
    #[serde(default, skip_serializing)]
    pub directml: Option<bool>,
    /// Let idle worker threads busy-wait for more work (ONNX Runtime's
    /// default): a little faster, but burns CPU after every run.
    pub spinning: bool,
    /// ONNX Runtime's memory arena: keeps the largest buffers ever needed
    /// allocated (hundreds of MB after one big page) instead of freeing them.
    pub mem_arena: bool,
    /// Hand the arena's free memory back after each OCR, so the big
    /// buffers live only while a page is read.
    pub shrink_arena: bool,
    /// ONNX Runtime's per-input-shape memory plan. Line widths vary from
    /// page to page, so plans pile up instead of being reused.
    pub mem_pattern: bool,
}

impl Default for PpOcrConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            det_model: DET_MODEL.into(),
            rec_model: REC_MODEL.into(),
            dict: "ppocrv6_dict.txt".into(),
            lm_model: LM_MODEL.into(),
            lm: true,
            runtime: None,
            det_limit: 960,
            det_no_upscale: false,
            det_thresh: 0.15,
            box_thresh: 0.25,
            unclip_ratio: 1.4,
            vertical_ratio: 1.5,
            rec_batch: 16,
            threads: 0,
            webgpu: true,
            directml: None,
            spinning: false,
            mem_arena: true,
            shrink_arena: true,
            mem_pattern: false,
        }
    }
}

/// The current PP-OCRv6_manga release (v0.3) files.
pub const DET_MODEL: &str = "det/manga_det_v0.3.onnx";
pub const REC_MODEL: &str = "rec/manga_rec_v0.3.onnx";
pub const LM_MODEL: &str = "lm/manga_lm3.npz";

/// Older releases' models: configs written by earlier versions name them
/// (they're switched to the current ones on load), and downloaded copies
/// are deleted once the current ones are in.
pub const LEGACY_MODELS: [&str; 8] = [
    "det/manga_det_v0.1.onnx",
    "det/manga_det_v0.1_fp16.onnx",
    "det/manga_det_v0.2.onnx",
    "det/manga_det_v0.2_fp16.onnx",
    "rec/manga_rec_v0.1.onnx",
    "rec/manga_rec_v0.1_fp16.onnx",
    "rec/manga_rec_v0.2.onnx",
    "rec/manga_rec_v0.2_fp16.onnx",
];

impl PpOcrConfig {
    /// Points a config from an older version at the current models and
    /// drops the legacy `directml` key in favor of `webgpu`.
    /// Returns whether anything changed.
    pub fn migrate(&mut self) -> bool {
        let mut changed = false;
        for (f, new) in [
            (&mut self.det_model, DET_MODEL),
            (&mut self.rec_model, REC_MODEL),
        ] {
            if LEGACY_MODELS.contains(&f.replace('\\', "/").as_str()) {
                *f = new.into();
                changed = true;
            }
        }
        if self.directml.take().is_some() {
            changed = true;
        }
        changed
    }

    /// The files the PP-OCR engine needs, relative to its model folder.
    pub fn files(&self) -> Vec<&str> {
        let mut f = vec![
            self.det_model.as_str(),
            self.rec_model.as_str(),
            self.dict.as_str(),
        ];
        if self.lm {
            f.push(&self.lm_model);
        }
        f
    }
}

fn search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        roots.push(dir.clone());
        // target/{debug,release}/ while developing → repo root.
        if let Some(repo) = dir.parent().and_then(Path::parent) {
            roots.push(repo.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Some(cfg) = dirs::config_dir() {
        roots.push(cfg.join("chidoripop"));
    }
    roots
}

pub(crate) fn locate(explicit: Option<&Path>, rel: &str) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    search_roots()
        .into_iter()
        .map(|r| r.join(rel))
        .find(|p| p.exists())
        .ok_or_else(|| anyhow!("{rel} not found (run scripts/fetch-models.ps1)"))
}

/// Where ONNX Runtime is looked for, relative to the search roots.
pub const RUNTIME_REL: &str = "runtime/chidoripop_onnxruntime.dll";

/// Whether a file is there and not an empty leftover.
fn present(p: &Path) -> bool {
    p.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
}

/// ONNX Runtime is installed.
pub fn runtime_present(cfg: &PpOcrConfig) -> bool {
    locate(cfg.runtime.as_deref(), RUNTIME_REL).is_ok_and(|p| present(&p))
}

/// Where the runtime that would be loaded is.
pub fn runtime_path(cfg: &PpOcrConfig) -> Option<PathBuf> {
    locate(cfg.runtime.as_deref(), RUNTIME_REL)
        .ok()
        .filter(|p| present(p))
}

/// The runtime is the `WebGPU` build: `dxcompiler.dll`, `dxil.dll`, and
/// `onnxruntime_providers_shared.dll` sit next to it.
pub fn runtime_has_webgpu(cfg: &PpOcrConfig) -> bool {
    locate(cfg.runtime.as_deref(), RUNTIME_REL).is_ok_and(|p| {
        [
            "dxcompiler.dll",
            "dxil.dll",
            "onnxruntime_providers_shared.dll",
        ]
        .iter()
        .all(|dll| present(&p.with_file_name(dll)))
    })
}

/// The PP-OCR models (detector, recognizer, dictionary, LM if on) are installed.
pub fn ppocr_models_present(cfg: &PpOcrConfig) -> bool {
    locate(cfg.model_dir.as_deref(), "models/ppocr")
        .is_ok_and(|d| cfg.files().iter().all(|f| present(&d.join(f))))
}

/// The meiki models are installed (the PP-OCR recognizer too, if meiki uses it).
pub fn meiki_models_present(cfg: &MeikiConfig, onnx: &PpOcrConfig) -> bool {
    let det = match cfg.detector {
        MeikiDetector::Meiki => &cfg.det_model,
        MeikiDetector::Mida => &cfg.mida_model,
    };
    let own = match cfg.recognizer {
        MeikiRecognizer::Meiki => vec![det, &cfg.rec_model, &cfg.vrec_model],
        MeikiRecognizer::Ppocr => vec![det],
    };
    locate(cfg.model_dir.as_deref(), "models/meiki")
        .is_ok_and(|d| own.iter().all(|f| present(&d.join(f))))
        && (cfg.recognizer == MeikiRecognizer::Meiki || ppocr_models_present(onnx))
}

/// The VOCR engine's files: meiki's detector and vertical recognizer, and VOCR's recognizer.
pub fn vocr_models_present(cfg: &VocrConfig, meiki: &MeikiConfig, onnx: &PpOcrConfig) -> bool {
    let textspot = cfg.detector == VocrDetector::Textspot;
    let mut own = Vec::new();
    match cfg.detector {
        VocrDetector::Meiki => own.push(&meiki.det_model),
        VocrDetector::Mida => own.push(&meiki.mida_model),
        VocrDetector::Textspot => {}
    }
    if cfg.vertical == VocrVertical::Meiki {
        own.push(&meiki.vrec_model);
    }
    (own.is_empty()
        || locate(meiki.model_dir.as_deref(), "models/meiki")
            .is_ok_and(|d| own.iter().all(|f| present(&d.join(f)))))
        && locate(cfg.model_dir.as_deref(), "models/vocr").is_ok_and(|d| {
            present(&d.join(&cfg.rec_model)) && (!textspot || present(&d.join(&cfg.det_model)))
        })
        && (cfg.vertical == VocrVertical::Meiki || ppocr_models_present(onnx))
}

static ORT_ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> =
    OnceLock::new();
static LOADED_WEBGPU_RUNTIME: AtomicBool = AtomicBool::new(false);

pub(crate) fn environment(runtime: &Path) -> Result<&'static ort::environment::Environment> {
    ORT_ENV
        .get_or_init(|| {
            let has_webgpu = [
                "dxil.dll",
                "dxcompiler.dll",
                "onnxruntime_providers_shared.dll",
            ]
            .iter()
            .all(|dll| present(&runtime.with_file_name(dll)));
            LOADED_WEBGPU_RUNTIME.store(has_webgpu, Ordering::Relaxed);
            // Preload sibling runtime DLLs from the runtime directory so ORT
            // resolves the matching versions instead of older System32 copies.
            for sibling in [
                "dxil.dll",
                "dxcompiler.dll",
                "onnxruntime_providers_shared.dll",
                "DirectML.dll",
            ] {
                let path = runtime.with_file_name(sibling);
                if path.is_file() {
                    // SAFETY: sibling runtime DLLs' DllMain does no work of ours.
                    match unsafe { libloading::Library::new(&path) } {
                        Ok(lib) => std::mem::forget(lib),
                        Err(e) => tracing::warn!("{}: {e}", path.display()),
                    }
                }
            }
            ort::init_from(runtime)
                .map_err(|e| e.to_string())?
                .with_name("chidoripop")
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| anyhow!("ONNX Runtime ({}): {e}", runtime.display()))
}

pub(crate) fn ortx<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|e| anyhow!("onnxruntime: {e}"))
}

/// ONNX Runtime intra-op threads `cfg` asks for.
fn threads(cfg: &PpOcrConfig) -> usize {
    if cfg.threads == 0 {
        std::thread::available_parallelism().map_or(4, std::num::NonZero::get)
    } else {
        cfg.threads
    }
}

pub(crate) struct Model {
    pub(crate) session: Session,
    fp16: bool,
    /// Fixed input width, if the model has one.
    fixed_width: Option<usize>,
    /// Run options that shrink the arena afterwards.
    shrink: Option<RunOptions>,
}

impl Model {
    pub(crate) fn load(
        env: &ort::environment::Environment,
        path: &Path,
        cfg: &PpOcrConfig,
    ) -> Result<Self> {
        let threads = threads(cfg);
        let mut builder = ortx(Session::builder(env))?;
        builder = ortx(builder.with_optimization_level(GraphOptimizationLevel::Level3))?;
        builder = ortx(builder.with_intra_threads(threads))?;
        builder = ortx(builder.with_intra_op_spinning(cfg.spinning))?;
        builder = ortx(builder.with_inter_op_spinning(cfg.spinning))?;
        builder = ortx(builder.with_memory_pattern(cfg.mem_pattern))?;
        let cpu_ep = ort::ep::CPU::default()
            .with_arena_allocator(cfg.mem_arena)
            .build();
        let use_webgpu = cfg.webgpu && LOADED_WEBGPU_RUNTIME.load(Ordering::Relaxed);
        #[cfg(feature = "webgpu")]
        if use_webgpu {
            let webgpu_ep = {
                #[cfg(windows)]
                {
                    ort::ep::WebGPU::default()
                        .with_dawn_backend_type(ort::ep::webgpu::DawnBackendType::D3D12)
                        .build()
                }
                #[cfg(not(windows))]
                {
                    ort::ep::WebGPU::default().build()
                }
            };
            builder = ortx(builder.with_execution_providers([webgpu_ep, cpu_ep]))?;
        } else {
            if cfg.webgpu {
                tracing::info!(
                    "WebGPU runtime not present yet; running {} on CPU until runtime upgrade finishes",
                    path.display()
                );
            }
            builder = ortx(builder.with_execution_providers([cpu_ep]))?;
        }
        #[cfg(not(feature = "webgpu"))]
        {
            let _ = use_webgpu;
            builder = ortx(builder.with_execution_providers([cpu_ep]))?;
        }
        let session = ortx(builder.commit_from_file(path))
            .with_context(|| format!("loading {}", path.display()))?;
        let input = session
            .inputs()
            .first()
            .ok_or_else(|| anyhow!("{} has no inputs", path.display()))?;
        let fp16 = input.dtype().tensor_type() == Some(TensorElementType::Float16);
        let fixed_width = input
            .dtype()
            .tensor_shape()
            .and_then(|s| s.get(3).copied())
            .filter(|&w| w > 0)
            .map(|w| w as usize);
        let mut shrink = ortx(RunOptions::new())?;
        ortx(shrink.set("memory.enable_memory_arena_shrinkage", "cpu:0"))?;
        let shrink = (cfg.mem_arena && cfg.shrink_arena && !use_webgpu).then_some(shrink);
        Ok(Self {
            session,
            fp16,
            fixed_width,
            shrink,
        })
    }

    /// Runs the model on one NCHW f32 tensor and returns output 0 as f32.
    /// `last`: the last run of this OCR, after which the arena may shrink.
    fn run(&mut self, input: Array4<f32>, last: bool) -> Result<ndarray::ArrayD<f32>> {
        self.run_with(input, last, |a| Ok(a.to_owned()))
    }

    /// `run`, handing output 0 to `f` as a view of ONNX Runtime's own
    /// buffer (no copy unless the model outputs f16).
    fn run_with<R>(
        &mut self,
        input: Array4<f32>,
        last: bool,
        f: impl FnOnce(ArrayViewD<f32>) -> Result<R>,
    ) -> Result<R> {
        let t: ort::value::DynValue = if self.fp16 {
            ortx(Tensor::from_array(input.mapv(half::f16::from_f32)))?.into_dyn()
        } else {
            ortx(Tensor::from_array(input))?.into_dyn()
        };
        let outputs = match self.shrink.as_ref().filter(|_| last) {
            Some(opts) => ortx(self.session.run_with_options(ort::inputs![t], opts))?,
            None => ortx(self.session.run(ort::inputs![t]))?,
        };
        let v = &outputs[0];
        if let Ok(a) = v.try_extract_array::<f32>() {
            return f(a);
        }
        let a: ArrayViewD<half::f16> = ortx(v.try_extract_array::<half::f16>())?;
        f(a.mapv(half::f16::to_f32).view())
    }
}

/// Greedy CTC over [T, classes] probabilities: (class, first frame,
/// probability) of each emitted character, and whether any value is
/// outside [-0.01, 1.01] (the model outputs logits, to be softmaxed).
/// One pass over the (large) output for both.
fn greedy_ctc(
    probs: &ndarray::ArrayView2<f32>,
    classes: usize,
) -> (Vec<(usize, usize, f32)>, bool) {
    // Vectorized: the row's maximum and range check in 8 lanes, then the
    // first class equal to that maximum, which is the one the strict `>`
    // scan below picks. A row outside the range (or with NaN) takes the
    // scan, which also reports it.
    let mut greedy = Vec::new();
    let mut prev = 0usize;
    for (t, row) in probs.outer_iter().enumerate() {
        let Some(row) = row.to_slice() else {
            return greedy_ctc_scan(probs, classes);
        };
        let (chunks, tail) = row.as_chunks::<8>();
        let (mut mx, mut ok) = ([f32::MIN; 8], [true; 8]);
        for ch in chunks {
            for l in 0..8 {
                mx[l] = if ch[l] > mx[l] { ch[l] } else { mx[l] };
                ok[l] &= ch[l] >= -0.01 && ch[l] <= 1.01;
            }
        }
        let mut best_p = mx
            .iter()
            .copied()
            .fold(f32::MIN, |a, b| if b > a { b } else { a });
        let mut fine = ok.iter().all(|&o| o);
        for &p in tail {
            best_p = if p > best_p { p } else { best_p };
            fine &= (-0.01..=1.01).contains(&p);
        }
        if !fine {
            return greedy_ctc_scan(probs, classes);
        }
        // Exact: `best_p` is one of the row's values.
        #[allow(clippy::float_cmp, reason = "best_p is copied from the row")]
        let best = row.iter().position(|&p| p == best_p).unwrap_or(0);
        if best != 0 && best != prev && best < classes {
            greedy.push((best, t, best_p));
        }
        prev = best;
    }
    (greedy, false)
}

/// `greedy_ctc` one class at a time; also tells whether any value lies outside [-0.01, 1.01].
fn greedy_ctc_scan(
    probs: &ndarray::ArrayView2<f32>,
    classes: usize,
) -> (Vec<(usize, usize, f32)>, bool) {
    let mut greedy = Vec::new();
    let mut prev = 0usize;
    let mut bad = false;
    let mut row_buf = Vec::new();
    for (t, row) in probs.outer_iter().enumerate() {
        let row = if let Some(s) = row.to_slice() {
            s
        } else {
            row_buf.clear();
            row_buf.extend(row.iter().copied());
            &row_buf[..]
        };
        let (mut best, mut best_p) = (0usize, f32::MIN);
        for (c, &p) in row.iter().enumerate() {
            if p > best_p {
                best = c;
                best_p = p;
            }
            bad |= !(-0.01..=1.01).contains(&p);
        }
        if best != 0 && best != prev && best < classes {
            greedy.push((best, t, best_p));
        }
        prev = best;
    }
    (greedy, bad)
}

/// One crop read: text, characters with their position along the line, mean confidence.
type Recognized = (String, Vec<(String, f32)>, f32);

pub struct PpOcr {
    det: Option<Model>,
    rec: Model,
    vocab: Vec<String>,
    lm: Option<lm::CtcLm>,
    cfg: PpOcrConfig,
}

impl PpOcr {
    pub fn new(cfg: &PpOcrConfig) -> Result<Self> {
        let runtime = locate(cfg.runtime.as_deref(), "runtime/chidoripop_onnxruntime.dll")?;
        let dir = locate(cfg.model_dir.as_deref(), "models/ppocr")?;
        let env = environment(&runtime)?;
        let det = Some(Model::load(env, &dir.join(&cfg.det_model), cfg)?);
        Self::with_det(cfg, det, env, &dir)
    }

    /// Only the recognizer, for boxes from another detector (`read_boxes`).
    pub fn new_rec_only(cfg: &PpOcrConfig) -> Result<Self> {
        let runtime = locate(cfg.runtime.as_deref(), "runtime/chidoripop_onnxruntime.dll")?;
        let dir = locate(cfg.model_dir.as_deref(), "models/ppocr")?;
        let env = environment(&runtime)?;
        Self::with_det(cfg, None, env, &dir)
    }

    fn with_det(
        cfg: &PpOcrConfig,
        det: Option<Model>,
        env: &ort::environment::Environment,
        dir: &Path,
    ) -> Result<Self> {
        let rec = Model::load(env, &dir.join(&cfg.rec_model), cfg)?;
        let dict = std::fs::read_to_string(dir.join(&cfg.dict))
            .with_context(|| format!("reading {}", cfg.dict))?;
        let mut vocab = vec![String::new()]; // 0 = CTC blank
        vocab.extend(dict.lines().map(|l| l.trim_end_matches('\r').to_string()));
        vocab.push(" ".into());
        let lm = if cfg.lm {
            match lm::CtcLm::load(&dir.join(&cfg.lm_model), &vocab) {
                Ok(lm) => Some(lm),
                Err(e) => {
                    tracing::warn!("PP-OCR LM off: {e:#}");
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            det,
            rec,
            vocab,
            lm,
            cfg: cfg.clone(),
        })
    }

    fn detect(&mut self, img: &BgraImage) -> Result<Vec<[[f32; 2]; 4]>> {
        // BGR order with ImageNet mean/std applied per channel index, as
        // the reference does on OpenCV's BGR array.
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        let (w, h) = (img.width as f32, img.height as f32);
        let limit = self.cfg.det_limit as f32;
        let mut ratio = if w.max(h) / w.min(h) > 2.0 {
            (0.75 * limit * limit / (w * h)).sqrt().min(1.0)
        } else {
            limit / w.max(h)
        };
        if self.cfg.det_no_upscale {
            ratio = ratio.min(1.0);
        }
        let rw = (((w * ratio / 32.0).round() as u32) * 32).max(32);
        let rh = (((h * ratio / 32.0).round() as u32) * 32).max(32);
        let resized = img.resize(rw, rh)?;
        let (rw_, rh_) = (rw as usize, rh as usize);
        // The same per-byte values, looked up instead of computed per pixel.
        let lut: [[f32; 256]; 3] =
            std::array::from_fn(|c| std::array::from_fn(|v| (v as f32 / 255.0 - MEAN[c]) / STD[c]));
        let mut input = Array4::<f32>::zeros((1, 3, rh_, rw_));
        {
            let plane = rw_ * rh_;
            let buf = input
                .as_slice_mut()
                .context("input tensor not contiguous")?;
            let (p0, rest) = buf.split_at_mut(plane);
            let (p1, p2) = rest.split_at_mut(plane);
            for (i, px) in resized.data.as_chunks::<4>().0.iter().enumerate() {
                p0[i] = lut[0][px[0] as usize];
                p1[i] = lut[1][px[1] as usize];
                p2[i] = lut[2][px[2] as usize];
            }
        }
        let pred = self
            .det
            .as_mut()
            .ok_or_else(|| anyhow!("no PP-OCR detector"))?
            .run(input, true)?;
        let shape = pred.shape().to_vec();
        let (ph, pw) = (shape[shape.len() - 2], shape[shape.len() - 1]);
        let map = pred
            .as_slice()
            .ok_or_else(|| anyhow!("non-contiguous det output"))?;
        let map = &map[..ph * pw];
        let boxes = db::boxes(
            map,
            pw,
            ph,
            self.cfg.det_thresh,
            self.cfg.box_thresh,
            self.cfg.unclip_ratio,
        );
        let (sx, sy) = (w / pw as f32, h / ph as f32);
        Ok(boxes
            .into_iter()
            .map(|b| b.map(|p| [(p[0] * sx).clamp(0.0, w), (p[1] * sy).clamp(0.0, h)]))
            .collect())
    }

    fn recognize_crops(&mut self, crops: &[(BgraImage, bool)]) -> Result<Vec<Recognized>> {
        const H: usize = 48;
        const WIDTH_BUCKETS: &[usize] = &[64, 96, 128, 176, 240, 320, 448, 640];
        const LM_SKIP_MIN_CONF: f32 = 0.98;

        if crops.is_empty() {
            return Ok(Vec::new());
        }

        // Preserve exact natural aspect ratio (`nat_w`) and right-pad with zeros
        // into a small geometric set of width buckets. Zero-padding within ~1.4x
        // avoids aspect-ratio distortion while slashing DirectML dynamic-shape
        // dispatches per capture.
        let target: Vec<(usize, usize)> = crops
            .iter()
            .map(|(c, _)| {
                if let Some(w) = self.rec.fixed_width {
                    return (w, w);
                }
                let nat = (H as f32 * c.width as f32 / c.height.max(1) as f32)
                    .round()
                    .clamp(16.0, 4800.0) as usize;
                let bucket = WIDTH_BUCKETS
                    .iter()
                    .copied()
                    .find(|&b| b >= nat)
                    .unwrap_or_else(|| nat.div_ceil(64) * 64);
                (nat, bucket)
            })
            .collect();
        let mut order: Vec<usize> = (0..crops.len()).collect();
        order.sort_by_key(|&i| target[i].1);
        let batch = self.cfg.rec_batch.max(1);
        let mut groups: Vec<&[usize]> = Vec::new();
        for same in order.chunk_by(|&a, &b| target[a].1 == target[b].1) {
            groups.extend(same.chunks(batch));
        }
        let mut results = vec![(String::new(), Vec::new(), 0.0f32); crops.len()];
        let chunks = groups.len();
        // (v / 255 - 0.5) / 0.5 for every byte value.
        let norm: [f32; 256] = std::array::from_fn(|v| (v as f32 / 255.0 - 0.5) / 0.5);
        let (vocab, lm) = (&self.vocab, self.lm.as_ref());
        for (n, chunk) in groups.into_iter().enumerate() {
            let Some(&first) = chunk.first() else {
                continue;
            };
            let wmax = target[first].1;
            let mut input = Array4::<f32>::zeros((chunk.len(), 3, H, wmax));
            for (b, &i) in chunk.iter().enumerate() {
                let w = target[i].0;
                let resized = crops[i].0.resize(w as u32, H as u32)?;
                let mut view = input.index_axis_mut(Axis(0), b);
                let planes = view.as_slice_mut().context("input tensor not contiguous")?;
                let (p0, rest) = planes.split_at_mut(H * wmax);
                let (p1, p2) = rest.split_at_mut(H * wmax);
                for y in 0..H {
                    let src = &resized.data[y * w * 4..][..w * 4];
                    let o = y * wmax;
                    for (x, px) in src.as_chunks::<4>().0.iter().enumerate() {
                        p0[o + x] = norm[px[0] as usize];
                        p1[o + x] = norm[px[1] as usize];
                        p2[o + x] = norm[px[2] as usize];
                    }
                }
            }
            let last = n + 1 == chunks;
            self.rec.run_with(input, last, |out| {
                let out = out.into_dimensionality::<ndarray::Ix3>()?; // [N, T, C]
                let t_len = out.shape()[1];
                let decode_one = |b: usize, i: usize| -> (usize, Recognized) {
                    let nat = target[i].0;
                    let frames = if nat == wmax {
                        t_len
                    } else {
                        (nat * t_len).div_ceil(wmax).clamp(1, t_len)
                    };
                    let raw = out.index_axis(Axis(0), b);
                    let raw = raw.slice(ndarray::s![..frames, ..]);
                    let soft;
                    let (probs, greedy) = if let (g, false) = greedy_ctc(&raw, vocab.len()) {
                        (raw, g)
                    } else {
                        soft = softmax(&raw);
                        (soft.view(), greedy_ctc(&soft.view(), vocab.len()).0)
                    };
                    let conf: f32 = greedy.iter().map(|g| g.2).sum();
                    let min_conf: f32 = greedy.iter().map(|g| g.2).fold(1.0f32, f32::min);
                    let n = greedy.len().max(1) as f32;
                    let pos = |t: usize| {
                        let x_in = (t as f32 + 0.5) * wmax as f32 / t_len as f32;
                        x_in / nat as f32 * crops[i].0.width as f32
                    };
                    let rescored = if min_conf >= LM_SKIP_MIN_CONF {
                        None
                    } else {
                        lm.and_then(|lm| {
                            let g: Vec<(usize, usize)> =
                                greedy.iter().map(|g| (g.0, g.1)).collect();
                            lm.rescore(&probs, &g)
                        })
                    };
                    let chars: Vec<(String, f32)> = match rescored {
                        Some(v) => v
                            .into_iter()
                            .map(|(c, t)| (c.to_string(), pos(t)))
                            .collect(),
                        None => greedy
                            .iter()
                            .map(|&(c, t, _)| (vocab[c].clone(), pos(t)))
                            .collect(),
                    };
                    let text: String = chars.iter().map(|c| c.0.as_str()).collect();
                    (i, (text, chars, conf / n))
                };

                if chunk.len() < 4 {
                    for (b, &i) in chunk.iter().enumerate() {
                        let (idx, rec) = decode_one(b, i);
                        results[idx] = rec;
                    }
                } else {
                    let threads = std::thread::available_parallelism()
                        .map_or(4, std::num::NonZero::get)
                        .min(8)
                        .min(chunk.len());
                    let per_thread = chunk.len().div_ceil(threads);
                    let decoded: Vec<Vec<(usize, Recognized)>> = std::thread::scope(|s| {
                        let handles: Vec<_> = (0..threads)
                            .filter_map(|tid| {
                                let start = tid * per_thread;
                                let end = (start + per_thread).min(chunk.len());
                                if start >= end {
                                    return None;
                                }
                                Some(s.spawn(move || {
                                    (start..end)
                                        .map(|b| decode_one(b, chunk[b]))
                                        .collect::<Vec<_>>()
                                }))
                            })
                            .collect();
                        handles.into_iter().filter_map(|h| h.join().ok()).collect()
                    });
                    for part in decoded {
                        for (idx, rec) in part {
                            results[idx] = rec;
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(results)
    }
}

impl OcrEngine for PpOcr {
    fn name(&self) -> &'static str {
        "ppocr"
    }

    fn recognize(&mut self, img: &BgraImage) -> Result<OcrResult> {
        if img.width < 4 || img.height < 4 {
            bail!("image too small");
        }
        let mut boxes = self.detect(img)?;
        split_merged_vertical_columns(img, &mut boxes);
        expand_clipped_vertical_ends(img, &mut boxes, self.cfg.vertical_ratio);
        self.read_boxes(img, &boxes)
    }

    fn has_text_in_roi(&mut self, img: &BgraImage, roi: Rect) -> Result<Option<bool>> {
        if img.width < 4 || img.height < 4 || roi.w <= 0.0 || roi.h <= 0.0 {
            return Ok(Some(false));
        }
        // Run the already-warmed full-frame DB detector (skips rec, TTA, and LM
        // without triggering new WebGPU shader compilations per ROI shape).
        let boxes = self.detect(img)?;
        let pad = 24.0f32;
        let (rx0, ry0) = (roi.x - pad, roi.y - pad);
        let (rx1, ry1) = (roi.x + roi.w + pad, roi.y + roi.h + pad);
        let found = boxes.iter().any(|&q| {
            let b = Quad(q).bounds();
            b.x < rx1 && b.x + b.w > rx0 && b.y < ry1 && b.y + b.h > ry0
        });
        Ok(Some(found))
    }
}

impl PpOcr {
    /// Recognizes the given line boxes (image pixels).
    pub fn read_boxes(&mut self, img: &BgraImage, boxes: &[[[f32; 2]; 4]]) -> Result<OcrResult> {
        self.read_boxes_as(img, boxes, None)
    }

    /// `read_boxes` with each box's orientation given by its detector
    /// instead of guessed from its aspect ratio.
    pub(crate) fn read_boxes_as(
        &mut self,
        img: &BgraImage,
        boxes: &[[[f32; 2]; 4]],
        vert: Option<&[bool]>,
    ) -> Result<OcrResult> {
        let mut slots = Vec::with_capacity(boxes.len());
        let mut crops = Vec::with_capacity(boxes.len());
        for (i, b) in boxes.iter().enumerate() {
            let r = Quad(*b).bounds();
            let (x, y) = (r.x.floor() as i32, r.y.floor() as i32);
            let (w, h) = (
                (r.right().ceil() as i32 - x).max(1) as u32,
                (r.bottom().ceil() as i32 - y).max(1) as u32,
            );
            let crop = img.warp_quad(*b).unwrap_or_else(|| img.crop(x, y, w, h));
            if crop.width < 2 || crop.height < 2 {
                continue;
            }
            let rect = Rect::new(x as f32, y as f32, w as f32, h as f32);
            let vertical = vert.map_or(
                crop.height as f32 > crop.width as f32 * self.cfg.vertical_ratio,
                |v| v[i],
            );
            if vertical {
                let ink_v = measure_ink_thickness(&crop, true);
                let primary = crops.len();
                crops.push((crop.rotate_ccw(), true));
                slots.push((rect, *b, true, primary, None, false, ink_v, None));
            } else if vert.is_none() && crop.height > crop.width {
                // Taller than wide, but below `vertical_ratio` (e.g. a 2-char
                // vertical bubble `少し` widened by absorbed furigana `すこ`):
                // recognize both orientations in the same batch and keep the
                // stronger reading.
                let ink_h = measure_ink_thickness(&crop, false);
                let ink_v = measure_ink_thickness(&crop, true);
                let rotated = crop.rotate_ccw();
                let primary = crops.len();
                crops.push((crop, false));
                let alt = crops.len();
                crops.push((rotated, true));
                slots.push((rect, *b, false, primary, Some(alt), false, ink_h, ink_v));
            } else {
                let ink_h = measure_ink_thickness(&crop, false);
                let primary = crops.len();
                let right_ruby_split = if vert.is_none() {
                    detect_right_ruby_split(&crop)
                } else {
                    None
                };
                let (alt_vertical, ink_alt) = if let Some(split_x) = right_ruby_split {
                    let trimmed = crop.crop(0, 0, split_x, crop.height);
                    let ink_v = measure_ink_thickness(&trimmed, true);
                    crops.push((crop, false));
                    let alt = crops.len();
                    crops.push((trimmed.rotate_ccw(), true));
                    (Some(alt), ink_v)
                } else {
                    crops.push((crop, false));
                    (None, None)
                };
                slots.push((
                    rect,
                    *b,
                    false,
                    primary,
                    alt_vertical,
                    right_ruby_split.is_some(),
                    ink_h,
                    ink_alt,
                ));
            }
        }
        let mut texts = self.recognize_crops(&crops)?;
        self.refine_low_confidence_crops(&crops, &mut texts)?;
        let mut out = OcrResult {
            width: img.width,
            height: img.height,
            lines: Vec::new(),
        };
        for (
            rect,
            quad,
            slot_vert,
            primary,
            alt_vertical,
            right_ruby_split,
            ink_primary,
            ink_alt,
        ) in slots
        {
            let (vertical, ink_thickness, (text, chars, conf)) = if let Some(alt_idx) = alt_vertical
            {
                let use_vert = if right_ruby_split {
                    prefer_vertical_single_kanji_with_ruby(
                        &texts[primary].0,
                        texts[primary].2,
                        &texts[alt_idx].0,
                        texts[alt_idx].2,
                    )
                } else {
                    prefer_vertical_candidate(
                        &texts[primary].0,
                        texts[primary].2,
                        &texts[alt_idx].0,
                        texts[alt_idx].2,
                    )
                };
                if use_vert {
                    (true, ink_alt, std::mem::take(&mut texts[alt_idx]))
                } else {
                    (false, ink_primary, std::mem::take(&mut texts[primary]))
                }
            } else {
                (slot_vert, ink_primary, std::mem::take(&mut texts[primary]))
            };
            if text.trim().is_empty() {
                continue;
            }
            let mut line = Line::new(text, Quad(quad));
            line.vertical = vertical;
            line.confidence = Some(conf);
            line.ink_thickness = ink_thickness;
            line.char_pitch = median_char_pitch(&chars, vertical);
            line.glyphs = place_glyphs(rect, vertical, &chars);
            out.lines.push(line);
        }
        Ok(out)
    }

    /// Confidence-gated TTA: re-batches a capped set of low-confidence crops
    /// (`conf < 0.78`) with percentile contrast stretch + 4 px background end
    /// padding in one batched `rec` call.
    fn refine_low_confidence_crops(
        &mut self,
        crops: &[(BgraImage, bool)],
        texts: &mut [Recognized],
    ) -> Result<()> {
        const TTA_CONF_CEIL: f32 = 0.78;
        const TTA_PAD_X: u32 = 4;
        const MAX_TTA_CROPS: usize = 16;

        let mut candidates: Vec<(usize, f32)> = crops
            .iter()
            .zip(texts.iter())
            .enumerate()
            .filter_map(|(idx, ((crop, _), (_, _, conf)))| {
                (*conf < TTA_CONF_CEIL && crop.width >= 12 && crop.height >= 12)
                    .then_some((idx, *conf))
            })
            .collect();
        if candidates.is_empty() {
            return Ok(());
        }
        // On busy full-screen captures without a region filter, prioritize
        // near-threshold real text over ultra-low-confidence background art.
        if candidates.len() > MAX_TTA_CROPS {
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
            candidates.truncate(MAX_TTA_CROPS);
            candidates.sort_unstable_by_key(|&(idx, _)| idx);
        }
        let mut targets = Vec::with_capacity(candidates.len());
        let mut variants = Vec::with_capacity(candidates.len());
        for (idx, _) in candidates {
            let (crop, vert) = &crops[idx];
            targets.push(idx);
            variants.push((crop.contrast_stretch().pad_ends(TTA_PAD_X), *vert));
        }
        let refined = self.recognize_crops(&variants)?;
        for (orig_idx, (mut text, mut chars, conf)) in targets.into_iter().zip(refined) {
            if text.trim().is_empty() {
                continue;
            }
            let (orig_text, _, orig_conf) = &texts[orig_idx];
            let g_new = glyph_count(&text);
            let g_old = glyph_count(orig_text);
            let better = (orig_text.trim().is_empty() && conf >= 0.70)
                || (conf > *orig_conf + 0.05 && g_new >= g_old)
                || (g_new > g_old && conf >= *orig_conf && conf >= 0.80);
            if better {
                for (_, cx) in &mut chars {
                    *cx = (*cx - TTA_PAD_X as f32).max(0.0);
                }
                texts[orig_idx] = (std::mem::take(&mut text), chars, conf);
            }
        }
        Ok(())
    }
}

/// Detects a 1-kanji vertical box widened past `w >= h` by absorbed
/// right-side vertical furigana (e.g. `私` + `わたし`, `実` + `みのり`,
/// `誰` + `だれ`), returning the X coordinate of the white gutter separating
/// the square main kanji on the left from the narrow ruby band on the right.
fn detect_right_ruby_split(crop: &BgraImage) -> Option<u32> {
    let (w, h) = (crop.width as usize, crop.height as usize);
    if w < 20 || h < 16 || w < h || (w as f32) > (h as f32) * 1.9 {
        return None;
    }

    let stride = w * 4;
    let luma_at = |x: usize, y: usize| -> u8 {
        let p = y * stride + x * 4;
        let b = u32::from(crop.data[p]);
        let g = u32::from(crop.data[p + 1]);
        let r = u32::from(crop.data[p + 2]);
        ((77 * r + 150 * g + 29 * b) >> 8) as u8
    };

    let mut hist = [0u32; 256];
    let mut border_hist = [0u32; 256];
    let mut total = 0u32;
    let mut border_total = 0u32;
    for y in 0..h {
        let on_y = y == 0 || y + 1 == h;
        for x in 0..w {
            let l = luma_at(x, y);
            hist[l as usize] += 1;
            total += 1;
            if on_y || x == 0 || x + 1 == w {
                border_hist[l as usize] += 1;
                border_total += 1;
            }
        }
    }
    if total == 0 || border_total == 0 {
        return None;
    }
    let pct = |counts: &[u32; 256], n: u32, p: u32| -> u8 {
        let target = (u64::from(n) * u64::from(p) / 100).max(1);
        let mut acc = 0u64;
        for (v, &c) in counts.iter().enumerate() {
            acc += u64::from(c);
            if acc >= target {
                return v as u8;
            }
        }
        255
    };
    let bg = pct(&border_hist, border_total, 50);
    let clean_border = if bg >= 210 {
        border_hist[bg.saturating_sub(35) as usize..=255]
            .iter()
            .sum::<u32>()
            * 100
            >= border_total * 75
    } else if bg <= 45 {
        border_hist[0..=bg.saturating_add(35) as usize]
            .iter()
            .sum::<u32>()
            * 100
            >= border_total * 75
    } else {
        false
    };
    if !clean_border {
        return None;
    }
    let p10 = pct(&hist, total, 10);
    let p90 = pct(&hist, total, 90);
    let (light_bg, thresh) = if bg >= 210 && bg.saturating_sub(p10) >= 60 {
        let delta = ((u32::from(bg - p10) * 45) / 100).max(40) as u8;
        (true, bg.saturating_sub(delta))
    } else if bg <= 45 && p90.saturating_sub(bg) >= 60 {
        let delta = ((u32::from(p90 - bg) * 45) / 100).max(40) as u8;
        (false, bg.saturating_add(delta))
    } else {
        return None;
    };

    let mut proj = vec![0u32; w];
    let mut col_ymin = vec![usize::MAX; w];
    let mut col_ymax = vec![0usize; w];
    for y in 0..h {
        for x in 0..w {
            let l = luma_at(x, y);
            let is_ink = if light_bg { l < thresh } else { l > thresh };
            if is_ink {
                proj[x] += 1;
                col_ymin[x] = col_ymin[x].min(y);
                col_ymax[x] = col_ymax[x].max(y);
            }
        }
    }
    let peak = proj.iter().copied().max().unwrap_or(0);
    if peak < 6 {
        return None;
    }
    let active_min = (peak / 12).max(2);
    let valley_max = (peak / 15).max(1);

    let ink_x0 = proj.iter().position(|&c| c >= active_min)?;
    let ink_x1 = proj.iter().rposition(|&c| c >= active_min)?;
    let ink_span = ink_x1.saturating_sub(ink_x0) + 1;
    if ink_span < 16 {
        return None;
    }

    let scan_lo = ink_x0 + (ink_span * 45) / 100;
    let scan_hi = ink_x0 + (ink_span * 85) / 100;
    let band_stats = |range: std::ops::Range<usize>| -> Option<(f32, f32, u32)> {
        let (mut s, mut e, mut ymin, mut ymax, mut mass) =
            (usize::MAX, 0usize, usize::MAX, 0usize, 0u32);
        for c in range {
            if proj[c] >= active_min {
                s = s.min(c);
                e = e.max(c);
                ymin = ymin.min(col_ymin[c]);
                ymax = ymax.max(col_ymax[c]);
                mass += proj[c];
            }
        }
        if s > e || ymin > ymax {
            return None;
        }
        Some(((e - s + 1) as f32, (ymax - ymin + 1) as f32, mass))
    };

    let mut best_split: Option<(u32, usize)> = None;
    let mut x = scan_lo;
    while x <= scan_hi && x < w {
        if proj[x] <= valley_max {
            let vs = x;
            let mut min_v = proj[x];
            while x <= scan_hi && x < w && proj[x] <= valley_max {
                min_v = min_v.min(proj[x]);
                x += 1;
            }
            let ve = x - 1;
            let mid = (vs + ve).div_ceil(2);
            if let (Some((bw, bh, bmass)), Some((rw, rh, rmass))) =
                (band_stats(ink_x0..vs), band_stats((ve + 1)..(ink_x1 + 1)))
                && bw >= 10.0
                && bh >= 10.0
                && bw >= 0.75 * bh
                && bw <= 1.35 * bh
                && rw >= 3.0
                && rw <= 0.58 * bw
                && rh >= 0.55 * bh
                && rmass * 100 <= bmass * 48
                && (best_split.is_none_or(|(bmin, _)| min_v < bmin))
            {
                best_split = Some((min_v, mid));
            }
        } else {
            x += 1;
        }
    }

    best_split.map(|(_, mid)| mid as u32)
}

/// Decides whether a trimmed single-kanji vertical reading beats the full
/// horizontal reading when `detect_right_ruby_split` found a narrow tall ruby
/// band on the right of a square kanji (e.g. `私` + `わたし` misread as `私を`/`私に`).
fn prefer_vertical_single_kanji_with_ruby(
    horiz_text: &str,
    horiz_conf: f32,
    vert_text: &str,
    vert_conf: f32,
) -> bool {
    if glyph_count(vert_text) != 1 || !has_kanji(vert_text) || vert_conf < 0.85 {
        return false;
    }
    if glyph_count(horiz_text) < 2 {
        return false;
    }
    if let Some(rest) = horiz_text.strip_prefix(vert_text) {
        let is_narrow_valid_suffix = rest.chars().filter(|c| !c.is_whitespace()).any(|c| {
            c.is_ascii()
                || matches!(
                    c,
                    '!' | '！'
                        | '?'
                        | '？'
                        | '…'
                        | '。'
                        | '、'
                        | '・'
                        | '」'
                        | '』'
                        | ')'
                        | '）'
                        | 'ー'
                        | '―'
                        | '~'
                        | '〜'
                )
        });
        if !is_narrow_valid_suffix {
            return true;
        }
    }
    vert_conf >= 0.92 && horiz_conf < 0.78
}

fn split_merged_vertical_columns(img: &BgraImage, boxes: &mut Vec<[[f32; 2]; 4]>) {
    if boxes.is_empty() || img.width < 16 || img.height < 16 {
        return;
    }
    let mut out = Vec::with_capacity(boxes.len());
    for &b in boxes.iter() {
        let q = Quad(b);
        if q.axes().0[1].abs() >= 0.04 {
            out.push(b);
            continue;
        }
        let r = q.bounds();
        if let Some(split_x) = find_merged_column_split(img, r) {
            out.push(Quad::from_rect(Rect::from_ltrb(r.x, r.y, split_x, r.bottom())).0);
            out.push(Quad::from_rect(Rect::from_ltrb(split_x, r.y, r.right(), r.bottom())).0);
        } else {
            out.push(b);
        }
    }
    *boxes = out;
}

fn find_merged_column_split(img: &BgraImage, r: Rect) -> Option<f32> {
    if !(48.0..=160.0).contains(&r.w) || r.h < 80.0 || r.h < r.w * 1.15 {
        return None;
    }
    let x0 = (r.x.floor() as i32).clamp(0, img.width as i32 - 1) as usize;
    let y0 = (r.y.floor() as i32).clamp(0, img.height as i32 - 1) as usize;
    let x1 = (r.right().ceil() as i32).clamp(0, img.width as i32) as usize;
    let y1 = (r.bottom().ceil() as i32).clamp(0, img.height as i32) as usize;
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    if w < 44 || h < 70 {
        return None;
    }
    let stride = img.stride();
    let luma_at = |x: usize, y: usize| -> u8 {
        let p = y * stride + x * 4;
        let b = u32::from(img.data[p]);
        let g = u32::from(img.data[p + 1]);
        let r_ch = u32::from(img.data[p + 2]);
        ((77 * r_ch + 150 * g + 29 * b) >> 8) as u8
    };
    let mut hist = [0u32; 256];
    let mut border_hist = [0u32; 256];
    let mut total = 0u32;
    let mut border_total = 0u32;
    for y in y0..y1 {
        let on_y = y == y0 || y + 1 == y1;
        for x in x0..x1 {
            let l = luma_at(x, y);
            hist[l as usize] += 1;
            total += 1;
            if on_y || x == x0 || x + 1 == x1 {
                border_hist[l as usize] += 1;
                border_total += 1;
            }
        }
    }
    if total == 0 || border_total == 0 {
        return None;
    }
    let pct = |counts: &[u32; 256], n: u32, p: u32| -> u8 {
        let target = (u64::from(n) * u64::from(p) / 100).max(1);
        let mut acc = 0u64;
        for (v, &c) in counts.iter().enumerate() {
            acc += u64::from(c);
            if acc >= target {
                return v as u8;
            }
        }
        255
    };
    let bg = pct(&border_hist, border_total, 50);
    let clean_border = if bg >= 210 {
        border_hist[bg.saturating_sub(35) as usize..=255]
            .iter()
            .sum::<u32>()
            * 100
            >= border_total * 75
    } else if bg <= 45 {
        border_hist[0..=bg.saturating_add(35) as usize]
            .iter()
            .sum::<u32>()
            * 100
            >= border_total * 75
    } else {
        false
    };
    if !clean_border {
        return None;
    }
    let p10 = pct(&hist, total, 10);
    let p90 = pct(&hist, total, 90);
    let (light_bg, thresh) = if bg >= 210 && bg.saturating_sub(p10) >= 60 {
        (
            true,
            bg.saturating_sub(((u32::from(bg - p10) * 45) / 100).max(40) as u8),
        )
    } else if bg <= 45 && p90.saturating_sub(bg) >= 60 {
        (
            false,
            bg.saturating_add(((u32::from(p90 - bg) * 45) / 100).max(40) as u8),
        )
    } else {
        return None;
    };

    let mut proj = vec![0u32; w];
    let mut col_ymin = vec![usize::MAX; w];
    let mut col_ymax = vec![0usize; w];
    for y in y0..y1 {
        let ly = y - y0;
        for x in 0..w {
            let l = luma_at(x0 + x, y);
            let is_ink = if light_bg { l < thresh } else { l > thresh };
            if is_ink {
                proj[x] += 1;
                col_ymin[x] = col_ymin[x].min(ly);
                col_ymax[x] = col_ymax[x].max(ly);
            }
        }
    }
    let peak = proj.iter().copied().max().unwrap_or(0);
    if peak < 10 {
        return None;
    }
    let valley_max = (peak / 20).max(1);
    let active_min = (peak / 12).max(2);

    let scan_lo = w / 4;
    let scan_hi = (w * 3) / 4;
    let mut best_valley: Option<(usize, usize)> = None;
    let mut x = scan_lo;
    while x < scan_hi {
        if proj[x] <= valley_max {
            let vs = x;
            while x < scan_hi && proj[x] <= valley_max {
                x += 1;
            }
            let ve = x - 1;
            if ve > vs && best_valley.is_none_or(|(bs, be)| (ve - vs) > (be - bs)) {
                best_valley = Some((vs, ve));
            }
        } else {
            x += 1;
        }
    }
    let (vs, ve) = best_valley?;

    let band_stats = |range: std::ops::Range<usize>| -> Option<(f32, f32, u32)> {
        let (mut s, mut e, mut ymin, mut ymax, mut mass) =
            (usize::MAX, 0usize, usize::MAX, 0usize, 0u32);
        for c in range {
            if proj[c] >= active_min {
                s = s.min(c);
                e = e.max(c);
                ymin = ymin.min(col_ymin[c]);
                ymax = ymax.max(col_ymax[c]);
                mass += proj[c];
            }
        }
        if s > e || ymin > ymax {
            return None;
        }
        Some(((e - s + 1) as f32, (ymax - ymin + 1) as f32, mass))
    };

    let (lw, lh, lmass) = band_stats(0..vs)?;
    let (rw, rh, rmass) = band_stats((ve + 1)..w)?;
    if lw < 14.0 || rw < 14.0 {
        return None;
    }
    if lw.min(rw) < 0.72 * lw.max(rw) {
        return None;
    }
    if lmass.min(rmass) * 100 < lmass.max(rmass) * 45 {
        return None;
    }
    if lh < 1.8 * lw || rh < 1.8 * rw {
        return None;
    }
    Some(x0 as f32 + f32::midpoint(vs as f32, (ve + 1) as f32))
}

fn detect_bubble_ink_polarity(img: &BgraImage, r: Rect) -> Option<(bool, u8)> {
    let x0 = (r.x.floor() as i32).clamp(0, img.width as i32 - 1) as u32;
    let x1 = (r.right().ceil() as i32).clamp(0, img.width as i32 - 1) as u32;
    let y0 = (r.y.floor() as i32).clamp(0, img.height as i32 - 1) as u32;
    let y1 = (r.bottom().ceil() as i32).clamp(0, img.height as i32 - 1) as u32;
    let (mut light, mut dark, mut total) = (0u32, 0u32, 0u32);
    let stride = img.width as usize * 4;
    let mut y = y0;
    while y <= y1 {
        let row = y as usize * stride;
        let mut x = x0;
        while x <= x1 {
            let p = row + x as usize * 4;
            let b = u32::from(img.data[p]);
            let g = u32::from(img.data[p + 1]);
            let r_ch = u32::from(img.data[p + 2]);
            let luma = (77 * r_ch + 150 * g + 29 * b) >> 8;
            if luma >= 210 {
                light += 1;
            } else if luma <= 45 {
                dark += 1;
            }
            total += 1;
            x += 3;
        }
        y += 3;
    }
    if total == 0 {
        return None;
    }
    if light * 100 >= total * 45 {
        Some((true, 150))
    } else if dark * 100 >= total * 45 {
        Some((false, 105))
    } else {
        None
    }
}

fn scan_vertical_end(
    img: &BgraImage,
    r: Rect,
    light_bg: bool,
    thresh: u8,
    scan_up: bool,
    limit: f32,
) -> Option<f32> {
    let img_w = img.width as i32;
    let img_h = img.height as i32;
    let stride = img.width as usize * 4;

    if scan_up && r.y - limit < 4.0 {
        return None;
    }
    if !scan_up && limit - r.bottom() < 4.0 {
        return None;
    }

    let cx0 = (r.x + 0.15 * r.w).floor().clamp(0.0, (img_w - 1) as f32) as i32;
    let cx1 = (r.right() - 0.15 * r.w)
        .ceil()
        .clamp(0.0, (img_w - 1) as f32) as i32;
    if cx1 <= cx0 {
        return None;
    }

    let allow_x0 = (r.x - 0.20 * r.w).floor().max(0.0) as i32;
    let allow_x1 = (r.right() + 0.20 * r.w).ceil().min((img_w - 1) as f32) as i32;
    let (allow_y0, allow_y1) = if scan_up {
        (
            (limit - 0.35 * r.w).floor().max(0.0) as i32,
            (r.y + 0.25 * r.w).ceil().min((img_h - 1) as f32) as i32,
        )
    } else {
        (
            (r.bottom() - 0.25 * r.w).floor().max(0.0) as i32,
            (limit + 0.35 * r.w).ceil().min((img_h - 1) as f32) as i32,
        )
    };
    let grid_x0 = (allow_x0 - 1).max(0);
    let grid_x1 = (allow_x1 + 1).min(img_w - 1);
    let grid_y0 = (allow_y0 - 1).max(0);
    let grid_y1 = (allow_y1 + 1).min(img_h - 1);
    let gw = (grid_x1 - grid_x0 + 1) as usize;
    let gh = (grid_y1 - grid_y0 + 1) as usize;
    if gw == 0 || gh == 0 {
        return None;
    }

    let pixel_is_ink = |x: i32, y: i32| -> bool {
        let p = y as usize * stride + x as usize * 4;
        let b = u32::from(img.data[p]);
        let g = u32::from(img.data[p + 1]);
        let r_ch = u32::from(img.data[p + 2]);
        let luma = ((77 * r_ch + 150 * g + 29 * b) >> 8) as u8;
        if light_bg {
            luma < thresh
        } else {
            luma > thresh
        }
    };

    let mut visited = vec![false; gw * gh];
    let mut queue = std::collections::VecDeque::new();
    let max_gap = (0.80 * r.w).ceil() as i32;
    let min_cc_w = 0.35 * r.w;
    let max_cc_h = 1.0 * r.w;

    let (mut cur_edge, mut new_edge, y_limit, step) = if scan_up {
        let start = (r.y.ceil() as i32).min(img_h - 1);
        (start, start, limit.floor().max(0.0) as i32, -1i32)
    } else {
        let start = (r.bottom().floor() as i32).max(0);
        (
            start,
            start,
            limit.ceil().min((img_h - 1) as f32) as i32,
            1i32,
        )
    };

    let mut y = cur_edge + step;
    'scan: while if scan_up { y >= y_limit } else { y <= y_limit } {
        let dist = if scan_up { cur_edge - y } else { y - cur_edge };
        if dist > max_gap {
            break;
        }
        for x in cx0..=cx1 {
            let idx = (y - grid_y0) as usize * gw + (x - grid_x0) as usize;
            if visited[idx] || !pixel_is_ink(x, y) {
                continue;
            }
            visited[idx] = true;
            queue.clear();
            queue.push_back((x, y));
            let (mut bx0, mut by0, mut bx1, mut by1) = (x, y, x, y);
            let mut escaped_h = false;
            let mut escaped_v = false;
            while let Some((px, py)) = queue.pop_front() {
                if px < allow_x0 || px > allow_x1 {
                    escaped_h = true;
                }
                if py < allow_y0 || py > allow_y1 {
                    escaped_v = true;
                }
                bx0 = bx0.min(px);
                by0 = by0.min(py);
                bx1 = bx1.max(px);
                by1 = by1.max(py);
                for dy in -1..=1 {
                    let ny = py + dy;
                    if ny < grid_y0 || ny > grid_y1 {
                        continue;
                    }
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = px + dx;
                        if nx < grid_x0 || nx > grid_x1 {
                            continue;
                        }
                        let nidx = (ny - grid_y0) as usize * gw + (nx - grid_x0) as usize;
                        if !visited[nidx] && pixel_is_ink(nx, ny) {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
            if escaped_h {
                break 'scan;
            }
            if escaped_v {
                continue;
            }
            let cc_w = (bx1 - bx0 + 1) as f32;
            let cc_h = (by1 - by0 + 1) as f32;
            if cc_w >= min_cc_w && cc_h <= max_cc_h {
                if scan_up {
                    new_edge = new_edge.min(by0);
                    cur_edge = cur_edge.min(by0);
                } else {
                    new_edge = new_edge.max(by1);
                    cur_edge = cur_edge.max(by1);
                }
            }
        }
        y += step;
    }

    let pad = (0.20 * r.w).clamp(4.0, 8.0);
    if scan_up && new_edge < r.y.floor() as i32 {
        let final_top = (new_edge as f32 - pad).max(limit);
        (final_top < r.y).then_some(final_top)
    } else if !scan_up && new_edge > r.bottom().ceil() as i32 {
        let final_bot = (new_edge as f32 + pad).min(limit);
        (final_bot > r.bottom()).then_some(final_bot)
    } else {
        None
    }
}

/// Expands the top and bottom edges of vertical line boxes when DB clips off a
/// thin isolated end glyph (typically `一`, `二`, `」`) while rejecting bubble
/// outlines, panel borders, and adjacent furigana via bounded 8-CC tracing.
fn expand_clipped_vertical_ends(img: &BgraImage, boxes: &mut [[[f32; 2]; 4]], vratio: f32) {
    if boxes.is_empty() || img.width < 8 || img.height < 8 {
        return;
    }
    let rects: Vec<Rect> = boxes.iter().map(|&b| Quad(b).bounds()).collect();
    let img_h = img.height as f32;

    for i in 0..boxes.len() {
        if Quad(boxes[i]).axes().0[1].abs() >= 0.04 {
            continue;
        }
        let r = rects[i];
        if r.h <= r.w * vratio || !(14.0..=100.0).contains(&r.w) {
            continue;
        }
        let Some((light_bg, thresh)) = detect_bubble_ink_polarity(img, r) else {
            continue;
        };
        let mut max_top = (r.y - 1.25 * r.w).max(0.0);
        let mut max_bot = (r.bottom() + 1.15 * r.w).min(img_h);
        for (j, other) in rects.iter().enumerate() {
            if j == i {
                continue;
            }
            if other.overlap_x(&r) > 0.25 * r.w.min(other.w) {
                if other.y < r.y && other.bottom() > r.y {
                    max_top = r.y;
                } else if other.bottom() <= r.y + 4.0 {
                    max_top = max_top.max(other.bottom() + 1.0);
                }
                if other.bottom() > r.bottom() && other.y < r.bottom() {
                    max_bot = r.bottom();
                } else if other.y >= r.bottom() - 4.0 {
                    max_bot = max_bot.min(other.y - 1.0);
                }
            }
        }
        let new_top = scan_vertical_end(img, r, light_bg, thresh, true, max_top).unwrap_or(r.y);
        let new_bot =
            scan_vertical_end(img, r, light_bg, thresh, false, max_bot).unwrap_or(r.bottom());
        if new_top < r.y || new_bot > r.bottom() {
            boxes[i] = Quad::from_rect(Rect::from_ltrb(r.x, new_top, r.right(), new_bot)).0;
        }
    }
}

/// Measures the true cross-axis glyph ink thickness (in pixels) of a text crop,
/// stripping DB detector box padding and any weaker absorbed furigana band on
/// the ruby side (right for vertical, top for horizontal).
fn measure_ink_thickness(crop: &BgraImage, vertical: bool) -> Option<f32> {
    let (w, h) = (crop.width as usize, crop.height as usize);
    let (cross_len, main_len) = if vertical { (w, h) } else { (h, w) };
    if cross_len < 4 || main_len < 4 {
        return None;
    }

    let stride = w * 4;
    let luma_at = |x: usize, y: usize| -> u8 {
        let p = y * stride + x * 4;
        let b = u32::from(crop.data[p]);
        let g = u32::from(crop.data[p + 1]);
        let r = u32::from(crop.data[p + 2]);
        ((77 * r + 150 * g + 29 * b) >> 8) as u8
    };

    let mut hist = [0u32; 256];
    let mut border_hist = [0u32; 256];
    let mut total = 0u32;
    let mut border_total = 0u32;
    for y in 0..h {
        let on_y_border = y == 0 || y + 1 == h;
        for x in 0..w {
            let l = luma_at(x, y);
            hist[l as usize] += 1;
            total += 1;
            if on_y_border || x == 0 || x + 1 == w {
                border_hist[l as usize] += 1;
                border_total += 1;
            }
        }
    }
    if total == 0 || border_total == 0 {
        return None;
    }

    let percentile = |counts: &[u32; 256], n: u32, pct: u32| -> u8 {
        let target = (u64::from(n) * u64::from(pct) / 100).max(1);
        let mut acc = 0u64;
        for (v, &c) in counts.iter().enumerate() {
            acc += u64::from(c);
            if acc >= target {
                return v as u8;
            }
        }
        255
    };

    let bg = percentile(&border_hist, border_total, 50);
    let clean_border = if bg >= 210 {
        let lo = bg.saturating_sub(35) as usize;
        border_hist[lo..=255].iter().sum::<u32>() * 100 >= border_total * 75
    } else if bg <= 45 {
        let hi = bg.saturating_add(35) as usize;
        border_hist[0..=hi].iter().sum::<u32>() * 100 >= border_total * 75
    } else {
        false
    };
    if !clean_border {
        return None;
    }

    let p10 = percentile(&hist, total, 10);
    let p90 = percentile(&hist, total, 90);
    let (light_bg, thresh) = if bg >= 210 && bg.saturating_sub(p10) >= 60 {
        let delta = ((u32::from(bg - p10) * 45) / 100).max(40) as u8;
        (true, bg.saturating_sub(delta))
    } else if bg <= 45 && p90.saturating_sub(bg) >= 60 {
        let delta = ((u32::from(p90 - bg) * 45) / 100).max(40) as u8;
        (false, bg.saturating_add(delta))
    } else {
        return None;
    };

    let mut proj = vec![0u32; cross_len];
    if vertical {
        for y in 0..h {
            for (x, slot) in proj.iter_mut().enumerate() {
                let l = luma_at(x, y);
                let is_ink = if light_bg { l < thresh } else { l > thresh };
                if is_ink {
                    *slot += 1;
                }
            }
        }
    } else {
        for (y, slot) in proj.iter_mut().enumerate() {
            for x in 0..w {
                let l = luma_at(x, y);
                let is_ink = if light_bg { l < thresh } else { l > thresh };
                if is_ink {
                    *slot += 1;
                }
            }
        }
    }

    let peak = proj.iter().copied().max().unwrap_or(0);
    if peak < 2 {
        return None;
    }
    let min_col = (peak / 12).max(2);

    let mut runs: Vec<(usize, usize, u32)> = Vec::new();
    let mut c = 0usize;
    while c < cross_len {
        if proj[c] < min_col {
            c += 1;
            continue;
        }
        let start = c;
        let mut mass = 0u32;
        while c < cross_len && proj[c] >= min_col {
            mass += proj[c];
            c += 1;
        }
        let end = c - 1;
        if let Some(prev) = runs.last_mut()
            && start <= prev.1 + 2
        {
            for &v in &proj[(prev.1 + 1)..start] {
                prev.2 += v;
            }
            prev.1 = end;
            prev.2 += mass;
        } else {
            runs.push((start, end, mass));
        }
    }
    if runs.is_empty() {
        return None;
    }

    let best_idx = runs
        .iter()
        .enumerate()
        .max_by_key(|(_, r)| r.2)
        .map_or(0, |(idx, _)| idx);
    let (bs, be, bmass) = runs[best_idx];
    let bwidth = (be - bs + 1) as f32;

    let (mut min_s, mut max_e) = (bs, be);
    for (idx, &(s, e, mass)) in runs.iter().enumerate() {
        if idx == best_idx {
            continue;
        }
        if mass * 100 < bmass * 12 {
            continue;
        }
        let on_ruby_side = if vertical { s > be } else { e < bs };
        let run_w = (e - s + 1) as f32;
        if on_ruby_side && mass * 100 < bmass * 45 && run_w <= 0.65 * bwidth {
            continue;
        }
        min_s = min_s.min(s);
        max_e = max_e.max(e);
    }

    Some((max_e - min_s + 1) as f32)
}

fn prefer_vertical_candidate(
    horiz_text: &str,
    horiz_conf: f32,
    vert_text: &str,
    vert_conf: f32,
) -> bool {
    let gh = glyph_count(horiz_text);
    let gv = glyph_count(vert_text);
    if gv == 0 {
        return false;
    }
    if gh == 0 {
        return true;
    }
    if gv > gh && vert_conf >= 0.70 && is_japanese_text(vert_text) {
        return true;
    }
    if gh > gv && horiz_conf >= 0.70 && is_japanese_text(horiz_text) {
        return false;
    }
    if gv == 1 && gh == 1 {
        vert_conf > horiz_conf + 0.08
    } else {
        vert_conf >= horiz_conf
    }
}

/// Row-wise softmax, for recognizers that output logits.
fn softmax(x: &ndarray::ArrayView2<f32>) -> ndarray::Array2<f32> {
    let mut y = x.to_owned();
    for mut row in y.outer_iter_mut() {
        let m = row.fold(f32::MIN, |a, &b| a.max(b));
        row.mapv_inplace(|v| (v - m).exp());
        let s = row.sum();
        row.mapv_inplace(|v| v / s);
    }
    y
}

/// Turns CTC character centers (along the reading axis, crop pixels) into
/// glyph boxes: each glyph spans from the midpoint with its predecessor to
/// the midpoint with its successor. The first and last reach half a
/// character pitch past their centre (at most to the line box): a
/// detector's box can run well past the text (mida's by a line's
/// thickness and a pad at each end), and stretching the end glyphs to it
/// made them twice as long as the rest.
pub(crate) fn place_glyphs(rect: Rect, vertical: bool, chars: &[(String, f32)]) -> Vec<Glyph> {
    let (start, len, across) = if vertical {
        (rect.y, rect.h, rect.w)
    } else {
        (rect.x, rect.w, rect.h)
    };
    let n = chars.len();
    let half = end_half_pitch(chars, across);
    (0..n)
        .map(|i| {
            let a = if i == 0 {
                chars[0].1 - half
            } else {
                f32::midpoint(chars[i - 1].1, chars[i].1)
            };
            let b = if i + 1 == n {
                chars[n - 1].1 + half
            } else {
                f32::midpoint(chars[i].1, chars[i + 1].1)
            };
            let (a, b) = (a.clamp(0.0, len), b.clamp(0.0, len).max(a));
            let r = if vertical {
                Rect::new(rect.x, start + a, rect.w, b - a)
            } else {
                Rect::new(start + a, rect.y, b - a, rect.h)
            };
            Glyph {
                ch: chars[i].0.clone(),
                rect: r,
            }
        })
        .collect()
}

fn median_char_pitch(chars: &[(String, f32)], vertical: bool) -> Option<f32> {
    if chars.len() < 2 {
        return None;
    }
    let mut cjk_gaps: Vec<f32> = Vec::new();
    let mut all_gaps: Vec<f32> = Vec::new();
    for w in chars.windows(2) {
        let g = w[1].1 - w[0].1;
        if g <= 2.0 {
            continue;
        }
        all_gaps.push(g);
        if vertical
            || (w[0].0.chars().all(|c| !c.is_ascii()) && w[1].0.chars().all(|c| !c.is_ascii()))
        {
            cjk_gaps.push(g);
        }
    }
    let gaps = if cjk_gaps.is_empty() {
        &mut all_gaps
    } else {
        &mut cjk_gaps
    };
    if gaps.is_empty() {
        return None;
    }
    gaps.sort_by(f32::total_cmp);
    Some(gaps[(gaps.len() - 1) / 2])
}

/// Half the line's character pitch (the median centre spacing, kept
/// within 0.4–1.5 × the line's thickness; the thickness alone for one
/// character).
fn end_half_pitch(chars: &[(String, f32)], across: f32) -> f32 {
    let mut gaps: Vec<f32> = chars
        .windows(2)
        .map(|w| w[1].1 - w[0].1)
        .filter(|g| *g > 0.0)
        .collect();
    let pitch = if gaps.is_empty() {
        across
    } else {
        gaps.sort_by(f32::total_cmp);
        gaps[gaps.len() / 2].clamp(0.4 * across, 1.5 * across)
    };
    (pitch / 2.0).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn end_glyphs_stop_half_a_pitch_out() {
        // A 20 px tall line box with 30 px of slack before and after
        // three characters 20 px apart.
        let chars: Vec<(String, f32)> = [40.0, 60.0, 80.0]
            .iter()
            .map(|&c| ("あ".to_string(), c))
            .collect();
        let g = place_glyphs(Rect::new(100.0, 0.0, 120.0, 20.0), false, &chars);
        let spans: Vec<(f32, f32)> = g.iter().map(|g| (g.rect.x, g.rect.right())).collect();
        assert_eq!(spans, vec![(130.0, 150.0), (150.0, 170.0), (170.0, 190.0)]);
        // A tight box still bounds them.
        let g = place_glyphs(Rect::new(100.0, 0.0, 85.0, 20.0), false, &chars);
        assert_eq!(g[2].rect.right(), 185.0);
    }

    #[test]
    fn greedy_ctc_matches_the_scan() {
        // Rows whose length is not a multiple of 8, ties (the first one wins),
        // a maximum in the tail, and a row outside the range.
        let mut seed = 7u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        for cols in [1, 7, 8, 9, 23, 64, 101] {
            let mut a =
                ndarray::Array2::<f32>::from_shape_fn((40, cols), |_| (rnd() * 4.0).floor() / 4.0);
            a[[3, cols - 1]] = 1.0;
            assert_eq!(
                greedy_ctc(&a.view(), cols),
                greedy_ctc_scan(&a.view(), cols),
                "{cols}"
            );
            assert_eq!(
                greedy_ctc(&a.view(), cols / 2),
                greedy_ctc_scan(&a.view(), cols / 2)
            );
            a[[20, 0]] = 3.0;
            let r = greedy_ctc(&a.view(), cols);
            assert!(r.1);
            assert_eq!(r, greedy_ctc_scan(&a.view(), cols));
        }
    }

    #[test]
    fn dual_orientation_prefers_two_char_vertical_over_truncated_horizontal() {
        assert!(prefer_vertical_candidate("少", 0.96, "少し", 0.91));
        assert!(!prefer_vertical_candidate("隆", 0.98, "降", 0.92));
        assert!(!prefer_vertical_candidate("隆", 0.95, "", 0.0));
        assert!(prefer_vertical_candidate("", 0.0, "はい", 0.85));
    }

    #[test]
    fn expands_clipped_leading_bar_but_ignores_bubble_border() {
        let make_white = || BgraImage {
            width: 120,
            height: 220,
            data: vec![255u8; 120 * 220 * 4],
        };
        let draw_black = |img: &mut BgraImage, x0: u32, y0: u32, x1: u32, y1: u32| {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let p = (y * img.width + x) as usize * 4;
                    img.data[p] = 0;
                    img.data[p + 1] = 0;
                    img.data[p + 2] = 0;
                }
            }
        };

        let mut img = make_white();
        draw_black(&mut img, 45, 48, 70, 52);
        draw_black(&mut img, 45, 198, 70, 202);
        let mut boxes = vec![Quad::from_rect(Rect::from_ltrb(40.0, 60.0, 74.0, 190.0)).0];
        expand_clipped_vertical_ends(&img, &mut boxes, 1.5);
        assert!(Quad(boxes[0]).bounds().y <= 48.0);
        assert!(Quad(boxes[0]).bounds().bottom() >= 202.0);

        let mut border_img = make_white();
        draw_black(&mut border_img, 5, 48, 115, 51);
        let mut boxes = vec![Quad::from_rect(Rect::from_ltrb(40.0, 60.0, 74.0, 190.0)).0];
        expand_clipped_vertical_ends(&border_img, &mut boxes, 1.5);
        assert!((Quad(boxes[0]).bounds().y - 60.0).abs() < 0.01);
    }

    #[test]
    fn ink_thickness_strips_padding_and_absorbed_ruby_band() {
        let make_white = |w: u32, h: u32| BgraImage {
            width: w,
            height: h,
            data: vec![255u8; (w * h * 4) as usize],
        };
        let fill_black = |img: &mut BgraImage, x0: u32, y0: u32, x1: u32, y1: u32| {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let p = (y * img.width + x) as usize * 4;
                    img.data[p] = 0;
                    img.data[p + 1] = 0;
                    img.data[p + 2] = 0;
                }
            }
        };

        let mut ruby = make_white(28, 60);
        fill_black(&mut ruby, 8, 6, 20, 54);
        let ruby_t = measure_ink_thickness(&ruby, true).unwrap_or(0.0);
        assert!((ruby_t - 13.0).abs() <= 1.0, "got {ruby_t}");

        let mut base = make_white(56, 150);
        fill_black(&mut base, 4, 8, 33, 142);
        fill_black(&mut base, 41, 12, 50, 56);
        let base_t = measure_ink_thickness(&base, true).unwrap_or(0.0);
        assert!((base_t - 30.0).abs() <= 1.0, "got {base_t}");
    }

    #[test]
    fn detects_single_kanji_with_absorbed_right_ruby_but_not_two_full_chars() {
        let make_white = |w: u32, h: u32| BgraImage {
            width: w,
            height: h,
            data: vec![255u8; (w * h * 4) as usize],
        };
        let fill_black = |img: &mut BgraImage, x0: u32, y0: u32, x1: u32, y1: u32| {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let p = (y * img.width + x) as usize * 4;
                    img.data[p] = 0;
                    img.data[p + 1] = 0;
                    img.data[p + 2] = 0;
                }
            }
        };

        let mut kanji_ruby = make_white(56, 36);
        fill_black(&mut kanji_ruby, 3, 4, 30, 31);
        fill_black(&mut kanji_ruby, 38, 3, 48, 32);
        let split = detect_right_ruby_split(&kanji_ruby);
        assert!(
            split.is_some_and(|x| (31..=38).contains(&x)),
            "expected split in gutter, got {split:?}"
        );

        let mut two_chars = make_white(68, 36);
        fill_black(&mut two_chars, 3, 4, 30, 31);
        fill_black(&mut two_chars, 36, 4, 63, 31);
        assert_eq!(detect_right_ruby_split(&two_chars), None);

        assert!(prefer_vertical_single_kanji_with_ruby(
            "私を", 0.99, "私", 0.99
        ));
        assert!(prefer_vertical_single_kanji_with_ruby(
            "実の", 0.96, "実", 0.99
        ));
        assert!(!prefer_vertical_single_kanji_with_ruby(
            "私!", 0.99, "私", 0.99
        ));
        assert!(!prefer_vertical_single_kanji_with_ruby(
            "私を", 0.99, "私", 0.70
        ));
    }
}
