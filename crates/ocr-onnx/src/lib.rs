//! PP-OCRv6_manga (Kellenok/PP-OCRv6_manga) on ONNX Runtime.
//!
//! Pipeline follows the model's `examples/onnx_openvino.py`:
//! det (DB) → axis-aligned crops (tall crops rotated 90° CCW) → rec (CTC)
//! → optional character LM rescoring (`lm.rs`, v0.3's `ctc_lm.py`).
//! Differences: no OpenCV (contours via imageproc), batched recognition,
//! and CTC timesteps are kept to place each character inside its line.

mod db;
mod lm;
mod meiki;
mod mida;
mod textspot;
mod vocr;

pub use meiki::{Meiki, MeikiConfig, MeikiDetector, MeikiRecognizer};
pub use vocr::{VocrConfig, VocrDetector, VocrVertical};

use anyhow::{Context, Result, anyhow, bail};
use chidoripop_core::{BgraImage, Glyph, Line, OcrEngine, OcrResult, Quad, Rect};
use ndarray::{Array4, ArrayViewD, Axis};
use ort::session::{RunOptions, Session, builder::GraphOptimizationLevel};
use ort::value::{Tensor, TensorElementType};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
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
    /// Use the DirectML execution provider (needs the DirectML runtime build).
    pub directml: bool,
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
            rec_batch: 8,
            threads: 0,
            directml: false,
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
    /// Points a config from an older version at the current models.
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

/// The runtime is the DirectML build: DirectML.dll sits next to it.
pub fn runtime_has_directml(cfg: &PpOcrConfig) -> bool {
    locate(cfg.runtime.as_deref(), RUNTIME_REL)
        .is_ok_and(|p| present(&p.with_file_name("DirectML.dll")))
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

pub(crate) fn environment(runtime: &Path) -> Result<&'static ort::environment::Environment> {
    ORT_ENV
        .get_or_init(|| {
            // ONNX Runtime asks for "DirectML.dll" by name, which would find
            // the exe's folder or System32's older copy, not the one that
            // came with the runtime: load that one first, for good.
            let dml = runtime.with_file_name("DirectML.dll");
            if dml.is_file() {
                // SAFETY: DirectML.dll's DllMain does no work of ours.
                match unsafe { libloading::Library::new(&dml) } {
                    Ok(lib) => std::mem::forget(lib),
                    Err(e) => tracing::warn!("{}: {e}", dml.display()),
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
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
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
        if !cfg.directml {
            builder = ortx(
                builder.with_execution_providers([ort::ep::CPU::default()
                    .with_arena_allocator(cfg.mem_arena)
                    .build()]),
            )?;
        }
        if cfg.directml {
            builder =
                ortx(builder.with_execution_providers([ort::ep::DirectML::default().build()]))?;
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
        let shrink = (cfg.mem_arena && cfg.shrink_arena && !cfg.directml).then_some(shrink);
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
fn greedy_ctc(probs: ndarray::ArrayView2<f32>, classes: usize) -> (Vec<(usize, usize, f32)>, bool) {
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
    probs: ndarray::ArrayView2<f32>,
    classes: usize,
) -> (Vec<(usize, usize, f32)>, bool) {
    let mut greedy = Vec::new();
    let mut prev = 0usize;
    let mut bad = false;
    let mut row_buf = Vec::new();
    for (t, row) in probs.outer_iter().enumerate() {
        let row = match row.to_slice() {
            Some(s) => s,
            None => {
                row_buf.clear();
                row_buf.extend(row.iter().copied());
                &row_buf[..]
            }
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
        // BGR order with ImageNet mean/std applied per channel index, as
        // the reference does on OpenCV's BGR array.
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        let (rw_, rh_) = (rw as usize, rh as usize);
        // The same per-byte values, looked up instead of computed per pixel.
        let lut: [[f32; 256]; 3] =
            std::array::from_fn(|c| std::array::from_fn(|v| (v as f32 / 255.0 - MEAN[c]) / STD[c]));
        let mut input = Array4::<f32>::zeros((1, 3, rh_, rw_));
        {
            let plane = rw_ * rh_;
            let buf = input.as_slice_mut().unwrap();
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
        let target: Vec<usize> = crops
            .iter()
            .map(|(c, _)| {
                if let Some(w) = self.rec.fixed_width {
                    return w;
                }
                // v0.3 reads lines at their natural width (v0.2 capped it
                // at 640); the cap only guards against absurd crops.
                let natural = (H as f32 * c.width as f32 / c.height.max(1) as f32).round() as usize;
                natural.clamp(16, 4800)
            })
            .collect();
        // Only crops of the same width share a batch: padding a line to a
        // wider one costs time (the recognizer runs over the padding too)
        // and changes what it reads near the line's end (a final 。 was
        // often lost), while the reference reads each line unpadded.
        let mut order: Vec<usize> = (0..crops.len()).collect();
        order.sort_by_key(|&i| target[i]);
        let batch = self.cfg.rec_batch.max(1);
        let mut groups: Vec<&[usize]> = Vec::new();
        for same in order.chunk_by(|&a, &b| target[a] == target[b]) {
            groups.extend(same.chunks(batch));
        }
        let mut results = vec![(String::new(), Vec::new(), 0.0f32); crops.len()];
        let chunks = groups.len();
        // (v / 255 - 0.5) / 0.5 for every byte value.
        let norm: [f32; 256] = std::array::from_fn(|v| (v as f32 / 255.0 - 0.5) / 0.5);
        let (vocab, lm) = (&self.vocab, self.lm.as_ref());
        for (n, chunk) in groups.into_iter().enumerate() {
            let wmax = chunk.iter().map(|&i| target[i]).max().unwrap();
            let mut input = Array4::<f32>::zeros((chunk.len(), 3, H, wmax));
            for (b, &i) in chunk.iter().enumerate() {
                let w = target[i];
                let resized = crops[i].0.resize(w as u32, H as u32)?;
                let mut view = input.index_axis_mut(Axis(0), b);
                let planes = view.as_slice_mut().expect("standard layout");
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
                for (b, &i) in chunk.iter().enumerate() {
                    // Only the frames over this crop, not the batch padding.
                    let frames = (target[i] * t_len).div_ceil(wmax).clamp(1, t_len);
                    let raw = out.index_axis(Axis(0), b);
                    let raw = raw.slice(ndarray::s![..frames, ..]);
                    let soft;
                    let (probs, greedy) = match greedy_ctc(raw, vocab.len()) {
                        (g, false) => (raw, g),
                        (_, true) => {
                            soft = softmax(raw);
                            (soft.view(), greedy_ctc(soft.view(), vocab.len()).0)
                        }
                    };
                    let conf: f32 = greedy.iter().map(|g| g.2).sum();
                    let n = greedy.len().max(1) as f32;
                    // Position along the crop's reading axis, in crop pixels.
                    // Rotated crops read left→right too, so width is the reading axis.
                    let pos = |t: usize| {
                        let x_in = (t as f32 + 0.5) * wmax as f32 / t_len as f32;
                        x_in / target[i] as f32 * crops[i].0.width as f32
                    };
                    let rescored = lm.and_then(|lm| {
                        let g: Vec<(usize, usize)> = greedy.iter().map(|g| (g.0, g.1)).collect();
                        lm.rescore(probs, &g)
                    });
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
                    results[i] = (text, chars, conf / n);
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
        let boxes = self.detect(img)?;
        self.read_boxes(img, &boxes)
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
        let mut rects = Vec::with_capacity(boxes.len());
        let mut crops = Vec::with_capacity(boxes.len());
        for (i, b) in boxes.iter().enumerate() {
            let r = Quad(*b).bounds();
            let (x, y) = (r.x.floor() as i32, r.y.floor() as i32);
            let (w, h) = (
                (r.right().ceil() as i32 - x).max(1) as u32,
                (r.bottom().ceil() as i32 - y).max(1) as u32,
            );
            let crop = img.crop(x, y, w, h);
            if crop.width < 2 || crop.height < 2 {
                continue;
            }
            let vertical = vert.map_or(
                crop.height as f32 > crop.width as f32 * self.cfg.vertical_ratio,
                |v| v[i],
            );
            let crop = if vertical { crop.rotate_ccw() } else { crop };
            rects.push((
                Rect::new(x as f32, y as f32, w as f32, h as f32),
                vertical,
                *b,
            ));
            crops.push((crop, vertical));
        }
        let texts = self.recognize_crops(&crops)?;
        let mut out = OcrResult {
            width: img.width,
            height: img.height,
            lines: Vec::new(),
        };
        for ((rect, vertical, quad), (text, chars, conf)) in rects.into_iter().zip(texts) {
            if text.trim().is_empty() {
                continue;
            }
            let mut line = Line::new(text, Quad(quad));
            line.vertical = vertical;
            line.confidence = Some(conf);
            line.glyphs = place_glyphs(rect, vertical, &chars);
            out.lines.push(line);
        }
        Ok(out)
    }
}

/// Row-wise softmax, for recognizers that output logits.
fn softmax(x: ndarray::ArrayView2<f32>) -> ndarray::Array2<f32> {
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
                (chars[i - 1].1 + chars[i].1) / 2.0
            };
            let b = if i + 1 == n {
                chars[n - 1].1 + half
            } else {
                (chars[i].1 + chars[i + 1].1) / 2.0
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
                greedy_ctc(a.view(), cols),
                greedy_ctc_scan(a.view(), cols),
                "{cols}"
            );
            assert_eq!(
                greedy_ctc(a.view(), cols / 2),
                greedy_ctc_scan(a.view(), cols / 2)
            );
            a[[20, 0]] = 3.0;
            let r = greedy_ctc(a.view(), cols);
            assert!(r.1);
            assert_eq!(r, greedy_ctc_scan(a.view(), cols));
        }
    }
}
