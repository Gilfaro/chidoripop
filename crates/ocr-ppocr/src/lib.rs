//! PP-OCRv6_manga (Kellenok/PP-OCRv6_manga) on ONNX Runtime.
//!
//! Pipeline follows the model's `examples/onnx_openvino.py`:
//! det (DB) → axis-aligned crops (tall crops rotated 90° CCW) → rec (CTC).
//! Differences: no OpenCV (contours via imageproc), batched recognition,
//! and CTC timesteps are kept to place each character inside its line.

mod db;
mod meiki;
mod textspot;
mod vocr;

pub use meiki::{Meiki, MeikiConfig, MeikiRecognizer};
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
            det_model: "det/manga_det_v0.2.onnx".into(),
            rec_model: "rec/manga_rec_v0.2.onnx".into(),
            dict: "ppocrv6_dict.txt".into(),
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

/// The PP-OCR models (detector, recognizer, dictionary) are installed.
pub fn ppocr_models_present(cfg: &PpOcrConfig) -> bool {
    locate(cfg.model_dir.as_deref(), "models/ppocr").is_ok_and(|d| {
        [&cfg.det_model, &cfg.rec_model, &cfg.dict]
            .iter()
            .all(|f| present(&d.join(f)))
    })
}

/// The meiki models are installed (the PP-OCR recognizer too, if meiki uses it).
pub fn meiki_models_present(cfg: &MeikiConfig, onnx: &PpOcrConfig) -> bool {
    let own = match cfg.recognizer {
        MeikiRecognizer::Meiki => vec![&cfg.det_model, &cfg.rec_model, &cfg.vrec_model],
        MeikiRecognizer::Ppocr => vec![&cfg.det_model],
    };
    locate(cfg.model_dir.as_deref(), "models/meiki")
        .is_ok_and(|d| own.iter().all(|f| present(&d.join(f))))
        && (cfg.recognizer == MeikiRecognizer::Meiki || ppocr_models_present(onnx))
}

/// The VOCR engine's files: meiki's detector and vertical recognizer, and VOCR's recognizer.
pub fn vocr_models_present(cfg: &VocrConfig, meiki: &MeikiConfig, onnx: &PpOcrConfig) -> bool {
    let textspot = cfg.detector == VocrDetector::Textspot;
    let mut own = Vec::new();
    if cfg.detector == VocrDetector::Meiki {
        own.push(&meiki.det_model);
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
        let threads = if cfg.threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        } else {
            cfg.threads
        };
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
        let t: ort::value::DynValue = if self.fp16 {
            ortx(Tensor::from_array(input.mapv(half::f16::from_f32)))?.into_dyn()
        } else {
            ortx(Tensor::from_array(input))?.into_dyn()
        };
        let outputs = match self.shrink.as_ref().filter(|_| last) {
            Some(opts) => ortx(self.session.run_with_options(ort::inputs![t], opts))?,
            None => ortx(self.session.run(ort::inputs![t]))?,
        };
        extract(&outputs[0])
    }
}

fn extract(v: &ort::value::DynValue) -> Result<ndarray::ArrayD<f32>> {
    if let Ok(a) = v.try_extract_array::<f32>() {
        return Ok(a.to_owned());
    }
    let a: ArrayViewD<half::f16> = ortx(v.try_extract_array::<half::f16>())?;
    Ok(a.mapv(half::f16::to_f32))
}

/// One crop read: text, characters with their position along the line, mean confidence.
type Recognized = (String, Vec<(String, f32)>, f32);

pub struct PpOcr {
    det: Option<Model>,
    rec: Model,
    vocab: Vec<String>,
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
        Ok(Self {
            det,
            rec,
            vocab,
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
        let mut input = Array4::<f32>::zeros((1, 3, rh_, rw_));
        {
            let plane = rw_ * rh_;
            let buf = input.as_slice_mut().unwrap();
            for (i, px) in resized.data.as_chunks::<4>().0.iter().enumerate() {
                for c in 0..3 {
                    buf[c * plane + i] = (px[c] as f32 / 255.0 - MEAN[c]) / STD[c];
                }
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
                let natural = (H as f32 * c.width as f32 / c.height.max(1) as f32).round() as usize;
                let max = if natural > 2000 { 2400 } else { 640 };
                natural.clamp(16, max)
            })
            .collect();
        // Batch crops of similar width to waste little padding.
        let mut order: Vec<usize> = (0..crops.len()).collect();
        order.sort_by_key(|&i| target[i]);
        let mut results = vec![(String::new(), Vec::new(), 0.0f32); crops.len()];
        let chunks = order.len().div_ceil(self.cfg.rec_batch.max(1));
        for (n, chunk) in order.chunks(self.cfg.rec_batch.max(1)).enumerate() {
            let wmax = chunk.iter().map(|&i| target[i]).max().unwrap();
            let mut input = Array4::<f32>::zeros((chunk.len(), 3, H, wmax));
            for (b, &i) in chunk.iter().enumerate() {
                let resized = crops[i].0.resize(target[i] as u32, H as u32)?;
                let mut view = input.index_axis_mut(Axis(0), b);
                for y in 0..H {
                    for x in 0..target[i] {
                        let px = &resized.data[(y * target[i] + x) * 4..][..4];
                        for c in 0..3 {
                            view[[c, y, x]] = (px[c] as f32 / 255.0 - 0.5) / 0.5;
                        }
                    }
                }
            }
            let out = self.rec.run(input, n + 1 == chunks)?; // [N, T, C]
            let (t_len, classes) = (out.shape()[1], out.shape()[2]);
            for (b, &i) in chunk.iter().enumerate() {
                let probs = out.index_axis(Axis(0), b);
                let mut text = String::new();
                let mut chars = Vec::new();
                let mut prev = 0usize;
                let mut conf = 0.0f32;
                for t in 0..t_len {
                    let row = probs.index_axis(Axis(0), t);
                    let (mut best, mut best_p) = (0usize, f32::MIN);
                    for c in 0..classes {
                        if row[c] > best_p {
                            best = c;
                            best_p = row[c];
                        }
                    }
                    if best != 0
                        && best != prev
                        && let Some(s) = self.vocab.get(best)
                    {
                        // Position along the crop's reading axis, in crop pixels.
                        let x_in = (t as f32 + 0.5) * wmax as f32 / t_len as f32;
                        // Rotated crops read left→right too, so width is the reading axis.
                        let pos = x_in / target[i] as f32 * crops[i].0.width as f32;
                        text.push_str(s);
                        chars.push((s.clone(), pos));
                        conf += best_p;
                    }
                    prev = best;
                }
                let n = chars.len().max(1) as f32;
                results[i] = (text, chars, conf / n);
            }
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

/// Turns CTC character centers (along the reading axis, crop pixels) into
/// glyph boxes: each glyph spans from the midpoint with its predecessor to
/// the midpoint with its successor; the ends extend to the line box.
pub(crate) fn place_glyphs(rect: Rect, vertical: bool, chars: &[(String, f32)]) -> Vec<Glyph> {
    let (start, len) = if vertical {
        (rect.y, rect.h)
    } else {
        (rect.x, rect.w)
    };
    let n = chars.len();
    (0..n)
        .map(|i| {
            let a = if i == 0 {
                0.0
            } else {
                (chars[i - 1].1 + chars[i].1) / 2.0
            };
            let b = if i + 1 == n {
                len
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
