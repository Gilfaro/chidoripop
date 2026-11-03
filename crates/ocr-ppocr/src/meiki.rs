//! meikiocr (rtr46/meikiocr): a DETR-style line detector and a recognizer
//! that returns each character with its own box, trained on Japanese game
//! text. Port of the reference `meikiocr/ocr.py` (same pre/post-processing).
//!
//! `recognizer = "ppocr"` pairs the meiki detector with the PP-OCR
//! recognizer (lines longer than 48 characters, or a different trade-off).

use crate::{Model, PpOcr, PpOcrConfig, environment, locate, ortx, place_glyphs};
use anyhow::{Context, Result, anyhow, bail};
use chidoripop_core::{BgraImage, Line, OcrEngine, OcrResult, Quad, Rect};
use ndarray::{Array2, Array4, Axis};
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

const DET_W: usize = 960;
const DET_H: usize = 544;
const REC_W: usize = 960;
const REC_H: usize = 32;
const VREC_W: usize = 32;
const VREC_H: usize = 480;
/// Content height of a segment when a tall line is split.
const VREC_SEGMENT: f32 = 420.0;
const VREC_OVERLAP: f32 = 64.0;
const OVERLAP: f32 = 0.3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MeikiRecognizer {
    #[default]
    Meiki,
    /// meiki detector + PP-OCR recognizer (`[ppocr]` models).
    Ppocr,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MeikiConfig {
    /// Default: `models/meiki` next to the exe, in the working dir, or in %APPDATA%\popup.
    pub model_dir: Option<std::path::PathBuf>,
    pub det_model: String,
    pub rec_model: String,
    pub vrec_model: String,
    pub det_threshold: f32,
    pub rec_threshold: f32,
    pub recognizer: MeikiRecognizer,
    pub rec_batch: usize,
    // Runtime, threads and DirectML come from [ppocr].
}

impl Default for MeikiConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            det_model: "meiki.text.detect.v0.1.960x544.onnx".into(),
            rec_model: "meiki.text.rec.v0.960x32.onnx".into(),
            vrec_model: "meiki.text.rec.v0.vertical.32x480.onnx".into(),
            det_threshold: 0.5,
            rec_threshold: 0.1,
            recognizer: MeikiRecognizer::Meiki,
            rec_batch: 8,
        }
    }
}

pub struct Meiki {
    det: Model,
    rec: Option<(Model, Model)>,
    ppocr: Option<PpOcr>,
    cfg: MeikiConfig,
}

/// One recognizer input: where it came from and how much of the tensor is content.
struct Crop {
    line: usize,
    /// Source rect of this crop (a segment for split vertical lines).
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    /// Content size inside the padded tensor.
    eff_w: f32,
    eff_h: f32,
}

struct Cand {
    ch: char,
    conf: f32,
    a: f32,
    b: f32,
}

impl Meiki {
    pub fn new(cfg: &MeikiConfig, onnx: &PpOcrConfig) -> Result<Self> {
        let runtime = locate(
            onnx.runtime.as_deref(),
            "runtime/chidoripop_onnxruntime.dll",
        )?;
        let dir = locate(cfg.model_dir.as_deref(), "models/meiki")
            .context("meiki models missing (run scripts/fetch-models.ps1 -Meiki)")?;
        let env = environment(&runtime)?;
        // DirectML (ORT 1.24 / DirectML 1.15) gives wrong output for these
        // D-FINE models (garbage boxes, low scores; 」」」」 from the
        // recognizer) at any graph optimization level: they run on the CPU.
        let cpu = PpOcrConfig {
            directml: false,
            ..onnx.clone()
        };
        let det = Model::load(env, &dir.join(&cfg.det_model), &cpu)?;
        let (rec, ppocr) = match cfg.recognizer {
            MeikiRecognizer::Meiki => (
                Some((
                    Model::load(env, &dir.join(&cfg.rec_model), &cpu)?,
                    Model::load(env, &dir.join(&cfg.vrec_model), &cpu)?,
                )),
                None,
            ),
            MeikiRecognizer::Ppocr => (None, Some(PpOcr::new_rec_only(onnx)?)),
        };
        Ok(Self {
            det,
            rec,
            ppocr,
            cfg: cfg.clone(),
        })
    }

    /// Line boxes `[x1, y1, x2, y2]` in image pixels, top to bottom.
    fn detect(&mut self, img: &BgraImage) -> Result<Vec<[f32; 4]>> {
        let (w, h) = (img.width as f32, img.height as f32);
        let scale = (DET_W as f32 / w).min(DET_H as f32 / h);
        let (rw, rh) = (
            ((w * scale) as u32).clamp(1, DET_W as u32),
            ((h * scale) as u32).clamp(1, DET_H as u32),
        );
        let resized = img.resize(rw, rh)?;
        let mut input = Array4::<f32>::zeros((1, 3, DET_H, DET_W));
        fill(&mut input.index_axis_mut(Axis(0), 0), &resized, 0, 0);
        let sizes = Array2::from_shape_vec(
            (1, 2),
            vec![(DET_W as f32 / scale) as i64, (DET_H as f32 / scale) as i64],
        )?;
        let outputs = ortx(self.det.session.run(ort::inputs![
            "images" => ortx(Tensor::from_array(input))?,
            "orig_target_sizes" => ortx(Tensor::from_array(sizes))?,
        ]))?;
        let boxes = ortx(outputs["boxes"].try_extract_array::<f32>())?;
        let scores = ortx(outputs["scores"].try_extract_array::<f32>())?;
        let n = scores.shape()[1];
        if tracing::enabled!(tracing::Level::TRACE) {
            let top: Vec<String> = (0..n.min(4))
                .map(|i| {
                    format!(
                        "{:.2}@{:?}",
                        scores[[0, i]],
                        [0, 1, 2, 3].map(|k| boxes[[0, i, k]] as i32)
                    )
                })
                .collect();
            tracing::trace!("det raw: {top:?}");
        }
        let mut out: Vec<[f32; 4]> = (0..n)
            .filter(|&i| scores[[0, i]] > self.cfg.det_threshold)
            .map(|i| {
                let b = |k: usize, max: f32| boxes[[0, i, k]].clamp(0.0, max).floor();
                [b(0, w), b(1, h), b(2, w), b(3, h)]
            })
            .filter(|b| b[2] - b[0] >= 2.0 && b[3] - b[1] >= 2.0)
            .collect();
        out.sort_by(|a, b| a[1].total_cmp(&b[1]));
        Ok(out)
    }

    fn read(&mut self, img: &BgraImage, boxes: &[[f32; 4]]) -> Result<OcrResult> {
        let mut result = OcrResult {
            width: img.width,
            height: img.height,
            lines: Vec::new(),
        };
        let (h_lines, v_lines): (Vec<usize>, Vec<usize>) =
            (0..boxes.len()).partition(|&i| boxes[i][3] - boxes[i][1] <= boxes[i][2] - boxes[i][0]);
        let mut chars: Vec<Vec<Cand>> = (0..boxes.len()).map(|_| Vec::new()).collect();
        for (lines, vertical) in [(h_lines, false), (v_lines, true)] {
            if lines.is_empty() {
                continue;
            }
            let crops = crops(boxes, &lines, vertical);
            for chunk in crops.chunks(self.cfg.rec_batch.max(1)) {
                self.recognize_chunk(img, chunk, vertical, &mut chars)?;
            }
        }
        for (i, mut cands) in chars.into_iter().enumerate() {
            let b = boxes[i];
            let vertical = b[3] - b[1] > b[2] - b[0];
            let accepted = nms(&mut cands);
            let mut text: Vec<char> = accepted.iter().map(|c| c.ch).collect();
            fix_swapped(&mut text);
            if text.iter().all(|c| c.is_whitespace()) {
                continue;
            }
            let rect = Rect::new(b[0], b[1], b[2] - b[0], b[3] - b[1]);
            let start = if vertical { rect.y } else { rect.x };
            let centers: Vec<(String, f32)> = text
                .iter()
                .zip(&accepted)
                .map(|(ch, c)| (ch.to_string(), (c.a + c.b) / 2.0 - start))
                .collect();
            let conf = accepted.iter().map(|c| c.conf).sum::<f32>() / accepted.len().max(1) as f32;
            let quad = Quad([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]);
            let mut line = Line::new(text.iter().collect::<String>(), quad);
            line.vertical = vertical;
            line.confidence = Some(conf);
            line.glyphs = place_glyphs(rect, vertical, &centers);
            result.lines.push(line);
        }
        Ok(result)
    }

    fn recognize_chunk(
        &mut self,
        img: &BgraImage,
        chunk: &[Crop],
        vertical: bool,
        chars: &mut [Vec<Cand>],
    ) -> Result<()> {
        let (tw, th) = if vertical {
            (VREC_W, VREC_H)
        } else {
            (REC_W, REC_H)
        };
        let mut input = Array4::<f32>::zeros((chunk.len(), 3, th, tw));
        for (b, c) in chunk.iter().enumerate() {
            let crop = img.crop(c.x as i32, c.y as i32, c.w as u32, c.h as u32);
            let resized = crop.resize(c.eff_w as u32, c.eff_h as u32)?;
            fill(&mut input.index_axis_mut(Axis(0), b), &resized, 0, 0);
        }
        let sizes = Array2::from_shape_vec((1, 2), vec![tw as i64, th as i64])?;
        let (rec, vrec) = self
            .rec
            .as_mut()
            .ok_or_else(|| anyhow!("no meiki recognizer"))?;
        let model = if vertical { vrec } else { rec };
        let outputs = ortx(model.session.run(ort::inputs![
            "images" => ortx(Tensor::from_array(input))?,
            "orig_target_sizes" => ortx(Tensor::from_array(sizes))?,
        ]))?;
        let codes = ortx(outputs["char_codes"].try_extract_array::<i32>())?;
        let boxes = ortx(outputs["boxes"].try_extract_array::<f32>())?;
        let scores = ortx(outputs["scores"].try_extract_array::<f32>())?;
        let k = scores.shape()[1];
        for (b, c) in chunk.iter().enumerate() {
            for j in 0..k {
                let conf = scores[[b, j]];
                if conf < self.cfg.rec_threshold {
                    continue;
                }
                let Some(ch) = char::from_u32(codes[[b, j]] as u32) else {
                    continue;
                };
                let [mut x1, mut y1, mut x2, mut y2] = [0, 1, 2, 3].map(|q| boxes[[b, j, q]]);
                // Map tensor pixels back to the source crop, as the reference does.
                let rect = if !vertical {
                    if x1 >= c.eff_w {
                        continue;
                    }
                    (x1, x2) = (x1.min(c.eff_w), x2.min(c.eff_w));
                    let (sx, sy) = (c.w / c.eff_w, c.h / REC_H as f32);
                    Rect::new(c.x + x1 * sx, c.y + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)
                } else {
                    if y1 >= c.eff_h {
                        continue;
                    }
                    (y1, y2) = (y1.min(c.eff_h), y2.min(c.eff_h));
                    let (sx, sy) = (c.w / VREC_W as f32, c.h / c.eff_h);
                    let r = Rect::new(c.x + x1 * sx, c.y + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
                    if r.h < 1.0 {
                        continue;
                    }
                    r
                };
                let (a, bb) = if vertical {
                    (rect.y, rect.bottom())
                } else {
                    (rect.x, rect.right())
                };
                chars[c.line].push(Cand { ch, conf, a, b: bb });
            }
        }
        Ok(())
    }
}

/// Recognizer inputs for `lines`; tall vertical lines become overlapping segments.
fn crops(boxes: &[[f32; 4]], lines: &[usize], vertical: bool) -> Vec<Crop> {
    let mut out = Vec::new();
    for &i in lines {
        let [x1, y1, x2, y2] = boxes[i];
        let (w, h) = (x2 - x1, y2 - y1);
        if !vertical {
            let mut eff_h = REC_H as f32;
            let mut eff_w = (w * eff_h / h).round();
            if eff_w > REC_W as f32 {
                eff_h = (eff_h * REC_W as f32 / eff_w).round().max(1.0);
                eff_w = REC_W as f32;
            }
            out.push(Crop {
                line: i,
                x: x1,
                y: y1,
                w,
                h,
                eff_w: eff_w.max(1.0),
                eff_h,
            });
            continue;
        }
        let scale = VREC_W as f32 / w;
        let (starts, seg_h, max_h) = if h * scale > VREC_H as f32 {
            let seg = VREC_SEGMENT / scale;
            let stride = (VREC_SEGMENT - VREC_OVERLAP) / scale;
            let mut s = Vec::new();
            let mut y = y1;
            while y + seg < y2 {
                s.push(y);
                y += stride;
            }
            let last = y2 - seg;
            if s.last().is_none_or(|&p| last > p + 1.0) {
                s.push(last);
            }
            (s, seg, VREC_SEGMENT)
        } else {
            (vec![y1], h, VREC_H as f32)
        };
        for sy in starts {
            let sy1 = sy.round();
            let sy2 = (sy + seg_h).round().min(y2);
            let hh = sy2 - sy1;
            if hh < 1.0 {
                continue;
            }
            let eff_h = (hh * scale).round().clamp(1.0, max_h);
            out.push(Crop {
                line: i,
                x: x1,
                y: sy1,
                w,
                h: hh,
                eff_w: VREC_W as f32,
                eff_h,
            });
        }
    }
    out
}

/// Keeps the most confident character where predictions overlap along the
/// reading axis; returns them in reading order.
fn nms(cands: &mut [Cand]) -> Vec<&Cand> {
    cands.sort_by(|a, b| b.conf.total_cmp(&a.conf));
    let mut kept: Vec<&Cand> = Vec::new();
    for c in cands.iter() {
        let lc = c.b - c.a + 1e-6;
        let overlaps = kept.iter().any(|k| {
            if c.a >= k.b || k.a >= c.b {
                return false;
            }
            let inter = (c.b.min(k.b) - c.a.max(k.a)).max(0.0);
            inter / lc.min(k.b - k.a + 1e-6) > OVERLAP
        });
        if !overlaps {
            kept.push(c);
        }
    }
    kept.sort_by(|a, b| a.a.total_cmp(&b.a));
    kept
}

/// Pairs the recognizer reads in the wrong order (from the reference).
fn fix_swapped(text: &mut [char]) {
    const PAIRS: [(char, char); 8] = [
        ('儡', '傀'),
        ('談', '冗'),
        ('汰', '淘'),
        ('沱', '滂'),
        ('攣', '痙'),
        ('酊', '酩'),
        ('麭', '麺'),
        ('哭', '慟'),
    ];
    for (a, b) in PAIRS {
        if let Some(i) = text.windows(2).position(|w| w[0] == a && w[1] == b) {
            text.swap(i, i + 1);
        }
    }
}

/// Writes BGR / 255 (the reference feeds OpenCV's BGR array) into a CHW view at (ox, oy).
fn fill(dst: &mut ndarray::ArrayViewMut3<f32>, img: &BgraImage, ox: usize, oy: usize) {
    let (w, h) = (img.width as usize, img.height as usize);
    for y in 0..h {
        let row = &img.data[y * w * 4..][..w * 4];
        for (x, px) in row.as_chunks::<4>().0.iter().enumerate() {
            for c in 0..3 {
                dst[[c, oy + y, ox + x]] = px[c] as f32 / 255.0;
            }
        }
    }
}

impl OcrEngine for Meiki {
    fn name(&self) -> &'static str {
        "meiki"
    }

    fn recognize(&mut self, img: &BgraImage) -> Result<OcrResult> {
        if img.width < 4 || img.height < 4 {
            bail!("image too small");
        }
        let t = std::time::Instant::now();
        let boxes = self.detect(img)?;
        tracing::debug!(
            "meiki det: {} lines in {} ms",
            boxes.len(),
            t.elapsed().as_millis()
        );
        if let Some(pp) = &mut self.ppocr {
            // PP-OCR's recognizer was trained on DB boxes, which are looser.
            let quads: Vec<[[f32; 2]; 4]> = boxes
                .iter()
                .map(|b| {
                    let pad = ((b[3] - b[1]).min(b[2] - b[0]) * 0.1).round();
                    let (x1, y1) = ((b[0] - pad).max(0.0), (b[1] - pad).max(0.0));
                    let (x2, y2) = (
                        (b[2] + pad).min(img.width as f32),
                        (b[3] + pad).min(img.height as f32),
                    );
                    [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                })
                .collect();
            return pp.read_boxes(img, &quads);
        }
        self.read(img, &boxes)
    }
}
