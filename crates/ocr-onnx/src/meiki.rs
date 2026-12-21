//! meikiocr (rtr46/meikiocr): a DETR-style line detector and a recognizer
//! that returns each character with its own box, trained on Japanese game
//! text. Port of the reference `meikiocr/ocr.py` (same pre/post-processing).
//!
//! `recognizer = "ppocr"` pairs the meiki detector with the PP-OCR
//! recognizer (lines longer than 48 characters, or a different trade-off).
//! The `vocr` engine (`Meiki::with_vocr`) reads horizontal lines with
//! vita-vn-ocr's VOCR recognizer and vertical ones with meiki's.

use crate::mida::Mida;
use crate::textspot::Textspot;
use crate::vocr::{Vocr, VocrConfig, VocrDetector, VocrVertical};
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

/// The line detector of the meiki engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MeikiDetector {
    #[default]
    Meiki,
    /// rtr46/mida: meiki's author's experimental line detector (smaller,
    /// faster; horizontal and vertical lines).
    Mida,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MeikiConfig {
    /// Default: `models/meiki` next to the exe, in the working dir, or in %APPDATA%\popup.
    pub model_dir: Option<std::path::PathBuf>,
    pub det_model: String,
    pub rec_model: String,
    pub vrec_model: String,
    /// "meiki" (default) or "mida" (`mida_model`, in `model_dir`).
    pub detector: MeikiDetector,
    /// mida's model; also `[vocr] detector = "mida"`'s.
    pub mida_model: String,
    pub det_threshold: f32,
    pub rec_threshold: f32,
    pub recognizer: MeikiRecognizer,
    pub rec_batch: usize,
    // Runtime, threads and DirectML come from [ppocr].
}

/// mida's model (rtr46/mida).
pub const MIDA_MODEL: &str = "mida_l_alpha_v0.0.3.onnx";
/// mida models older versions wrote as the default.
const LEGACY_MIDA: [&str; 1] = ["mida_l_alpha_v0.0.1.onnx"];

impl MeikiConfig {
    /// Points a config from an older version at the current mida model.
    /// Returns whether anything changed.
    pub fn migrate(&mut self) -> bool {
        let old = LEGACY_MIDA.contains(&self.mida_model.as_str());
        if old {
            self.mida_model = MIDA_MODEL.into();
        }
        old
    }
}

impl Default for MeikiConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            det_model: "meiki.text.detect.v0.1.960x544.onnx".into(),
            rec_model: "meiki.text.rec.v0.960x32.onnx".into(),
            vrec_model: "meiki.text.rec.v0.vertical.32x480.onnx".into(),
            detector: MeikiDetector::Meiki,
            mida_model: MIDA_MODEL.into(),
            det_threshold: 0.5,
            rec_threshold: 0.1,
            recognizer: MeikiRecognizer::Meiki,
            rec_batch: 8,
        }
    }
}

pub struct Meiki {
    /// meiki's detector, unless textspot replaces it.
    det: Option<Model>,
    textspot: Option<Textspot>,
    mida: Option<Mida>,
    rec: Option<Model>,
    vrec: Option<Model>,
    ppocr: Option<PpOcr>,
    vocr: Option<Vocr>,
    /// PP-OCR's recognizer for the VOCR engine's vertical lines.
    pp_vertical: Option<PpOcr>,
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
        Self::load(cfg, None, onnx)
    }

    /// meiki's detector, VOCR for horizontal lines, meiki's vertical recognizer.
    pub fn with_vocr(cfg: &MeikiConfig, vocr: &VocrConfig, onnx: &PpOcrConfig) -> Result<Self> {
        Self::load(cfg, Some(vocr), onnx)
    }

    fn load(cfg: &MeikiConfig, vocr: Option<&VocrConfig>, onnx: &PpOcrConfig) -> Result<Self> {
        let runtime = locate(
            onnx.runtime.as_deref(),
            "runtime/chidoripop_onnxruntime.dll",
        )?;
        let meiki_dir = || {
            locate(cfg.model_dir.as_deref(), "models/meiki")
                .context("meiki models missing (run scripts/fetch-models.ps1 -Meiki)")
        };
        let env = environment(&runtime)?;
        // D-FINE meiki models fail on WebGPU (ORT 1.27.0 rejects their 1D
        // `/model/decoder/decoder/integral/MatMul` tensor), and textspot
        // (213 KB) / VOCR (2.5 MB, unbatched per line) are 2–3× slower on
        // WebGPU than CPU due to per-dispatch GPU overhead: keep them on CPU.
        let cpu = PpOcrConfig {
            webgpu: false,
            ..onnx.clone()
        };
        let load =
            |file: &str| -> Result<Model> { Model::load(env, &meiki_dir()?.join(file), &cpu) };
        // mida is bit-identical and ~2.2× faster on WebGPU: follow [ppocr] webgpu.
        let mida_cfg = onnx;
        if let Some(v) = vocr {
            let vdir = locate(v.model_dir.as_deref(), "models/vocr")
                .context("VOCR model missing (tray → OCR engine → Download)")?;
            let (det, textspot, mida) = match v.detector {
                VocrDetector::Meiki => (Some(load(&cfg.det_model)?), None, None),
                VocrDetector::Textspot => (
                    None,
                    Some(Textspot::load(env, &vdir.join(&v.det_model), &cpu)?),
                    None,
                ),
                VocrDetector::Mida => (
                    None,
                    None,
                    Some(Mida::load(
                        env,
                        &meiki_dir()?.join(&cfg.mida_model),
                        mida_cfg,
                    )?),
                ),
            };
            let pp_vertical = v.vertical == VocrVertical::Ppocr;
            return Ok(Self {
                det,
                textspot,
                mida,
                rec: None,
                vrec: if pp_vertical {
                    None
                } else {
                    Some(load(&cfg.vrec_model)?)
                },
                ppocr: None,
                vocr: Some(Vocr::load(env, &vdir.join(&v.rec_model), &cpu)?),
                pp_vertical: if pp_vertical {
                    Some(PpOcr::new_rec_only(onnx)?)
                } else {
                    None
                },
                cfg: cfg.clone(),
            });
        }
        let (rec, vrec, ppocr) = match cfg.recognizer {
            MeikiRecognizer::Meiki => (
                Some(load(&cfg.rec_model)?),
                Some(load(&cfg.vrec_model)?),
                None,
            ),
            MeikiRecognizer::Ppocr => (None, None, Some(PpOcr::new_rec_only(onnx)?)),
        };
        let (det, mida) = match cfg.detector {
            MeikiDetector::Meiki => (Some(load(&cfg.det_model)?), None),
            MeikiDetector::Mida => (
                None,
                Some(Mida::load(
                    env,
                    &meiki_dir()?.join(&cfg.mida_model),
                    mida_cfg,
                )?),
            ),
        };
        Ok(Self {
            det,
            textspot: None,
            mida,
            rec,
            vrec,
            ppocr,
            vocr: None,
            pp_vertical: None,
            cfg: cfg.clone(),
        })
    }

    /// Line boxes `[x1, y1, x2, y2]` in image pixels, top to bottom, and
    /// whether each is vertical.
    fn detect(&mut self, img: &BgraImage) -> Result<(Vec<[f32; 4]>, Vec<bool>)> {
        if let Some(ts) = &mut self.textspot {
            let grey: Vec<u8> = img
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| {
                    ((77 * u32::from(p[2]) + 150 * u32::from(p[1]) + 29 * u32::from(p[0])) >> 8)
                        as u8
                })
                .collect();
            let mut found = ts.detect(&grey, img.width as usize, img.height as usize)?;
            found.sort_by(|a, b| a.y0.total_cmp(&b.y0));
            // Vertical lines go to meiki's recognizer, which was trained on
            // meiki's looser boxes: grow textspot's tight ink boxes a little.
            let pad = (4.0 * img.height as f32 / 544.0).round().max(2.0);
            let (w, h) = (img.width as f32, img.height as f32);
            return Ok(found
                .iter()
                .map(|b| {
                    let p = if b.vertical { pad } else { 0.0 };
                    (
                        [
                            (b.x0 - p).max(0.0).floor(),
                            (b.y0 - p).max(0.0).floor(),
                            (b.x1 + p).min(w).ceil(),
                            (b.y1 + p).min(h).ceil(),
                        ],
                        b.vertical,
                    )
                })
                .filter(|(b, _)| b[2] - b[0] >= 2.0 && b[3] - b[1] >= 2.0)
                .unzip());
        }
        if let Some(m) = &mut self.mida {
            // Already padded (vita-vn-ocr's frame pad), rounded outward.
            return Ok(m
                .detect(img)?
                .iter()
                .map(|b| {
                    (
                        [b.x0.floor(), b.y0.floor(), b.x1.ceil(), b.y1.ceil()],
                        b.vertical,
                    )
                })
                .filter(|(b, _)| b[2] - b[0] >= 2.0 && b[3] - b[1] >= 2.0)
                .unzip());
        }
        let det = self.det.as_mut().ok_or_else(|| anyhow!("no detector"))?;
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
        let outputs = ortx(det.session.run(ort::inputs![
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
        let vert = out.iter().map(|b| b[3] - b[1] > b[2] - b[0]).collect();
        Ok((out, vert))
    }

    fn read(&mut self, img: &BgraImage, boxes: &[[f32; 4]], vert: &[bool]) -> Result<OcrResult> {
        let mut result = OcrResult {
            width: img.width,
            height: img.height,
            lines: Vec::new(),
        };
        let (h_lines, v_lines): (Vec<usize>, Vec<usize>) =
            (0..boxes.len()).partition(|&i| !vert[i]);
        let mut chars: Vec<Vec<Cand>> = (0..boxes.len()).map(|_| Vec::new()).collect();
        let mut vocr_lines: Vec<(usize, Rect, crate::vocr::VocrLine)> = Vec::new();
        if let Some(vocr) = &mut self.vocr {
            // vita-vn-ocr's crops: meiki boxes plus max(2, round(4 H / 544))
            // px; textspot's tight boxes plus its "k6v4" pad (6 across the
            // line's ends, 4 above and below, at 544 px).
            let k = |n: f32| (n * img.height as f32 / 544.0).round_ties_even().max(2.0);
            let (px, py) = if self.mida.is_some() {
                // mida's boxes carry their pad already.
                (0.0, 0.0)
            } else if self.textspot.is_some() {
                (k(6.0), k(4.0))
            } else {
                (k(4.0), k(4.0))
            };
            for &i in &h_lines {
                let b = boxes[i];
                let x1 = (b[0] - px).floor().max(0.0);
                let y1 = (b[1] - py).floor().max(0.0);
                let x2 = (b[2] + px).ceil().min(img.width as f32);
                let y2 = (b[3] + py).ceil().min(img.height as f32);
                if x2 - x1 < 2.0 || y2 - y1 < 2.0 {
                    continue;
                }
                let crop = img.crop(x1 as i32, y1 as i32, (x2 - x1) as u32, (y2 - y1) as u32);
                vocr_lines.push((i, Rect::new(x1, y1, x2 - x1, y2 - y1), vocr.read(&crop)?));
            }
        }
        let h_lines = if self.vocr.is_some() {
            Vec::new()
        } else {
            h_lines
        };
        if let Some(pp) = self.pp_vertical.as_mut().filter(|_| !v_lines.is_empty()) {
            // PP-OCR's recognizer was trained on DB boxes, which are looser.
            let quads: Vec<[[f32; 2]; 4]> =
                v_lines.iter().map(|&i| loose_quad(boxes[i], img)).collect();
            let vert = vec![true; quads.len()];
            result
                .lines
                .extend(pp.read_boxes_as(img, &quads, Some(&vert))?.lines);
        }
        let v_lines = if self.pp_vertical.is_some() {
            Vec::new()
        } else {
            v_lines
        };
        for (lines, vertical) in [(h_lines, false), (v_lines, true)] {
            if lines.is_empty() {
                continue;
            }
            let crops = crops(boxes, &lines, vertical);
            for chunk in crops.chunks(self.cfg.rec_batch.max(1)) {
                self.recognize_chunk(img, chunk, vertical, &mut chars)?;
            }
        }
        for (i, crop, line) in vocr_lines {
            if line.chars.iter().all(|(c, _)| c.trim().is_empty()) {
                continue;
            }
            let b = boxes[i];
            let rect = Rect::new(b[0], b[1], b[2] - b[0], b[3] - b[1]);
            let centers: Vec<(String, f32)> = line
                .chars
                .into_iter()
                .map(|(c, x)| (c, x + crop.x - rect.x))
                .collect();
            let quad = Quad([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]);
            let mut l = Line::new(
                centers.iter().map(|(c, _)| c.as_str()).collect::<String>(),
                quad,
            );
            l.confidence = Some(line.conf);
            l.glyphs = place_glyphs(rect, false, &centers);
            result.lines.push(l);
        }
        for (i, mut cands) in chars.into_iter().enumerate() {
            if cands.is_empty() {
                continue;
            }
            let b = boxes[i];
            let vertical = vert[i];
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
                .map(|(ch, c)| (ch.to_string(), f32::midpoint(c.a, c.b) - start))
                .collect();
            let conf = accepted.iter().map(|c| c.conf).sum::<f32>() / accepted.len().max(1) as f32;
            let quad = Quad([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]);
            let mut line = Line::new(text.iter().collect::<String>(), quad);
            line.vertical = vertical;
            line.confidence = Some(conf);
            line.glyphs = place_glyphs(rect, vertical, &centers);
            result.lines.push(line);
        }
        // Detector boxes can run past the text (mida's by a line's thickness
        // at each end): the line box ends where its glyphs do.
        for l in &mut result.lines {
            trim_to_glyphs(l);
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
        let model = if vertical {
            self.vrec.as_mut()
        } else {
            self.rec.as_mut()
        }
        .ok_or_else(|| anyhow!("no meiki recognizer"))?;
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
                let rect = if vertical {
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
                } else {
                    if x1 >= c.eff_w {
                        continue;
                    }
                    (x1, x2) = (x1.min(c.eff_w), x2.min(c.eff_w));
                    let (sx, sy) = (c.w / c.eff_w, c.h / REC_H as f32);
                    Rect::new(c.x + x1 * sx, c.y + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)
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

/// Shrinks an axis-aligned line box along its reading axis to its glyphs.
fn trim_to_glyphs(l: &mut Line) {
    let (Some(first), Some(last)) = (l.glyphs.first(), l.glyphs.last()) else {
        return;
    };
    let q = &mut l.quad.0;
    if l.vertical {
        let (y0, y1) = (first.rect.y, last.rect.bottom());
        if y1 > y0 {
            (q[0][1], q[1][1], q[2][1], q[3][1]) = (y0, y0, y1, y1);
        }
    } else {
        let (x0, x1) = (first.rect.x, last.rect.right());
        if x1 > x0 {
            (q[0][0], q[1][0], q[2][0], q[3][0]) = (x0, x1, x1, x0);
        }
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

/// A detector box grown by a tenth of its thickness, as PP-OCR's recognizer
/// expects (DB boxes are looser than meiki's).
fn loose_quad(b: [f32; 4], img: &BgraImage) -> [[f32; 2]; 4] {
    let pad = ((b[3] - b[1]).min(b[2] - b[0]) * 0.1).round();
    let (x1, y1) = ((b[0] - pad).max(0.0), (b[1] - pad).max(0.0));
    let (x2, y2) = (
        (b[2] + pad).min(img.width as f32),
        (b[3] + pad).min(img.height as f32),
    );
    [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
}

/// Writes BGR / 255 (the reference feeds `OpenCV`'s BGR array) into a CHW view at (ox, oy).
fn fill(dst: &mut ndarray::ArrayViewMut3<f32>, img: &BgraImage, ox: usize, oy: usize) {
    let (w, h) = (img.width as usize, img.height as usize);
    for y in 0..h {
        let row = &img.data[y * w * 4..][..w * 4];
        for (x, px) in row.as_chunks::<4>().0.iter().enumerate() {
            for c in 0..3 {
                dst[[c, oy + y, ox + x]] = f32::from(px[c]) / 255.0;
            }
        }
    }
}

impl OcrEngine for Meiki {
    fn name(&self) -> &'static str {
        if self.vocr.is_some() { "vocr" } else { "meiki" }
    }

    fn recognize(&mut self, img: &BgraImage) -> Result<OcrResult> {
        if img.width < 4 || img.height < 4 {
            bail!("image too small");
        }
        let t = std::time::Instant::now();
        let (boxes, vert) = self.detect(img)?;
        tracing::debug!(
            "meiki det: {} lines in {} ms",
            boxes.len(),
            t.elapsed().as_millis()
        );
        if let Some(pp) = &mut self.ppocr {
            // PP-OCR's recognizer was trained on DB boxes, which are looser.
            let quads: Vec<[[f32; 2]; 4]> = boxes.iter().map(|&b| loose_quad(b, img)).collect();
            // mida knows each line's orientation; meiki's boxes leave it to
            // PP-OCR's aspect rule ([ppocr] vertical_ratio).
            let orient = self.mida.is_some().then_some(vert.as_slice());
            let mut result = pp.read_boxes_as(img, &quads, orient)?;
            for l in &mut result.lines {
                trim_to_glyphs(l);
            }
            return Ok(result);
        }
        self.read(img, &boxes, &vert)
    }

    fn has_text_in_roi(&mut self, img: &BgraImage, roi: Rect) -> Result<Option<bool>> {
        if img.width < 4 || img.height < 4 || roi.w <= 0.0 || roi.h <= 0.0 {
            return Ok(Some(false));
        }
        let (boxes, _) = self.detect(img)?;
        let pad = 24.0f32;
        let (rx0, ry0) = (roi.x - pad, roi.y - pad);
        let (rx1, ry1) = (roi.x + roi.w + pad, roi.y + roi.h + pad);
        let found = boxes
            .iter()
            .any(|b| b[0] < rx1 && b[2] > rx0 && b[1] < ry1 && b[3] > ry0);
        Ok(Some(found))
    }
}
