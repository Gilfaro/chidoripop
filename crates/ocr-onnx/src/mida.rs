//! mida (rtr46/mida): meiki's author's experimental line detector, a
//! kernel detector at stride 8 that finds horizontal and vertical lines.
//! The decode follows vita-vn-ocr's `eval/mida_det.py` (the author's own is
//! unpublished), with the settings vita-vn-ocr registered: the image fit
//! into 960 × 544 (up or down, no padding), BGR / 255, kernel logit > 0,
//! components of at least two cells, each end grown by the line's
//! thickness, then a pad on the ends (vita-vn-ocr pads all sides; across
//! the line it hurt every recognizer here).
//!
//! Network: `images` (1, 3, h, w) float32, any h and w → `maps`
//! (1, 4, ⌈h/8⌉, ⌈w/8⌉): K (kernel logit, a band along a line's middle),
//! O (orientation logit, > 0 for vertical), A1 / A2 (distance from a cell's
//! centre to the line's near / far edge across it, in stride units).

use crate::{Model, PpOcrConfig, ortx};
use anyhow::Result;
use chidoripop_core::BgraImage;
use ndarray::Array4;
use ort::value::Tensor;

const STRIDE: f32 = 8.0;
const FIT_W: f32 = 960.0;
const FIT_H: f32 = 544.0;
const THRESHOLD: f32 = 0.0;
const MIN_CELLS: usize = 2;
const ALONG: f32 = 1.0;
const FRAME_PAD_BASE: f32 = 4.0;

/// A detected line in image pixels.
pub(crate) struct MidaBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub vertical: bool,
}

pub(crate) struct Mida {
    model: Model,
}

impl Mida {
    pub(crate) fn load(
        env: &ort::environment::Environment,
        path: &std::path::Path,
        cfg: &PpOcrConfig,
    ) -> Result<Self> {
        Ok(Self {
            model: Model::load(env, path, cfg)?,
        })
    }

    /// Lines of `img`, top to bottom.
    pub(crate) fn detect(&mut self, img: &BgraImage) -> Result<Vec<MidaBox>> {
        let (w, h) = (img.width as f32, img.height as f32);
        let s = (FIT_W / w).min(FIT_H / h);
        let ch = ((h * s).round() as u32).max(1);
        let cw = ((w * ch as f32 / h).round() as u32).max(1);
        let resized = img.resize(cw, ch)?;
        let (cwu, chu) = (cw as usize, ch as usize);
        let mut input = Array4::<f32>::zeros((1, 3, chu, cwu));
        for y in 0..chu {
            let row = &resized.data[y * resized.stride()..][..cwu * 4];
            for (x, px) in row.as_chunks::<4>().0.iter().enumerate() {
                for c in 0..3 {
                    // BGRA → BGR planes.
                    input[[0, c, y, x]] = px[c] as f32 / 255.0;
                }
            }
        }
        let outputs = ortx(
            self.model
                .session
                .run(ort::inputs!["images" => ortx(Tensor::from_array(input))?]),
        )?;
        let maps = ortx(outputs["maps"].try_extract_array::<f32>())?;
        let (mh, mw) = (maps.shape()[2], maps.shape()[3]);
        let at = |c: usize, i: usize| maps[[0, c, i / mw, i % mw]];
        let (fx, fy) = (cw as f32 / w, ch as f32 / h);
        let pad = (FRAME_PAD_BASE * h / 544.0).round().max(2.0);

        // 4-connected components of K > threshold.
        let mut seen = vec![false; mh * mw];
        let mut out = Vec::new();
        let mut stack = Vec::new();
        let mut comp = Vec::new();
        for start in 0..mh * mw {
            if seen[start] || at(0, start) <= THRESHOLD {
                continue;
            }
            seen[start] = true;
            stack.push(start);
            comp.clear();
            while let Some(i) = stack.pop() {
                comp.push(i);
                let (r, c) = (i / mw, i % mw);
                let mut visit = |j: usize| {
                    if !seen[j] && at(0, j) > THRESHOLD {
                        seen[j] = true;
                        stack.push(j);
                    }
                };
                if r > 0 {
                    visit(i - mw);
                }
                if r + 1 < mh {
                    visit(i + mw);
                }
                if c > 0 {
                    visit(i - 1);
                }
                if c + 1 < mw {
                    visit(i + 1);
                }
            }
            if comp.len() < MIN_CELLS {
                continue;
            }
            let vertical = comp.iter().map(|&i| at(1, i)).sum::<f32>() > 0.0;
            let (mut near, mut far) = (0.0f32, 0.0f32);
            let (mut lo, mut hi) = (usize::MAX, 0usize);
            for &i in &comp {
                let (r, c) = (i / mw, i % mw);
                let (across, along) = if vertical { (c, r) } else { (r, c) };
                let centre = STRIDE * across as f32 + (STRIDE - 1.0) / 2.0;
                near += centre - STRIDE * at(2, i);
                far += centre + STRIDE * at(3, i);
                lo = lo.min(along);
                hi = hi.max(along);
            }
            let n = comp.len() as f32;
            let (near, far) = (near / n, far / n);
            if far <= near {
                continue;
            }
            let t = ALONG * (far - near);
            let (lo, hi) = (STRIDE * lo as f32 - t, STRIDE * (hi + 1) as f32 + t);
            let (x0, x1, y0, y1) = if vertical {
                (near / fx, far / fx, lo / fy, hi / fy)
            } else {
                (lo / fx, hi / fx, near / fy, far / fy)
            };
            // The pad goes on the line's ends only: across the line it
            // reached into the next column (or ruby) and cost meiki's
            // vertical recognizer half its accuracy (36 → 15 % CER).
            let (px, py) = if vertical { (0.0, pad) } else { (pad, 0.0) };
            let b = MidaBox {
                x0: (x0 - px).max(0.0),
                y0: (y0 - py).max(0.0),
                x1: (x1 + px).min(w),
                y1: (y1 + py).min(h),
                vertical,
            };
            if b.x1 - b.x0 >= 1.0 && b.y1 - b.y0 >= 1.0 {
                out.push(b);
            }
        }
        out.sort_by(|a, b| a.y0.total_cmp(&b.y0).then(a.x0.total_cmp(&b.x0)));
        Ok(out)
    }
}
