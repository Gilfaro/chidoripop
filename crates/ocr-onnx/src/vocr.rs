//! VOCR (bee-san/vita-vn-ocr): a small CTC line recognizer for Japanese
//! visual-novel text. This port follows the reference `tools/vocr_onnx.py`:
//! integer luma, inverted when the text is darker than its background,
//! the C runtime's fixed-point bilinear resize to the model's height, a
//! right pad to the stride, greedy CTC, and `vocr_charbox.c`'s character
//! cells.
//!
//! The recognizer reads horizontal lines only. The `Meiki` engine pairs it
//! with meiki's detector (the "R" pipeline in vita-vn-ocr's desktop
//! benchmarks) and keeps meiki's vertical recognizer for vertical lines.

use crate::{Model, PpOcrConfig, ortx};
use anyhow::{Context, Result, anyhow};
use chidoripop_core::BgraImage;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VocrConfig {
    /// Default: `models/vocr` next to the exe, in the working dir, or in %APPDATA%\chidoripop.
    pub model_dir: Option<std::path::PathBuf>,
    /// The recognizer: VOCR6.2 L (largest), N or S, "fast" or "exact" ONNX.
    pub rec_model: String,
    /// Line detector: "meiki" (default: meiki's detector, any layout) or
    /// "textspot" (vita-vn-ocr's textspot-desktop research detector: tight
    /// boxes, faster, best on dialogue boxes and crop OCR of VN text, weak on
    /// manga and dense pages) or "mida" (rtr46/mida, meiki's author's
    /// experimental detector, `[meiki] mida_model`).
    pub detector: VocrDetector,
    /// The textspot detector's model, in `model_dir`.
    pub det_model: String,
    /// Recognizer for vertical lines (VOCR reads horizontal ones only):
    /// "ppocr" (default: PP-OCR's recognizer, 4.7 % CER on vertical VN
    /// frames, needs the PP-OCR models) or "meiki" (meiki's vertical
    /// recognizer: 25 %, no extra download).
    pub vertical: VocrVertical,
    // The vertical recognizer (and the default detector) come from [meiki];
    // runtime and threads from [ppocr].
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VocrDetector {
    #[default]
    Meiki,
    Textspot,
    /// rtr46/mida (`[meiki] mida_model`): faster than meiki's detector,
    /// finds vertical lines too.
    Mida,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VocrVertical {
    Meiki,
    #[default]
    Ppocr,
}

impl Default for VocrConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            rec_model: "VOCR6.2_L_fast.onnx".into(),
            detector: VocrDetector::Meiki,
            det_model: "textspot_desktop.onnx".into(),
            vertical: VocrVertical::Ppocr,
        }
    }
}

/// One recognized line, in crop pixels.
pub(crate) struct VocrLine {
    /// Characters with their centre along the line.
    pub chars: Vec<(String, f32)>,
    pub conf: f32,
}

pub(crate) struct Vocr {
    model: Model,
    vocab: Vec<String>,
    /// Calibration groups of each class (charbox cells).
    groups: Vec<u8>,
    cal: [i64; 9],
    height: usize,
    stride: usize,
    min_width: usize,
    max_width: usize,
    sections: bool,
}

const Q: i64 = 16;

impl Vocr {
    pub(crate) fn load(
        env: &ort::environment::Environment,
        path: &std::path::Path,
        cfg: &PpOcrConfig,
    ) -> Result<Self> {
        let model = Model::load(env, path, cfg)?;
        let meta = ortx(model.session.metadata())?;
        let get = |k: &str| {
            meta.custom(k)
                .ok_or_else(|| anyhow!("{}: no {k} (not a VOCR ONNX file?)", path.display()))
        };
        if get("vocr.format")? != "1" || get("vocr.kind")? != "recognizer" {
            anyhow::bail!("{}: not a VOCR recognizer of format 1", path.display());
        }
        let num = |k: &str| -> Result<usize> { get(k)?.trim().parse().context(k.to_string()) };
        let vocab: Vec<String> = serde_json::from_str(&get("vocr.vocab")?).context("vocr.vocab")?;
        let cal: Vec<i64> = match meta.custom("vocr.charbox_cal") {
            Some(s) => serde_json::from_str(&s).context("vocr.charbox_cal")?,
            None => vec![0; 9],
        };
        let cal: [i64; 9] = cal
            .try_into()
            .map_err(|_| anyhow!("vocr.charbox_cal: 9 values"))?;
        let groups = vocab.iter().map(|t| char_group(t)).collect();
        let sections = model
            .session
            .inputs()
            .iter()
            .any(|i| i.name() == "head_sections");
        let (height, stride, max_width) = (
            num("vocr.height")?,
            num("vocr.stride")?,
            num("vocr.max_width")?,
        );
        let min_width = num("vocr.min_width").unwrap_or(8);
        drop(meta);
        Ok(Self {
            model,
            vocab,
            groups,
            cal,
            height,
            stride,
            min_width,
            max_width,
            sections,
        })
    }

    /// Reads one horizontal line crop.
    pub(crate) fn read(&mut self, crop: &BgraImage) -> Result<VocrLine> {
        let (w, h) = (crop.width as usize, crop.height as usize);
        let mut grey = luma(crop);
        if line_dark(&grey, w, h) {
            for v in &mut grey {
                *v = 255 - *v;
            }
        }
        let (input, nw) = preprocess(
            &grey,
            w,
            h,
            self.height,
            self.stride,
            self.min_width,
            self.max_width,
        );
        let padded = input.len() / self.height;
        let tensor = ortx(Tensor::from_array((
            [1usize, 1, self.height, padded],
            input.into_boxed_slice(),
        )))?;
        let outputs = if self.sections {
            let s = ortx(Tensor::from_array((
                [0usize; 0],
                vec![true].into_boxed_slice(),
            )))?;
            ortx(self.model.session.run(ort::inputs![
                "grey" => tensor,
                "head_sections" => s,
            ]))?
        } else {
            ortx(self.model.session.run(ort::inputs!["grey" => tensor]))?
        };
        let best: Vec<i64> = match outputs["best"].try_extract_array::<i64>() {
            Ok(a) => a.iter().copied().collect(),
            Err(_) => ortx(outputs["best"].try_extract_array::<i32>())?
                .iter()
                .map(|&v| i64::from(v))
                .collect(),
        };
        let topk = ortx(outputs["topk_logits"].try_extract_array::<f32>())?;
        let k = *topk.shape().last().unwrap_or(&1);
        let topk: Vec<f32> = topk.iter().copied().collect();
        drop(outputs);

        // Greedy CTC: a frame's class is emitted when it's not the blank (0)
        // and differs from the frame before.
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut last = 0i64;
        for (t, &c) in best.iter().enumerate() {
            if c > 0 && c != last && (c as usize) < self.vocab.len() {
                spans.push((c as usize, t));
            }
            last = c;
        }
        let conf = if spans.is_empty() {
            1.0
        } else {
            let frame_conf = |t: usize| {
                let v = &topk[t * k..][..k];
                1.0 / (1.0 + v[1..].iter().map(|x| (x - v[0]).exp()).sum::<f32>())
            };
            spans.iter().map(|&(_, t)| frame_conf(t)).sum::<f32>() / spans.len() as f32
        };
        let centres = self.cells(&spans, w, nw);
        Ok(VocrLine {
            chars: spans
                .iter()
                .zip(centres)
                .map(|(&(c, _), x)| (self.vocab[c].clone(), x))
                .collect(),
            conf,
        })
    }

    /// `vocr_charbox.c`'s calibrated centre of each character, in crop px.
    fn cells(&self, spans: &[(usize, usize)], w: usize, nw: usize) -> Vec<f32> {
        let (w, nw, stride) = (w as i64, nw as i64, self.stride as i64);
        spans
            .iter()
            .map(|&(cls, f0)| {
                let r = Q * (stride * f0 as i64 + stride / 2)
                    + self.cal[0]
                    + self.cal[1 + self.groups[cls] as usize];
                let c = div_round(r * w, nw).clamp(0, w * Q);
                c as f32 / Q as f32
            })
            .collect()
    }
}

fn div_round(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + b / 2) / b
    } else {
        -((-a + b / 2) / b)
    }
}

/// eval/charbox.py's calibration groups.
fn char_group(t: &str) -> u8 {
    const CLOSE: &str = "、。，．」』）】〉》〕｝］〙〗”’";
    const OPEN: &str = "「『（【〈《〔｛［〘〖“‘";
    const DOTS: &str = "…‥・";
    const SMALL: &str =
        "ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶㇰㇱㇲㇳㇴㇵㇶㇷㇸㇹㇺㇻㇼㇽㇾㇿ";
    const LONG: &str = "ー―─～〜－";
    const MARK: &str = "！？♪☆★♥♡※";
    let mut it = t.chars();
    let (Some(ch), None) = (it.next(), it.next()) else {
        return 0;
    };
    for (g, s) in [
        (1, CLOSE),
        (2, OPEN),
        (3, DOTS),
        (4, SMALL),
        (5, LONG),
        (6, MARK),
    ] {
        if s.contains(ch) {
            return g;
        }
    }
    let o = ch as u32;
    if o < 0x80 || (0xFF61..=0xFF9F).contains(&o) {
        7
    } else {
        0
    }
}

/// (77 R + 150 G + 29 B) >> 8 of a BGRA image, as the C runtime.
fn luma(img: &BgraImage) -> Vec<u8> {
    let (w, h) = (img.width as usize, img.height as usize);
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = &img.data[y * img.stride()..][..w * 4];
        for px in row.as_chunks::<4>().0 {
            let (b, g, r) = (u32::from(px[0]), u32::from(px[1]), u32::from(px[2]));
            out.push(((77 * r + 150 * g + 29 * b) >> 8) as u8);
        }
    }
    out
}

/// `vocr_line_dark`: the text is darker than its background (judged
/// against the median of the crop's border).
fn line_dark(g: &[u8], w: usize, h: usize) -> bool {
    if w == 0 || h == 0 {
        return false;
    }
    let mut border: Vec<u8> = Vec::with_capacity(2 * (w + h));
    border.extend_from_slice(&g[..w]);
    border.extend_from_slice(&g[(h - 1) * w..][..w]);
    for y in 0..h {
        border.push(g[y * w]);
        border.push(g[y * w + w - 1]);
    }
    border.sort_unstable();
    let bg = i32::from(border[border.len() / 2]);
    let mut hist = [0usize; 256];
    for &v in g {
        hist[v as usize] += 1;
    }
    let n = w * h;
    let pct = |k: usize| {
        let mut cum = 0;
        for (v, &c) in hist.iter().enumerate() {
            cum += c;
            if cum >= k {
                return v as i32;
            }
        }
        255
    };
    let (lo, hi) = (pct(n * 2 / 100), pct(n * 98 / 100));
    let d = 16.max((hi - lo) / 4);
    let (mut nd, mut nb) = (0usize, 0usize);
    for &v in g {
        let v = i32::from(v);
        if v < bg - d {
            nd += 1;
        } else if v > bg + d {
            nb += 1;
        }
    }
    nd > 8 * nb
}

/// `vocr_resized_width`: round(w * height / h), half to even, clamped.
fn resized_width(w: usize, h: usize, height: usize, min_w: usize, max_w: usize) -> usize {
    let num = w * height;
    let mut q = (2 * num + h) / (2 * h);
    if (2 * num + h).is_multiple_of(2 * h) && q & 1 == 1 {
        q -= 1;
    }
    q.clamp(min_w, max_w)
}

/// `OpenCV` `INTER_LINEAR`'s source indices and fractions for an `n_in` → `n_out` resize.
fn coef(n_out: usize, n_in: usize) -> Vec<(i64, f32)> {
    let scale = 1.0 / (n_out as f64 / n_in as f64);
    (0..n_out)
        .map(|i| {
            let f = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let mut s = f as i64;
            if s as f32 > f {
                s -= 1;
            }
            (s, f - s as f32)
        })
        .collect()
}

/// cvRound: half to even.
fn round_even(v: f32) -> i64 {
    v.round_ties_even() as i64
}

/// The network input (height × padded width, row-major) and the resized
/// width: `runtime/vocr.c`'s fixed-point resize, then a right pad to the
/// stride that repeats the last column.
fn preprocess(
    g: &[u8],
    w: usize,
    h: usize,
    height: usize,
    stride: usize,
    min_w: usize,
    max_w: usize,
) -> (Vec<u8>, usize) {
    let nw = resized_width(w, h, height, min_w, max_w);
    let padded = nw.div_ceil(stride) * stride;
    let rows: Vec<(usize, usize, i64, i64)> = coef(height, h)
        .into_iter()
        .map(|(s, f)| {
            let r0 = s.clamp(0, h as i64 - 1) as usize;
            let r1 = (s + 1).clamp(0, h as i64 - 1) as usize;
            (
                r0,
                r1,
                round_even((1.0 - f) * 2048.0),
                round_even(f * 2048.0),
            )
        })
        .collect();
    let cols: Vec<(usize, usize, i64, i64)> = coef(nw, w)
        .into_iter()
        .map(|(mut s, mut f)| {
            if s < 0 {
                s = 0;
                f = 0.0;
            }
            if s >= w as i64 - 1 {
                s = w as i64 - 1;
                f = 0.0;
            }
            let s = s as usize;
            let s1 = if s + 1 < w { s + 1 } else { s };
            (
                s,
                s1,
                round_even((1.0 - f) * 2048.0),
                round_even(f * 2048.0),
            )
        })
        .collect();
    let mut out = vec![0u8; height * padded];
    for (y, &(r0, r1, b0, b1)) in rows.iter().enumerate() {
        let (p0, p1) = (&g[r0 * w..][..w], &g[r1 * w..][..w]);
        for x in 0..padded {
            let (sx, s1, a0, a1) = cols[x.min(nw - 1)];
            let h0 = i64::from(p0[sx]) * a0 + i64::from(p0[s1]) * a1;
            let h1 = i64::from(p1[sx]) * a0 + i64::from(p1[s1]) * a1;
            let v = (((b0 * (h0 >> 4)) >> 16) + ((b1 * (h1 >> 4)) >> 16) + 2) >> 2;
            out[y * padded + x] = v.clamp(0, 255) as u8;
        }
    }
    (out, nw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_round_half_to_even() {
        assert_eq!(resized_width(100, 32, 32, 8, 1024), 100);
        assert_eq!(resized_width(3, 64, 32, 8, 1024), 8);
        // 5 * 32 / 64 = 2.5 → 2, then clamped to the minimum.
        assert_eq!(resized_width(5, 64, 32, 1, 1024), 2);
        assert_eq!(resized_width(7, 64, 32, 1, 1024), 4);
        assert_eq!(resized_width(100_000, 32, 32, 8, 1024), 1024);
    }

    #[test]
    fn identity_resize_keeps_pixels() {
        let g: Vec<u8> = (0..32 * 16).map(|i| (i * 7 % 256) as u8).collect();
        let (out, nw) = preprocess(&g, 16, 32, 32, 8, 8, 1024);
        assert_eq!(nw, 16);
        assert_eq!(out, g);
    }

    #[test]
    fn dark_text_on_light_background() {
        let (w, h) = (40, 20);
        let mut g = vec![230u8; w * h];
        for y in 6..14 {
            for x in 5..35 {
                if (x + y) % 3 == 0 {
                    g[y * w + x] = 20;
                }
            }
        }
        assert!(line_dark(&g, w, h));
        let inv: Vec<u8> = g.iter().map(|v| 255 - v).collect();
        assert!(!line_dark(&inv, w, h));
    }
}
