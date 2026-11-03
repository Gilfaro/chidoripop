//! Shared types for chidoripop: images, OCR results, the engine trait and layout.

pub mod geom;
pub mod image;
pub mod layout;
pub mod text;

pub use geom::{Quad, Rect};
pub use image::BgraImage;

use serde::{Deserialize, Serialize};

/// One recognized character (or grapheme) with its box in image pixels.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Glyph {
    #[serde(rename = "c")]
    pub ch: String,
    #[serde(rename = "r")]
    pub rect: Rect,
}

/// One text line. `glyphs` concatenated equals `text` (after layout).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Line {
    pub text: String,
    pub quad: Quad,
    pub vertical: bool,
    pub glyphs: Vec<Glyph>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// Block (paragraph) index after layout; engines may pre-fill a hint.
    #[serde(rename = "b", default, skip_serializing_if = "Option::is_none")]
    pub block: Option<i32>,
}

impl Line {
    pub fn new(text: impl Into<String>, quad: Quad) -> Self {
        Self {
            text: text.into(),
            quad,
            vertical: false,
            glyphs: Vec::new(),
            confidence: None,
            block: None,
        }
    }
    pub fn rect(&self) -> Rect {
        self.quad.bounds()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct OcrResult {
    pub width: u32,
    pub height: u32,
    pub lines: Vec<Line>,
}

impl OcrResult {
    pub fn text(&self) -> String {
        self.lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Offsets every coordinate (used when OCR ran on a crop).
    pub fn translate(&mut self, dx: f32, dy: f32) {
        for line in &mut self.lines {
            line.quad = line.quad.translate(dx, dy);
            for g in &mut line.glyphs {
                g.rect.x += dx;
                g.rect.y += dy;
            }
        }
    }

    /// Scales every coordinate (used when OCR ran on a resized image).
    pub fn scale(&mut self, sx: f32, sy: f32) {
        for line in &mut self.lines {
            line.quad = line.quad.scale(sx, sy);
            for g in &mut line.glyphs {
                g.rect = g.rect.scale(sx, sy);
            }
        }
    }
}

/// An OCR engine. Engines are created once and kept warm.
pub trait OcrEngine: Send {
    fn name(&self) -> &'static str;
    /// Recognizes text. Coordinates in the result are in `img` pixels.
    /// Engines must return raw lines; [`layout::finish`] fills glyphs,
    /// direction, furigana and order afterwards.
    fn recognize(&mut self, img: &BgraImage) -> anyhow::Result<OcrResult>;
}
