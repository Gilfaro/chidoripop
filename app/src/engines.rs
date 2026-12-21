//! Builds OCR engines by name and runs the shared pre/post-processing.

use crate::config::{Config, EngineKind};
use anyhow::{Result, bail};
use chidoripop_core::{BgraImage, OcrEngine, OcrResult, layout};
use std::time::{Duration, Instant};

pub fn create(kind: EngineKind, cfg: &Config) -> Result<Box<dyn OcrEngine>> {
    let _ = cfg;
    match kind {
        #[cfg(feature = "oneocr")]
        EngineKind::OneOcr => Ok(Box::new(chidoripop_ocr_oneocr::OneOcr::new(
            cfg.oneocr.dir.as_deref(),
        )?)),
        #[cfg(feature = "screenai")]
        EngineKind::ScreenAi => Ok(Box::new(chidoripop_ocr_screenai::ScreenAi::new(
            cfg.screenai.dir.as_deref(),
            cfg.screenai.light_mode,
        )?)),
        #[cfg(feature = "onnx")]
        EngineKind::PpOcr => Ok(Box::new(chidoripop_ocr_onnx::PpOcr::new(&cfg.ppocr)?)),
        #[cfg(feature = "onnx")]
        EngineKind::Meiki => Ok(Box::new(chidoripop_ocr_onnx::Meiki::new(
            &cfg.meiki, &cfg.ppocr,
        )?)),
        #[cfg(feature = "onnx")]
        EngineKind::Vocr => Ok(Box::new(chidoripop_ocr_onnx::Meiki::with_vocr(
            &cfg.meiki, &cfg.vocr, &cfg.ppocr,
        )?)),
        #[allow(unreachable_patterns)]
        other => bail!("engine {other:?} is not compiled in"),
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Timings {
    pub pre: Duration,
    pub ocr: Duration,
    pub post: Duration,
}

/// Runs an engine with the shared steps: optional downscale to
/// `max_side`, OCR, coordinate mapping back, layout.
pub fn run(
    engine: &mut dyn OcrEngine,
    img: &BgraImage,
    cfg: &Config,
) -> Result<(OcrResult, Timings)> {
    let t0 = Instant::now();
    let (work, scale) = img.fit_within(cfg.ocr.max_side)?;
    let t1 = Instant::now();
    let mut result = engine.recognize(&work)?;
    let t2 = Instant::now();
    #[allow(clippy::float_cmp, reason = "exactly 1.0 when nothing scales")]
    if scale != 1.0 {
        result.scale(scale, scale);
    }
    result.width = img.width;
    result.height = img.height;
    layout::finish(&mut result, &cfg.layout);
    let t3 = Instant::now();
    Ok((
        result,
        Timings {
            pre: t1 - t0,
            ocr: t2 - t1,
            post: t3 - t2,
        },
    ))
}
