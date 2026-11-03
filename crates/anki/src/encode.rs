use anyhow::{Result, anyhow};
use chidoripop_core::BgraImage;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageFormat {
    /// Lossy WebP via libwebp: fast, the default.
    Webp,
    /// AVIF via rav1e: smaller files, slower to encode.
    Avif,
}

impl ImageFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Webp => "webp",
            Self::Avif => "avif",
        }
    }
}

/// Downscales to fit `max_w` × `max_h` (0 = unbounded) and encodes.
pub fn encode(
    img: &BgraImage,
    format: ImageFormat,
    quality: u8,
    max_w: u32,
    max_h: u32,
    avif_speed: u8,
) -> Result<Vec<u8>> {
    let mut s = 1.0f32;
    if max_w > 0 && img.width > max_w {
        s = s.min(max_w as f32 / img.width as f32);
    }
    if max_h > 0 && img.height > max_h {
        s = s.min(max_h as f32 / img.height as f32);
    }
    let scaled;
    let img = if s < 1.0 {
        scaled = img.resize(
            ((img.width as f32 * s).round() as u32).max(1),
            ((img.height as f32 * s).round() as u32).max(1),
        )?;
        &scaled
    } else {
        img
    };
    let quality = quality.clamp(1, 100);
    match format {
        ImageFormat::Webp => {
            let rgb = img.to_rgb();
            let mem = webp::Encoder::from_rgb(&rgb, img.width, img.height).encode(quality as f32);
            Ok(mem.to_vec())
        }
        ImageFormat::Avif => {
            let rgb = img.to_rgb();
            let px: &[rgb::RGB8] = rgb::FromSlice::as_rgb(rgb.as_slice());
            let enc = ravif::Encoder::new()
                .with_quality(quality as f32)
                .with_speed(avif_speed.clamp(1, 10))
                .encode_rgb(imgref::Img::new(
                    px,
                    img.width as usize,
                    img.height as usize,
                ))
                .map_err(|e| anyhow!("AVIF encode: {e}"))?;
            Ok(enc.avif_file)
        }
    }
}
