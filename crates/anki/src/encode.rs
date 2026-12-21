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
            let mem =
                webp::Encoder::from_rgb(&rgb, img.width, img.height).encode(f32::from(quality));
            Ok(mem.to_vec())
        }
        ImageFormat::Avif => {
            let rgb = img.to_rgb();
            let px: &[rgb::RGB8] = rgb::FromSlice::as_rgb(rgb.as_slice());
            let enc = ravif::Encoder::new()
                .with_quality(f32::from(quality))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A 1600×900 picture with gradients and hard edges, like a game frame.
    fn sample() -> BgraImage {
        let (w, h) = (1600u32, 900u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let edge = (x / 40 + y / 40) % 2 == 0 && y > 700;
                rgba.extend_from_slice(&[
                    (x * 255 / w) as u8,
                    (y * 255 / h) as u8,
                    if edge { 255 } else { 60 },
                    255,
                ]);
            }
        }
        BgraImage::from_rgba(w, h, rgba)
    }

    /// Width and height from the AVIF `ispe` box.
    fn avif_size(data: &[u8]) -> Option<(u32, u32)> {
        let i = data.windows(4).position(|b| b == b"ispe")?;
        let be = |o: usize| u32::from_be_bytes(data[o..o + 4].try_into().unwrap());
        Some((be(i + 8), be(i + 12)))
    }

    #[test]
    #[allow(clippy::print_stderr, reason = "timings of the optional real image")]
    fn encodes_avif_and_webp_with_downscale() {
        let img = sample();
        let avif = encode(&img, ImageFormat::Avif, 80, 1280, 0, 9).unwrap();
        assert_eq!(&avif[4..8], b"ftyp");
        assert_eq!(&avif[8..12], b"avif");
        assert_eq!(avif_size(&avif), Some((1280, 720)));

        let webp = encode(&img, ImageFormat::Webp, 80, 1280, 0, 9).unwrap();
        assert_eq!(&webp[0..4], b"RIFF");
        assert_eq!(&webp[8..12], b"WEBP");

        // Keep them for an outside decoder: CHIDORIPOP_ENCODE_OUT=<dir>.
        if let Ok(dir) = std::env::var("CHIDORIPOP_ENCODE_OUT") {
            let dir = std::path::Path::new(&dir);
            std::fs::write(dir.join("sample.avif"), &avif).unwrap();
            std::fs::write(dir.join("sample.webp"), &webp).unwrap();
            if let Ok(src) = std::env::var("CHIDORIPOP_ENCODE_SRC") {
                let real = BgraImage::load(src).unwrap();
                for (f, ext) in [(ImageFormat::Avif, "avif"), (ImageFormat::Webp, "webp")] {
                    let t = std::time::Instant::now();
                    let out = encode(&real, f, 80, 1280, 0, 9).unwrap();
                    eprintln!("real {ext}: {} bytes in {:?}", out.len(), t.elapsed());
                    std::fs::write(dir.join(format!("real.{ext}")), out).unwrap();
                }
            }
        }
    }
}
