use anyhow::{Context, Result, bail};
use fast_image_resize as fr;

/// Tightly packed 8-bit BGRA image (stride = width * 4), the format both
/// GDI and Windows Graphics Capture hand us and OneOCR wants.
#[derive(Clone)]
pub struct BgraImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl std::fmt::Debug for BgraImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BgraImage({}x{})", self.width, self.height)
    }
}

impl BgraImage {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self> {
        if data.len() != (width as usize) * (height as usize) * 4 {
            bail!(
                "BGRA buffer size {} does not match {}x{}",
                data.len(),
                width,
                height
            );
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn stride(&self) -> usize {
        self.width as usize * 4
    }

    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let img = image::open(path)
            .with_context(|| format!("opening {}", path.display()))?
            .to_rgba8();
        Ok(Self::from_rgba(img.width(), img.height(), img.into_raw()))
    }

    pub fn from_rgba(width: u32, height: u32, mut rgba: Vec<u8>) -> Self {
        for px in rgba.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
        Self {
            width,
            height,
            data: rgba,
        }
    }

    pub fn to_rgba(&self) -> Vec<u8> {
        let mut out = self.data.clone();
        for px in out.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
            px[3] = 255;
        }
        out
    }

    pub fn to_rgb(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.width as usize * self.height as usize * 3);
        for px in self.data.as_chunks::<4>().0 {
            out.extend_from_slice(&[px[2], px[1], px[0]]);
        }
        out
    }

    pub fn save_png(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        image::save_buffer(
            path,
            &self.to_rgba(),
            self.width,
            self.height,
            image::ExtendedColorType::Rgba8,
        )?;
        Ok(())
    }

    /// Crops to the given rectangle (clamped to the image).
    pub fn crop(&self, x: i32, y: i32, w: u32, h: u32) -> Self {
        let x0 = x.clamp(0, self.width as i32) as usize;
        let y0 = y.clamp(0, self.height as i32) as usize;
        let x1 = (x + w as i32).clamp(0, self.width as i32) as usize;
        let y1 = (y + h as i32).clamp(0, self.height as i32) as usize;
        let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        let mut data = Vec::with_capacity(cw * ch * 4);
        let stride = self.stride();
        for row in y0..y1 {
            data.extend_from_slice(&self.data[row * stride + x0 * 4..row * stride + x1 * 4]);
        }
        Self {
            width: cw as u32,
            height: ch as u32,
            data,
        }
    }

    /// SIMD resize (bilinear for upscaling, area-like for downscaling).
    pub fn resize(&self, width: u32, height: u32) -> Result<Self> {
        if width == self.width && height == self.height {
            return Ok(self.clone());
        }
        let src =
            fr::images::ImageRef::new(self.width, self.height, &self.data, fr::PixelType::U8x4)?;
        let mut dst = fr::images::Image::new(width, height, fr::PixelType::U8x4);
        let alg = if width < self.width {
            fr::ResizeAlg::Convolution(fr::FilterType::Box)
        } else {
            fr::ResizeAlg::Convolution(fr::FilterType::Bilinear)
        };
        let mut resizer = fr::Resizer::new();
        resizer.resize(&src, &mut dst, &fr::ResizeOptions::new().resize_alg(alg))?;
        Ok(Self {
            width,
            height,
            data: dst.into_vec(),
        })
    }

    /// Scales so that the longer side is at most `max_side` (never upscales).
    /// Returns the image and the factor to map result coordinates back.
    pub fn fit_within(&self, max_side: u32) -> Result<(Self, f32)> {
        let long = self.width.max(self.height);
        if long <= max_side || max_side == 0 {
            return Ok((self.clone(), 1.0));
        }
        let s = max_side as f32 / long as f32;
        let (w, h) = (
            ((self.width as f32 * s).round() as u32).max(1),
            ((self.height as f32 * s).round() as u32).max(1),
        );
        Ok((self.resize(w, h)?, self.width as f32 / w as f32))
    }

    /// Rotates 90° counter-clockwise (top-to-bottom becomes left-to-right).
    pub fn rotate_ccw(&self) -> Self {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut out = vec![0u8; self.data.len()];
        // new image is h x w: new(x', y') = old(x = w-1-y', y = x')
        for y in 0..h {
            for x in 0..w {
                let (nx, ny) = (y, w - 1 - x);
                let s = (y * w + x) * 4;
                let d = (ny * h + nx) * 4;
                out[d..d + 4].copy_from_slice(&self.data[s..s + 4]);
            }
        }
        Self {
            width: h as u32,
            height: w as u32,
            data: out,
        }
    }

    /// True when nearly every pixel is black (failed GDI capture of a GPU window).
    pub fn is_blank(&self) -> bool {
        let step = (self.data.len() / 4 / 4096).max(1);
        let mut lit = 0usize;
        let mut total = 0usize;
        for px in self.data.as_chunks::<4>().0.iter().step_by(step) {
            total += 1;
            if px[0] as u32 + px[1] as u32 + px[2] as u32 > 24 {
                lit += 1;
            }
        }
        lit * 200 < total
    }
}
