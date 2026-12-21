use anyhow::{Context, Result, bail};
use fast_image_resize as fr;
use std::cell::RefCell;

thread_local! {
    static RESIZER: RefCell<fr::Resizer> = RefCell::new(fr::Resizer::new());
}

/// Tightly packed 8-bit BGRA image (stride = width * 4), the format both
/// GDI and Windows Graphics Capture hand us and `OneOCR` wants.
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
    #[must_use]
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
        RESIZER.with(|cell| {
            cell.borrow_mut()
                .resize(&src, &mut dst, &fr::ResizeOptions::new().resize_alg(alg))
        })?;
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
    #[must_use]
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

    /// Extracts an upright de-skewed crop from an oriented 4-point quad
    /// (`[TL, TR, BR, BL]`) when tilted `~4.5°..35°`, returning `None` for
    /// nearly axis-aligned or degenerate quads.
    #[must_use]
    pub fn warp_quad(&self, quad: [[f32; 2]; 4]) -> Option<Self> {
        if self.width < 2 || self.height < 2 {
            return None;
        }
        let [p0, p1, _, p3] = quad;
        let u = [p1[0] - p0[0], p1[1] - p0[1]];
        let v = [p3[0] - p0[0], p3[1] - p0[1]];
        let uw = u[0].hypot(u[1]);
        let vh = v[0].hypot(v[1]);
        if uw < 4.0 || vh < 4.0 || u[0] <= 0.0 || v[1] <= 0.0 {
            return None;
        }
        let tilt = (u[1].abs() / uw).max(v[0].abs() / vh);
        if !(0.08..=0.58).contains(&tilt) {
            return None;
        }
        let cross = (u[0] * v[1] - u[1] * v[0]).abs() / (uw * vh);
        if cross < 0.85 {
            return None;
        }

        let out_w = (uw.round() as u32).clamp(2, 4096);
        let out_h = (vh.round() as u32).clamp(2, 4096);
        let mut out = vec![255u8; (out_w as usize) * (out_h as usize) * 4];
        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;
        let stride = self.stride();
        let inv_w = 1.0 / out_w as f32;
        let inv_h = 1.0 / out_h as f32;

        for dy in 0..out_h as usize {
            let tv = (dy as f32 + 0.5) * inv_h;
            let bx = p0[0] + tv * v[0];
            let by = p0[1] + tv * v[1];
            let dst_row = dy * (out_w as usize) * 4;
            for dx in 0..out_w as usize {
                let tu = (dx as f32 + 0.5) * inv_w;
                let sx = (bx + tu * u[0]).clamp(0.0, max_x);
                let sy = (by + tu * u[1]).clamp(0.0, max_y);
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let x1 = (x0 + 1).min(self.width as usize - 1);
                let y1 = (y0 + 1).min(self.height as usize - 1);
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let p00 = y0 * stride + x0 * 4;
                let p10 = y0 * stride + x1 * 4;
                let p01 = y1 * stride + x0 * 4;
                let p11 = y1 * stride + x1 * 4;
                let dp = dst_row + dx * 4;
                for c in 0..3 {
                    let val = f32::from(self.data[p00 + c]) * w00
                        + f32::from(self.data[p10 + c]) * w10
                        + f32::from(self.data[p01 + c]) * w01
                        + f32::from(self.data[p11 + c]) * w11;
                    out[dp + c] = val.round().clamp(0.0, 255.0) as u8;
                }
                out[dp + 3] = 255;
            }
        }
        Some(Self {
            width: out_w,
            height: out_h,
            data: out,
        })
    }

    /// Percentile contrast stretch (2nd..98th luma) for rescuing faint or
    /// low-contrast text crops during confidence-gated TTA.
    #[must_use]
    pub fn contrast_stretch(&self) -> Self {
        let mut hist = [0u32; 256];
        let mut total = 0u32;
        for px in self.data.as_chunks::<4>().0 {
            let l = ((77 * u32::from(px[2]) + 150 * u32::from(px[1]) + 29 * u32::from(px[0])) >> 8)
                as usize;
            hist[l] += 1;
            total += 1;
        }
        if total == 0 {
            return self.clone();
        }
        let pct = |p: u32| -> u8 {
            let target = (u64::from(total) * u64::from(p) / 100).max(1);
            let mut acc = 0u64;
            for (v, &c) in hist.iter().enumerate() {
                acc += u64::from(c);
                if acc >= target {
                    return v as u8;
                }
            }
            255
        };
        let lo = pct(2);
        let hi = pct(98);
        if hi <= lo.saturating_add(16) || (lo <= 10 && hi >= 245) {
            return self.clone();
        }
        let scale = 255.0 / f32::from(hi - lo);
        let lut: [u8; 256] = std::array::from_fn(|v| {
            ((v as f32 - f32::from(lo)) * scale)
                .round()
                .clamp(0.0, 255.0) as u8
        });
        let mut out = self.data.clone();
        for px in out.as_chunks_mut::<4>().0 {
            px[0] = lut[px[0] as usize];
            px[1] = lut[px[1] as usize];
            px[2] = lut[px[2] as usize];
        }
        Self {
            width: self.width,
            height: self.height,
            data: out,
        }
    }

    /// Pads left and right ends of a horizontal recognition strip with `pad_x`
    /// columns matching the strip's corner background color (helps CTC read
    /// characters that touch pixel `0` or `width - 1`).
    #[must_use]
    pub fn pad_ends(&self, pad_x: u32) -> Self {
        if pad_x == 0 || self.width == 0 || self.height == 0 {
            return self.clone();
        }
        let nw = self.width + 2 * pad_x;
        let fill = [self.data[0], self.data[1], self.data[2], 255u8];
        let mut data = vec![0u8; (nw as usize) * (self.height as usize) * 4];
        for px in data.as_chunks_mut::<4>().0 {
            *px = fill;
        }
        let src_stride = self.stride();
        let dst_stride = nw as usize * 4;
        let pad_bytes = pad_x as usize * 4;
        for y in 0..self.height as usize {
            let s = y * src_stride;
            let d = y * dst_stride + pad_bytes;
            data[d..d + src_stride].copy_from_slice(&self.data[s..s + src_stride]);
        }
        Self {
            width: nw,
            height: self.height,
            data,
        }
    }

    /// True when nearly every pixel is black (failed GDI capture of a GPU window).
    pub fn is_blank(&self) -> bool {
        let step = (self.data.len() / 4 / 4096).max(1);
        let mut lit = 0usize;
        let mut total = 0usize;
        for px in self.data.as_chunks::<4>().0.iter().step_by(step) {
            total += 1;
            if u32::from(px[0]) + u32::from(px[1]) + u32::from(px[2]) > 24 {
                lit += 1;
            }
        }
        lit * 200 < total
    }
}
