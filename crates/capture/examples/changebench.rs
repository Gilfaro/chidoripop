//! Micro-benchmarks `ChangeDetector` CPU cost across 1920×1080 scenarios:
//! cargo run --release -p chidoripop-capture --example changebench
#![allow(clippy::print_stdout, reason = "a command-line benchmark")]

use anyhow::{Context, Result};
use chidoripop_capture::{ChangeDetector, Pixels};
use chidoripop_core::BgraImage;
use std::hint::black_box;
use std::time::Instant;

fn make_frame(w: u32, h: u32, shift: u32) -> Result<BgraImage> {
    let mut data = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        let sy = (y + shift) % 240;
        let row = (y * w) as usize * 4;
        for x in 0..w {
            let sx = (x + shift) % 240;
            let v = if ((sx / 32) + (sy / 32)).is_multiple_of(2) {
                50u8
            } else {
                180u8
            };
            let i = row + x as usize * 4;
            data[i] = v;
            data[i + 1] = v;
            data[i + 2] = v;
            data[i + 3] = 255;
        }
    }
    BgraImage::new(w, h, data)
}

fn bench(name: &str, iters: usize, mut f: impl FnMut(usize)) {
    for i in 0..10 {
        f(i);
    }
    let t0 = Instant::now();
    for i in 0..iters {
        f(i);
    }
    let total_us = t0.elapsed().as_secs_f64() * 1e6;
    let avg_us = total_us / iters as f64;
    let cpu_pct = (avg_us * 4.0) / 1e4;
    println!("{name:<36} {avg_us:7.1} µs/poll   (~{cpu_pct:.3}% of 1 core @ 4 Hz)");
}

fn main() -> Result<()> {
    let (w, h) = (1920, 1080);
    let frames: Vec<BgraImage> = (0..8)
        .map(|i| make_frame(w, h, i * 7))
        .collect::<Result<_>>()?;

    // 1. Full 1080p moving scene (panning CG / movie).
    let mut det = ChangeDetector::default();
    det.update(&frames[0]);
    det.protect(w, h, [[200.0, 820.0, 1200.0, 120.0]]);
    det.commit_ocr();
    bench("1080p full-frame moving scene", 200, |i| {
        black_box(det.update(&frames[i % frames.len()]));
    });

    // 1b. 1080p GPU-downsampled luma moving video with intact static subtitle.
    let (step, sw, sh) = ChangeDetector::sample_layout_for(w, h);
    let luma_frames: Vec<Vec<u8>> = frames
        .iter()
        .map(|f| {
            let mut out = vec![0u8; (sw * sh) as usize];
            for sy in 0..sh {
                for sx in 0..sw {
                    let i = ((sy * step) * w + (sx * step)) as usize * 4;
                    let v = ((u32::from(f.data[i]) * 29
                        + u32::from(f.data[i + 1]) * 150
                        + u32::from(f.data[i + 2]) * 77)
                        >> 8) as u8;
                    out[(sy * sw + sx) as usize] = v;
                }
            }
            // Paint crisp static white subtitle strokes in bottom band.
            for sy in (sh - 45)..(sh - 32) {
                for sx in (60..360).step_by(3) {
                    out[(sy * sw + sx) as usize] = 255;
                    out[(sy * sw + sx + 1) as usize] = 10;
                }
            }
            out
        })
        .collect();
    let mut det_luma = ChangeDetector::default();
    det_luma.update_luma(w, h, step, sw, sh, &luma_frames[0], sw as usize);
    for f in &luma_frames {
        det_luma.update_luma(w, h, step, sw, sh, f, sw as usize);
    }
    det_luma.protect(
        w,
        h,
        [[
            60.0 * step as f32,
            (sh - 45) as f32 * step as f32,
            300.0 * step as f32,
            14.0 * step as f32,
        ]],
    );
    det_luma.commit_ocr();
    bench("1080p GPU-luma video + intact sub", 200, |i| {
        black_box(det_luma.update_luma(
            w,
            h,
            step,
            sw,
            sh,
            &luma_frames[i % luma_frames.len()],
            sw as usize,
        ));
    });

    // 2. Full 1080p static frame (e.g. GDI/PrintWindow poll on still scene).
    let mut det_static = ChangeDetector::default();
    det_static.update(&frames[0]);
    det_static.protect(w, h, [[200.0, 820.0, 1200.0, 120.0]]);
    det_static.commit_ocr();
    bench("1080p full-frame still scene", 200, |_| {
        black_box(det_static.update(&frames[0]));
    });

    // 3. Small dirty patch (typing 1 glyph / textbox line in 1080p).
    let mut det_patch = ChangeDetector::default();
    det_patch.update(&frames[0]);
    let pr = det_patch
        .patch_rect([200, 820, 400, 48])
        .context("valid patch")?;
    let mut pdata = vec![0u8; (pr[2] * pr[3] * 4) as usize];
    for y in 0..pr[3] {
        let src = ((pr[1] + y) * w + pr[0]) as usize * 4;
        let dst = (y * pr[2]) as usize * 4;
        pdata[dst..dst + pr[2] as usize * 4]
            .copy_from_slice(&frames[1].data[src..src + pr[2] as usize * 4]);
    }
    let patch_img = BgraImage::new(pr[2], pr[3], pdata)?;
    let patch_px = Pixels::from(&patch_img);
    bench("1080p dirty patch (400x48)", 400, |_| {
        black_box(det_patch.update_patches(&[(pr, patch_px)]));
    });

    // 4. Unchanged (DXGI reports no dirty rects — idle fast path).
    let mut det_idle = ChangeDetector::default();
    det_idle.update(&frames[0]);
    for _ in 0..5 {
        det_idle.update_unchanged();
    }
    bench("1080p idle (update_unchanged)", 2000, |_| {
        black_box(det_idle.update_unchanged());
    });
    Ok(())
}
