//! DB (Differentiable Binarization) post-processing without `OpenCV`:
//! threshold → outer contours → min-area box → mean-score filter →
//! unclip (grow by area·ratio/perimeter) → box in prob-map pixels.

use image::GrayImage;
use imageproc::contours::{BorderType, find_contours};
use imageproc::geometry::min_area_rect;
use imageproc::point::Point;

pub fn boxes(
    map: &[f32],
    w: usize,
    h: usize,
    thresh: f32,
    box_thresh: f32,
    unclip_ratio: f32,
) -> Vec<[[f32; 2]; 4]> {
    let raw: Vec<u8> = map[..w * h]
        .iter()
        .map(|&v| if v > thresh { 255 } else { 0 })
        .collect();
    let Some(bitmap) = GrayImage::from_raw(w as u32, h as u32, raw) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for contour in find_contours::<i32>(&bitmap) {
        if contour.border_type != BorderType::Outer || contour.points.len() < 4 {
            continue;
        }
        let pts: Vec<Point<f32>> = contour
            .points
            .iter()
            .map(|p| Point::new(p.x as f32, p.y as f32))
            .collect();
        let rect = min_area_rect(&pts).map(|p| [p.x, p.y]);
        let (a, b) = sides(&rect);
        if a.min(b) < 3.0 {
            continue;
        }
        if score(map, w, h, &rect) < box_thresh {
            continue;
        }
        let d = (a * b) * unclip_ratio / (2.0 * (a + b));
        let grown = grow(&rect, d);
        let (a, b) = sides(&grown);
        if a.min(b) < 5.0 {
            continue;
        }
        out.push(order(grown));
    }
    out
}

fn dist(p: [f32; 2], q: [f32; 2]) -> f32 {
    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt()
}

fn sides(r: &[[f32; 2]; 4]) -> (f32, f32) {
    (dist(r[0], r[1]), dist(r[1], r[2]))
}

/// Moves each edge of the rectangle outward by `d`.
fn grow(r: &[[f32; 2]; 4], d: f32) -> [[f32; 2]; 4] {
    let unit = |p: [f32; 2], q: [f32; 2]| {
        let l = dist(p, q).max(f32::EPSILON);
        [(q[0] - p[0]) / l, (q[1] - p[1]) / l]
    };
    let u = unit(r[0], r[1]);
    let v = unit(r[1], r[2]);
    let m = |p: [f32; 2], su: f32, sv: f32| {
        [
            p[0] + d * (su * u[0] + sv * v[0]),
            p[1] + d * (su * u[1] + sv * v[1]),
        ]
    };
    [
        m(r[0], -1.0, -1.0),
        m(r[1], 1.0, -1.0),
        m(r[2], 1.0, 1.0),
        m(r[3], -1.0, 1.0),
    ]
}

/// Mean probability inside the (rotated) rectangle.
fn score(map: &[f32], w: usize, h: usize, r: &[[f32; 2]; 4]) -> f32 {
    let xs = r.iter().map(|p| p[0]);
    let ys = r.iter().map(|p| p[1]);
    let x0 = xs.clone().fold(f32::MAX, f32::min).floor().max(0.0) as usize;
    let x1 = (xs.fold(f32::MIN, f32::max).ceil() as usize).min(w.saturating_sub(1));
    let y0 = ys.clone().fold(f32::MAX, f32::min).floor().max(0.0) as usize;
    let y1 = (ys.fold(f32::MIN, f32::max).ceil() as usize).min(h.saturating_sub(1));
    let inside = |x: f32, y: f32| {
        let mut sign = 0i8;
        for i in 0..4 {
            let (a, b) = (r[i], r[(i + 1) % 4]);
            let c = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
            let s = if c > 0.0 {
                1
            } else if c < 0.0 {
                -1
            } else {
                0
            };
            if s != 0 {
                if sign != 0 && s != sign {
                    return false;
                }
                sign = s;
            }
        }
        true
    };
    let (mut sum, mut n) = (0.0f32, 0u32);
    for y in y0..=y1 {
        for x in x0..=x1 {
            if inside(x as f32 + 0.5, y as f32 + 0.5) {
                sum += map[y * w + x];
                n += 1;
            }
        }
    }
    if n == 0 { 0.0 } else { sum / n as f32 }
}

/// Orders cyclic rectangle corners clockwise in screen coords starting from
/// top-left (minimal `x + y`), preserving all 4 distinct corners even at 45° tilt.
fn order(mut r: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let mut signed = 0.0f32;
    for i in 0..4 {
        let a = r[i];
        let b = r[(i + 1) % 4];
        signed += a[0] * b[1] - b[0] * a[1];
    }
    if signed < 0.0 {
        r.reverse();
    }
    let tl = (0..4)
        .min_by(|&a, &b| (r[a][0] + r[a][1]).total_cmp(&(r[b][0] + r[b][1])))
        .unwrap_or(0);
    r.rotate_left(tl);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_text_blob() {
        let (w, h) = (64, 32);
        let mut map = vec![0.0f32; w * h];
        for y in 10..20 {
            for x in 8..50 {
                map[y * w + x] = 0.9;
            }
        }
        let b = boxes(&map, w, h, 0.15, 0.25, 1.4);
        assert_eq!(b.len(), 1);
        let xs: Vec<f32> = b[0].iter().map(|p| p[0]).collect();
        assert!(xs.iter().copied().fold(f32::MAX, f32::min) < 8.0);
        assert!(xs.iter().copied().fold(f32::MIN, f32::max) > 49.0);
    }
}
