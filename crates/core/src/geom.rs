use serde::{Deserialize, Serialize};

/// Axis-aligned rectangle. Serialized as `[x, y, w, h]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "[f32; 4]", into = "[f32; 4]")]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl From<[f32; 4]> for Rect {
    fn from(v: [f32; 4]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            w: v[2],
            h: v[3],
        }
    }
}
impl From<Rect> for [f32; 4] {
    fn from(r: Rect) -> Self {
        // Round to 0.1 px: keeps IPC messages short.
        let q = |v: f32| (v * 10.0).round() / 10.0;
        [q(r.x), q(r.y), q(r.w), q(r.h)]
    }
}

impl Rect {
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    pub fn from_ltrb(l: f32, t: f32, r: f32, b: f32) -> Self {
        Self {
            x: l,
            y: t,
            w: (r - l).max(0.0),
            h: (b - t).max(0.0),
        }
    }
    pub fn right(&self) -> f32 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
    pub fn cx(&self) -> f32 {
        self.x + self.w / 2.0
    }
    pub fn cy(&self) -> f32 {
        self.y + self.h / 2.0
    }
    pub fn area(&self) -> f32 {
        self.w * self.h
    }
    #[must_use]
    pub fn scale(&self, sx: f32, sy: f32) -> Self {
        Self {
            x: self.x * sx,
            y: self.y * sy,
            w: self.w * sx,
            h: self.h * sy,
        }
    }
    #[must_use]
    pub fn inflate(&self, d: f32) -> Self {
        Self {
            x: self.x - d,
            y: self.y - d,
            w: self.w + 2.0 * d,
            h: self.h + 2.0 * d,
        }
    }
    #[must_use]
    pub fn inflate_xy(&self, dx: f32, dy: f32) -> Self {
        Self {
            x: self.x - dx,
            y: self.y - dy,
            w: self.w + 2.0 * dx,
            h: self.h + 2.0 * dy,
        }
    }
    #[must_use]
    pub fn union(&self, o: &Self) -> Self {
        Self::from_ltrb(
            self.x.min(o.x),
            self.y.min(o.y),
            self.right().max(o.right()),
            self.bottom().max(o.bottom()),
        )
    }
    pub fn intersects(&self, o: &Self) -> bool {
        self.x < o.right() && o.x < self.right() && self.y < o.bottom() && o.y < self.bottom()
    }
    /// Length of the overlap of the two x ranges.
    pub fn overlap_x(&self, o: &Self) -> f32 {
        (self.right().min(o.right()) - self.x.max(o.x)).max(0.0)
    }
    pub fn overlap_y(&self, o: &Self) -> f32 {
        (self.bottom().min(o.bottom()) - self.y.max(o.y)).max(0.0)
    }
}

/// Four corner points, clockwise from top-left in reading orientation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Quad(pub [[f32; 2]; 4]);

impl Quad {
    pub fn from_rect(r: Rect) -> Self {
        Self([
            [r.x, r.y],
            [r.right(), r.y],
            [r.right(), r.bottom()],
            [r.x, r.bottom()],
        ])
    }
    pub fn bounds(&self) -> Rect {
        let (mut l, mut t, mut r, mut b) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for p in &self.0 {
            l = l.min(p[0]);
            t = t.min(p[1]);
            r = r.max(p[0]);
            b = b.max(p[1]);
        }
        Rect::from_ltrb(l, t, r, b)
    }
    #[must_use]
    pub fn translate(&self, dx: f32, dy: f32) -> Self {
        Self(self.0.map(|p| [p[0] + dx, p[1] + dy]))
    }
    #[must_use]
    pub fn scale(&self, sx: f32, sy: f32) -> Self {
        Self(self.0.map(|p| [p[0] * sx, p[1] * sy]))
    }
    /// Rect rotated by `angle_deg` around its top-left corner (Screen AI's convention).
    pub fn rotated_rect(x: f32, y: f32, w: f32, h: f32, angle_deg: f32) -> Self {
        let (s, c) = angle_deg.to_radians().sin_cos();
        let rot = |dx: f32, dy: f32| [x + dx * c - dy * s, y + dx * s + dy * c];
        Self([rot(0.0, 0.0), rot(w, 0.0), rot(w, h), rot(0.0, h)])
    }
    /// Length of the first edge (p0→p1) and the second edge (p1→p2).
    pub fn edge_lengths(&self) -> (f32, f32) {
        let d = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        (d(self.0[0], self.0[1]), d(self.0[1], self.0[2]))
    }

    /// Unsigned area of this convex quad in square pixels.
    pub fn area(&self) -> f32 {
        signed_polygon_area(&self.0).abs()
    }

    /// True edge lengths `(width, height)` along `TL->TR`/`BL->BR` and `TL->BL`/`TR->BR`.
    pub fn edge_sizes(&self) -> (f32, f32) {
        let dist = |a: [f32; 2], b: [f32; 2]| (b[0] - a[0]).hypot(b[1] - a[1]);
        let w = f32::midpoint(dist(self.0[0], self.0[1]), dist(self.0[3], self.0[2]));
        let h = f32::midpoint(dist(self.0[0], self.0[3]), dist(self.0[1], self.0[2]));
        if w > 0.0 && h > 0.0 {
            (w, h)
        } else {
            let b = self.bounds();
            (b.w, b.h)
        }
    }

    /// True cross-axis thickness of the quad (unaffected by tilt).
    pub fn thickness(&self, vertical: bool) -> f32 {
        let (w, h) = self.edge_sizes();
        if vertical { w } else { h }
    }

    /// True reading-axis length of the quad (unaffected by tilt).
    pub fn length(&self, vertical: bool) -> f32 {
        let (w, h) = self.edge_sizes();
        if vertical { h } else { w }
    }

    /// Orthonormal local frame `(u_right, v_down)` aligned with the quad's
    /// longer edge pair (snapped to axis-aligned when tilt < ~2.3°).
    pub fn axes(&self) -> ([f32; 2], [f32; 2]) {
        let [p0, p1, p2, p3] = self.0;
        let ux = (p1[0] - p0[0]) + (p2[0] - p3[0]);
        let uy = (p1[1] - p0[1]) + (p2[1] - p3[1]);
        let vx = (p3[0] - p0[0]) + (p2[0] - p1[0]);
        let vy = (p3[1] - p0[1]) + (p2[1] - p1[1]);
        let ul = ux.hypot(uy);
        let vl = vx.hypot(vy);
        if ul < 1e-4 && vl < 1e-4 {
            return ([1.0, 0.0], [0.0, 1.0]);
        }
        let u = if ul >= vl {
            let mut u = [ux / ul, uy / ul];
            if u[0] < 0.0 {
                u = [-u[0], -u[1]];
            }
            u
        } else {
            let mut v = [vx / vl, vy / vl];
            if v[1] < 0.0 {
                v = [-v[0], -v[1]];
            }
            [v[1], -v[0]]
        };
        if u[1].abs() < 0.04 {
            return ([1.0, 0.0], [0.0, 1.0]);
        }
        (u, [-u[1], u[0]])
    }

    /// Projects all 4 corners onto the orthonormal frame `(u, v)` and returns
    /// the bounding rectangle in that rotated coordinate system.
    pub fn project_rect(&self, u: [f32; 2], v: [f32; 2]) -> Rect {
        let (mut min_u, mut min_v, mut max_u, mut max_v) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for p in &self.0 {
            let pu = p[0] * u[0] + p[1] * u[1];
            let pv = p[0] * v[0] + p[1] * v[1];
            min_u = min_u.min(pu);
            min_v = min_v.min(pv);
            max_u = max_u.max(pu);
            max_v = max_v.max(pv);
        }
        Rect::from_ltrb(min_u, min_v, max_u, max_v)
    }

    /// Reconstructs an oriented quad from a rectangle in the orthonormal frame `(u, v)`.
    pub fn from_projected_rect(r: Rect, u: [f32; 2], v: [f32; 2]) -> Self {
        let map = |su: f32, sv: f32| [su * u[0] + sv * v[0], su * u[1] + sv * v[1]];
        Self([
            map(r.x, r.y),
            map(r.right(), r.y),
            map(r.right(), r.bottom()),
            map(r.x, r.bottom()),
        ])
    }

    /// Exact intersection area of two convex quads via Sutherland-Hodgman clipping.
    pub fn intersection_area(&self, other: &Self) -> f32 {
        if !self.bounds().intersects(&other.bounds()) {
            return 0.0;
        }
        let sa = signed_polygon_area(&self.0);
        let sb = signed_polygon_area(&other.0);
        if sa.abs() < 1e-6 || sb.abs() < 1e-6 {
            return 0.0;
        }
        let mut clip = other.0;
        if sb < 0.0 {
            clip.reverse();
        }
        let mut buf_a = [[0.0f32; 2]; 8];
        let mut buf_b = [[0.0f32; 2]; 8];
        buf_a[..4].copy_from_slice(&self.0);
        if sa < 0.0 {
            buf_a[..4].reverse();
        }
        let mut len = 4usize;

        for k in 0..4 {
            if len < 3 {
                return 0.0;
            }
            let a = clip[k];
            let b = clip[(k + 1) % 4];
            let ex = b[0] - a[0];
            let ey = b[1] - a[1];
            let mut out_len = 0usize;
            let mut s = buf_a[len - 1];
            let mut ds = ex * (s[1] - a[1]) - ey * (s[0] - a[0]);
            for &e in &buf_a[..len] {
                let de = ex * (e[1] - a[1]) - ey * (e[0] - a[0]);
                if de >= 0.0 {
                    if ds < 0.0 && out_len < 8 {
                        let t = ds / (ds - de);
                        buf_b[out_len] = [s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])];
                        out_len += 1;
                    }
                    if out_len < 8 {
                        buf_b[out_len] = e;
                        out_len += 1;
                    }
                } else if ds >= 0.0 && out_len < 8 {
                    let t = ds / (ds - de);
                    buf_b[out_len] = [s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])];
                    out_len += 1;
                }
                s = e;
                ds = de;
            }
            buf_a[..out_len].copy_from_slice(&buf_b[..out_len]);
            len = out_len;
        }
        if len < 3 {
            0.0
        } else {
            signed_polygon_area(&buf_a[..len]).abs()
        }
    }

    /// Separating-axis test: true when two convex 4-point quads share interior area.
    pub fn intersects_quad(&self, other: &Self) -> bool {
        let project = |q: &[[f32; 2]; 4], ax: f32, ay: f32| -> (f32, f32) {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for p in q {
                let v = p[0] * ax + p[1] * ay;
                lo = lo.min(v);
                hi = hi.max(v);
            }
            (lo, hi)
        };
        for q in [&self.0, &other.0] {
            for k in 0..2 {
                let ex = q[k + 1][0] - q[k][0];
                let ey = q[k + 1][1] - q[k][1];
                if ex.abs() + ey.abs() < 1e-6 {
                    continue;
                }
                let (ax, ay) = (-ey, ex);
                let (a0, a1) = project(&self.0, ax, ay);
                let (b0, b1) = project(&other.0, ax, ay);
                if a1 <= b0 || b1 <= a0 {
                    return false;
                }
            }
        }
        true
    }
}

/// Signed area via the shoelace formula (positive for CW winding in screen coords).
fn signed_polygon_area(pts: &[[f32; 2]]) -> f32 {
    let mut sum = 0.0f32;
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sat_distinguishes_parallel_slanted_columns_from_overlapping_quads() {
        let a = Quad::rotated_rect(100.0, 100.0, 30.0, 120.0, -30.0);
        let b = Quad::rotated_rect(140.0, 77.0, 30.0, 120.0, -30.0);
        assert!(a.bounds().intersects(&b.bounds()));
        assert!(!a.intersects_quad(&b));
        assert!(a.intersection_area(&b) < 1e-3);

        let c = Quad::rotated_rect(112.0, 95.0, 30.0, 120.0, -30.0);
        assert!(a.intersects_quad(&c));
        assert!(a.intersection_area(&c) > 0.0);
    }

    #[test]
    fn oriented_quad_thickness_axes_and_intersection_area() {
        let q = Quad::rotated_rect(100.0, 200.0, 300.0, 30.0, 12.0);
        assert!((q.thickness(false) - 30.0).abs() < 0.05);
        assert!((q.length(false) - 300.0).abs() < 0.05);
        assert!((q.area() - 9000.0).abs() < 1.0);

        let (u, v) = q.axes();
        let proj = q.project_rect(u, v);
        assert!((proj.w - 300.0).abs() < 0.1);
        assert!((proj.h - 30.0).abs() < 0.1);
        let back = Quad::from_projected_rect(proj, u, v);
        assert!((q.intersection_area(&back) - q.area()).abs() < 1.0);
    }
}
