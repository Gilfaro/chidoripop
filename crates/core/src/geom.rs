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
    pub fn scale(&self, sx: f32, sy: f32) -> Self {
        Self {
            x: self.x * sx,
            y: self.y * sy,
            w: self.w * sx,
            h: self.h * sy,
        }
    }
    pub fn inflate(&self, d: f32) -> Self {
        Self {
            x: self.x - d,
            y: self.y - d,
            w: self.w + 2.0 * d,
            h: self.h + 2.0 * d,
        }
    }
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
    pub fn translate(&self, dx: f32, dy: f32) -> Self {
        Self(self.0.map(|p| [p[0] + dx, p[1] + dy]))
    }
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
}
