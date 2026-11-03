//! Change detection for auto-recapture.
//!
//! Frames are reduced to a small grayscale grid (≤256 cells wide, ~4+ px per
//! cell), so a poll costs well under a millisecond even for a whole window.
//! Per cell:
//! - a change is a luma step above `cell_delta`; the frame changed when at
//!   least `min_cells` unmasked cells did, so one new line in a big window
//!   counts while a few noisy pixels don't;
//! - besides mean luma, each cell counts its strong luma steps ("edges"):
//!   text is high-contrast edges, while a background moving behind a
//!   dimmed textbox mostly changes brightness. The two signals are masked
//!   separately, so a line typing out over a panning background is seen
//!   (edges) while the background itself is ignored (flickering luma);
//! - `activity` (moving average of "changed") masks cells that keep
//!   flickering: blinking cursors, sparkles, animated backgrounds;
//! - `noise` learns cells whose changes led to an OCR with the same text
//!   (slow animations), with growing back-off, decaying so a cell comes
//!   back once it calms down;
//! - cells under the current OCR text learn noise more slowly; edge
//!   changes there mean the shown text itself changed (`Change::text`).
//!
//! With an exact grid (built from a full-resolution frame), only small
//! patches around the screen's dirty rectangles need to be read per poll:
//! a cell's value is computed from the same source pixels either way.

use chidoripop_core::BgraImage;

#[derive(Debug, Clone, Copy)]
pub struct ChangeParams {
    /// Luma step (0-255) that counts as a changed cell.
    pub cell_delta: u8,
    /// Changed (unmasked) cells needed to call it a change.
    pub min_cells: usize,
    /// Activity (0-1, share of recent polls a cell changed in) above which
    /// a cell counts as animated and is ignored.
    pub flicker: f32,
}

impl Default for ChangeParams {
    fn default() -> Self {
        Self {
            cell_delta: 12,
            min_cells: 3,
            flicker: 0.2,
        }
    }
}

/// Moving-average weight of the newest poll for `activity`
/// (≈ the last 10 polls).
const ACTIVITY_ALPHA: f32 = 0.1;
/// Per-poll decay of `noise`: half-life ≈ 140 polls (~35 s at 250 ms).
const NOISE_DECAY: f32 = 0.995;
/// Learned noise at which a cell is ignored (two useless OCRs close together).
const NOISE_MASK: f32 = 1.5;
/// Cap of learned noise: masked for at most ~2.5 min after the last useless OCR.
const NOISE_MAX: f32 = 30.0;
/// Share of `flicker` above which a cell is no longer "quiet" (with
/// `ACTIVITY_ALPHA` 0.1 and flicker 0.2: one change masks for ~7 polls).
const NOVELTY: f32 = 0.25;
/// Changed cells outside the text zone (at least this many, or 1% of the
/// grid) that make a poll "busy"; most recent polls busy = a moving scene.
const BUSY_MIN_CELLS: usize = 30;
const BUSY_ALPHA: f32 = 0.2;
/// Mean row-luma difference (0-255) below which nothing moved enough to
/// look for a scroll.
const SCROLL_MIN_DIFF: f32 = 1.0;
/// A shift must explain the new rows this much better than no shift.
const SCROLL_RATIO: f32 = 0.4;
/// Luma step between neighbouring pixels that counts as an edge.
const EDGE_STEP: i32 = 40;
/// Change in a cell's edge count that counts as changed (at least; a
/// third of the count for busy cells).
const EDGE_DELTA: i16 = 2;

/// Borrowed BGRA pixels with a row pitch (a `BgraImage`, or mapped GPU
/// memory read without copying).
#[derive(Clone, Copy)]
pub struct Pixels<'a> {
    pub data: &'a [u8],
    pub stride: usize,
    pub width: u32,
    pub height: u32,
}

impl<'a> From<&'a BgraImage> for Pixels<'a> {
    fn from(img: &'a BgraImage) -> Self {
        Self {
            data: &img.data,
            stride: img.width as usize * 4,
            width: img.width,
            height: img.height,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Change {
    /// Unmasked cells that changed since the previous poll.
    pub cells: usize,
    /// Cells currently ignored as animated or learned noise.
    pub masked: usize,
    /// True when `cells >= min_cells` (or this is the first frame).
    pub changed: bool,
    /// The edges under the current OCR text changed: that text is gone or
    /// being replaced.
    pub text: bool,
    /// The scene is moving: only edges around the current text count.
    pub busy: bool,
    /// Edge changes watched in a moving scene: around the current text
    /// when the motion is sharp, anywhere when it is smooth.
    pub zone: usize,
    /// Watched edge changes needed now (one glyph above the learned noise).
    pub zone_min: usize,
    /// The moving scene has sharp edges of its own (diagnostics).
    pub sharp: bool,
    /// Raw edge changes outside the text zone this poll (diagnostics).
    pub outside_edges: usize,
    /// Rows (grid cells) the picture moved up (+) or down (-) since the
    /// previous poll; 0 when it did not scroll.
    pub scroll: i32,
}

pub struct ChangeDetector {
    pub params: ChangeParams,
    /// Grid size and the source size it was built from (`None`: a
    /// pre-scaled capture; exact patches can't be applied then).
    w: u32,
    h: u32,
    src: Option<(u32, u32)>,
    prev: Vec<Cell>,
    /// Luma / edge changes this poll.
    hits: Vec<bool>,
    ehits: Vec<bool>,
    activity: Vec<f32>,
    eactivity: Vec<f32>,
    noise: Vec<f32>,
    protected: Vec<bool>,
    /// Around the current text: its lines plus a line height of margin
    /// right and below (where the next line most likely appears).
    zone: Vec<bool>,
    /// Moving average of "lots changed outside the zone": a moving scene.
    busy: f32,
    /// Same for edge changes only: the motion itself is sharp (a detailed
    /// CG panning), not smooth (gradients, fog, light).
    ebusy: f32,
    /// Typical edge changes per poll around / under the text that were not
    /// new text: a detailed background seen through a translucent textbox.
    znoise: f32,
    tnoise: f32,
    /// Mean luma per grid row at the previous poll (scroll detection).
    rows: Vec<f32>,
    /// The grid when changes last counted (about the last OCR'd frame):
    /// text fading in changes too little per poll, but adds up against it.
    base: Vec<Cell>,
    /// Under another window (not the target's pixels): ignored entirely.
    hidden: Vec<bool>,
    /// Cells that changed since the last `end_episode`.
    episode: Vec<bool>,
}

impl Default for ChangeDetector {
    fn default() -> Self {
        Self::new(ChangeParams::default())
    }
}

/// Luma of one grid cell: up to 4×4 samples at fixed positions inside the
/// cell's source pixels `[x0,x1)×[y0,y1)`. `img` holds the source starting
/// at (`ox`,`oy`), so a patch gives exactly the same value as a full frame.
/// Mean luma and edge count of a cell, from up to 4 of its rows (every
/// pixel of those rows, so thin strokes are not skipped).
fn cell_stats(img: &Pixels, ox: u32, oy: u32, x0: u32, x1: u32, y0: u32, y1: u32) -> Cell {
    let ys = (y1 - y0).min(4);
    let stride = img.stride;
    let (mut sum, mut n, mut edges) = (0u32, 0u32, 0u32);
    for sy in 0..ys {
        let y = (y0 + (y1 - y0) * sy / ys - oy) as usize;
        let row =
            &img.data[y * stride + (x0 - ox) as usize * 4..y * stride + (x1 - ox) as usize * 4];
        let mut last = -1i32;
        for p in row.as_chunks::<4>().0 {
            let l = ((p[0] as u32 * 29 + p[1] as u32 * 150 + p[2] as u32 * 77) >> 8) as i32;
            sum += l as u32;
            n += 1;
            if last >= 0 && (l - last).abs() > EDGE_STEP {
                edges += 1;
            }
            last = l;
        }
    }
    Cell {
        luma: (sum / n.max(1)) as u8,
        edges: edges.min(255) as u8,
    }
}

/// A grid cell's signals.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Cell {
    luma: u8,
    edges: u8,
}

impl ChangeDetector {
    pub fn new(params: ChangeParams) -> Self {
        Self {
            params,
            w: 0,
            h: 0,
            src: None,
            prev: Vec::new(),
            base: Vec::new(),
            hits: Vec::new(),
            ehits: Vec::new(),
            activity: Vec::new(),
            eactivity: Vec::new(),
            noise: Vec::new(),
            protected: Vec::new(),
            zone: Vec::new(),
            busy: 0.0,
            ebusy: 0.0,
            znoise: 0.0,
            tnoise: 0.0,
            rows: Vec::new(),
            hidden: Vec::new(),
            episode: Vec::new(),
        }
    }

    /// Grid size for a `w`×`h` source: ≤256 cells wide, cells ≥4 px.
    pub fn grid_size(w: u32, h: u32) -> (u32, u32) {
        let tw = (w / 4).clamp(1, 256);
        let th = ((h as u64 * tw as u64 / w.max(1) as u64) as u32).clamp(1, 256);
        (tw, th)
    }

    /// Luma grid of a full-resolution frame.
    pub fn thumbnail(img: &Pixels) -> (u32, u32, Vec<Cell>) {
        let (tw, th) = Self::grid_size(img.width, img.height);
        let mut out = Vec::with_capacity((tw * th) as usize);
        for ty in 0..th {
            let y0 = ty * img.height / th;
            let y1 = ((ty + 1) * img.height / th).max(y0 + 1);
            for tx in 0..tw {
                let x0 = tx * img.width / tw;
                let x1 = ((tx + 1) * img.width / tw).max(x0 + 1);
                out.push(cell_stats(img, 0, 0, x0, x1, y0, y1));
            }
        }
        (tw, th, out)
    }

    /// Luma: only a cell that was quiet for a while counts (any change in
    /// the last ~2 s masks it). New text keeps reaching fresh cells while it
    /// types out; a moving background keeps re-changing the same ones.
    fn masked(&self, i: usize) -> bool {
        self.activity[i] > self.params.flicker * NOVELTY || self.noise[i] >= NOISE_MASK
    }

    /// Edges: the same novelty rule, except under the current text, where
    /// only real flicker masks: the next line there is mostly seen through
    /// its glyph edges (its luma may be masked by the background).
    fn edges_masked(&self, i: usize) -> bool {
        let limit = if self.protected[i] {
            self.params.flicker * 1.5
        } else {
            self.params.flicker * NOVELTY
        };
        self.eactivity[i] > limit || self.noise[i] >= NOISE_MASK
    }

    /// New grid: everything counts as changed.
    fn init(&mut self, tw: u32, th: u32, src: Option<(u32, u32)>, cur: Vec<Cell>) -> Change {
        let n = cur.len();
        self.w = tw;
        self.h = th;
        self.src = src;
        self.base = cur.clone();
        self.prev = cur;
        self.hits = vec![false; n];
        self.ehits = vec![false; n];
        self.activity = vec![0.0; n];
        self.eactivity = vec![0.0; n];
        self.noise = vec![0.0; n];
        self.protected = vec![false; n];
        self.zone = vec![false; n];
        self.busy = 0.0;
        self.ebusy = 0.0;
        self.znoise = 0.0;
        self.tnoise = 0.0;
        self.rows = self.row_profile();
        self.hidden = vec![false; n];
        self.episode = vec![false; n];
        Change {
            cells: n,
            masked: 0,
            changed: true,
            text: true,
            ..Default::default()
        }
    }

    /// Applies `self.hits` (cells that changed this poll) to the statistics.
    fn finish(&mut self) -> Change {
        let (mut cells, mut masked, mut text) = (0, 0, 0);
        let (mut zone_edges, mut edges, mut outside_edges, mut outside_raw) =
            (0usize, 0usize, 0usize, 0usize);
        for i in 0..self.hits.len() {
            let hit = std::mem::take(&mut self.hits[i]);
            let ehit = std::mem::take(&mut self.ehits[i]);
            if self.hidden[i] {
                continue;
            }
            // Masks from the polls before this one: a cell's own first change counts.
            let (lm, em) = (self.masked(i), self.edges_masked(i));
            self.activity[i] += ACTIVITY_ALPHA * (hit as u8 as f32 - self.activity[i]);
            self.eactivity[i] += ACTIVITY_ALPHA * (ehit as u8 as f32 - self.eactivity[i]);
            self.noise[i] *= NOISE_DECAY;
            if lm && em {
                masked += 1;
            }
            let counted_edge = ehit && !em;
            if (hit && !lm) || counted_edge {
                cells += 1;
                self.episode[i] = true;
            }
            // Raw, before masking: whether the motion is sharp is about the
            // scene, and a panning CG's edges soon get masked as animated.
            if !self.zone[i] {
                if ehit {
                    outside_edges += 1;
                }
                if hit || ehit {
                    outside_raw += 1;
                }
            }
            if counted_edge {
                edges += 1;
                if self.zone[i] {
                    zone_edges += 1;
                }
            }
            if counted_edge && self.protected[i] {
                text += 1;
            }
        }
        // A moving scene (panning CG, video, particles) changes cells all
        // over every poll, so it would never settle. Then only the text zone
        // counts, and only through edges: glyphs are sharp, a background
        // behind a dimmed textbox mostly is not.
        let busy_cells = (self.hits.len() / 100).max(BUSY_MIN_CELLS);
        // Raw changes, masked ones included: a slow pan's cells soon get
        // masked as animated, yet the scene is still moving.
        self.busy += BUSY_ALPHA * ((outside_raw >= busy_cells) as u8 as f32 - self.busy);
        self.ebusy += BUSY_ALPHA * ((outside_edges >= busy_cells) as u8 as f32 - self.ebusy);
        let has_zone = self.zone.iter().any(|z| *z);
        let busy = self.busy > 0.5;
        // Smooth motion (gradients, fog, a single-colour background drifting)
        // has no edges of its own: then edges count anywhere, new text included,
        // also before there is any text. Sharp motion: only around the text.
        let sharp = self.ebusy > 0.5;
        // About one glyph: above the few cells a background flickers in the
        // zone now and then, or a blinking "next" arrow after the text.
        let glyph = self.params.min_cells * 3;
        // Scrolling (text rolling up/down, a vertical pan) moves the text
        // itself, possibly out of the zone: always a change, so it is read
        // once it stops (or on the `max_wait_ms` timer if it never does).
        let scroll = self.detect_scroll();
        let watched = if sharp { zone_edges } else { edges };
        // A detailed scene panning behind a translucent textbox shows
        // through around and under the glyphs: some edges there change every
        // poll. Learn that level and ask for clearly more (a new line changes
        // hundreds of cells at once).
        let zone_min = glyph + (2.0 * self.znoise) as usize;
        // Freshly protected text has no level of its own yet: the zone's
        // (the same background shows through both) stands in.
        let text_min = glyph + (2.0 * self.tnoise.max(self.znoise)) as usize;
        let zone_hit = watched >= zone_min;
        let text_hit = text >= text_min;
        Self::learn(&mut self.znoise, watched, zone_hit);
        Self::learn(&mut self.tnoise, text, text_hit);
        let changed = if scroll != 0 || (busy && sharp && !has_zone) {
            // Scrolling, or sharp motion with no text to watch around: every
            // change counts (the timer bounds the wait).
            cells >= self.params.min_cells
        } else if !busy {
            // Too little moves to call it a moving scene, yet some of it
            // keeps moving where the text is (a slow drift, a character
            // bobbing behind the textbox): above that, as around the text.
            // A still scene has no such noise: `min_cells` as ever.
            cells >= self.params.min_cells + (2.0 * self.znoise) as usize
        } else {
            zone_hit
        };
        let mut changed = changed;
        if busy || changed || self.base.len() != self.prev.len() {
            // Moving: the base would only collect the motion. Changed: the
            // episode starts from here.
            self.base.clone_from(&self.prev);
        } else {
            let drift = self.drift();
            if drift >= zone_min {
                tracing::trace!("faded in around the text: {drift} cells since the last change");
                changed = true;
                cells = cells.max(drift);
                self.base.clone_from(&self.prev);
            }
        }
        Change {
            cells,
            masked,
            changed,
            text: text_hit,
            busy,
            zone: watched,
            zone_min,
            sharp,
            outside_edges,
            scroll,
        }
    }

    /// Text-zone cells (or all cells when there is no text yet) that differ
    /// from `base`, not counting learned noise; marks them in the episode.
    fn drift(&mut self) -> usize {
        let any_zone = self.zone.iter().any(|z| *z);
        let mut n = 0;
        let mut hit = Vec::new();
        for i in 0..self.prev.len() {
            if self.hidden[i] || (any_zone && !self.zone[i]) || self.masked(i) {
                continue;
            }
            let (a, b) = (self.base[i], self.prev[i]);
            let (lo, hi) = (a.edges.min(b.edges) as i16, a.edges.max(b.edges) as i16);
            if (a.luma as i16 - b.luma as i16).abs() > self.params.cell_delta as i16
                || hi - lo >= EDGE_DELTA.max(hi / 3)
            {
                n += 1;
                hit.push(i);
            }
        }
        if n >= self.params.min_cells * 3 {
            for i in hit {
                self.episode[i] = true;
            }
        }
        n
    }

    /// Background level of a per-poll count: follows it quickly while it
    /// stays ordinary, barely moves on the spikes that are real changes.
    fn learn(level: &mut f32, count: usize, spike: bool) {
        let alpha = if spike { 0.01 } else { 0.2 };
        *level += alpha * (count as f32 - *level);
    }

    /// Mean luma of each grid row.
    fn row_profile(&self) -> Vec<f32> {
        if self.w == 0 {
            return Vec::new();
        }
        self.prev
            .chunks_exact(self.w as usize)
            .map(|r| r.iter().map(|c| c.luma as f32).sum::<f32>() / self.w as f32)
            .collect()
    }

    /// Vertical shift of the row profile since the last poll: the shift
    /// (up to a quarter of the height) that explains the new rows far better
    /// than no shift at all. 0 = no scroll (or nothing changed).
    fn detect_scroll(&mut self) -> i32 {
        let cur = self.row_profile();
        let prev = std::mem::replace(&mut self.rows, cur);
        let cur = &self.rows;
        let n = cur.len();
        if prev.len() != n || n < 8 {
            return 0;
        }
        // Shifts in half rows (`h`), interpolating between rows: a scroll
        // rarely moves by whole cells per poll.
        let at = |y2: i32| -> Option<f32> {
            let (a, b) = (y2.div_euclid(2), (y2 + 1).div_euclid(2));
            (a >= 0 && (b as usize) < n).then(|| (prev[a as usize] + prev[b as usize]) / 2.0)
        };
        let err = |h: i32| -> f32 {
            let (mut sum, mut k) = (0f32, 0u32);
            for y in 0..n as i32 {
                if let Some(p) = at(2 * y + h) {
                    sum += (cur[y as usize] - p).abs();
                    k += 1;
                }
            }
            sum / k.max(1) as f32
        };
        let still = err(0);
        if still < SCROLL_MIN_DIFF {
            return 0;
        }
        let max = (n / 2) as i32;
        let (best, best_err) = (-max..=max)
            .filter(|h| *h != 0)
            .map(|h| (h, err(h)))
            .fold((0, f32::MAX), |a, b| if b.1 < a.1 { b } else { a });
        if best_err < still * SCROLL_RATIO {
            if best > 0 {
                (best + 1) / 2
            } else {
                (best - 1) / 2
            }
        } else {
            0
        }
    }

    fn compare(&mut self, cur: Vec<Cell>) {
        for (i, c) in cur.into_iter().enumerate() {
            self.mark(i, c);
        }
    }

    fn mark(&mut self, i: usize, c: Cell) {
        let p = self.prev[i];
        if (c.luma as i16 - p.luma as i16).abs() > self.params.cell_delta as i16 {
            self.hits[i] = true;
        }
        // Relative: anti-aliased glyph edges over a moving background
        // wobble a few counts; a glyph appearing or clearing is ~0 <-> many.
        let (lo, hi) = (c.edges.min(p.edges) as i16, c.edges.max(p.edges) as i16);
        if hi - lo >= EDGE_DELTA.max(hi / 3) {
            self.ehits[i] = true;
        }
        self.prev[i] = c;
    }

    /// Compares a full-resolution frame with the previous poll.
    pub fn update(&mut self, img: &BgraImage) -> Change {
        self.update_pixels(&img.into())
    }

    pub fn update_pixels(&mut self, img: &Pixels) -> Change {
        let (tw, th, cur) = Self::thumbnail(img);
        let src = Some((img.width, img.height));
        if tw != self.w || th != self.h || self.src != src {
            return self.init(tw, th, src, cur);
        }
        self.compare(cur);
        self.finish()
    }

    /// Compares a frame already scaled to `grid_size` (one pixel per cell).
    pub fn update_scaled(&mut self, img: &BgraImage) -> Change {
        // One pixel per cell: no edges to count.
        let cur: Vec<Cell> = img
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| Cell {
                luma: ((p[0] as u32 * 29 + p[1] as u32 * 150 + p[2] as u32 * 77) >> 8) as u8,
                edges: 0,
            })
            .collect();
        if img.width != self.w || img.height != self.h || self.src.is_some() {
            return self.init(img.width, img.height, None, cur);
        }
        self.compare(cur);
        self.finish()
    }

    /// A full-resolution grid of a `w`×`h` source exists, so `patch_rect` /
    /// `update_patches` can be used.
    pub fn has_exact_grid(&self, w: u32, h: u32) -> bool {
        self.src == Some((w, h)) && !self.prev.is_empty()
    }

    /// Source-pixel rect `[x, y, w, h]` covering whole cells around `r`
    /// (also source px), or `None` if `r` misses the source.
    pub fn patch_rect(&self, r: [i32; 4]) -> Option<[u32; 4]> {
        let (sw, sh) = self.src?;
        let x0 = r[0].max(0) as u32;
        let y0 = r[1].max(0) as u32;
        let x1 = ((r[0] + r[2]).max(0) as u32).min(sw);
        let y1 = ((r[1] + r[3]).max(0) as u32).min(sh);
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        let cx0 = (x0 as u64 * self.w as u64 / sw as u64).saturating_sub(1) as u32;
        let cy0 = (y0 as u64 * self.h as u64 / sh as u64).saturating_sub(1) as u32;
        let cx1 = ((x1 as u64 * self.w as u64).div_ceil(sw as u64) as u32 + 1).min(self.w);
        let cy1 = ((y1 as u64 * self.h as u64).div_ceil(sh as u64) as u32 + 1).min(self.h);
        let px0 = cx0 * sw / self.w;
        let py0 = cy0 * sh / self.h;
        let px1 = if cx1 == self.w { sw } else { cx1 * sw / self.w };
        let py1 = if cy1 == self.h { sh } else { cy1 * sh / self.h };
        Some([px0, py0, px1 - px0, py1 - py0])
    }

    /// Compares only the cells inside the given patches (rects from
    /// `patch_rect` with their full-resolution pixels); every other cell
    /// counts as unchanged. Needs `has_exact_grid`.
    pub fn update_patches(&mut self, patches: &[([u32; 4], Pixels)]) -> Change {
        let Some((sw, sh)) = self.src else {
            return Change::default();
        };
        for ([px, py, pw, ph], img) in patches {
            if img.width < *pw || img.height < *ph {
                continue;
            }
            let cx0 = px * self.w / sw;
            let cy0 = py * self.h / sh;
            for ty in cy0..self.h {
                let y0 = ty * sh / self.h;
                let y1 = ((ty + 1) * sh / self.h).max(y0 + 1);
                if y0 >= py + ph {
                    break;
                }
                if y0 < *py || y1 > py + ph {
                    continue;
                }
                for tx in cx0..self.w {
                    let x0 = tx * sw / self.w;
                    let x1 = ((tx + 1) * sw / self.w).max(x0 + 1);
                    if x0 >= px + pw {
                        break;
                    }
                    if x0 < *px || x1 > px + pw {
                        continue;
                    }
                    let i = (ty * self.w + tx) as usize;
                    let v = cell_stats(img, *px, *py, x0, x1, y0, y1);
                    self.mark(i, v);
                }
            }
        }
        self.finish()
    }

    /// Nothing on screen changed (no dirty rectangles): only the statistics move.
    pub fn update_unchanged(&mut self) -> Change {
        if self.prev.is_empty() {
            return Change::default();
        }
        self.finish()
    }

    /// The OCR after this episode found the same text: whatever changed was
    /// not text, so learn those cells as noise, longer each time.
    /// Scene-wide changes (transitions, a menu) are not learned.
    pub fn episode_useless(&mut self) {
        let n = self.episode.iter().filter(|e| **e).count();
        if n * 3 > self.episode.len() {
            return self.end_episode();
        }
        for (i, e) in self.episode.iter().enumerate() {
            if *e {
                // Under text: masked after three useless OCRs instead of two.
                let step = if self.protected[i] { 0.5 } else { 1.0 };
                self.noise[i] = (self.noise[i] * 1.5 + step).min(NOISE_MAX);
            }
        }
        self.end_episode();
    }

    pub fn end_episode(&mut self) {
        self.episode.iter_mut().for_each(|e| *e = false);
    }

    /// The episode changed less than about one glyph (`min_cells` × 3
    /// cells): a twinkle, not text. Worth no OCR.
    pub fn episode_is_tiny(&self) -> bool {
        self.episode.iter().filter(|e| **e).count() < self.params.min_cells * 3
    }

    /// Cells under the current text (rects in source px of a `src_w`×`src_h`
    /// frame) learn noise more slowly and define the zone watched in a
    /// moving scene; replaces the previous set.
    pub fn protect(&mut self, src_w: u32, src_h: u32, rects: impl IntoIterator<Item = [f32; 4]>) {
        if self.protected.is_empty() || src_w == 0 || src_h == 0 {
            return;
        }
        self.protected.iter_mut().for_each(|p| *p = false);
        let rects: Vec<[f32; 4]> = rects.into_iter().collect();
        // No text (an empty textbox between lines, a transition): keep
        // watching where the last text was; the next one comes there.
        if rects.is_empty() {
            return;
        }
        self.zone.iter_mut().for_each(|p| *p = false);
        let (sx, sy) = (self.w as f32 / src_w as f32, self.h as f32 / src_h as f32);
        let mut bbox: Option<[f32; 4]> = None;
        let mut line_h = 0f32;
        for [x, y, w, h] in rects {
            Self::fill(
                &mut self.protected,
                self.w,
                self.h,
                [x * sx, y * sy, (x + w) * sx, (y + h) * sy],
                1.0,
            );
            line_h = line_h.max(w.min(h));
            let b = bbox.get_or_insert([x, y, x + w, y + h]);
            *b = [b[0].min(x), b[1].min(y), b[2].max(x + w), b[3].max(y + h)];
        }
        if let Some([x0, y0, x1, y1]) = bbox {
            let m = line_h;
            // Only right and below: the next text starts where this one
            // does (the textbox's top-left) and grows from there; past the
            // other sides is often the scenery around the textbox.
            Self::fill(
                &mut self.zone,
                self.w,
                self.h,
                [x0 * sx, y0 * sy, (x1 + m) * sx, (y1 + m) * sy],
                0.0,
            );
        }
    }

    /// Marks the cells of a cell-space rect `[x0, y0, x1, y1]`, padded by `pad` cells.
    fn fill(mask: &mut [bool], w: u32, h: u32, [x0, y0, x1, y1]: [f32; 4], pad: f32) {
        let cx0 = (x0 - pad).floor().max(0.0) as u32;
        let cy0 = (y0 - pad).floor().max(0.0) as u32;
        let cx1 = ((x1 + pad).ceil().max(0.0) as u32).min(w);
        let cy1 = ((y1 + pad).ceil().max(0.0) as u32).min(h);
        for cy in cy0..cy1 {
            for cx in cx0..cx1 {
                mask[(cy * w + cx) as usize] = true;
            }
        }
    }

    /// Cells under `rects` (source pixels, like `protect`) show another
    /// window, an always-on-top Task Manager say: their changes are not the
    /// target's and are ignored until the next call. Replaces the last set.
    pub fn hide(&mut self, src_w: u32, src_h: u32, rects: &[[f32; 4]]) {
        if self.hidden.is_empty() || src_w == 0 || src_h == 0 {
            return;
        }
        self.hidden.iter_mut().for_each(|p| *p = false);
        let (sx, sy) = (self.w as f32 / src_w as f32, self.h as f32 / src_h as f32);
        for &[x, y, w, h] in rects {
            let x0 = (x * sx).floor().max(0.0) as u32;
            let y0 = (y * sy).floor().max(0.0) as u32;
            let x1 = ((x + w) * sx).ceil().max(0.0).min(self.w as f32) as u32;
            let y1 = ((y + h) * sy).ceil().max(0.0).min(self.h as f32) as u32;
            for cy in y0..y1 {
                for cx in x0..x1 {
                    self.hidden[(cy * self.w + cx) as usize] = true;
                }
            }
        }
    }

    pub fn reset(&mut self) {
        self.w = 0;
        self.h = 0;
        self.src = None;
        self.prev.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: u32, h: u32, paint: &[(u32, u32, u32, u32)]) -> BgraImage {
        let mut data = vec![0u8; (w * h * 4) as usize];
        for &(x, y, rw, rh) in paint {
            for yy in y..y + rh {
                for xx in x..x + rw {
                    let i = ((yy * w + xx) * 4) as usize;
                    data[i..i + 3].copy_from_slice(&[255, 255, 255]);
                }
            }
        }
        BgraImage::new(w, h, data).unwrap()
    }

    fn crop(img: &BgraImage, r: [u32; 4]) -> BgraImage {
        let mut data = Vec::with_capacity((r[2] * r[3] * 4) as usize);
        for y in r[1]..r[1] + r[3] {
            let s = ((y * img.width + r[0]) * 4) as usize;
            data.extend_from_slice(&img.data[s..s + (r[2] * 4) as usize]);
        }
        BgraImage::new(r[2], r[3], data).unwrap()
    }

    #[test]
    fn patches_match_full_frames() {
        let mut d = ChangeDetector::default();
        let f0 = frame(1603, 901, &[(100, 100, 300, 40)]);
        d.update(&f0);
        assert!(d.has_exact_grid(1603, 901));
        // Same pixels as a patch: no change.
        let r = d.patch_rect([90, 90, 330, 60]).unwrap();
        let c0 = crop(&f0, r);
        assert!(!d.update_patches(&[(r, (&c0).into())]).changed);
        // New text inside the patch: change.
        let f1 = frame(1603, 901, &[(100, 100, 300, 40), (500, 600, 300, 40)]);
        let r = d.patch_rect([495, 595, 310, 50]).unwrap();
        let c1 = crop(&f1, r);
        let c = d.update_patches(&[(r, (&c1).into())]);
        assert!(c.changed, "{c:?}");
        // The full frame now agrees with the patched grid.
        assert_eq!(d.update(&f1).cells, 0);
    }

    #[test]
    fn small_line_in_big_window_counts() {
        let mut d = ChangeDetector::default();
        assert!(d.update(&frame(1600, 900, &[])).changed);
        assert!(!d.update(&frame(1600, 900, &[])).changed);
        // One 30 px line of text, ~0.5 % of the window.
        let c = d.update(&frame(1600, 900, &[(300, 700, 500, 30)]));
        assert!(c.changed, "{c:?}");
    }

    #[test]
    fn blinking_element_gets_masked() {
        let mut d = ChangeDetector::default();
        d.update(&frame(1600, 900, &[]));
        let blink = [(1300, 800, 40, 40)];
        let mut changed = 0;
        for i in 0..40 {
            let f = if i % 2 == 0 {
                frame(1600, 900, &blink)
            } else {
                frame(1600, 900, &[])
            };
            if d.update(&f).changed {
                changed += 1;
            }
        }
        assert!(changed < 10, "blink kept triggering: {changed}");
        // A real change elsewhere is still seen while the blink is masked.
        let c = d.update(&frame(1600, 900, &[(300, 700, 500, 30)]));
        assert!(c.changed && c.masked > 0, "{c:?}");
    }

    #[test]
    fn useless_changes_are_learned_but_text_stays_protected() {
        let mut d = ChangeDetector::default();
        d.update(&frame(800, 400, &[]));
        d.protect(800, 400, [[100.0, 300.0, 400.0, 30.0]]);
        let spark = [(700, 50, 40, 40)];
        // A slow animation: a sparkle every few seconds, quiet in between.
        for _ in 0..2 {
            assert!(d.update(&frame(800, 400, &spark)).changed);
            d.update(&frame(800, 400, &[]));
            d.episode_useless();
            for _ in 0..20 {
                d.update(&frame(800, 400, &[]));
            }
        }
        assert!(!d.update(&frame(800, 400, &spark)).changed);
        assert!(d.update(&frame(800, 400, &[(100, 300, 400, 30)])).changed);
    }

    /// Glyph-like strokes: 2 px bars every 6 px across `[x, y, w, h]`.
    fn strokes(x: u32, y: u32, w: u32, h: u32) -> Vec<(u32, u32, u32, u32)> {
        (0..w / 6).map(|i| (x + i * 6, y, 2, h)).collect()
    }

    #[test]
    fn moving_scene_only_watches_edges_around_the_text() {
        let mut d = ChangeDetector::default();
        d.update(&frame(800, 400, &[]));
        d.protect(800, 400, [[100.0, 300.0, 300.0, 30.0]]);
        // Blocks drifting all over the upper part of the scene, every poll.
        let scene = |t: u32| -> Vec<(u32, u32, u32, u32)> {
            (0..12)
                .map(|k| ((k * 61 + t * 7) % 740, (k * 37) % 200, 40, 40))
                .collect()
        };
        let mut last = Change::default();
        for t in 0..20 {
            last = d.update(&frame(800, 400, &scene(t)));
        }
        assert!(last.busy, "{last:?}");
        assert!(!last.changed, "the scene alone settles: {last:?}");
        // The next line types out where the text is.
        let mut paint = scene(20);
        paint.extend(strokes(100, 302, 200, 24));
        let c = d.update(&frame(800, 400, &paint));
        assert!(c.changed && c.text, "{c:?}");
    }

    #[test]
    fn scrolling_text_counts_until_it_stops() {
        let mut d = ChangeDetector::default();
        // Lines of text on a plain background, rolling up 6 px per poll.
        let page = |off: u32| -> Vec<(u32, u32, u32, u32)> {
            (0..12u32)
                .map(|k| 160 + k * 40)
                .filter(|y| *y >= off && *y - off + 16 <= 400)
                .flat_map(|y| strokes(100, y - off, 300 + (y / 40 % 3) * 60, 16))
                .collect()
        };
        d.update(&frame(800, 400, &page(0)));
        d.protect(800, 400, [[100.0, 40.0, 300.0, 16.0]]);
        let mut scrolled = 0;
        for t in 1..20 {
            let c = d.update(&frame(800, 400, &page(t * 6)));
            if c.scroll != 0 {
                scrolled += 1;
                assert!(c.changed, "{c:?}");
            }
        }
        assert!(scrolled >= 15, "scroll seen in {scrolled} of 19 polls");
        // Stopped: settles.
        d.update(&frame(800, 400, &page(120)));
        let c = d.update(&frame(800, 400, &page(120)));
        assert!(!c.changed && c.scroll == 0, "{c:?}");
    }

    /// Soft blobs (no sharp edges anywhere) drifting by `t` over a dark
    /// background: 9-nine's opening style, shades of one colour moving.
    fn gradient(w: u32, h: u32, t: u32, paint: &[(u32, u32, u32, u32)]) -> BgraImage {
        let mut img = frame(w, h, paint);
        let blobs: Vec<(f32, f32)> = (0..12u32)
            .map(|k| {
                (
                    ((k * 61 + t * 20) % 740) as f32 + 30.0,
                    ((k * 37) % 300) as f32 + 50.0,
                )
            })
            .collect();
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                if img.data[i] == 0 {
                    let v: f32 = blobs
                        .iter()
                        .map(|(bx, by)| {
                            let d2 = (x as f32 - bx).powi(2) + (y as f32 - by).powi(2);
                            150.0 * (-d2 / (2.0 * 35.0 * 35.0)).exp()
                        })
                        .sum();
                    let v = (30.0 + v).min(220.0) as u8;
                    img.data[i..i + 3].copy_from_slice(&[v, v, v]);
                }
            }
        }
        img
    }

    #[test]
    fn smooth_moving_background_settles_without_any_text_yet() {
        let mut d = ChangeDetector::default();
        let mut last = Change::default();
        for t in 0..20 {
            last = d.update(&gradient(800, 400, t, &[]));
        }
        assert!(last.busy && !last.changed, "{last:?}");
        // The first line appears anywhere.
        let c = d.update(&gradient(800, 400, 20, &strokes(300, 120, 200, 24)));
        assert!(c.changed, "{c:?}");
        // And once it is there, the drift alone settles again.
        d.update(&gradient(800, 400, 21, &strokes(300, 120, 200, 24)));
        let c = d.update(&gradient(800, 400, 22, &strokes(300, 120, 200, 24)));
        assert!(!c.changed, "{c:?}");
    }

    #[test]
    fn background_showing_through_the_textbox_is_not_new_text() {
        let mut d = ChangeDetector::default();
        let line = strokes(100, 300, 300, 30);
        d.update(&frame(800, 400, &line));
        d.protect(800, 400, [[100.0, 300.0, 300.0, 30.0]]);
        // A detailed scene panning above, and a few of its edges showing
        // through between the glyphs, different ones every poll.
        let mut text_polls = 0;
        for t in 0..40u32 {
            let mut p: Vec<_> = (0..12)
                .map(|k| ((k * 61 + t * 7) % 740, (k * 37) % 200, 40, 40))
                .collect();
            p.extend(line.iter().copied());
            p.extend((0..4).map(|k| (103 + ((t * 5 + k * 71) % 280) / 6 * 6, 302 + k * 6, 2, 2)));
            let c = d.update(&frame(800, 400, &p));
            if t >= 10 {
                assert!(!c.changed, "poll {t}: {c:?}");
                text_polls += c.text as u32;
            }
        }
        assert_eq!(text_polls, 0);
        // A new line: plenty.
        let mut p: Vec<_> = (0..12)
            .map(|k| ((k * 61 + 40 * 7) % 740, (k * 37) % 200, 40, 40))
            .collect();
        p.extend(strokes(103, 300, 300, 30));
        let c = d.update(&frame(800, 400, &p));
        assert!(c.changed && c.text, "{c:?}");
    }

    #[test]
    fn text_fading_in_is_seen() {
        let mut d = ChangeDetector::default();
        let old = strokes(100, 300, 300, 30);
        d.update(&frame(800, 400, &old));
        d.protect(800, 400, [[100.0, 300.0, 300.0, 30.0]]);
        // Old line gone, then the next one fades in over 10 polls.
        d.update(&frame(800, 400, &[]));
        d.update(&frame(800, 400, &[]));
        let mut seen = false;
        for k in 1..=10u8 {
            let mut img = frame(800, 400, &[]);
            for (x, y, w, h) in strokes(100, 300, 120, 30) {
                for yy in y..y + h {
                    for xx in x..x + w {
                        let i = ((yy * 800 + xx) * 4) as usize;
                        img.data[i..i + 3].fill(k * 25);
                    }
                }
            }
            seen |= d.update(&img).changed;
        }
        assert!(seen, "a fade-in must count at some point");
    }

    #[test]
    fn a_twinkle_is_a_tiny_episode() {
        let mut d = ChangeDetector::default();
        d.update(&frame(800, 400, &[]));
        assert!(d.update(&frame(800, 400, &[(500, 100, 8, 8)])).changed);
        assert!(d.episode_is_tiny());
        d.end_episode();
        assert!(
            d.update(&frame(800, 400, &strokes(100, 300, 200, 24)))
                .changed
        );
        assert!(!d.episode_is_tiny());
    }

    #[test]
    fn hidden_cells_are_ignored() {
        let mut d = ChangeDetector::default();
        d.update(&frame(800, 400, &[]));
        d.hide(800, 400, &[[600.0, 300.0, 200.0, 100.0]]);
        for i in 0..10 {
            let live = [(620 + (i % 3) * 30, 320, 120, 40)];
            assert!(!d.update(&frame(800, 400, &live)).changed);
        }
        assert!(d.update(&frame(800, 400, &[(100, 100, 300, 30)])).changed);
    }

    #[test]
    fn flicker_under_text_is_learned_slower_and_lines_still_count() {
        let mut d = ChangeDetector::default();
        d.update(&frame(800, 400, &[]));
        d.protect(800, 400, [[100.0, 300.0, 400.0, 30.0]]);
        // A few background cells behind the text twinkle every ~30 s.
        let twinkle = [(200, 304, 12, 8)];
        let mut fired = 0;
        for _ in 0..5 {
            if d.update(&frame(800, 400, &twinkle)).changed {
                fired += 1;
                d.update(&frame(800, 400, &[]));
                d.episode_useless();
            } else {
                d.update(&frame(800, 400, &[]));
                d.end_episode();
            }
            for _ in 0..20 {
                d.update(&frame(800, 400, &[]));
            }
        }
        assert_eq!(fired, 3, "learned after three useless OCRs");
        // The next line (the whole text area changes) is still seen.
        assert!(d.update(&frame(800, 400, &[(100, 300, 400, 30)])).changed);
    }
}
