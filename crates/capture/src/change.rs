//! Change detection for auto-recapture.
//!
//! Frames are sampled onto a compact exact-pixel luma grid (`≤ 480×320`,
//! grouped 2×2 into `≤ 240×160` coarse cells) in one sequential row-major
//! pass with zero per-poll allocations. Sampling exact pixels (rather than
//! averaging blocks) keeps static glyph strokes uncontaminated by moving
//! video or panning pixels right next to them.
//!
//! Four complementary signals handle both still scenes and VN visual effects
//! (scrolling backgrounds in any direction, background movies under text,
//! smooth gradients, particles, fades, and scrolling text):
//!
//! 1. **Still-scene motion & fade drift**: unmasked luma/edge changes per
//!    coarse cell (`activity` masks flickering cursors/sparkles; `noise`
//!    learns cells from useless OCRs; `drift_base` catches slow fade-ins).
//! 2. **Protected text integrity (`text_lost`)**: at OCR time we snapshot
//!    `ocr_base` and which sample pixels were stationary (`ocr_still`).
//!    While the same text sits over a 60 fps movie or panning CG, its
//!    stationary stroke pixels still match `ocr_base`; the instant the line
//!    clears, changes, or scrolls away, those pixels break.
//! 3. **New static structure (`new_static`)**: pixels that differ from
//!    `ocr_base`, carry high 2D spatial contrast (both horizontal and
//!    vertical strokes), and stay stationary for consecutive polls (`age`)
//!    in a spatially coherent cluster. Detects subtitles or VN choices
//!    appearing anywhere over a running movie or pan, even with no prior
//!    text zone.
//! 4. **2D pan/scroll detection (`scroll`, `scroll_x`)**: 1D row and column
//!    profiles detect vertical, horizontal, and diagonal scrolling (both
//!    frame-to-frame and against a rolling anchor for ultra-slow pans).
//!    Combined with `text_lost`, this separates a scrolling *background*
//!    behind static text (ignored) from scrolling *text* (tracked until it
//!    stops).
//!
//! With an exact grid (built from a full-resolution frame), only small
//! patches around DXGI dirty rectangles need to be sampled per poll: every
//! sample reads the exact same source pixel either way.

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

/// Target upper bounds for the exact-pixel sample grid.
const MAX_SAMPLE_W: u32 = 480;
const MAX_SAMPLE_H: u32 = 320;
/// Maximum frame-to-frame luma jitter for a sample to count as stationary
/// on crisp scenes (still VNs/games).
const STILL_DELTA: u8 = 8;
/// Wider frame-to-frame luma tolerance for high-contrast (`>= STROKE_EDGE_STEP`)
/// subtitle strokes during moving video/games (absorbs `YouTube` VP9/AV1/H.264
/// 4:2:0 ringing around glyph outlines without affecting background textures).
const STILL_DELTA_STROKE: u8 = 16;
/// Minimum local edge contrast for a pixel to qualify as a high-contrast
/// subtitle/glyph stroke eligible for `STILL_DELTA_STROKE` ringing tolerance.
const STROKE_EDGE_STEP: u8 = 80;
/// 2D spatial luma step between neighboring samples that counts as an edge.
const EDGE_STEP: u8 = 36;
/// Fixed-point scale for `activity` / `eactivity` (`10_000 == 1.0`).
const ACT_SCALE: f32 = 10_000.0;
/// `0.9 * 65536` for branchless SIMD-friendly shift decay (`(a * 58982) >> 16`).
const ACT_DECAY_Q16: u32 = 58_982;
/// Fixed-point scale for `noise` (`1_000 == 1.0`).
const NOISE_MASK_U16: u16 = 1_500;
const NOISE_MAX_U16: u16 = 30_000;
/// `0.995 * 65536` for shift decay (`(n * 65208 + 32768) >> 16`).
const NOISE_DECAY_Q16: u32 = 65_208;
/// Share of `flicker` above which a cell is no longer "quiet" (with
/// 10% EMA weight and flicker 0.2: one change masks for ~7 polls).
const NOVELTY: f32 = 0.25;
/// Changed cells outside the text zone (at least this many, or 1% of the
/// grid) that make a poll "busy"; most recent polls busy = a moving scene.
const BUSY_MIN_CELLS: usize = 30;
/// Fast attack, slower release so slow pans / low-fps animations stay solidly
/// `busy` instead of oscillating across the threshold on alternate polls.
const BUSY_ATTACK: f32 = 0.25;
const BUSY_RELEASE: f32 = 0.08;
const BUSY_ENTER: f32 = 0.5;
const BUSY_STAY: f32 = 0.3;
/// Mean row/col luma difference (0-255) below which nothing moved enough to
/// look for a pan/scroll.
const SCROLL_MIN_DIFF: f32 = 1.0;
/// A shift must explain the new profile this much better than no shift.
const SCROLL_RATIO: f32 = 0.4;
/// Maximum profile bins for 1D pan/scroll detection.
const PROFILE_BINS: usize = 48;
/// Polls between rolling anchor refreshes for ultra-slow pan detection.
const ANCHOR_POLLS: u8 = 6;
/// Consecutive unchanged polls before entering the ultra-cheap idle fast path.
const IDLE_FAST_PATH_POLLS: u8 = 4;
/// Compact band window (in coarse cells) for out-of-zone `new_static`
/// coherence filtering (~80 px tall horizontal / ~64 px wide vertical at 1080p).
const STATIC_BAND_H: usize = 10;
const STATIC_BAND_W: usize = 8;
/// Persistent text-zone prior cap and active threshold.
const ZONE_PRIOR_MAX: u8 = 6;
const ZONE_PRIOR_ACTIVE: u8 = 2;

// Per-poll bitflags stored in `cell_flags` for each coarse cell.
const FLAG_MOVED: u8 = 1 << 0;
const FLAG_EDGE_MOVED: u8 = 1 << 1;
const FLAG_STATIC_WARM: u8 = 1 << 2; // age == 1 static edge candidate
const FLAG_STATIC_CONF: u8 = 1 << 3; // age >= confirm_age static edge
const FLAG_TEXT_LOST: u8 = 1 << 4;
const FLAG_CONF_X: u8 = 1 << 5; // confirmed static vertical stroke (dx edge)
const FLAG_CONF_Y: u8 = 1 << 6; // confirmed static horizontal stroke (dy edge)
const FLAG_WARM_XY: u8 = 1 << 7; // warming static edge axis marker (dx)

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
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent flags of one poll"
)]
pub struct Change {
    /// Unmasked cells that changed since the previous poll.
    pub cells: usize,
    /// Cells currently ignored as animated or learned noise.
    pub masked: usize,
    /// True when a meaningful change occurred (or this is the first frame).
    pub changed: bool,
    /// The text under the current OCR overlay broke, disappeared, or is
    /// being replaced.
    pub text: bool,
    /// The scene is moving (movie, panning CG, animation).
    pub busy: bool,
    /// Watched edge changes in a moving scene (zone when sharp, all when smooth).
    pub zone: usize,
    /// Watched edge changes needed now (one glyph above the learned noise).
    pub zone_min: usize,
    /// The moving scene has sharp edges of its own (diagnostics).
    pub sharp: bool,
    /// Raw edge changes outside the text zone this poll (diagnostics).
    pub outside_edges: usize,
    /// Vertical scroll (coarse rows, up + / down -) when text is scrolling;
    /// 0 when not scrolling or when only a background behind static text pans.
    pub scroll: i32,
    /// Horizontal pan/scroll (coarse cols, left + / right -) detected this poll.
    pub scroll_x: i32,
    /// A new static structure just landed (`age == 1`) in a busy scene; the
    /// controller can poll faster to confirm on the next poll without running OCR yet.
    pub warming: bool,
    /// Protected static stroke cells that broke vs the last OCR'd frame.
    pub text_lost: usize,
    /// Coherent newly-confirmed static edge cells vs the last OCR'd frame.
    pub new_static: usize,
    /// Protected text has been broken for 2+ polls: safe to clear stale overlay
    /// immediately without artificially re-extending `pending`.
    pub clear_overlay: bool,
    /// New static structure (`new_static`) just confirmed across 3 frames and
    /// is already settled (no additional warming pixels): ready to OCR now.
    pub confirmed_static: bool,
    /// Change came solely from out-of-zone `new_static` in a busy scene (ideal
    /// candidate for Stage-2 lightweight detector gating).
    pub out_of_zone_only: bool,
    /// Protected text disappeared into empty moving video (no remaining static
    /// strokes in the protected zone): clear overlay and skip OCR.
    pub empty_disappear: bool,
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "independent cached state flags"
)]
pub struct ChangeDetector {
    pub params: ChangeParams,
    /// Source dimensions (`None` for pre-scaled captures where exact patches
    /// cannot be applied).
    src: Option<(u32, u32)>,
    /// Pixel sampling stride in source pixels (`>= 1`).
    step: u32,
    /// Right-shift from sample coordinates to coarse cell coordinates
    /// (`1` = 2×2 samples per cell for full-res; `0` = 1×1 for scaled).
    cell_shift: u8,
    /// Fine sample grid dimensions.
    sw: u32,
    sh: u32,
    /// Coarse cell grid dimensions.
    cw: u32,
    ch: u32,

    // Fine sample buffers (`sw * sh`, allocated once in `init`).
    cur: Vec<u8>,
    prev: Vec<u8>,
    /// Luma snapshot at the last OCR'd frame (or `init`).
    ocr_base: Vec<u8>,
    /// 1 if the sample was stationary (`age >= 1` or scene not busy) when
    /// `ocr_base` was committed, else 0.
    ocr_still: Vec<u8>,
    /// Luma snapshot when changes last counted (for slow fade-in detection).
    drift_base: Vec<u8>,
    /// Consecutive polls this sample stayed within `STILL_DELTA` of `prev`.
    age: Vec<u8>,
    /// Per-sample-row fast-skip flag: true when every sample in row `sy`
    /// already has `age >= 3` and `cur == prev`.
    row_settled: Vec<bool>,
    /// Per-coarse-row flag: true when row `cy` contains any `protected` cell.
    row_has_protected: Vec<bool>,
    /// Per-coarse-row flag: true when row `cy` contains any `zone` cell.
    row_has_zone: Vec<bool>,
    /// True after `commit_ocr` has been called for the current grid.
    has_ocr_base: bool,
    /// True when `self.prev` holds an exact copy of `self.cur` (false right
    /// after zero-copy full-frame updates until swapped on the next full frame).
    prev_synced: bool,

    // Coarse cell buffers (`cw * ch`, allocated once in `init`).
    cell_flags: Vec<u8>,
    /// Coarse cells whose protected text already broke (prevents extending
    /// `pending` forever after text clears completely).
    prev_broken: Vec<bool>,
    /// Coarse cells whose latest landing (`age == 0`) was already counted as
    /// an unmasked edge change, so `new_static` at `age == 2` won't double-fire.
    seen_edge_landing: Vec<bool>,
    activity: Vec<u16>,
    eactivity: Vec<u16>,
    noise: Vec<u16>,
    protected: Vec<bool>,
    zone: Vec<bool>,
    /// Decaying spatial prior of confirmed text zones (keeps main subtitle
    /// band watched even if one stray OCR lands elsewhere).
    zone_prior: Vec<u8>,
    hidden: Vec<bool>,
    episode: Vec<bool>,
    /// Scratch buffers for out-of-zone `new_static` band coherence.
    o_static_row: Vec<u16>,
    o_static_col: Vec<u16>,
    /// Cell-space bounding box `[cx0, cy0, cx1, cy1]` of the latest confirmed
    /// `new_static` cluster (used by Stage-2 lightweight detector gating).
    last_static_box: Option<[usize; 4]>,

    // Scene-level moving averages and state.
    has_protected: bool,
    has_zone: bool,
    has_hidden: bool,
    drift_checked: bool,
    busy: f32,
    ebusy: f32,
    is_busy: bool,
    is_sharp: bool,
    /// Adaptive edge contrast threshold for `protected` text strokes (excludes
    /// dimmed background edges showing through a translucent textbox).
    text_edge_step: u8,
    /// Typical per-poll edge changes around / under text from a background
    /// showing through a translucent textbox.
    znoise: f32,
    tnoise: f32,
    /// Typical per-poll fake `new_static` trickle inside / outside `zone`
    /// (e.g. panning detailed CGs).
    zsnoise: f32,
    osnoise: f32,
    zone_streak: u8,
    zstatic_streak: u8,
    ostatic_streak: u8,
    /// Consecutive polls with `text_lost` active (allows `text_streak >= 2`
    /// to clear stale overlay without extending `pending` indefinitely).
    lost_polls: u8,
    /// Consecutive `update_unchanged` polls.
    idle_polls: u8,
    /// Was the previous poll actively moving (`busy` or panning)? Used to
    /// notice when a panning scene with no text stops on a new frame.
    was_moving: bool,

    // 2D pan/scroll 1D profiles (binned to ≤ 80 entries, zero alloc per poll).
    row_sum: Vec<u32>,
    row_cnt: Vec<u32>,
    col_sum: Vec<u32>,
    col_cnt: Vec<u32>,
    row_prof: Vec<f32>,
    prev_row_prof: Vec<f32>,
    anchor_row_prof: Vec<f32>,
    col_prof: Vec<f32>,
    prev_col_prof: Vec<f32>,
    anchor_col_prof: Vec<f32>,
    anchor_age: u8,
    /// Recent pan streak (true when 2D pan was seen recently, including slow
    /// anchor pans).
    pan_hold: u8,
}

impl Default for ChangeDetector {
    fn default() -> Self {
        Self::new(ChangeParams::default())
    }
}

#[inline]
fn bgra_luma(b: u8, g: u8, r: u8) -> u8 {
    ((u32::from(b) * 29 + u32::from(g) * 150 + u32::from(r) * 77) >> 8) as u8
}

/// Computes the exact-pixel sample stride and grid dimensions for `w`×`h`.
fn sample_layout(w: u32, h: u32) -> (u32, u32, u32) {
    let step = w
        .div_ceil(MAX_SAMPLE_W)
        .max(h.div_ceil(MAX_SAMPLE_H))
        .max(1);
    let sw = w.div_ceil(step).max(1);
    let sh = h.div_ceil(step).max(1);
    (step, sw, sh)
}

/// Bins a raw sum/count array of length `n` into `out` (length `<= 80`).
fn build_profile(sums: &[u32], cnts: &[u32], bin: usize, out: &mut [f32]) {
    let n = sums.len();
    for (bi, slot) in out.iter_mut().enumerate() {
        let s0 = bi * bin;
        let s1 = (s0 + bin).min(n);
        let (mut s, mut c) = (0u64, 0u64);
        for k in s0..s1 {
            s += u64::from(sums[k]);
            c += u64::from(cnts[k]);
        }
        *slot = if c > 0 { s as f32 / c as f32 } else { 0.0 };
    }
}

/// 1D half-bin shift between `prev` and `cur` that explains `cur` far better
/// than no shift over the **same overlapping indices** (preventing a shift
/// from "explaining" a border change simply by cropping it out).
/// Returns shift in bins (positive = content moved toward 0).
fn detect_shift_1d(prev: &[f32], cur: &[f32]) -> i32 {
    let n = cur.len();
    if prev.len() != n || n < 8 {
        return 0;
    }
    let eval = |h: i32| -> (f32, f32) {
        let (mut err_sum, mut still_sum, mut k) = (0f32, 0f32, 0u32);
        for y in 0..n as i32 {
            let y2 = 2 * y + h;
            let a = y2.div_euclid(2);
            let b = (y2 + 1).div_euclid(2);
            if a >= 0 && (b as usize) < n {
                let c = cur[y as usize];
                let p = f32::midpoint(prev[a as usize], prev[b as usize]);
                err_sum += (c - p).abs();
                still_sum += (c - prev[y as usize]).abs();
                k += 1;
            }
        }
        let inv = 1.0 / k.max(1) as f32;
        (err_sum * inv, still_sum * inv)
    };
    let (_, still0) = eval(0);
    if still0 < SCROLL_MIN_DIFF {
        return 0;
    }
    let max = (n / 2).min(20) as i32;
    let (mut best, mut best_ratio) = (0i32, SCROLL_RATIO);
    for h in -max..=max {
        if h == 0 {
            continue;
        }
        let (e, s) = eval(h);
        if s >= SCROLL_MIN_DIFF {
            let ratio = e / s;
            if ratio < best_ratio {
                best_ratio = ratio;
                best = h;
            }
        }
    }
    match best.cmp(&0) {
        std::cmp::Ordering::Greater => (best + 1) / 2,
        std::cmp::Ordering::Less => (best - 1) / 2,
        std::cmp::Ordering::Equal => 0,
    }
}

impl ChangeDetector {
    pub fn new(params: ChangeParams) -> Self {
        Self {
            params,
            src: None,
            step: 1,
            cell_shift: 1,
            sw: 0,
            sh: 0,
            cw: 0,
            ch: 0,
            cur: Vec::new(),
            prev: Vec::new(),
            ocr_base: Vec::new(),
            ocr_still: Vec::new(),
            drift_base: Vec::new(),
            age: Vec::new(),
            row_settled: Vec::new(),
            row_has_protected: Vec::new(),
            row_has_zone: Vec::new(),
            has_ocr_base: false,
            prev_synced: true,
            cell_flags: Vec::new(),
            prev_broken: Vec::new(),
            seen_edge_landing: Vec::new(),
            activity: Vec::new(),
            eactivity: Vec::new(),
            noise: Vec::new(),
            protected: Vec::new(),
            zone: Vec::new(),
            zone_prior: Vec::new(),
            hidden: Vec::new(),
            episode: Vec::new(),
            o_static_row: Vec::new(),
            o_static_col: Vec::new(),
            last_static_box: None,
            has_protected: false,
            has_zone: false,
            has_hidden: false,
            drift_checked: false,
            busy: 0.0,
            ebusy: 0.0,
            is_busy: false,
            is_sharp: false,
            text_edge_step: EDGE_STEP,
            znoise: 0.0,
            tnoise: 0.0,
            zsnoise: 0.0,
            osnoise: 0.0,
            zone_streak: 0,
            zstatic_streak: 0,
            ostatic_streak: 0,
            lost_polls: 0,
            idle_polls: 0,
            was_moving: false,
            row_sum: Vec::new(),
            row_cnt: Vec::new(),
            col_sum: Vec::new(),
            col_cnt: Vec::new(),
            row_prof: Vec::new(),
            prev_row_prof: Vec::new(),
            anchor_row_prof: Vec::new(),
            col_prof: Vec::new(),
            prev_col_prof: Vec::new(),
            anchor_col_prof: Vec::new(),
            anchor_age: 0,
            pan_hold: 0,
        }
    }

    /// Exact-pixel sample stride and grid dimensions `(step, sw, sh)` for `w`×`h`
    /// (shared with GPU-side point-sampled luma downscaling).
    pub fn sample_layout_for(w: u32, h: u32) -> (u32, u32, u32) {
        sample_layout(w, h)
    }

    /// Grid size for pre-scaled GDI fallback captures (`≤ 256` wide, ≥ 4 px/cell).
    pub fn grid_size(w: u32, h: u32) -> (u32, u32) {
        let tw = (w / 4).clamp(1, 256);
        let th = ((u64::from(h) * u64::from(tw) / u64::from(w.max(1))) as u32).clamp(1, 256);
        (tw, th)
    }

    #[inline]
    fn limit_l(&self) -> u16 {
        (self.params.flicker * NOVELTY * ACT_SCALE).round() as u16
    }

    #[inline]
    fn limit_p(&self) -> u16 {
        (self.params.flicker * 1.5 * ACT_SCALE).round() as u16
    }

    #[inline]
    fn masked(&self, i: usize) -> bool {
        self.activity[i] > self.limit_l() || self.noise[i] >= NOISE_MASK_U16
    }

    /// Samples a full-resolution frame into `self.cur` in strict row-major order.
    fn sample_full_into(&mut self, img: &Pixels) {
        let step = self.step as usize;
        let step_bytes = step * 4;
        let sw = self.sw as usize;
        let sh = self.sh as usize;
        let stride = img.stride;
        let data = img.data;
        let needed_row = (sw - 1) * step_bytes + 4;
        for sy in 0..sh {
            let row_off = (sy * step) * stride;
            if row_off + needed_row > data.len() {
                break;
            }
            let row = &data[row_off..row_off + needed_row];
            let dst = &mut self.cur[sy * sw..(sy + 1) * sw];
            // Process all chunks of `step_bytes`, plus the final pixel.
            let full_chunks = sw - 1;
            for (slot, chunk) in dst[..full_chunks]
                .iter_mut()
                .zip(row[..full_chunks * step_bytes].chunks_exact(step_bytes))
            {
                *slot = bgra_luma(chunk[0], chunk[1], chunk[2]);
            }
            let last = full_chunks * step_bytes;
            dst[full_chunks] = bgra_luma(row[last], row[last + 1], row[last + 2]);
        }
    }

    /// Initializes all buffers for a new grid geometry; everything counts as changed.
    fn init_grid(&mut self, src: Option<(u32, u32)>, step: u32, sw: u32, sh: u32, cell_shift: u8) {
        self.src = src;
        self.step = step;
        self.cell_shift = cell_shift;
        self.sw = sw;
        self.sh = sh;
        let shift = u32::from(cell_shift);
        self.cw = sw.div_ceil(1 << shift);
        self.ch = sh.div_ceil(1 << shift);

        let sn = (sw * sh) as usize;
        let cn = (self.cw * self.ch) as usize;

        self.cur.resize(sn, 0);
        self.prev.resize(sn, 0);
        self.ocr_base.resize(sn, 0);
        self.ocr_still.resize(sn, 1);
        self.drift_base.resize(sn, 0);
        self.age.resize(sn, 0);
        self.row_settled.clear();
        self.row_settled.resize(sh as usize, false);
        self.row_has_protected.clear();
        self.row_has_protected.resize(self.ch as usize, false);
        self.row_has_zone.clear();
        self.row_has_zone.resize(self.ch as usize, false);
        self.has_ocr_base = false;
        self.prev_synced = true;

        self.cell_flags.resize(cn, 0);
        self.prev_broken.clear();
        self.prev_broken.resize(cn, false);
        self.seen_edge_landing.clear();
        self.seen_edge_landing.resize(cn, false);
        self.activity.clear();
        self.activity.resize(cn, 0);
        self.eactivity.clear();
        self.eactivity.resize(cn, 0);
        self.noise.clear();
        self.noise.resize(cn, 0);
        self.protected.clear();
        self.protected.resize(cn, false);
        self.zone.clear();
        self.zone.resize(cn, false);
        self.zone_prior.clear();
        self.zone_prior.resize(cn, 0);
        self.hidden.clear();
        self.hidden.resize(cn, false);
        self.episode.clear();
        self.episode.resize(cn, false);
        self.o_static_row.resize(self.ch as usize, 0);
        self.o_static_col.resize(self.cw as usize, 0);
        self.last_static_box = None;

        self.has_protected = false;
        self.has_zone = false;
        self.has_hidden = false;
        self.drift_checked = false;
        self.busy = 0.0;
        self.ebusy = 0.0;
        self.is_busy = false;
        self.is_sharp = false;
        self.text_edge_step = EDGE_STEP;
        self.znoise = 0.0;
        self.tnoise = 0.0;
        self.zsnoise = 0.0;
        self.osnoise = 0.0;
        self.zone_streak = 0;
        self.zstatic_streak = 0;
        self.ostatic_streak = 0;
        self.lost_polls = 0;
        self.idle_polls = 0;
        self.was_moving = false;

        let ch = self.ch as usize;
        let cw = self.cw as usize;
        self.row_sum.resize(ch, 0);
        self.row_cnt.resize(ch, 0);
        self.col_sum.resize(cw, 0);
        self.col_cnt.resize(cw, 0);

        let rbin = ch.div_ceil(PROFILE_BINS).max(1);
        let cbin = cw.div_ceil(PROFILE_BINS).max(1);
        let rlen = ch.div_ceil(rbin);
        let clen = cw.div_ceil(cbin);
        self.row_prof.resize(rlen, 0.0);
        self.prev_row_prof.resize(rlen, 0.0);
        self.anchor_row_prof.resize(rlen, 0.0);
        self.col_prof.resize(clen, 0.0);
        self.prev_col_prof.resize(clen, 0.0);
        self.anchor_col_prof.resize(clen, 0.0);
        self.anchor_age = 0;
        self.pan_hold = 0;
    }

    fn finish_init(&mut self) -> Change {
        self.prev.copy_from_slice(&self.cur);
        self.prev_synced = true;
        self.ocr_base.copy_from_slice(&self.cur);
        self.ocr_still.fill(1);
        self.drift_base.copy_from_slice(&self.cur);
        self.age.fill(0);
        self.row_settled.fill(false);
        self.compute_initial_profiles();
        Change {
            cells: self.activity.len(),
            masked: 0,
            changed: true,
            text: true,
            ..Default::default()
        }
    }

    fn fill_profile_sums(&mut self) {
        let sw = self.sw as usize;
        let cw = self.cw as usize;
        let ch = self.ch as usize;
        let shift = usize::from(self.cell_shift);
        self.row_sum.fill(0);
        self.row_cnt.fill(0);
        self.col_sum.fill(0);
        self.col_cnt.fill(0);
        // Sample the top-left pixel of each coarse cell (4× fewer loads than
        // full sample grid, identical 1D row/col means for scroll detection).
        if self.has_hidden {
            for cy in 0..ch {
                let sy = cy << shift;
                let row = &self.cur[sy * sw..sy * sw + sw];
                let cell_row = cy * cw;
                let (mut rsum, mut rcnt) = (0u32, 0u32);
                for cx in 0..cw {
                    if self.hidden[cell_row + cx] {
                        continue;
                    }
                    let u = u32::from(row[cx << shift]);
                    rsum += u;
                    rcnt += 1;
                    self.col_sum[cx] += u;
                    self.col_cnt[cx] += 1;
                }
                self.row_sum[cy] = rsum;
                self.row_cnt[cy] = rcnt;
            }
        } else {
            for cy in 0..ch {
                let sy = cy << shift;
                let row = &self.cur[sy * sw..sy * sw + sw];
                let mut rsum = 0u32;
                for cx in 0..cw {
                    let u = u32::from(row[cx << shift]);
                    rsum += u;
                    self.col_sum[cx] += u;
                }
                self.row_sum[cy] = rsum;
                self.row_cnt[cy] = cw as u32;
            }
            self.col_cnt.fill(ch as u32);
        }
    }

    fn compute_initial_profiles(&mut self) {
        self.fill_profile_sums();
        let rbin = (self.ch as usize).div_ceil(PROFILE_BINS).max(1);
        let cbin = (self.cw as usize).div_ceil(PROFILE_BINS).max(1);
        build_profile(&self.row_sum, &self.row_cnt, rbin, &mut self.prev_row_prof);
        build_profile(&self.col_sum, &self.col_cnt, cbin, &mut self.prev_col_prof);
        self.anchor_row_prof.copy_from_slice(&self.prev_row_prof);
        self.anchor_col_prof.copy_from_slice(&self.prev_col_prof);
        self.anchor_age = 0;
    }

    /// Core per-poll analysis over `self.cur` vs `self.prev` and `self.ocr_base`.
    /// When `full_frame` is true, skips copying `cur` → `prev` (the next full
    /// frame swaps buffers in O(1); patches sync lazily if needed).
    fn finish(&mut self, full_frame: bool) -> Change {
        let sw = self.sw as usize;
        let sh = self.sh as usize;
        let cw = self.cw as usize;
        let ch = self.ch as usize;
        let shift = usize::from(self.cell_shift);
        let cell_delta = self.params.cell_delta;
        let diff_delta = cell_delta.max(STILL_DELTA + 4);
        let text_edge_step = self.text_edge_step;
        let text_edge_half = (text_edge_step / 2).max(EDGE_STEP / 2);
        // Inside `zone`, require edge contrast at least half of `text_edge_step`
        // (`>= EDGE_STEP`): rejects dimmed background edges bleeding through a
        // translucent textbox while catching dimmer speaker names & soft fonts.
        let zone_edge_step = (text_edge_step / 2).max(EDGE_STEP);
        let has_hidden = self.has_hidden;
        let has_protected = self.has_protected;
        let has_zone = self.has_zone;
        let was_busy = self.is_busy;

        self.cell_flags.fill(0);
        self.last_static_box = None;

        let mut protected_strokes = 0usize;
        let mut protected_intact = 0usize;
        let mut protected_cur_static_edges = 0usize;
        let mut any_sample_moved = false;

        // Pass 1: Single row-major pass over the exact-pixel sample grid.
        // Unchanged stationary samples (`d_prev <= STILL_DELTA && age >= 3`
        // outside `protected`) exit immediately.
        for sy in 0..sh {
            let cy = sy >> shift;
            let row_prot = has_protected && self.row_has_protected[cy];
            let row_i = sy * sw;
            let top_i = sy.saturating_sub(1) * sw;
            let bot_i = (sy + 1).min(sh - 1) * sw;
            let cell_row = cy * cw;

            let cur_row = &self.cur[row_i..row_i + sw];
            let prev_row = &self.prev[row_i..row_i + sw];
            let base_row = &self.ocr_base[row_i..row_i + sw];
            let still_row = &self.ocr_still[row_i..row_i + sw];

            let cur_top = &self.cur[top_i..top_i + sw];
            let cur_bot = &self.cur[bot_i..bot_i + sw];
            let prev_top = &self.prev[top_i..top_i + sw];
            let prev_bot = &self.prev[bot_i..bot_i + sw];
            let base_top = &self.ocr_base[top_i..top_i + sw];
            let base_bot = &self.ocr_base[bot_i..bot_i + sw];

            let age_row = &mut self.age[row_i..row_i + sw];
            let hidden_row = &self.hidden[cell_row..cell_row + cw];
            let prot_row = &self.protected[cell_row..cell_row + cw];
            let zone_row = &self.zone[cell_row..cell_row + cw];
            let flags_row = &mut self.cell_flags[cell_row..cell_row + cw];

            // Fast whole-row skip: if every sample in this row already had
            // `age >= 3`, no protected cells lie in this row, and `cur == prev`
            // (vectorized `memcmp`), skip all `sw` samples in ~40 ns.
            if self.row_settled[sy] && !row_prot && cur_row == prev_row {
                continue;
            }
            // Fast path for non-protected, non-zone, unhidden rows during an
            // active sharp scene (~80% of a 1080p video/game frame): exact same
            // semantics as the general loop, but hoists `!row_prot`, `!has_hidden`,
            // `!row_zone`, and inner-pixel bounds checks out of the hot loop.
            if !row_prot
                && !has_hidden
                && was_busy
                && self.is_sharp
                && !self.row_has_zone[cy]
                && sw >= 2
            {
                let mut all_settled = true;
                for sx in 1..(sw - 1) {
                    let c = cur_row[sx];
                    let p = prev_row[sx];
                    let d_prev = c.abs_diff(p);
                    let cx = sx >> shift;
                    let mut stationary = d_prev <= STILL_DELTA;
                    if !stationary && d_prev <= STILL_DELTA_STROKE {
                        let cl = cur_row[sx - 1];
                        let cr = cur_row[sx + 1];
                        let ct = cur_top[sx];
                        let cb = cur_bot[sx];
                        let pl = prev_row[sx - 1];
                        let pr = prev_row[sx + 1];
                        let pt = prev_top[sx];
                        let pb = prev_bot[sx];
                        if (c.abs_diff(cl) >= STROKE_EDGE_STEP
                            && p.abs_diff(pl) >= STROKE_EDGE_STEP
                            && (c > cl) == (p > pl))
                            || (c.abs_diff(cr) >= STROKE_EDGE_STEP
                                && p.abs_diff(pr) >= STROKE_EDGE_STEP
                                && (c > cr) == (p > pr))
                            || (c.abs_diff(ct) >= STROKE_EDGE_STEP
                                && p.abs_diff(pt) >= STROKE_EDGE_STEP
                                && (c > ct) == (p > pt))
                            || (c.abs_diff(cb) >= STROKE_EDGE_STEP
                                && p.abs_diff(pb) >= STROKE_EDGE_STEP
                                && (c > cb) == (p > pb))
                        {
                            stationary = true;
                        }
                    }
                    if stationary {
                        let new_age = age_row[sx].saturating_add(1);
                        age_row[sx] = new_age;
                        if new_age < 3 {
                            all_settled = false;
                            let b = base_row[sx];
                            if c.abs_diff(b) > diff_delta {
                                let cur_dx =
                                    c.abs_diff(cur_row[sx - 1]).max(c.abs_diff(cur_row[sx + 1]));
                                let cur_dy = c.abs_diff(cur_top[sx]).max(c.abs_diff(cur_bot[sx]));
                                if cur_dx >= EDGE_STEP || cur_dy >= EDGE_STEP {
                                    if new_age == 1 {
                                        flags_row[cx] |= FLAG_STATIC_WARM
                                            | if cur_dx >= EDGE_STEP { FLAG_WARM_XY } else { 0 };
                                    } else {
                                        let prev_dx = p
                                            .abs_diff(prev_row[sx - 1])
                                            .max(p.abs_diff(prev_row[sx + 1]));
                                        let prev_dy =
                                            p.abs_diff(prev_top[sx]).max(p.abs_diff(prev_bot[sx]));
                                        let old_x = still_row[sx] != 0
                                            && ((c.abs_diff(cur_row[sx - 1]) >= EDGE_STEP
                                                && b.abs_diff(base_row[sx - 1]) >= diff_delta
                                                && (b > base_row[sx - 1])
                                                    == (c > cur_row[sx - 1]))
                                                || (c.abs_diff(cur_row[sx + 1]) >= EDGE_STEP
                                                    && b.abs_diff(base_row[sx + 1]) >= diff_delta
                                                    && (b > base_row[sx + 1])
                                                        == (c > cur_row[sx + 1])));
                                        let old_y = still_row[sx] != 0
                                            && ((c.abs_diff(cur_top[sx]) >= EDGE_STEP
                                                && b.abs_diff(base_top[sx]) >= diff_delta
                                                && (b > base_top[sx]) == (c > cur_top[sx]))
                                                || (c.abs_diff(cur_bot[sx]) >= EDGE_STEP
                                                    && b.abs_diff(base_bot[sx]) >= diff_delta
                                                    && (b > base_bot[sx]) == (c > cur_bot[sx])));
                                        let px =
                                            cur_dx >= EDGE_STEP && prev_dx >= EDGE_STEP && !old_x;
                                        let py =
                                            cur_dy >= EDGE_STEP && prev_dy >= EDGE_STEP && !old_y;
                                        if px || py {
                                            flags_row[cx] |= FLAG_STATIC_CONF
                                                | if px { FLAG_CONF_X } else { 0 }
                                                | if py { FLAG_CONF_Y } else { 0 };
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        age_row[sx] = 0;
                        all_settled = false;
                        any_sample_moved = true;
                        let cur_dx = c.abs_diff(cur_row[sx - 1]).max(c.abs_diff(cur_row[sx + 1]));
                        let cur_dy = c.abs_diff(cur_top[sx]).max(c.abs_diff(cur_bot[sx]));
                        let cur_edge = cur_dx >= EDGE_STEP || cur_dy >= EDGE_STEP;
                        let mut f = 0u8;
                        if d_prev > cell_delta {
                            f |= FLAG_MOVED;
                            if cur_edge {
                                f |= FLAG_EDGE_MOVED;
                            } else {
                                let prev_dx = p
                                    .abs_diff(prev_row[sx - 1])
                                    .max(p.abs_diff(prev_row[sx + 1]));
                                let prev_dy =
                                    p.abs_diff(prev_top[sx]).max(p.abs_diff(prev_bot[sx]));
                                if prev_dx >= EDGE_STEP || prev_dy >= EDGE_STEP {
                                    f |= FLAG_EDGE_MOVED;
                                }
                            }
                        } else {
                            let prev_dx = p
                                .abs_diff(prev_row[sx - 1])
                                .max(p.abs_diff(prev_row[sx + 1]));
                            let prev_dy = p.abs_diff(prev_top[sx]).max(p.abs_diff(prev_bot[sx]));
                            let prev_edge = prev_dx >= EDGE_STEP || prev_dy >= EDGE_STEP;
                            if cur_edge != prev_edge {
                                f |= FLAG_EDGE_MOVED;
                            }
                        }
                        if f != 0 {
                            flags_row[cx] |= f;
                        }
                    }
                }
                self.row_settled[sy] = all_settled;
                continue;
            }
            let mut all_settled = true;

            for sx in 0..sw {
                let c = cur_row[sx];
                let p = prev_row[sx];
                let d_prev = c.abs_diff(p);
                let cx = sx >> shift;
                let in_prot = row_prot && prot_row[cx];
                let sx_l = if sx > 0 { sx - 1 } else { 0 };
                let sx_r = if sx + 1 < sw { sx + 1 } else { sw - 1 };

                // Codec-ringing tolerance strictly on high-contrast glyph strokes
                // (`>= STROKE_EDGE_STEP` with preserved polarity) during busy
                // video, leaving mid-contrast panning CGs and background motion
                // on tight `STILL_DELTA = 8`.
                let mut stationary = d_prev <= STILL_DELTA;
                if !stationary
                    && was_busy
                    && d_prev <= STILL_DELTA_STROKE
                    && (!has_hidden || !hidden_row[cx])
                {
                    let high_contrast_same_pol = (c.abs_diff(cur_row[sx_l]) >= STROKE_EDGE_STEP
                        && p.abs_diff(prev_row[sx_l]) >= STROKE_EDGE_STEP
                        && (c > cur_row[sx_l]) == (p > prev_row[sx_l]))
                        || (c.abs_diff(cur_row[sx_r]) >= STROKE_EDGE_STEP
                            && p.abs_diff(prev_row[sx_r]) >= STROKE_EDGE_STEP
                            && (c > cur_row[sx_r]) == (p > prev_row[sx_r]))
                        || (c.abs_diff(cur_top[sx]) >= STROKE_EDGE_STEP
                            && p.abs_diff(prev_top[sx]) >= STROKE_EDGE_STEP
                            && (c > cur_top[sx]) == (p > prev_top[sx]))
                        || (c.abs_diff(cur_bot[sx]) >= STROKE_EDGE_STEP
                            && p.abs_diff(prev_bot[sx]) >= STROKE_EDGE_STEP
                            && (c > cur_bot[sx]) == (p > prev_bot[sx]));
                    if high_contrast_same_pol {
                        stationary = true;
                    }
                }

                // Ultra-fast skip for already-settled stationary samples.
                if stationary {
                    let new_age = age_row[sx].saturating_add(1);
                    age_row[sx] = new_age;
                    if new_age < 3 {
                        all_settled = false;
                    }
                    if new_age >= 3 && !in_prot {
                        continue;
                    }
                    if has_hidden && hidden_row[cx] {
                        continue;
                    }
                    let b = base_row[sx];
                    let d_base = c.abs_diff(b);
                    let mut flags = 0u8;

                    let need_static = (new_age == 1 || new_age == 2) && d_base > diff_delta;
                    if in_prot || need_static {
                        let cur_dx = c.abs_diff(cur_row[sx_l]).max(c.abs_diff(cur_row[sx_r]));
                        let cur_dy = c.abs_diff(cur_top[sx]).max(c.abs_diff(cur_bot[sx]));
                        if in_prot && (cur_dx >= zone_edge_step || cur_dy >= zone_edge_step) {
                            protected_cur_static_edges += 1;
                        }
                        if need_static {
                            let edge_step = if has_zone && zone_row[cx] {
                                zone_edge_step
                            } else {
                                EDGE_STEP
                            };
                            if cur_dx >= edge_step || cur_dy >= edge_step {
                                if new_age == 1 {
                                    flags |= FLAG_STATIC_WARM;
                                    if cur_dx >= EDGE_STEP {
                                        flags |= FLAG_WARM_XY;
                                    }
                                } else {
                                    let prev_dx =
                                        p.abs_diff(prev_row[sx_l]).max(p.abs_diff(prev_row[sx_r]));
                                    let prev_dy =
                                        p.abs_diff(prev_top[sx]).max(p.abs_diff(prev_bot[sx]));
                                    let old_x = still_row[sx] != 0
                                        && ((c.abs_diff(cur_row[sx_l]) >= EDGE_STEP
                                            && b.abs_diff(base_row[sx_l]) >= diff_delta
                                            && (b > base_row[sx_l]) == (c > cur_row[sx_l]))
                                            || (c.abs_diff(cur_row[sx_r]) >= EDGE_STEP
                                                && b.abs_diff(base_row[sx_r]) >= diff_delta
                                                && (b > base_row[sx_r]) == (c > cur_row[sx_r])));
                                    let old_y = still_row[sx] != 0
                                        && ((c.abs_diff(cur_top[sx]) >= EDGE_STEP
                                            && b.abs_diff(base_top[sx]) >= diff_delta
                                            && (b > base_top[sx]) == (c > cur_top[sx]))
                                            || (c.abs_diff(cur_bot[sx]) >= EDGE_STEP
                                                && b.abs_diff(base_bot[sx]) >= diff_delta
                                                && (b > base_bot[sx]) == (c > cur_bot[sx])));
                                    let px = cur_dx >= EDGE_STEP && prev_dx >= EDGE_STEP && !old_x;
                                    let py = cur_dy >= EDGE_STEP && prev_dy >= EDGE_STEP && !old_y;
                                    if px || py {
                                        flags |= FLAG_STATIC_CONF;
                                        if px {
                                            flags |= FLAG_CONF_X;
                                        }
                                        if py {
                                            flags |= FLAG_CONF_Y;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if in_prot && still_row[sx] != 0 {
                        let nbs = [
                            (base_row[sx_l], cur_row[sx_l]),
                            (base_row[sx_r], cur_row[sx_r]),
                            (base_top[sx], cur_top[sx]),
                            (base_bot[sx], cur_bot[sx]),
                        ];
                        let (mut best_g, mut best_bn, mut best_cn) = (0u8, b, c);
                        for (bn, cn) in nbs {
                            let g = b.abs_diff(bn);
                            if g > best_g {
                                best_g = g;
                                best_bn = bn;
                                best_cn = cn;
                            }
                        }
                        if best_g >= text_edge_step {
                            protected_strokes += 1;
                            let same_polarity = (b > best_bn) == (c > best_cn);
                            let edge_still_strong = c.abs_diff(best_cn) >= text_edge_half;
                            let endpoint_locked =
                                d_base <= diff_delta || best_cn.abs_diff(best_bn) <= diff_delta;
                            if same_polarity && edge_still_strong && endpoint_locked {
                                protected_intact += 1;
                            } else {
                                flags |= FLAG_TEXT_LOST;
                            }
                        }
                    }

                    if flags != 0 {
                        flags_row[cx] |= flags;
                    }
                    continue;
                }

                // Moving sample (`d_prev > STILL_DELTA`): `age` resets to 0.
                age_row[sx] = 0;
                all_settled = false;
                if has_hidden && hidden_row[cx] {
                    continue;
                }
                any_sample_moved = true;

                let edge_step = if has_zone && zone_row[cx] {
                    zone_edge_step
                } else {
                    EDGE_STEP
                };
                let cur_dx = c.abs_diff(cur_row[sx_l]).max(c.abs_diff(cur_row[sx_r]));
                let cur_dy = c.abs_diff(cur_top[sx]).max(c.abs_diff(cur_bot[sx]));
                let cur_edge = cur_dx >= edge_step || cur_dy >= edge_step;

                let mut flags = 0u8;
                if d_prev > cell_delta {
                    flags |= FLAG_MOVED;
                    if cur_edge && !in_prot {
                        // Short-circuit: outside `protected`, `cur_edge` alone
                        // guarantees `FLAG_EDGE_MOVED` (skips 4 `prev` loads).
                        flags |= FLAG_EDGE_MOVED;
                    } else {
                        let prev_dx = p.abs_diff(prev_row[sx_l]).max(p.abs_diff(prev_row[sx_r]));
                        let prev_dy = p.abs_diff(prev_top[sx]).max(p.abs_diff(prev_bot[sx]));
                        let prev_edge = prev_dx >= edge_step || prev_dy >= edge_step;
                        if cur_edge || prev_edge {
                            let still_same_edge = in_prot
                                && cur_edge
                                && prev_edge
                                && ((cur_row[sx_l].abs_diff(prev_row[sx_l]) <= STILL_DELTA
                                    && c.abs_diff(cur_row[sx_l]) >= edge_step
                                    && p.abs_diff(prev_row[sx_l]) >= edge_step
                                    && (c > cur_row[sx_l]) == (p > prev_row[sx_l]))
                                    || (cur_row[sx_r].abs_diff(prev_row[sx_r]) <= STILL_DELTA
                                        && c.abs_diff(cur_row[sx_r]) >= edge_step
                                        && p.abs_diff(prev_row[sx_r]) >= edge_step
                                        && (c > cur_row[sx_r]) == (p > prev_row[sx_r]))
                                    || (cur_top[sx].abs_diff(prev_top[sx]) <= STILL_DELTA
                                        && c.abs_diff(cur_top[sx]) >= edge_step
                                        && p.abs_diff(prev_top[sx]) >= edge_step
                                        && (c > cur_top[sx]) == (p > prev_top[sx]))
                                    || (cur_bot[sx].abs_diff(prev_bot[sx]) <= STILL_DELTA
                                        && c.abs_diff(cur_bot[sx]) >= edge_step
                                        && p.abs_diff(prev_bot[sx]) >= edge_step
                                        && (c > cur_bot[sx]) == (p > prev_bot[sx])));
                            if !still_same_edge {
                                flags |= FLAG_EDGE_MOVED;
                            }
                        }
                    }
                } else {
                    let prev_dx = p.abs_diff(prev_row[sx_l]).max(p.abs_diff(prev_row[sx_r]));
                    let prev_dy = p.abs_diff(prev_top[sx]).max(p.abs_diff(prev_bot[sx]));
                    let prev_edge = prev_dx >= edge_step || prev_dy >= edge_step;
                    if cur_edge != prev_edge {
                        flags |= FLAG_EDGE_MOVED;
                    }
                }

                if in_prot && still_row[sx] != 0 {
                    let b = base_row[sx];
                    let d_base = c.abs_diff(b);
                    let nbs = [
                        (base_row[sx_l], cur_row[sx_l]),
                        (base_row[sx_r], cur_row[sx_r]),
                        (base_top[sx], cur_top[sx]),
                        (base_bot[sx], cur_bot[sx]),
                    ];
                    let (mut best_g, mut best_bn, mut best_cn) = (0u8, b, c);
                    for (bn, cn) in nbs {
                        let g = b.abs_diff(bn);
                        if g > best_g {
                            best_g = g;
                            best_bn = bn;
                            best_cn = cn;
                        }
                    }
                    if best_g >= text_edge_step {
                        protected_strokes += 1;
                        let same_polarity = (b > best_bn) == (c > best_cn);
                        let edge_still_strong = c.abs_diff(best_cn) >= text_edge_half;
                        let endpoint_locked =
                            d_base <= diff_delta || best_cn.abs_diff(best_bn) <= diff_delta;
                        if same_polarity && edge_still_strong && endpoint_locked {
                            protected_intact += 1;
                        } else {
                            flags |= FLAG_TEXT_LOST;
                        }
                    }
                }

                if flags != 0 {
                    flags_row[cx] |= flags;
                }
            }
            self.row_settled[sy] = all_settled;
        }

        // Full-frame updates defer `prev` sync (swapped O(1) at start of next
        // full frame); patched updates sync `prev` immediately after return.
        if any_sample_moved {
            self.drift_checked = false;
            if full_frame {
                self.prev_synced = false;
            }
        }

        // Pass 2: Coarse-cell statistics, fixed-point u16 masking, and episode tracking.
        let cn = cw * ch;
        let (mut cells, mut masked, mut text_edges) = (0usize, 0usize, 0usize);
        let (mut zone_edges, mut edges, mut outside_edges, mut outside_raw) =
            (0usize, 0usize, 0usize, 0usize);
        let (mut text_lost_cells, mut newly_lost_cells) = (0usize, 0usize);
        let mut any_static_flags = 0u8;
        let limit_l = self.limit_l();
        let limit_p = self.limit_p();

        for i in 0..cn {
            if has_hidden && self.hidden[i] {
                continue;
            }
            let f = self.cell_flags[i];
            if f == 0 {
                let a = self.activity[i];
                let e = self.eactivity[i];
                let n = self.noise[i];
                let lm = a > limit_l || n >= NOISE_MASK_U16;
                let el = if has_protected && self.protected[i] {
                    limit_p
                } else {
                    limit_l
                };
                let em = e > el || n >= NOISE_MASK_U16;
                self.activity[i] = ((u32::from(a) * ACT_DECAY_Q16) >> 16) as u16;
                self.eactivity[i] = ((u32::from(e) * ACT_DECAY_Q16) >> 16) as u16;
                self.noise[i] = ((u32::from(n) * NOISE_DECAY_Q16 + 32_768) >> 16) as u16;
                masked += usize::from(lm && em);
                if self.prev_broken[i] {
                    self.prev_broken[i] = false;
                }
                continue;
            }
            any_static_flags |= f;
            let hit = (f & FLAG_MOVED) != 0;
            let ehit = (f & FLAG_EDGE_MOVED) != 0;

            let a = self.activity[i];
            let e = self.eactivity[i];
            let n = self.noise[i];
            let lm = a > limit_l || n >= NOISE_MASK_U16;
            let el = if has_protected && self.protected[i] {
                limit_p
            } else {
                limit_l
            };
            let em = e > el || n >= NOISE_MASK_U16;
            self.activity[i] =
                (((u32::from(a) * ACT_DECAY_Q16) >> 16) + if hit { 1_000 } else { 0 }) as u16;
            self.eactivity[i] =
                (((u32::from(e) * ACT_DECAY_Q16) >> 16) + if ehit { 1_000 } else { 0 }) as u16;
            self.noise[i] = ((u32::from(n) * NOISE_DECAY_Q16 + 32_768) >> 16) as u16;

            if lm && em {
                masked += 1;
            }
            let counted_edge = ehit && !em;
            if (hit && !lm) || counted_edge {
                cells += 1;
                self.episode[i] = true;
            }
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
                self.seen_edge_landing[i] = true;
                if self.zone[i] {
                    zone_edges += 1;
                }
            } else if (hit || ehit) && (f & (FLAG_STATIC_WARM | FLAG_STATIC_CONF)) == 0 {
                self.seen_edge_landing[i] = false;
            }
            if counted_edge && self.protected[i] {
                text_edges += 1;
            }
            if (f & FLAG_TEXT_LOST) != 0 {
                text_lost_cells += 1;
                if !self.prev_broken[i] {
                    newly_lost_cells += 1;
                    self.prev_broken[i] = true;
                    self.episode[i] = true;
                }
            } else if self.prev_broken[i] {
                self.prev_broken[i] = false;
            }
        }

        // Scene motion classification with asymmetric EMA + hysteresis.
        let busy_cells = (cn / 100).max(BUSY_MIN_CELLS);
        let raw_busy = outside_raw >= busy_cells;
        let raw_ebusy = outside_edges >= busy_cells;
        let ba = if raw_busy { BUSY_ATTACK } else { BUSY_RELEASE };
        let eba = if raw_ebusy { BUSY_ATTACK } else { BUSY_RELEASE };
        self.busy += ba * (f32::from(u8::from(raw_busy)) - self.busy);
        self.ebusy += eba * (f32::from(u8::from(raw_ebusy)) - self.ebusy);
        self.is_busy = if self.is_busy {
            self.busy > BUSY_STAY
        } else {
            self.busy > BUSY_ENTER
        };
        self.is_sharp = if self.is_sharp {
            self.ebusy > BUSY_STAY
        } else {
            self.ebusy > BUSY_ENTER
        };
        let busy = self.is_busy;
        let sharp = self.is_sharp;
        let glyph = self.params.min_cells * 3;

        // Protected text integrity verdict (computed BEFORE `detect_pan` so
        // steady moving video with intact text can skip 1D pan search entirely).
        let text_lost_hit = if self.has_protected && protected_strokes >= glyph {
            let broken_strokes = protected_strokes - protected_intact;
            let enough_loss =
                broken_strokes * 4 >= protected_strokes || text_lost_cells >= glyph * 2;
            text_lost_cells >= glyph && enough_loss
        } else {
            false
        };
        let text_intact = self.has_protected && protected_strokes >= glyph && !text_lost_hit;
        if text_lost_hit {
            self.lost_polls = self.lost_polls.saturating_add(1);
        } else {
            self.lost_polls = 0;
        }
        // Only treat `text_lost` as a *new* change on poll 1 or when additional
        // cells break; `clear_overlay` stays true on poll 2+ so the controller
        // clears stale overlay immediately without resetting `pending.last`.
        let text_lost_trigger =
            text_lost_hit && (self.lost_polls == 1 || newly_lost_cells >= self.params.min_cells);
        let clear_overlay = text_lost_hit && self.lost_polls >= 2;

        // 2D pan/scroll detection: skipped completely when `busy && text_intact`
        // (neither `panning` nor `text_scrolling` can change the verdict there).
        let (pan_x, pan_y) = if any_sample_moved
            && !(busy && text_intact)
            && (outside_raw >= self.params.min_cells || cells >= self.params.min_cells)
        {
            self.detect_pan()
        } else {
            self.anchor_age = self.anchor_age.saturating_add(1);
            (0, 0)
        };
        if pan_x != 0 || pan_y != 0 {
            self.pan_hold = 4;
        } else if !(busy && text_intact) {
            self.pan_hold = self.pan_hold.saturating_sub(1);
        }
        let panning = self.pan_hold > 0;

        let raw_scroll_y = pan_y;
        let text_scrolling = if text_intact {
            false
        } else if text_lost_hit && (raw_scroll_y != 0 || pan_x != 0) {
            true
        } else {
            raw_scroll_y != 0 && self.has_protected
        };
        let scroll = if text_scrolling { raw_scroll_y } else { 0 };

        // Pass 3: Coherent `new_static` cluster count (with horizontal/vertical
        // band coherence outside `zone` to reject scattered video clutter).
        let scene_active_now = raw_busy;
        let (mut z_warm, mut o_warm) = (0usize, 0usize);
        let (mut z_static, mut o_static_raw) = (0usize, 0usize);
        let mut o_static = 0usize;
        if (busy || panning)
            && scene_active_now
            && (any_static_flags & (FLAG_STATIC_WARM | FLAG_STATIC_CONF)) != 0
        {
            self.o_static_row.fill(0);
            self.o_static_col.fill(0);
            for cy in 0..ch {
                let row = cy * cw;
                for cx in 0..cw {
                    let i = row + cx;
                    if self.hidden[i]
                        || self.noise[i] >= NOISE_MASK_U16
                        || self.seen_edge_landing[i]
                    {
                        continue;
                    }
                    let f = self.cell_flags[i];
                    let is_warm = (f & FLAG_STATIC_WARM) != 0;
                    let is_conf = (f & FLAG_STATIC_CONF) != 0;
                    if !is_warm && !is_conf {
                        continue;
                    }
                    let in_zone = self.zone[i];
                    let nb = self.neighbor_flags(cx, cy);
                    if is_warm && (nb & (FLAG_STATIC_WARM | FLAG_STATIC_CONF)) != 0 {
                        if in_zone {
                            z_warm += 1;
                        } else if ((f | nb) & FLAG_WARM_XY) != 0 {
                            o_warm += 1;
                        }
                    }
                    if is_conf && (nb & FLAG_STATIC_CONF) != 0 {
                        let axes = (f | nb) & (FLAG_CONF_X | FLAG_CONF_Y);
                        if axes == (FLAG_CONF_X | FLAG_CONF_Y) {
                            if in_zone {
                                z_static += 1;
                            } else {
                                o_static_raw += 1;
                                self.o_static_row[cy] = self.o_static_row[cy].saturating_add(1);
                                self.o_static_col[cx] = self.o_static_col[cx].saturating_add(1);
                            }
                        }
                    }
                }
            }
            if o_static_raw > 0 {
                // Max confirmed static cells concentrated inside any single
                // horizontal text band (`STATIC_BAND_H` coarse rows) or
                // vertical text band (`STATIC_BAND_W` coarse cols).
                let best_h = max_window_sum(&self.o_static_row, STATIC_BAND_H);
                let best_v = max_window_sum(&self.o_static_col, STATIC_BAND_W);
                o_static = best_h.max(best_v);
            }
        }

        let watched = if sharp { zone_edges } else { edges };
        let zone_min = glyph + (2.0 * self.znoise) as usize;
        let text_min = glyph + (2.0 * self.tnoise.max(self.znoise)) as usize;
        let zstatic_min = glyph + (2.0 * self.zsnoise) as usize;
        let ostatic_min = glyph + (2.0 * self.osnoise) as usize;

        let zone_hit = watched >= zone_min;
        let text_hit = text_edges >= text_min || text_lost_trigger;
        let zstatic_hit = z_static >= zstatic_min;
        let ostatic_hit = o_static >= ostatic_min;
        let static_hit = zstatic_hit || ostatic_hit;
        let new_static_cells = z_static + o_static;
        let warming = !static_hit && (z_warm >= zstatic_min || o_warm >= ostatic_min);

        if !busy || scene_active_now {
            self.zone_streak = if zone_hit && text_intact {
                self.zone_streak.saturating_add(1)
            } else {
                0
            };
            if self.zone_streak >= 3 {
                self.znoise += 0.4 * (watched as f32 - self.znoise);
            } else {
                Self::learn(&mut self.znoise, watched, zone_hit);
            }
            Self::learn(&mut self.tnoise, text_edges, text_edges >= text_min);
        }
        if (busy || panning) && scene_active_now {
            self.zstatic_streak = if zstatic_hit {
                self.zstatic_streak.saturating_add(1)
            } else {
                0
            };
            self.ostatic_streak = if ostatic_hit {
                self.ostatic_streak.saturating_add(1)
            } else {
                0
            };
            let za = if zstatic_hit && self.zstatic_streak < 3 {
                0.01
            } else if self.zstatic_streak >= 3 {
                0.4
            } else {
                0.2
            };
            let oa = if ostatic_hit && self.ostatic_streak < 3 {
                0.01
            } else if self.ostatic_streak >= 3 {
                0.4
            } else {
                0.2
            };
            self.zsnoise += za * (z_static as f32 - self.zsnoise);
            self.osnoise += oa * (o_static as f32 - self.osnoise);
        } else if !busy && !panning {
            self.zsnoise *= 0.8;
            self.osnoise *= 0.8;
            self.zstatic_streak = 0;
            self.ostatic_streak = 0;
        }

        // Record confirmed `new_static` cells in `episode` and capture their tight ROI.
        if static_hit {
            let (mut bx0, mut by0, mut bx1, mut by1) = (usize::MAX, usize::MAX, 0usize, 0usize);
            for cy in 0..ch {
                let row = cy * cw;
                for cx in 0..cw {
                    let i = row + cx;
                    if self.hidden[i]
                        || self.noise[i] >= NOISE_MASK_U16
                        || (self.cell_flags[i] & FLAG_STATIC_CONF) == 0
                    {
                        continue;
                    }
                    let in_zone = self.zone[i];
                    if (in_zone && !zstatic_hit) || (!in_zone && !ostatic_hit) {
                        continue;
                    }
                    if !in_zone {
                        let axes = (self.cell_flags[i] | self.neighbor_flags(cx, cy))
                            & (FLAG_CONF_X | FLAG_CONF_Y);
                        if axes != (FLAG_CONF_X | FLAG_CONF_Y) {
                            continue;
                        }
                    }
                    self.episode[i] = true;
                    bx0 = bx0.min(cx);
                    by0 = by0.min(cy);
                    bx1 = bx1.max(cx);
                    by1 = by1.max(cy);
                }
            }
            if bx0 <= bx1 {
                self.last_static_box = Some([bx0, by0, bx1, by1]);
            }
        }

        let mut changed = if text_scrolling {
            cells >= self.params.min_cells || outside_raw >= self.params.min_cells
        } else if busy || panning {
            text_lost_trigger || static_hit || (zone_hit && (!sharp || self.has_zone))
        } else {
            cells >= self.params.min_cells + (2.0 * self.znoise) as usize || text_lost_trigger
        };

        let moving_now = busy || panning || outside_raw >= busy_cells;
        if !moving_now
            && self.was_moving
            && !self.has_protected
            && !changed
            && self.differs_from_ocr()
        {
            changed = true;
            cells = cells.max(glyph);
        }
        self.was_moving = moving_now;

        // Slow fade-in detection against `drift_base` (still scenes only).
        if busy || panning || changed || self.drift_base.len() != self.cur.len() {
            self.drift_base.copy_from_slice(&self.cur);
            self.drift_checked = true;
        } else if !self.drift_checked {
            self.drift_checked = true;
            let drift = self.drift();
            if drift >= zone_min {
                tracing::trace!("faded in around the text: {drift} cells since the last change");
                changed = true;
                cells = cells.max(drift);
                self.drift_base.copy_from_slice(&self.cur);
            }
        }

        let confirmed_static = static_hit && !warming && !text_scrolling;
        let out_of_zone_only =
            (busy || panning) && ostatic_hit && !zstatic_hit && !text_lost_trigger && !zone_hit;
        let empty_disappear = busy
            && text_lost_hit
            && self.lost_polls >= 2
            && !static_hit
            && !warming
            && protected_cur_static_edges < glyph;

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
            scroll_x: pan_x,
            warming,
            text_lost: text_lost_cells,
            new_static: new_static_cells,
            clear_overlay,
            confirmed_static,
            out_of_zone_only,
            empty_disappear,
        }
    }

    #[inline]
    fn neighbor_flags(&self, cx: usize, cy: usize) -> u8 {
        let cw = self.cw as usize;
        let ch = self.ch as usize;
        let y0 = cy.saturating_sub(1);
        let y1 = (cy + 1).min(ch - 1);
        let x0 = cx.saturating_sub(1);
        let x1 = (cx + 1).min(cw - 1);
        let mut acc = 0u8;
        for ny in y0..=y1 {
            let row = ny * cw;
            for nx in x0..=x1 {
                if nx == cx && ny == cy {
                    continue;
                }
                acc |= self.cell_flags[row + nx];
            }
        }
        acc
    }

    /// 2D pan/scroll detection from coarse row and column luma profiles.
    /// Checks frame-to-frame shift first, then falls back to a rolling anchor
    /// so ultra-slow pans (≤ 1 px/poll) are still caught.
    fn detect_pan(&mut self) -> (i32, i32) {
        self.fill_profile_sums();
        let rbin = (self.ch as usize).div_ceil(PROFILE_BINS).max(1);
        let cbin = (self.cw as usize).div_ceil(PROFILE_BINS).max(1);
        build_profile(&self.row_sum, &self.row_cnt, rbin, &mut self.row_prof);
        build_profile(&self.col_sum, &self.col_cnt, cbin, &mut self.col_prof);

        let mut dy = detect_shift_1d(&self.prev_row_prof, &self.row_prof);
        let mut dx = detect_shift_1d(&self.prev_col_prof, &self.col_prof);

        self.prev_row_prof.copy_from_slice(&self.row_prof);
        self.prev_col_prof.copy_from_slice(&self.col_prof);

        self.anchor_age = self.anchor_age.saturating_add(1);
        if dx == 0 && dy == 0 && self.anchor_age >= 2 {
            let ady = detect_shift_1d(&self.anchor_row_prof, &self.row_prof);
            let adx = detect_shift_1d(&self.anchor_col_prof, &self.col_prof);
            if adx != 0 || ady != 0 {
                dx = adx;
                dy = ady;
                self.anchor_row_prof.copy_from_slice(&self.row_prof);
                self.anchor_col_prof.copy_from_slice(&self.col_prof);
                self.anchor_age = 0;
            }
        }
        if self.anchor_age >= ANCHOR_POLLS {
            self.anchor_row_prof.copy_from_slice(&self.row_prof);
            self.anchor_col_prof.copy_from_slice(&self.col_prof);
            self.anchor_age = 0;
        }
        (dx, dy)
    }

    /// Text-zone cells (or all cells when there is no text yet) that drifted
    /// from `drift_base` (slow fade-in); zero heap allocations.
    fn drift(&mut self) -> usize {
        let sw = self.sw as usize;
        let sh = self.sh as usize;
        let cw = self.cw as usize;
        let shift = usize::from(self.cell_shift);
        let delta = self.params.cell_delta;
        let any_zone = self.has_zone;

        // Reuse `cell_flags` bit 0 to record drifted coarse cells.
        self.cell_flags.fill(0);
        let mut n = 0usize;
        for sy in 0..sh {
            let cy = sy >> shift;
            let row_i = sy * sw;
            let cell_row = cy * cw;
            for sx in 0..sw {
                let ci = cell_row + (sx >> shift);
                if self.cell_flags[ci] != 0
                    || self.hidden[ci]
                    || (any_zone && !self.zone[ci])
                    || self.masked(ci)
                {
                    continue;
                }
                let idx = row_i + sx;
                if self.cur[idx].abs_diff(self.drift_base[idx]) > delta {
                    self.cell_flags[ci] = 1;
                    n += 1;
                }
            }
        }
        if n >= self.params.min_cells * 3 {
            for (ep, &f) in self.episode.iter_mut().zip(&self.cell_flags) {
                if f != 0 {
                    *ep = true;
                }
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

    /// Compares a full-resolution frame with the previous poll.
    pub fn update(&mut self, img: &BgraImage) -> Change {
        self.update_pixels(&img.into())
    }

    pub fn update_pixels(&mut self, img: &Pixels) -> Change {
        self.idle_polls = 0;
        let (step, sw, sh) = sample_layout(img.width, img.height);
        let src = Some((img.width, img.height));
        if self.src != src || self.sw != sw || self.sh != sh || self.cell_shift != 1 {
            self.init_grid(src, step, sw, sh, 1);
            self.sample_full_into(img);
            return self.finish_init();
        }
        std::mem::swap(&mut self.cur, &mut self.prev);
        self.sample_full_into(img);
        self.finish(true)
    }

    /// Compares a GPU-downsampled exact-pixel luma frame (`sw`×`sh`, stride `>= sw`)
    /// corresponding to source size `src_w`×`src_h` at `step` (from [`Self::sample_layout_for`]).
    /// Zero BGRA→luma CPU conversion and zero `cur`/`prev` memcpy.
    #[allow(clippy::too_many_arguments)]
    pub fn update_luma(
        &mut self,
        src_w: u32,
        src_h: u32,
        step: u32,
        sw: u32,
        sh: u32,
        luma: &[u8],
        stride: usize,
    ) -> Change {
        self.idle_polls = 0;
        let src = Some((src_w, src_h));
        let fresh = self.src != src
            || self.step != step
            || self.sw != sw
            || self.sh != sh
            || self.cell_shift != 1;
        if fresh {
            self.init_grid(src, step, sw, sh, 1);
        } else {
            std::mem::swap(&mut self.cur, &mut self.prev);
        }
        let sw_u = sw as usize;
        let sh_u = sh as usize;
        if stride == sw_u && luma.len() >= sw_u * sh_u {
            self.cur[..sw_u * sh_u].copy_from_slice(&luma[..sw_u * sh_u]);
        } else {
            for sy in 0..sh_u {
                let off = sy * stride;
                if off + sw_u > luma.len() {
                    break;
                }
                self.cur[sy * sw_u..(sy + 1) * sw_u].copy_from_slice(&luma[off..off + sw_u]);
            }
        }
        if fresh {
            self.finish_init()
        } else {
            self.finish(true)
        }
    }

    /// Compares a frame already scaled to `grid_size` (one pixel per cell).
    pub fn update_scaled(&mut self, img: &BgraImage) -> Change {
        self.idle_polls = 0;
        let sw = img.width;
        let sh = img.height;
        if self.src.is_some() || self.sw != sw || self.sh != sh || self.cell_shift != 0 {
            self.init_grid(None, 1, sw, sh, 0);
            for (dst, p) in self.cur.iter_mut().zip(img.data.as_chunks::<4>().0) {
                *dst = bgra_luma(p[0], p[1], p[2]);
            }
            return self.finish_init();
        }
        std::mem::swap(&mut self.cur, &mut self.prev);
        for (dst, p) in self.cur.iter_mut().zip(img.data.as_chunks::<4>().0) {
            *dst = bgra_luma(p[0], p[1], p[2]);
        }
        self.finish(true)
    }

    /// A full-resolution grid of a `w`×`h` source exists, so `patch_rect` /
    /// `update_patches` can be used.
    pub fn has_exact_grid(&self, w: u32, h: u32) -> bool {
        self.src == Some((w, h)) && !self.cur.is_empty()
    }

    /// Source-pixel rect `[x, y, w, h]` covering whole sample positions around
    /// `r` (also source px), or `None` if `r` misses the source.
    pub fn patch_rect(&self, r: [i32; 4]) -> Option<[u32; 4]> {
        let (sw_src, sh_src) = self.src?;
        let x0 = r[0].max(0) as u32;
        let y0 = r[1].max(0) as u32;
        let x1 = ((r[0] + r[2]).max(0) as u32).min(sw_src);
        let y1 = ((r[1] + r[3]).max(0) as u32).min(sh_src);
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        let step = self.step;
        let sx0 = (x0 / step).saturating_sub(1);
        let sy0 = (y0 / step).saturating_sub(1);
        let sx1 = (x1.div_ceil(step) + 1).min(self.sw);
        let sy1 = (y1.div_ceil(step) + 1).min(self.sh);
        let px0 = sx0 * step;
        let py0 = sy0 * step;
        let px1 = ((sx1 - 1) * step + 1).min(sw_src);
        let py1 = ((sy1 - 1) * step + 1).min(sh_src);
        Some([px0, py0, px1 - px0, py1 - py0])
    }

    /// Compares only the samples inside the given patches (rects from
    /// `patch_rect` with their full-resolution pixels); every other sample
    /// counts as unchanged. Needs `has_exact_grid`.
    pub fn update_patches(&mut self, patches: &[([u32; 4], Pixels)]) -> Change {
        if self.src.is_none() {
            return Change::default();
        }
        self.idle_polls = 0;
        if !self.prev_synced {
            self.prev.copy_from_slice(&self.cur);
            self.prev_synced = true;
        }
        let step = self.step;
        let step_bytes = step as usize * 4;
        let sw = self.sw as usize;
        let mut ranges: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(patches.len());

        for ([px, py, pw, ph], img) in patches {
            if img.width < *pw || img.height < *ph || *pw == 0 || *ph == 0 {
                continue;
            }
            let sx0 = px.div_ceil(step).min(self.sw);
            let sy0 = py.div_ceil(step).min(self.sh);
            let sx1 = (px + pw).div_ceil(step).min(self.sw);
            let sy1 = (py + ph).div_ceil(step).min(self.sh);
            if sx0 >= sx1 || sy0 >= sy1 {
                continue;
            }
            ranges.push((sx0, sy0, sx1, sy1));
            let x_start_off = (sx0 * step - px) as usize * 4;
            let count = (sx1 - sx0) as usize;
            let row_end = x_start_off + (count - 1) * step_bytes + 3;
            let stride = img.stride;
            let data = img.data;

            for sy in sy0..sy1 {
                let row_off = (sy * step - py) as usize * stride;
                if row_off + row_end >= data.len() {
                    break;
                }
                let row = &data[row_off..=(row_off + row_end)];
                let dst =
                    &mut self.cur[sy as usize * sw + sx0 as usize..sy as usize * sw + sx1 as usize];
                let mut off = x_start_off;
                for slot in dst {
                    *slot = bgra_luma(row[off], row[off + 1], row[off + 2]);
                    off += step_bytes;
                }
            }
        }
        let change = self.finish(false);
        // Sync only the patched sample ranges into `prev` (instead of all 130 KB).
        for (sx0, sy0, sx1, sy1) in ranges {
            for sy in sy0..sy1 {
                let a = sy as usize * sw + sx0 as usize;
                let b = sy as usize * sw + sx1 as usize;
                self.prev[a..b].copy_from_slice(&self.cur[a..b]);
            }
        }
        change
    }

    /// Nothing on screen changed (no dirty rectangles): only the statistics
    /// and pixel stability counters advance.
    pub fn update_unchanged(&mut self) -> Change {
        if self.cur.is_empty() {
            return Change::default();
        }
        if !self.prev_synced {
            self.prev.copy_from_slice(&self.cur);
            self.prev_synced = true;
        }
        self.idle_polls = self.idle_polls.saturating_add(1);
        if self.idle_polls < IDLE_FAST_PATH_POLLS {
            return self.finish(false);
        }
        // Ultra-cheap idle fast path: `cur == prev` and `age >= 3` everywhere.
        let mut masked = 0usize;
        let limit_l = self.limit_l();
        let limit_p = self.limit_p();
        if self.has_hidden {
            for i in 0..self.activity.len() {
                if self.hidden[i] {
                    continue;
                }
                let a = self.activity[i];
                let e = self.eactivity[i];
                let n = self.noise[i];
                let lm = a > limit_l || n >= NOISE_MASK_U16;
                let el = if self.protected[i] { limit_p } else { limit_l };
                let em = e > el || n >= NOISE_MASK_U16;
                self.activity[i] = ((u32::from(a) * ACT_DECAY_Q16) >> 16) as u16;
                self.eactivity[i] = ((u32::from(e) * ACT_DECAY_Q16) >> 16) as u16;
                self.noise[i] = ((u32::from(n) * NOISE_DECAY_Q16 + 32_768) >> 16) as u16;
                if lm && em {
                    masked += 1;
                }
            }
        } else {
            for a in &mut self.activity {
                *a = ((u32::from(*a) * ACT_DECAY_Q16) >> 16) as u16;
            }
            for e in &mut self.eactivity {
                *e = ((u32::from(*e) * ACT_DECAY_Q16) >> 16) as u16;
            }
            for n in &mut self.noise {
                *n = ((u32::from(*n) * NOISE_DECAY_Q16 + 32_768) >> 16) as u16;
            }
            for (((&a, &e), &n), &p) in self
                .activity
                .iter()
                .zip(&self.eactivity)
                .zip(&self.noise)
                .zip(&self.protected)
            {
                let el = if p { limit_p } else { limit_l };
                masked += usize::from(n >= NOISE_MASK_U16 || (a > limit_l && e > el));
            }
        }
        self.busy *= 1.0 - BUSY_RELEASE;
        self.ebusy *= 1.0 - BUSY_RELEASE;
        if self.busy <= BUSY_STAY {
            self.is_busy = false;
        }
        if self.ebusy <= BUSY_STAY {
            self.is_sharp = false;
        }
        self.znoise *= 0.8;
        self.tnoise *= 0.8;
        self.zsnoise *= 0.8;
        self.osnoise *= 0.8;
        self.zone_streak = 0;
        self.zstatic_streak = 0;
        self.ostatic_streak = 0;
        self.pan_hold = 0;
        self.was_moving = false;
        let glyph = self.params.min_cells * 3;
        Change {
            cells: 0,
            masked,
            changed: false,
            text: false,
            busy: self.is_busy,
            zone: 0,
            zone_min: glyph + (2.0 * self.znoise) as usize,
            sharp: self.is_sharp,
            outside_edges: 0,
            scroll: 0,
            scroll_x: 0,
            warming: false,
            text_lost: 0,
            new_static: 0,
            clear_overlay: false,
            confirmed_static: false,
            out_of_zone_only: false,
            empty_disappear: false,
        }
    }

    /// Snapshots the current frame as the reference for the latest OCR result.
    /// Pixels that were stationary (`age >= 1`, or any pixel in a still scene)
    /// are recorded in `ocr_still` so moving movie pixels behind text are
    /// excluded from future `text_lost` checks.
    pub fn commit_ocr(&mut self) {
        if self.cur.is_empty() {
            return;
        }
        self.ocr_base.copy_from_slice(&self.cur);
        self.drift_base.copy_from_slice(&self.cur);
        let scene_moving = self.is_busy || self.pan_hold > 0;
        if scene_moving {
            for (st, &a) in self.ocr_still.iter_mut().zip(&self.age) {
                *st = u8::from(a >= 1);
            }
        } else {
            self.ocr_still.fill(1);
        }
        self.prev_broken.fill(false);
        self.seen_edge_landing.fill(false);
        self.lost_polls = 0;
        self.has_ocr_base = true;
        self.update_text_edge_step();
    }

    /// Computes an adaptive edge-contrast threshold inside `protected` from
    /// `ocr_base` so dimmed background edges showing through a translucent
    /// textbox are excluded from `text_lost` while true glyph strokes stay
    /// tracked.
    fn update_text_edge_step(&mut self) {
        if !self.has_protected || self.ocr_base.is_empty() {
            self.text_edge_step = EDGE_STEP;
            return;
        }
        let sw = self.sw as usize;
        let sh = self.sh as usize;
        let cw = self.cw as usize;
        let shift = usize::from(self.cell_shift);
        let mut max_grad = 0u8;
        for sy in 0..sh {
            let cy = sy >> shift;
            let cell_row = cy * cw;
            let row_i = sy * sw;
            let top_i = sy.saturating_sub(1) * sw;
            let bot_i = (sy + 1).min(sh - 1) * sw;
            let base_row = &self.ocr_base[row_i..row_i + sw];
            let base_top = &self.ocr_base[top_i..top_i + sw];
            let base_bot = &self.ocr_base[bot_i..bot_i + sw];
            let still_row = &self.ocr_still[row_i..row_i + sw];
            for sx in 0..sw {
                let ci = cell_row + (sx >> shift);
                if !self.protected[ci] || still_row[sx] == 0 {
                    continue;
                }
                let b = base_row[sx];
                let sx_l = sx.saturating_sub(1);
                let sx_r = (sx + 1).min(sw - 1);
                let g = b
                    .abs_diff(base_row[sx_l])
                    .max(b.abs_diff(base_row[sx_r]))
                    .max(b.abs_diff(base_top[sx]))
                    .max(b.abs_diff(base_bot[sx]));
                if g > max_grad {
                    max_grad = g;
                }
            }
        }
        self.text_edge_step = (max_grad / 2).max(EDGE_STEP);
    }

    /// Synchronizes the grid with a manually captured frame (e.g. hotkey
    /// capture) and commits it as the OCR reference so the next auto-poll
    /// does not redundantly re-OCR the same frame.
    pub fn sync_ocr(&mut self, img: &BgraImage) {
        let pixels: Pixels = img.into();
        let (step, sw, sh) = sample_layout(pixels.width, pixels.height);
        let src = Some((pixels.width, pixels.height));
        if self.src != src || self.sw != sw || self.sh != sh || self.cell_shift != 1 {
            self.init_grid(src, step, sw, sh, 1);
            self.sample_full_into(&pixels);
            self.prev.copy_from_slice(&self.cur);
            self.compute_initial_profiles();
        } else {
            self.sample_full_into(&pixels);
            self.prev.copy_from_slice(&self.cur);
        }
        self.prev_synced = true;
        self.age.fill(2);
        self.row_settled.fill(false);
        self.commit_ocr();
        self.end_episode();
    }

    /// Marks the currently protected text as cleared (e.g. a subtitle
    /// disappeared into empty moving video) without running OCR, while
    /// preserving the watched `zone` and `zone_prior` for the next subtitle.
    pub fn clear_protected(&mut self) {
        self.protected.fill(false);
        self.row_has_protected.fill(false);
        self.prev_broken.fill(false);
        self.seen_edge_landing.fill(false);
        self.has_protected = false;
        self.lost_polls = 0;
        self.commit_ocr();
        self.end_episode();
    }

    /// Tight bounding box `[x, y, w, h]` in source pixels covering the latest
    /// confirmed `new_static` cluster (falling back to active `episode` cells),
    /// for Stage-2 lightweight detector gating.
    pub fn episode_roi(&self, src_w: u32, src_h: u32) -> Option<[f32; 4]> {
        if self.cw == 0 || self.ch == 0 || src_w == 0 || src_h == 0 {
            return None;
        }
        let [min_x, min_y, max_x, max_y] = if let Some(b) = self.last_static_box {
            b
        } else {
            let cw = self.cw as usize;
            let ch = self.ch as usize;
            let (mut bx0, mut by0, mut bx1, mut by1) = (usize::MAX, usize::MAX, 0usize, 0usize);
            for cy in 0..ch {
                let row = cy * cw;
                for cx in 0..cw {
                    if self.episode[row + cx] {
                        bx0 = bx0.min(cx);
                        by0 = by0.min(cy);
                        bx1 = bx1.max(cx);
                        by1 = by1.max(cy);
                    }
                }
            }
            if bx0 > bx1 {
                return None;
            }
            [bx0, by0, bx1, by1]
        };
        let sx = src_w as f32 / self.cw as f32;
        let sy = src_h as f32 / self.ch as f32;
        let x0 = (min_x as f32 * sx).max(0.0);
        let y0 = (min_y as f32 * sy).max(0.0);
        let x1 = ((max_x + 1) as f32 * sx).min(src_w as f32);
        let y1 = ((max_y + 1) as f32 * sy).min(src_h as f32);
        Some([x0, y0, (x1 - x0).max(1.0), (y1 - y0).max(1.0)])
    }

    /// Whether the current frame still differs from the last committed OCR
    /// frame on unmasked cells (used in still scenes to cancel transient
    /// changes like eye blinks or passing particles before running OCR).
    pub fn differs_from_ocr(&self) -> bool {
        if !self.has_ocr_base || self.cur.is_empty() {
            return true;
        }
        if self.is_busy || self.pan_hold > 0 {
            return true;
        }
        let sw = self.sw as usize;
        let sh = self.sh as usize;
        let cw = self.cw as usize;
        let shift = usize::from(self.cell_shift);
        let delta = self.params.cell_delta;
        let need = self.params.min_cells;
        let limit_flicker = (self.params.flicker * ACT_SCALE).round() as u16;
        let mut diff_cells = 0usize;
        for cy in 0..self.ch as usize {
            let sy0 = cy << shift;
            let sy1 = (sy0 + (1 << shift)).min(sh);
            let cell_row = cy * cw;
            for cx in 0..cw {
                let ci = cell_row + cx;
                // Skip only true flicker (`activity > flicker`) or learned
                // noise, not novelty (`flicker * NOVELTY`) — a freshly changed
                // cell has `activity == 0.1` right after its own first change.
                if self.hidden[ci]
                    || self.activity[ci] > limit_flicker
                    || self.noise[ci] >= NOISE_MASK_U16
                {
                    continue;
                }
                let sx0 = cx << shift;
                let sx1 = (sx0 + (1 << shift)).min(sw);
                let mut hit = false;
                'cell: for sy in sy0..sy1 {
                    let row = sy * sw;
                    for sx in sx0..sx1 {
                        let i = row + sx;
                        if self.cur[i].abs_diff(self.ocr_base[i]) > delta {
                            hit = true;
                            break 'cell;
                        }
                    }
                }
                if hit {
                    diff_cells += 1;
                    if diff_cells >= need {
                        return true;
                    }
                }
            }
        }
        false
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
                let step: u32 = if self.protected[i] { 500 } else { 1_000 };
                let grown = (u32::from(self.noise[i]) * 3 / 2 + step).min(u32::from(NOISE_MAX_U16));
                self.noise[i] = grown as u16;
            }
        }
        self.end_episode();
    }

    pub fn end_episode(&mut self) {
        self.episode.fill(false);
    }

    /// The episode changed less than about one glyph (`min_cells` × 3
    /// cells): a twinkle, not text. Worth no OCR.
    pub fn episode_is_tiny(&self) -> bool {
        self.episode.iter().filter(|e| **e).count() < self.params.min_cells * 3
    }

    /// Cells under the current text (rects in source px of a `src_w`×`src_h`
    /// frame) learn noise more slowly, guard against background scrolling,
    /// and define the zone watched in a moving scene; replaces the previous set.
    pub fn protect(&mut self, src_w: u32, src_h: u32, rects: impl IntoIterator<Item = [f32; 4]>) {
        if self.protected.is_empty() || src_w == 0 || src_h == 0 {
            return;
        }
        self.protected.fill(false);
        self.row_has_protected.fill(false);
        self.prev_broken.fill(false);
        self.seen_edge_landing.fill(false);
        self.lost_polls = 0;
        let rects: Vec<[f32; 4]> = rects.into_iter().collect();
        // No text (an empty textbox between lines, a transition): keep
        // watching where the last text was; the next one comes there.
        if rects.is_empty() {
            self.has_protected = false;
            return;
        }
        self.zone.fill(false);
        self.has_protected = true;
        self.has_zone = true;
        let (sx, sy) = (self.cw as f32 / src_w as f32, self.ch as f32 / src_h as f32);
        let mut bbox: Option<[f32; 4]> = None;
        let mut line_h = 0f32;
        let mut vertical_lines = 0usize;
        let total_lines = rects.len();
        for [x, y, w, h] in rects {
            Self::fill(
                &mut self.protected,
                self.cw,
                self.ch,
                [x * sx, y * sy, (x + w) * sx, (y + h) * sy],
                1.0,
            );
            let py0 = ((y * sy) - 1.0).floor().max(0.0) as u32;
            let py1 = (((y + h) * sy) + 1.0).ceil().max(0.0).min(self.ch as f32) as u32;
            for cy in py0..py1 {
                self.row_has_protected[cy as usize] = true;
            }
            if h > w * 1.5 {
                vertical_lines += 1;
            }
            line_h = line_h.max(w.min(h));
            let b = bbox.get_or_insert([x, y, x + w, y + h]);
            *b = [b[0].min(x), b[1].min(y), b[2].max(x + w), b[3].max(y + h)];
        }
        if let Some([x0, y0, x1, y1]) = bbox {
            let m = line_h;
            let is_vertical = vertical_lines * 2 > total_lines;
            // Vertical Japanese text grows to the LEFT and below; horizontal
            // text grows to the RIGHT and below (plus a modest left margin for
            // centered lines).
            let (ml, mr, mb) = if is_vertical {
                (m * 1.5, m * 0.5, m)
            } else {
                (m * 0.5, m, m)
            };
            Self::fill(
                &mut self.zone,
                self.cw,
                self.ch,
                [(x0 - ml) * sx, y0 * sy, (x1 + mr) * sx, (y1 + mb) * sy],
                0.0,
            );
            // Update decaying spatial prior of confirmed text bands so a single
            // stray OCR (e.g. a corner logo or popup choice) never forgets the
            // main subtitle / dialogue band.
            for (z, p) in self.zone.iter_mut().zip(&mut self.zone_prior) {
                if *z {
                    *p = p.saturating_add(2).min(ZONE_PRIOR_MAX);
                } else {
                    *p = p.saturating_sub(1);
                    if *p >= ZONE_PRIOR_ACTIVE {
                        *z = true;
                    }
                }
            }
            let cw = self.cw as usize;
            for cy in 0..self.ch as usize {
                self.row_has_zone[cy] = self.zone[cy * cw..(cy + 1) * cw].iter().any(|&z| z);
            }
        }
        self.update_text_edge_step();
    }

    /// Marks the cells of a cell-space rect `[x0, y0, x1, y1]`, padded by `pad` cells.
    fn fill(mask: &mut [bool], w: u32, h: u32, [x0, y0, x1, y1]: [f32; 4], pad: f32) {
        let cx0 = (x0 - pad).floor().max(0.0) as u32;
        let cy0 = (y0 - pad).floor().max(0.0) as u32;
        let cx1 = ((x1 + pad).ceil().max(0.0) as u32).min(w);
        let cy1 = ((y1 + pad).ceil().max(0.0) as u32).min(h);
        for cy in cy0..cy1 {
            let row = (cy * w) as usize;
            for cx in cx0..cx1 {
                mask[row + cx as usize] = true;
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
        self.hidden.fill(false);
        self.has_hidden = !rects.is_empty();
        if rects.is_empty() {
            return;
        }
        let (sx, sy) = (self.cw as f32 / src_w as f32, self.ch as f32 / src_h as f32);
        for &[x, y, w, h] in rects {
            let x0 = (x * sx).floor().max(0.0) as u32;
            let y0 = (y * sy).floor().max(0.0) as u32;
            let x1 = ((x + w) * sx).ceil().max(0.0).min(self.cw as f32) as u32;
            let y1 = ((y + h) * sy).ceil().max(0.0).min(self.ch as f32) as u32;
            for cy in y0..y1 {
                let row = (cy * self.cw) as usize;
                for cx in x0..x1 {
                    self.hidden[row + cx as usize] = true;
                }
            }
        }
    }

    pub fn reset(&mut self) {
        self.src = None;
        self.sw = 0;
        self.sh = 0;
        self.cw = 0;
        self.ch = 0;
        self.cur.clear();
        self.prev.clear();
        self.has_ocr_base = false;
        self.has_protected = false;
        self.has_zone = false;
        self.prev_synced = true;
        self.idle_polls = 0;
    }
}

/// Sliding-window maximum sum over `counts` of width `win` (O(n)).
fn max_window_sum(counts: &[u16], win: usize) -> usize {
    if counts.is_empty() || win == 0 {
        return 0;
    }
    let w = win.min(counts.len());
    let mut sum: usize = counts[..w].iter().map(|&c| usize::from(c)).sum();
    let mut best = sum;
    for i in w..counts.len() {
        sum += usize::from(counts[i]);
        sum -= usize::from(counts[i - w]);
        if sum > best {
            best = sum;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: u32, h: u32, paint: &[(u32, u32, u32, u32)]) -> BgraImage {
        let mut data = vec![0u8; (w * h * 4) as usize];
        for &(x, y, rw, rh) in paint {
            for yy in y..(y + rh).min(h) {
                for xx in x..(x + rw).min(w) {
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
                text_polls += u32::from(c.text);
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

    /// 2D glyph-like strokes (both vertical bars and horizontal crossbars,
    /// like Japanese kanji/kana) across `[x, y, w, h]`.
    fn glyphs(x: u32, y: u32, w: u32, h: u32) -> Vec<(u32, u32, u32, u32)> {
        let mut out = Vec::new();
        let step = 12u32;
        for i in 0..w / step {
            let gx = x + i * step;
            // Vertical stroke + top/middle horizontal bars.
            out.push((gx, y, 2, h));
            out.push((gx + 6, y, 2, h));
            out.push((gx, y, 8, 2));
            out.push((gx, y + h / 2, 8, 2));
        }
        out
    }

    /// Detailed panning background (sharp checkerboard/stripes/buildings)
    /// shifted by `(ox, oy)` pixels, with optional static foreground painted
    /// directly on top (no textbox).
    fn panning_bg(
        w: u32,
        h: u32,
        ox: i32,
        oy: i32,
        dim_box: Option<(u32, u32, u32, u32)>,
        fg: &[(u32, u32, u32, u32)],
    ) -> BgraImage {
        let mut data = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            let sy = (y as i32 + oy).rem_euclid(200) as u32;
            for x in 0..w {
                let sx = (x as i32 + ox).rem_euclid(240) as u32;
                // Distinct multi-scale scenery pattern (buildings + windows + sky).
                let v = if ((sx / 30) + (sy / 25)).is_multiple_of(2) {
                    45u8
                } else if (sx % 30) < 12 && (sy % 25) < 10 {
                    165u8
                } else {
                    105u8
                };
                let v = if let Some((bx, by, bw, bh)) = dim_box
                    && x >= bx
                    && x < bx + bw
                    && y >= by
                    && y < by + bh
                {
                    // 70% dark translucent textbox over the background.
                    (u16::from(v) * 3 / 10) as u8
                } else {
                    v
                };
                let i = ((y * w + x) * 4) as usize;
                data[i] = v;
                data[i + 1] = v;
                data[i + 2] = v;
                data[i + 3] = 255;
            }
        }
        for &(x, y, rw, rh) in fg {
            for yy in y..(y + rh).min(h) {
                for xx in x..(x + rw).min(w) {
                    let i = ((yy * w + xx) * 4) as usize;
                    data[i..i + 3].copy_from_slice(&[255, 255, 255]);
                }
            }
        }
        BgraImage::new(w, h, data).unwrap()
    }

    /// Chaotic background movie frame `t` (different sharp shapes/textures
    /// every poll across the entire frame, including behind the text).
    fn movie_frame(w: u32, h: u32, t: u32, fg: &[(u32, u32, u32, u32)]) -> BgraImage {
        let mut data = vec![0u8; (w * h * 4) as usize];
        // Deterministic chaotic wave + sharp moving shapes (not a rigid shift).
        let seed = t.wrapping_mul(2_654_435_761);
        for y in 0..h {
            let gy = y / 16;
            for x in 0..w {
                let gx = x / 16;
                let hval = (gx.wrapping_mul(374_761_393)
                    ^ gy.wrapping_mul(668_265_263)
                    ^ seed.wrapping_mul(1_274_126_177))
                .rotate_left(13);
                // Keep movie luma in 15..195 so white (255) un-outlined text
                // always stays readable.
                let v = 15 + ((hval >> 24) as u8 % 180);
                let i = ((y * w + x) * 4) as usize;
                data[i] = v;
                data[i + 1] = v;
                data[i + 2] = v;
                data[i + 3] = 255;
            }
        }
        for &(x, y, rw, rh) in fg {
            for yy in y..(y + rh).min(h) {
                for xx in x..(x + rw).min(w) {
                    let i = ((yy * w + xx) * 4) as usize;
                    data[i..i + 3].copy_from_slice(&[255, 255, 255]);
                }
            }
        }
        BgraImage::new(w, h, data).unwrap()
    }

    #[test]
    fn vertical_scrolling_background_behind_static_text_settles() {
        let mut d = ChangeDetector::default();
        let text = glyphs(100, 300, 360, 28);
        let box_rect = Some((80, 285, 640, 90));
        d.update(&panning_bg(800, 400, 0, 0, box_rect, &text));
        d.protect(800, 400, [[100.0, 300.0, 360.0, 28.0]]);
        d.commit_ocr();

        // Background scrolls vertically upward 8 px/poll for 25 polls.
        for t in 1..25i32 {
            let c = d.update(&panning_bg(800, 400, 0, t * 8, box_rect, &text));
            if t >= 10 {
                assert_eq!(
                    c.scroll, 0,
                    "vertical BG pan misclassified as scroll: {c:?}"
                );
                assert!(!c.changed, "vertical BG pan triggered at poll {t}: {c:?}");
            }
        }
        // New line replaces the old one while vertical pan continues.
        let text2 = glyphs(104, 304, 360, 28);
        let c = d.update(&panning_bg(800, 400, 0, 25 * 8, box_rect, &text2));
        assert!(
            c.changed && c.text,
            "new line missed during vertical pan: {c:?}"
        );
    }

    #[test]
    fn horizontal_and_diagonal_scrolling_background_behind_static_text() {
        for (dx, dy) in [(9i32, 0i32), (-9, 0), (7, 5), (-6, -5)] {
            let mut d = ChangeDetector::default();
            let text = glyphs(100, 300, 360, 28);
            let box_rect = Some((80, 285, 640, 90));
            d.update(&panning_bg(800, 400, 0, 0, box_rect, &text));
            d.protect(800, 400, [[100.0, 300.0, 360.0, 28.0]]);
            d.commit_ocr();

            for t in 1..25i32 {
                let c = d.update(&panning_bg(800, 400, t * dx, t * dy, box_rect, &text));
                if t >= 12 {
                    assert!(!c.changed, "pan ({dx},{dy}) triggered at poll {t}: {c:?}");
                }
            }
            // Replace text while panning continues.
            let text2 = glyphs(104, 304, 360, 28);
            let c = d.update(&panning_bg(800, 400, 25 * dx, 25 * dy, box_rect, &text2));
            assert!(
                c.changed && c.text,
                "new line missed during pan ({dx},{dy}): {c:?}"
            );
        }
    }

    #[test]
    fn slow_scrolling_background_in_any_direction_settles() {
        for (dx, dy) in [(1i32, 0i32), (0, 1), (1, 1)] {
            let mut d = ChangeDetector::default();
            let text = glyphs(100, 300, 360, 28);
            let box_rect = Some((80, 285, 640, 90));
            d.update(&panning_bg(800, 400, 0, 0, box_rect, &text));
            d.protect(800, 400, [[100.0, 300.0, 360.0, 28.0]]);
            d.commit_ocr();

            let mut false_triggers = 0;
            let mut first_false = None;
            for t in 1..40i32 {
                let c = d.update(&panning_bg(800, 400, t * dx, t * dy, box_rect, &text));
                if t >= 15 && c.changed {
                    false_triggers += 1;
                    if first_false.is_none() {
                        first_false = Some((t, c));
                    }
                }
            }
            assert_eq!(
                false_triggers, 0,
                "slow pan ({dx},{dy}) caused {false_triggers} false triggers; first: {first_false:?}"
            );
            // New line appears while slow pan continues.
            let text2 = glyphs(104, 304, 360, 28);
            let c = d.update(&panning_bg(800, 400, 40 * dx, 40 * dy, box_rect, &text2));
            assert!(
                c.changed && c.text,
                "new line missed during slow pan ({dx},{dy}): {c:?}"
            );
        }
    }

    #[test]
    fn background_movie_under_frameless_text() {
        let mut d = ChangeDetector::default();
        let line1 = glyphs(100, 300, 360, 28);
        // Warm up with movie playing under line1 so `ocr_still` isolates glyphs.
        d.update(&movie_frame(800, 400, 0, &line1));
        for t in 1..10 {
            d.update(&movie_frame(800, 400, t, &line1));
        }
        d.protect(800, 400, [[100.0, 300.0, 360.0, 28.0]]);
        d.commit_ocr();

        // Movie rages directly behind frameless un-outlined text for 25 polls.
        for t in 10..35 {
            let c = d.update(&movie_frame(800, 400, t, &line1));
            assert!(
                !c.changed && !c.text,
                "movie under frameless text triggered at poll {t}: {c:?}"
            );
        }

        // Line 1 disappears while movie keeps playing: instant detection!
        let c = d.update(&movie_frame(800, 400, 35, &[]));
        assert!(
            c.changed && c.text && c.text_lost > 0,
            "disappearance over movie missed: {c:?}"
        );

        // OCR ran on empty frame.
        d.protect(800, 400, []);
        d.commit_ocr();

        // Line 2 appears over the raging movie: detected once static!
        let line2 = glyphs(120, 300, 320, 28);
        d.update(&movie_frame(800, 400, 36, &line2));
        let c1 = d.update(&movie_frame(800, 400, 37, &line2));
        let c2 = d.update(&movie_frame(800, 400, 38, &line2));
        assert!(
            c1.warming || c1.changed || c2.changed,
            "new line over movie missed: c1={c1:?} c2={c2:?}"
        );
        assert!(
            c2.changed || c1.changed,
            "confirmed static missed: c2={c2:?}"
        );
        // Settles cleanly on the next poll (doesn't hold pending forever).
        let c3 = d.update(&movie_frame(800, 400, 39, &line2));
        assert!(!c3.changed, "new line over movie failed to settle: {c3:?}");
    }

    #[test]
    fn first_subtitle_appearing_over_running_movie_without_prior_text() {
        let mut d = ChangeDetector::default();
        // Movie plays with NO text yet (`!has_zone`, `!has_protected`).
        for t in 0..15 {
            let c = d.update(&movie_frame(800, 400, t, &[]));
            if t >= 8 {
                assert!(!c.changed, "empty movie triggered at poll {t}: {c:?}");
            }
        }
        // First subtitle appears anywhere on screen over the movie!
        let sub = glyphs(160, 320, 400, 28);
        d.update(&movie_frame(800, 400, 15, &sub)); // age 0
        let c1 = d.update(&movie_frame(800, 400, 16, &sub)); // age 1 -> warming
        assert!(c1.warming, "expected warming at age=1: {c1:?}");
        let c2 = d.update(&movie_frame(800, 400, 17, &sub)); // age 2 -> confirmed!
        assert!(
            c2.changed && c2.new_static > 0,
            "first subtitle over movie missed: {c2:?}"
        );
        // Settles immediately on age 3.
        let c3 = d.update(&movie_frame(800, 400, 18, &sub));
        assert!(!c3.changed, "subtitle failed to settle: {c3:?}");
    }

    #[test]
    fn choices_appearing_outside_text_zone_over_movie() {
        let mut d = ChangeDetector::default();
        let line = glyphs(100, 320, 360, 28);
        d.update(&movie_frame(800, 400, 0, &line));
        for t in 1..10 {
            d.update(&movie_frame(800, 400, t, &line));
        }
        d.protect(800, 400, [[100.0, 320.0, 360.0, 28.0]]);
        d.commit_ocr();

        // VN choice appears in the middle of the screen (far outside `zone`).
        let mut both = line;
        both.extend(glyphs(220, 120, 280, 28));
        d.update(&movie_frame(800, 400, 10, &both)); // age 0
        let c1 = d.update(&movie_frame(800, 400, 11, &both)); // age 1
        let c2 = d.update(&movie_frame(800, 400, 12, &both)); // age 2
        assert!(c1.warming, "expected warming for choices: {c1:?}");
        assert!(
            c2.changed && c2.new_static > 0,
            "choices outside text zone missed over movie: {c2:?}"
        );
    }

    #[test]
    fn anime_op_still_shot_does_not_false_trigger() {
        let mut d = ChangeDetector::default();
        let line = glyphs(100, 320, 360, 28);
        d.update(&movie_frame(800, 400, 0, &line));
        for t in 1..10 {
            d.update(&movie_frame(800, 400, t, &line));
        }
        d.protect(800, 400, [[100.0, 320.0, 360.0, 28.0]]);
        d.commit_ocr();

        // Movie cuts to a still frame and holds it for 5 polls while text stays.
        let still = movie_frame(800, 400, 42, &line);
        for k in 0..5 {
            let c = d.update(&still);
            assert!(
                !c.changed,
                "movie still shot false-triggered at poll {k}: {c:?}"
            );
        }
    }

    #[test]
    fn vertical_japanese_text_grows_left_in_busy_scene() {
        let mut d = ChangeDetector::default();
        let col1 = strokes(680, 60, 24, 220);
        let scene = |t: u32| -> Vec<(u32, u32, u32, u32)> {
            (0..12)
                .map(|k| ((k * 41 + t * 7) % 450, (k * 37) % 340, 40, 40))
                .collect()
        };
        let mut f0 = scene(0);
        f0.extend(col1.iter().copied());
        d.update(&frame(800, 400, &f0));
        // Vertical line rect (h > w * 1.5).
        d.protect(800, 400, [[680.0, 60.0, 24.0, 220.0]]);
        d.commit_ocr();
        for t in 1..15 {
            let mut p = scene(t);
            p.extend(col1.iter().copied());
            d.update(&frame(800, 400, &p));
        }
        // Next vertical column appears to the LEFT of col1!
        let mut p = scene(15);
        p.extend(col1.iter().copied());
        p.extend(strokes(650, 60, 24, 220));
        let c = d.update(&frame(800, 400, &p));
        assert!(
            c.changed,
            "next vertical column to the left was missed: {c:?}"
        );
    }

    #[test]
    fn eye_blink_self_cancels_via_differs_from_ocr() {
        let mut d = ChangeDetector::default();
        let base_img = frame(800, 400, &glyphs(100, 300, 300, 28));
        d.sync_ocr(&base_img);
        assert!(!d.differs_from_ocr());

        // Character blinks eyes at (380, 120, 60, 16).
        let mut blink_rects = glyphs(100, 300, 300, 28);
        blink_rects.push((380, 120, 60, 16));
        assert!(d.update(&frame(800, 400, &blink_rects)).changed);
        assert!(d.differs_from_ocr());

        // Eyes open again before settle: matches OCR reference!
        d.update(&base_img);
        assert!(!d.differs_from_ocr());
    }

    #[test]
    fn horizontal_strokes_over_smooth_bg_are_detected() {
        let mut d = ChangeDetector::default();
        for t in 0..15 {
            d.update(&gradient(800, 400, t, &[]));
        }
        // Pure horizontal strokes (like 一, 二, 三, ー).
        let h_bars = vec![(200, 150, 180, 2), (200, 162, 180, 2), (200, 174, 180, 2)];
        let c = d.update(&gradient(800, 400, 15, &h_bars));
        assert!(c.changed, "horizontal strokes missed over smooth bg: {c:?}");
    }

    #[test]
    fn unchanged_fast_path_settles_and_matches() {
        let mut d = ChangeDetector::default();
        let img = frame(1920, 1080, &glyphs(200, 800, 600, 36));
        d.update(&img);
        for _ in 0..10 {
            let c = d.update_unchanged();
            assert!(!c.changed && c.cells == 0, "{c:?}");
        }
    }

    #[test]
    fn compressed_video_subtitle_ringing_stays_stable_and_detects_empty_disappear() {
        let mut d = ChangeDetector::default();
        let line = glyphs(120, 310, 340, 28);
        let with_jitter = |t: u32, fg: &[(u32, u32, u32, u32)]| -> BgraImage {
            let mut img = movie_frame(800, 400, t, fg);
            // Simulate YouTube VP9/AV1 12-luma compression ripple on subtitle strokes.
            let v = if t.is_multiple_of(2) { 255u8 } else { 243u8 };
            for &(x, y, rw, rh) in fg {
                for yy in y..(y + rh).min(400) {
                    for xx in x..(x + rw).min(800) {
                        let i = ((yy * 800 + xx) * 4) as usize;
                        img.data[i..i + 3].fill(v);
                    }
                }
            }
            img
        };
        for t in 0..10 {
            d.update(&with_jitter(t, &line));
        }
        d.protect(800, 400, [[120.0, 310.0, 340.0, 28.0]]);
        d.commit_ocr();

        // 12-luma codec ripple while movie rages behind text: zero false triggers!
        for t in 10..25 {
            let c = d.update(&with_jitter(t, &line));
            assert!(!c.changed && !c.empty_disappear, "poll {t}: {c:?}");
        }

        // Subtitle disappears into empty moving video: poll 1 breaks, poll 2 signals empty_disappear!
        let c1 = d.update(&movie_frame(800, 400, 25, &[]));
        assert!(
            c1.changed && c1.text_lost > 0 && !c1.empty_disappear,
            "{c1:?}"
        );
        let c2 = d.update(&movie_frame(800, 400, 26, &[]));
        assert!(c2.clear_overlay && c2.empty_disappear, "{c2:?}");

        // Clear protected without OCR, then next subtitle appears and confirms immediately.
        d.clear_protected();
        let line2 = glyphs(140, 310, 320, 28);
        d.update(&with_jitter(27, &line2));
        let w = d.update(&with_jitter(28, &line2));
        assert!(w.warming, "{w:?}");
        let conf = d.update(&with_jitter(29, &line2));
        assert!(conf.changed && conf.confirmed_static, "{conf:?}");
    }

    #[test]
    fn band_coherence_rejects_scattered_static_corners_but_keeps_subtitle() {
        let mut d = ChangeDetector::default();
        for t in 0..12 {
            d.update(&movie_frame(800, 400, t, &[]));
        }
        // 8 tiny isolated 2D corners scattered across completely different rows
        // (total > min_cells*3 if summed globally, but <= 2 cells per 80px band).
        let scattered = [
            (40, 20, 6, 6),
            (600, 70, 6, 6),
            (180, 130, 6, 6),
            (520, 190, 6, 6),
            (90, 250, 6, 6),
            (680, 310, 6, 6),
            (310, 360, 6, 6),
        ];
        for t in 12..16 {
            let c = d.update(&movie_frame(800, 400, t, &scattered));
            assert!(
                !c.changed,
                "scattered clutter false-triggered at {t}: {c:?}"
            );
        }

        // A real subtitle line in one horizontal band triggers cleanly with out_of_zone_only + ROI.
        let sub = glyphs(180, 320, 360, 28);
        d.update(&movie_frame(800, 400, 16, &sub));
        let w = d.update(&movie_frame(800, 400, 17, &sub));
        assert!(w.warming, "{w:?}");
        let conf = d.update(&movie_frame(800, 400, 18, &sub));
        assert!(
            conf.changed && conf.confirmed_static && conf.out_of_zone_only,
            "{conf:?}"
        );
        let roi = d.episode_roi(800, 400).expect("episode ROI present");
        assert!(roi[1] >= 280.0 && roi[1] <= 340.0, "unexpected ROI {roi:?}");
    }

    #[test]
    fn zone_prior_retains_subtitle_band_after_stray_ocr_elsewhere() {
        let mut d = ChangeDetector::default();
        d.update(&frame(800, 400, &[]));
        // Two confirmed subtitles in the bottom band build prior >= 4.
        d.protect(800, 400, [[120.0, 320.0, 400.0, 28.0]]);
        d.protect(800, 400, [[120.0, 320.0, 400.0, 28.0]]);
        // One stray OCR in the top-left corner must NOT erase the bottom band from `zone`.
        d.protect(800, 400, [[20.0, 20.0, 80.0, 24.0]]);
        let bottom_cy = (330.0 * d.ch as f32 / 400.0) as usize;
        let bottom_cx = (300.0 * d.cw as f32 / 800.0) as usize;
        assert!(d.zone[bottom_cy * d.cw as usize + bottom_cx]);
    }

    #[test]
    fn update_luma_matches_update_pixels() {
        let mut d_px = ChangeDetector::default();
        let mut d_lu = ChangeDetector::default();
        let (w, h) = (1920, 1080);
        let (step, sw, sh) = ChangeDetector::sample_layout_for(w, h);
        let to_luma = |img: &BgraImage| -> Vec<u8> {
            let mut out = vec![0u8; (sw * sh) as usize];
            for sy in 0..sh {
                for sx in 0..sw {
                    let i = ((sy * step) * w + (sx * step)) as usize * 4;
                    out[(sy * sw + sx) as usize] =
                        bgra_luma(img.data[i], img.data[i + 1], img.data[i + 2]);
                }
            }
            out
        };
        let f0 = frame(w, h, &glyphs(200, 820, 600, 36));
        let f1 = frame(w, h, &glyphs(220, 820, 620, 36));
        assert_eq!(
            d_px.update(&f0),
            d_lu.update_luma(w, h, step, sw, sh, &to_luma(&f0), sw as usize)
        );
        assert_eq!(
            d_px.update(&f1),
            d_lu.update_luma(w, h, step, sw, sh, &to_luma(&f1), sw as usize)
        );
    }
}
