//! textspot-desktop (vita-vn-ocr v0.5.3-textspot-desktop.1): a 51k-parameter
//! line detector for visual-novel frames that returns tight ink boxes,
//! followed by its refinement step that snaps each horizontal box's edges to
//! the line's ink on the full-resolution frame. Port of the reference
//! `tsdesk.py` (size policy, the C path's integer resize, decode) and
//! `tsdesk_refine.py` (integer arithmetic throughout, as its C twin).
//!
//! Upstream marks it a research release: tighter boxes and faster than
//! meiki's detector on dialogue boxes, weaker on dense pages and ornaments.

use crate::{Model, PpOcrConfig, ortx};
use anyhow::{Result, anyhow, bail};
use ort::value::Tensor;

const ALIGN: usize = 32;
const Q14: i64 = 16384;

/// One detected line in frame px.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TsBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub vertical: bool,
}

pub(crate) struct Textspot {
    model: Model,
    /// Longer side the frame is scaled to ("long:N").
    long: Option<f64>,
    /// Or never scaled up past it ("fit:N").
    fit: Option<f64>,
    stride: usize,
    tags: usize,
    min_cells: usize,
    conf_min_logit: f64,
    min_across: f64,
    along_reach: f64,
    max_boxes: usize,
}

impl Textspot {
    pub(crate) fn load(
        env: &ort::environment::Environment,
        path: &std::path::Path,
        cfg: &PpOcrConfig,
    ) -> Result<Self> {
        let model = Model::load(env, path, cfg)?;
        let meta = ortx(model.session.metadata())?;
        let json = |k: &str| -> Option<serde_json::Value> {
            meta.custom(k).and_then(|s| serde_json::from_str(&s).ok())
        };
        if json("vocr.kind")
            .and_then(|v| v.as_str().map(str::to_owned))
            .as_deref()
            != Some("textspot-desktop-detector")
        {
            bail!("{}: not a textspot-desktop detector", path.display());
        }
        let size = json("vocr.size")
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_else(|| "fit:960".into());
        let (kind, n) = size.split_once(':').unwrap_or(("fit", &size));
        let n: f64 = n.parse().map_err(|_| anyhow!("vocr.size {size:?}"))?;
        let (long, fit) = match kind {
            "long" => (Some(n), None),
            "fit" => (None, Some(n)),
            _ => (None, None),
        };
        let num = |k: &str| json(k).and_then(|v| v.as_f64());
        let dec = json("vocr.decode").unwrap_or_default();
        let d = |k: &str, def: f64| {
            dec.get(k)
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(def)
        };
        let stride = num("vocr.stride").ok_or_else(|| anyhow!("no vocr.stride"))? as usize;
        let tags = num("vocr.tags").unwrap_or(4.0) as usize;
        drop(meta);
        Ok(Self {
            model,
            long,
            fit,
            stride,
            tags,
            min_cells: d("min_cells", 2.0) as usize,
            conf_min_logit: d("conf_min_logit", 0.0),
            min_across: d("min_across", 4.0),
            along_reach: d("along_reach", 3.0),
            max_boxes: d("max_boxes", 256.0) as usize,
        })
    }

    /// Lines of a grey frame (w × h), refined, in frame px.
    pub(crate) fn detect(&mut self, g: &[u8], w: usize, h: usize) -> Result<Vec<TsBox>> {
        let long = w.max(h) as f64;
        let f = match (self.long, self.fit) {
            (Some(n), _) => n / long,
            (_, Some(n)) => (n / long).min(1.0),
            _ => 1.0,
        };
        #[allow(clippy::float_cmp, reason = "exactly 1.0 when nothing scales")]
        let (iw, ih) = if f == 1.0 {
            (w, h)
        } else {
            (
                ((w as f64 * f).round_ties_even() as usize).max(1),
                ((h as f64 * f).round_ties_even() as usize).max(1),
            )
        };
        let small = resize(g, w, h, iw, ih);
        let (pw, ph) = (iw.div_ceil(ALIGN) * ALIGN, ih.div_ceil(ALIGN) * ALIGN);
        let mut input = vec![0u8; pw * ph];
        for y in 0..ph {
            let src = &small[y.min(ih - 1) * iw..][..iw];
            let row = &mut input[y * pw..][..pw];
            row[..iw].copy_from_slice(src);
            row[iw..].fill(src[iw - 1]);
        }
        let tensor = ortx(Tensor::from_array((
            [1usize, 1, ph, pw],
            input.into_boxed_slice(),
        )))?;
        let outputs = ortx(self.model.session.run(ort::inputs![tensor]))?;
        let maps = ortx(outputs[0].try_extract_array::<f32>())?;
        let shape = maps.shape().to_vec();
        let (c, hm_all, wm_all) = (shape[1], shape[2], shape[3]);
        if c < 6 + self.tags {
            bail!("textspot maps have {c} channels");
        }
        let flat: Vec<f32> = maps.iter().copied().collect();
        drop(outputs);
        let boxes = self.decode(&flat, hm_all, wm_all, iw, ih);
        let (fx, fy) = (iw as f64 / w as f64, ih as f64 / h as f64);
        let mut out: Vec<TsBox> = boxes
            .into_iter()
            .filter_map(|b| {
                let x0 = (b.x0 / fx).max(0.0);
                let y0 = (b.y0 / fy).max(0.0);
                let x1 = (b.x1 / fx).min(w as f64);
                let y1 = (b.y1 / fy).min(h as f64);
                (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1, f64::from(u8::from(b.vertical))])
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|b| TsBox {
                x0: b[0] as f32,
                y0: b[1] as f32,
                x1: b[2] as f32,
                y1: b[3] as f32,
                vertical: b[4] > 0.0,
            })
            .collect();
        refine(g, w, h, &mut out);
        Ok(out)
    }

    /// `tsdesk.decode`: boxes in network-input px, by confidence.
    fn decode(&self, maps: &[f32], hm_all: usize, wm_all: usize, w: usize, h: usize) -> Vec<DBox> {
        #[derive(Clone, Default)]
        struct Comp {
            cnt: f64,
            k: f64,
            o: f64,
            top: usize,
            left: usize,
            bottom: usize,
            right: usize,
            near: f64,
            far: f64,
            n1: f64,
            n2: f64,
            start: f64,
            end: f64,
            tags: Vec<f64>,
        }
        let s = self.stride;
        let (hm, wm) = (h.div_ceil(s).min(hm_all), w.div_ceil(s).min(wm_all));
        let at = |ch: usize, r: usize, c: usize| f64::from(maps[(ch * hm_all + r) * wm_all + c]);
        // 4-connected components of K > 0, labelled in raster order of first cell.
        let mut lab = vec![0usize; hm * wm];
        let mut n = 1;
        let mut stack = Vec::new();
        for r0 in 0..hm {
            for c0 in 0..wm {
                if lab[r0 * wm + c0] != 0 || at(0, r0, c0) <= 0.0 {
                    continue;
                }
                lab[r0 * wm + c0] = n;
                stack.push((r0, c0));
                while let Some((r, c)) = stack.pop() {
                    let mut push = |rr: usize, cc: usize| {
                        if lab[rr * wm + cc] == 0 && at(0, rr, cc) > 0.0 {
                            lab[rr * wm + cc] = n;
                            stack.push((rr, cc));
                        }
                    };
                    if r > 0 {
                        push(r - 1, c);
                    }
                    if r + 1 < hm {
                        push(r + 1, c);
                    }
                    if c > 0 {
                        push(r, c - 1);
                    }
                    if c + 1 < wm {
                        push(r, c + 1);
                    }
                }
                n += 1;
            }
        }
        if n <= 1 {
            return Vec::new();
        }
        let mut comps = vec![
            Comp {
                top: usize::MAX,
                left: usize::MAX,
                tags: vec![0.0; self.tags],
                ..Default::default()
            };
            n
        ];
        // Sums in raster order, as the reference (np.bincount over the cells).
        for r in 0..hm {
            for c in 0..wm {
                let l = lab[r * wm + c];
                if l == 0 {
                    continue;
                }
                let p = &mut comps[l];
                p.cnt += 1.0;
                p.k += at(0, r, c);
                p.o += at(1, r, c);
                p.top = p.top.min(r);
                p.left = p.left.min(c);
                p.bottom = p.bottom.max(r);
                p.right = p.right.max(c);
            }
        }
        let vert: Vec<bool> = comps
            .iter()
            .map(|p| p.cnt > 0.0 && p.o / p.cnt > 0.0)
            .collect();
        let half = (s as f64 - 1.0) / 2.0;
        for r in 0..hm {
            for c in 0..wm {
                let l = lab[r * wm + c];
                if l == 0 {
                    continue;
                }
                let v = vert[l];
                let p = &mut comps[l];
                let cc = s as f64 * (if v { c } else { r }) as f64 + half;
                p.near += cc - at(2, r, c);
                p.far += cc + at(3, r, c);
                let ai = if v { r } else { c };
                let (first, last) = if v {
                    (p.top, p.bottom)
                } else {
                    (p.left, p.right)
                };
                let ca = s as f64 * ai as f64 + half;
                if ai == first {
                    p.n1 += 1.0;
                    p.start += ca - at(4, r, c);
                }
                if ai == last {
                    p.n2 += 1.0;
                    p.end += ca + at(5, r, c);
                }
                for (t, tag) in p.tags.iter_mut().enumerate().take(self.tags) {
                    *tag += at(6 + t, r, c);
                }
            }
        }
        let mut out = Vec::new();
        for (l, p) in comps.iter().enumerate().skip(1) {
            let logit = p.k / p.cnt;
            if (p.cnt as usize) < self.min_cells || logit < self.conf_min_logit {
                continue;
            }
            let (near, far) = (p.near / p.cnt, p.far / p.cnt);
            let size = far - near;
            if size < self.min_across {
                continue;
            }
            let v = vert[l];
            let (first, last) = if v {
                (p.top, p.bottom)
            } else {
                (p.left, p.right)
            };
            let (lo, hi) = ((s * first) as f64, (s * (last + 1)) as f64);
            let s = s as f64;
            let mut b0 = p.start / p.n1.max(1.0);
            let mut b1 = p.end / p.n2.max(1.0);
            if b0 > lo + s {
                b0 = lo + s;
            }
            if b0 < lo - self.along_reach * size {
                b0 = lo - self.along_reach * size;
            }
            if b1 < hi - s {
                b1 = hi - s;
            }
            if b1 > hi + self.along_reach * size {
                b1 = hi + self.along_reach * size;
            }
            let (x0, x1, y0, y1) = if v {
                (near, far, b0, b1)
            } else {
                (b0, b1, near, far)
            };
            let (x0, y0) = (x0.max(0.0), y0.max(0.0));
            let (x1, y1) = (x1.min(w as f64), y1.min(h as f64));
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            out.push(DBox {
                x0,
                y0,
                x1,
                y1,
                vertical: v,
                logit,
            });
        }
        out.sort_by(|a, b| {
            b.logit
                .total_cmp(&a.logit)
                .then(a.y0.total_cmp(&b.y0))
                .then(a.x0.total_cmp(&b.x0))
        });
        out.truncate(self.max_boxes);
        out
    }
}

struct DBox {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    vertical: bool,
    logit: f64,
}

/// One axis of `vocr_desk_resize`: Q14 area weights when shrinking,
/// bilinear on pixel centres when growing.
fn axis(n: usize, m: usize) -> Vec<Vec<(usize, i64)>> {
    let (n, m) = (n as i64, m as i64);
    (0..m)
        .map(|i| match m.cmp(&n) {
            std::cmp::Ordering::Equal => vec![(i as usize, Q14)],
            std::cmp::Ordering::Less => {
                let k_max = n / m + 2;
                let (lo, hi) = (i * n, i * n + n);
                let (mut j, mut k, mut cum, mut prev) = (lo / m, 0, 0, 0);
                let mut v = Vec::new();
                while j * m < hi && k < k_max {
                    let (a, b) = (lo.max(j * m), hi.min((j + 1) * m));
                    cum += b - a;
                    let q = (cum * 2 * Q14 + n) / (2 * n);
                    v.push((j as usize, q - prev));
                    prev = q;
                    j += 1;
                    k += 1;
                }
                v
            }
            std::cmp::Ordering::Greater => {
                let num = (2 * i + 1) * n - m;
                if num <= 0 {
                    return vec![(0, Q14)];
                }
                let x0 = num / (2 * m);
                let r = num - x0 * 2 * m;
                if x0 >= n - 1 {
                    return vec![((n - 1) as usize, Q14)];
                }
                let w1 = (r * Q14 + m) / (2 * m);
                vec![(x0 as usize, Q14 - w1), (x0 as usize + 1, w1)]
            }
        })
        .collect()
}

/// `vocr_desk_resize`: separable integer weights, rows first.
fn resize(g: &[u8], w: usize, h: usize, dw: usize, dh: usize) -> Vec<u8> {
    if (w, h) == (dw, dh) {
        return g.to_vec();
    }
    let (ax, ay) = (axis(w, dw), axis(h, dh));
    let mut tmp = vec![0i64; h * dw];
    for y in 0..h {
        let row = &g[y * w..][..w];
        for (x, taps) in ax.iter().enumerate() {
            tmp[y * dw + x] = taps.iter().map(|&(i, wt)| i64::from(row[i]) * wt).sum();
        }
    }
    let mut out = vec![0u8; dw * dh];
    for (y, taps) in ay.iter().enumerate() {
        for x in 0..dw {
            let acc: i64 = taps.iter().map(|&(i, wt)| tmp[i * dw + x] * wt).sum();
            out[y * dw + x] = ((acc + (1 << 27)) >> 28).clamp(0, 255) as u8;
        }
    }
    out
}

// ---------------------------------------------------------------- refine

/// `tsdesk_refine.DEFAULTS`.
mod opt {
    pub const MIN_H: i64 = 4;
    pub const MIN_W: i64 = 4;
    pub const BAND_PCT: i64 = 25;
    pub const BAND_MIN: i64 = 2;
    pub const START_PCT: i64 = 180;
    pub const END_PCT: i64 = 400;
    pub const ALONG_MIN: i64 = 3;
    pub const CORE_PCT: i64 = 25;
    pub const ALONG_CORE_PCT: i64 = 50;
    pub const ROW_GAP: i64 = 0;
    pub const VALLEY_PCT: i64 = 8;
    pub const LOW_RUN_PCT: i64 = 20;
    pub const RISE_PCT: i64 = 50;
    pub const BEYOND_PCT: i64 = 15;
    pub const GAP_PCT: i64 = 70;
    pub const GAP_MIN: i64 = 2;
    pub const GAP_START_PCT: i64 = 35;
    pub const BAR_PCT: i64 = 15;
    pub const SHRINK_A_PCT: i64 = 0;
    pub const SHRINK_L_PCT: i64 = 25;
    pub const FLOOR: i64 = 28;
    pub const K_PCT: i64 = 40;
    pub const MARGIN_PCT: i64 = 90;
    pub const MARGIN_GAP_PCT: i64 = 50;
    pub const MARGIN_MIN: i64 = 3;
    pub const NOISE_ADD: i64 = 12;
    pub const BUSY_PCT: i64 = 25;
}

fn r100(v: i64, pct: i64) -> i64 {
    (v * pct + 50) / 100
}

/// The element ceil(pct n / 100) - 1 of the sorted values (0 when empty).
fn quantile(mut vals: Vec<i64>, pct: i64) -> i64 {
    let n = vals.len() as i64;
    if n == 0 {
        return 0;
    }
    let idx = ((pct * n + 99) / 100 - 1).clamp(0, n - 1) as usize;
    *vals.select_nth_unstable(idx).1
}

fn lower_median(mut vals: Vec<i64>) -> i64 {
    let i = (vals.len() - 1) / 2;
    *vals.select_nth_unstable(i).1
}

/// `_walk`: (last ink index, ran out of [0, n) within the gap).
#[allow(clippy::too_many_arguments)]
fn walk(
    cnt: &[i64],
    start: i64,
    step: i64,
    gap: i64,
    stop: Option<&[bool]>,
    gap2: Option<i64>,
    edge: i64,
) -> (i64, bool) {
    let n = cnt.len() as i64;
    let (mut last, mut i, mut run) = (start, start + step, 0);
    while 0 <= i && i < n {
        if stop.is_some_and(|s| s[i as usize]) {
            return (last, false);
        }
        if cnt[i as usize] > 0 {
            last = i;
            run = 0;
        } else {
            run += 1;
            let g = match gap2 {
                Some(g2) if (i - edge) * step > 0 => g2,
                _ => gap,
            };
            if run > g {
                return (last, false);
            }
        }
        i += step;
    }
    (last, true)
}

/// `_walk_rows`: `walk` that also ends at a valley.
#[allow(clippy::too_many_arguments)]
fn walk_rows(
    cnt: &[i64],
    start: i64,
    step: i64,
    gap: i64,
    low: i64,
    rise: i64,
    low_max: i64,
    beyond_max: i64,
    stop: Option<&[bool]>,
) -> (i64, bool) {
    let n = cnt.len() as i64;
    let (mut last, mut i, mut run, mut lows, mut valley) = (start, start + step, 0, 0, -1i64);
    while 0 <= i && i < n {
        if stop.is_some_and(|s| s[i as usize]) {
            return (last, false);
        }
        let c = cnt[i as usize];
        if c > 0 {
            if c <= low {
                if lows == 0 {
                    valley = i;
                }
                lows += 1;
                if lows > low_max {
                    return (valley, false);
                }
            } else {
                lows = 0;
                if valley >= 0 && c >= rise {
                    return (valley, false);
                }
            }
            if valley >= 0 && (i - valley) * step > beyond_max {
                return (valley, false);
            }
            last = i;
            run = 0;
        } else {
            run += 1;
            if run > gap {
                return (last, false);
            }
        }
        i += step;
    }
    (last, true)
}

/// `neighbour_limits`: the frame px each box's edges may not grow past.
fn neighbour_limits(boxes: &[TsBox], w: usize, h: usize) -> Vec<[i64; 4]> {
    let (w, h) = (w as i64, h as i64);
    let px: Vec<[i64; 4]> = boxes
        .iter()
        .map(|b| {
            [
                (b.x0.floor() as i64).clamp(0, w),
                (b.y0.floor() as i64).clamp(0, h),
                (b.x1.ceil() as i64).clamp(0, w),
                (b.y1.ceil() as i64).clamp(0, h),
            ]
        })
        .collect();
    (0..boxes.len())
        .map(|i| {
            let a = &boxes[i];
            let [ix0, iy0, ix1, iy1] = px[i];
            let (mut nl, mut nt, mut nr, mut nb) = (0, 0, w, h);
            for (j, b) in boxes.iter().enumerate() {
                if j == i {
                    continue;
                }
                let [jx0, jy0, jx1, jy1] = px[j];
                let oy = a.y1.min(b.y1) - a.y0.max(b.y0);
                let ox = a.x1.min(b.x1) - a.x0.max(b.x0);
                if oy >= 0.5 * (a.y1 - a.y0).min(b.y1 - b.y0) {
                    if b.x0 > a.x0 {
                        nr = nr.min(ix1.max(jx0));
                    }
                    if b.x1 < a.x1 {
                        nl = nl.max(ix0.min(jx1));
                    }
                }
                if ox >= 0.5 * (a.x1 - a.x0).min(b.x1 - b.x0) {
                    if b.y0 < a.y0 {
                        nt = nt.max(iy0.min(jy1));
                    }
                    if b.y1 > a.y1 {
                        nb = nb.min(iy1.max(jy0));
                    }
                }
            }
            [nl, nt, nr, nb]
        })
        .collect()
}

/// Snaps every horizontal box's edges to its ink (`tsdesk_refine.refine`).
fn refine(g: &[u8], w: usize, h: usize, boxes: &mut [TsBox]) {
    let lims = neighbour_limits(boxes, w, h);
    for (b, lim) in boxes.iter_mut().zip(lims) {
        if !b.vertical
            && let Some(r) = refine_box(g, w, h, b, lim)
        {
            *b = r;
        }
    }
}

/// `refine_box`; None keeps the box as it is.
fn refine_box(g: &[u8], gw: usize, gh: usize, b: &TsBox, lim: [i64; 4]) -> Option<TsBox> {
    use opt::{
        ALONG_CORE_PCT, ALONG_MIN, BAND_MIN, BAND_PCT, BAR_PCT, BEYOND_PCT, BUSY_PCT, CORE_PCT,
        END_PCT, FLOOR, GAP_MIN, GAP_PCT, GAP_START_PCT, K_PCT, LOW_RUN_PCT, MARGIN_GAP_PCT,
        MARGIN_MIN, MARGIN_PCT, MIN_H, MIN_W, NOISE_ADD, RISE_PCT, ROW_GAP, SHRINK_A_PCT,
        SHRINK_L_PCT, START_PCT, VALLEY_PCT,
    };
    let (fw, fh) = (gw as i64, gh as i64);
    let ix0 = (b.x0.floor() as i64).clamp(0, fw);
    let iy0 = (b.y0.floor() as i64).clamp(0, fh);
    let ix1 = (b.x1.ceil() as i64).clamp(0, fw);
    let iy1 = (b.y1.ceil() as i64).clamp(0, fh);
    let (h, w) = (iy1 - iy0, ix1 - ix0);
    if h < MIN_H || w < MIN_W {
        return None;
    }
    let a = BAND_MIN.max(r100(h, BAND_PCT));
    let ls = ALONG_MIN.max(r100(h, START_PCT));
    let le = ALONG_MIN.max(r100(h, END_PCT));
    let (wx0, wx1) = ((ix0 - ls).max(0), (ix1 + le).min(fw));
    let (wy0, wy1) = ((iy0 - a).max(0), (iy1 + a).min(fh));
    let (mh, mw) = (wy1 - wy0, wx1 - wx0);
    let (bx0, by0) = (ix0 - wx0, iy0 - wy0);
    let px = |x: i64, y: i64| i64::from(g[(y.clamp(0, fh - 1) * fw + x.clamp(0, fw - 1)) as usize]);
    let win = |x: i64, y: i64| px(wx0 + x, wy0 + y);
    // Background: the lower median of the window's border ring.
    let mut ring = Vec::with_capacity((2 * (mw + mh)) as usize);
    ring.extend((0..mw).map(|x| win(x, 0)));
    ring.extend((0..mw).map(|x| win(x, mh - 1)));
    for y in 1..mh - 1 {
        ring.push(win(0, y));
        ring.push(win(mw - 1, y));
    }
    let bg = lower_median(ring);
    let idx = |x: i64, y: i64| (y * mw + x) as usize;
    let mut d = vec![0i64; (mh * mw) as usize];
    let mut c3 = vec![0i64; (mh * mw) as usize];
    for y in 0..mh {
        for x in 0..mw {
            d[idx(x, y)] = (win(x, y) - bg).abs();
            let (mut lo, mut hi) = (255, 0);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let v = px(wx0 + x + dx, wy0 + y + dy);
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            c3[idx(x, y)] = hi - lo;
        }
    }
    let region = |m: &[i64], x0: i64, x1: i64, y0: i64, y1: i64| -> Vec<i64> {
        let mut v = Vec::new();
        for y in y0..y1 {
            for x in x0..x1 {
                v.push(m[idx(x, y)]);
            }
        }
        v
    };
    let tc = FLOOR.max(r100(
        quantile(region(&c3, bx0, bx0 + w, by0, by0 + h), 99),
        K_PCT,
    ));
    let mg = 2.max(r100(h, MARGIN_GAP_PCT));
    let mut qs = Vec::new();
    for (sx0, sx1) in [(0, bx0 - mg), (bx0 + w + mg, mw)] {
        if sx1 - sx0 < MARGIN_MIN {
            continue;
        }
        qs.push(quantile(region(&d, sx0, sx1, by0, by0 + h), MARGIN_PCT) + NOISE_ADD);
    }
    let noise = qs.iter().copied().min().unwrap_or(0);
    let t = FLOOR
        .max(r100(
            quantile(region(&d, bx0, bx0 + w, by0, by0 + h), 99),
            K_PCT,
        ))
        .max(noise);
    let m0: Vec<bool> = (0..(mh * mw) as usize)
        .map(|i| d[i] > t && c3[i] > tc)
        .collect();
    let mut m = vec![false; m0.len()];
    for y in 0..mh {
        for x in 0..mw {
            let i = idx(x, y);
            let nb = (y > 0 && m0[idx(x, y - 1)])
                || (y + 1 < mh && m0[idx(x, y + 1)])
                || (x > 0 && m0[idx(x - 1, y)])
                || (x + 1 < mw && m0[idx(x + 1, y)]);
            m[i] = m0[i] && nb;
        }
    }
    let (lim_t, lim_b, lim_l, lim_r) = (wy0 > 0, wy1 < fh, wx0 > 0, wx1 < fw);
    let s_a = r100(h, SHRINK_A_PCT);
    let [nl, nt, nr, nbm] = lim;
    let rstop: Vec<bool> = (0..mh).map(|y| y + wy0 < nt || y + wy0 >= nbm).collect();
    let cstop: Vec<bool> = (0..mw).map(|x| x + wx0 < nl || x + wx0 >= nr).collect();

    // (top, bottom) in window rows over window columns [cx0, cx1); None: no ink.
    let across = |cx0: i64, cx1: i64| -> Option<(Option<i64>, Option<i64>)> {
        let rc: Vec<i64> = (0..mh)
            .map(|y| (cx0..cx1).filter(|&x| m[idx(x, y)]).count() as i64)
            .collect();
        let q = r100(h, CORE_PCT).min((h - 1) / 2);
        let (k0, k1) = (by0 + q, by0 + h - q);
        let ink: Vec<i64> = (k0..k1).filter(|&y| rc[y as usize] > 0).collect();
        let (Some(&first), Some(&last)) = (ink.first(), ink.last()) else {
            return None;
        };
        let med = lower_median(ink.iter().map(|&y| rc[y as usize]).collect());
        let low = if VALLEY_PCT <= 0 {
            0
        } else {
            r100(med, VALLEY_PCT)
        };
        let rise = r100(med, RISE_PCT);
        let low_max = 2.max(r100(h, LOW_RUN_PCT));
        let beyond = 2.max(r100(h, BEYOND_PCT));
        let (top, more) = walk_rows(
            &rc,
            first,
            -1,
            ROW_GAP,
            low,
            rise,
            low_max,
            beyond,
            Some(&rstop),
        );
        let top = if (more && lim_t) || top - by0 > s_a {
            None
        } else {
            Some(top)
        };
        let (bot, more) = walk_rows(
            &rc,
            last,
            1,
            ROW_GAP,
            low,
            rise,
            low_max,
            beyond,
            Some(&rstop),
        );
        let bot = if (more && lim_b) || (by0 + h - 1) - bot > s_a {
            None
        } else {
            Some(bot)
        };
        Some((top, bot))
    };

    let (mut top, mut bot) = across(bx0, bx0 + w)?;
    let rt = top.unwrap_or(by0);
    let rb = bot.map_or(by0 + h, |b| b + 1);
    let hh = rb - rt;
    let mut cc: Vec<i64> = (0..mw)
        .map(|x| (rt..rb).filter(|&y| m[idx(x, y)]).count() as i64)
        .collect();
    let bar = 1.max(r100(hh, BAR_PCT));
    let mut barrier: Vec<bool> = cstop;
    if BAR_PCT > 0 && rt - bar >= 0 && rb + bar <= mh {
        for x in 0..mw {
            let all = (rt - bar..rb + bar).all(|y| {
                m[idx(x, y)] || (x > 0 && m[idx(x - 1, y)]) || (x + 1 < mw && m[idx(x + 1, y)])
            });
            if all {
                cc[x as usize] = 0;
                barrier[x as usize] = true;
            }
        }
    }
    let c = r100(hh, ALONG_CORE_PCT).min((w - 1) / 2);
    let (k0, k1) = (bx0 + c, bx0 + w - c);
    let ink: Vec<i64> = (k0..k1).filter(|&x| cc[x as usize] > 0).collect();
    let (Some(&first), Some(&last)) = (ink.first(), ink.last()) else {
        return None;
    };
    let gap = GAP_MIN.max(r100(hh, GAP_PCT));
    let s_l = r100(hh, SHRINK_L_PCT);
    let gs = (GAP_START_PCT > 0).then(|| GAP_MIN.max(r100(hh, GAP_START_PCT)));
    let (left, more) = walk(&cc, first, -1, gap, Some(&barrier), gs, bx0);
    let left = if (more && lim_l) || left - bx0 > s_l {
        None
    } else {
        Some(left)
    };
    let (right, more) = walk(&cc, last, 1, gap, Some(&barrier), None, 0);
    let right = if (more && lim_r) || (bx0 + w - 1) - right > s_l {
        None
    } else {
        Some(right)
    };
    let cl = left.unwrap_or(bx0);
    let cr = right.map_or(bx0 + w, |r| r + 1);
    if let Some((t2, b2)) = across(cl, cr) {
        (top, bot) = (t2, b2);
    }
    let bt = top.unwrap_or(by0);
    let bb = bot.map_or(by0 + h, |b| b + 1);
    let outside = mh * mw - (bb - bt) * (cr - cl);
    let total = m.iter().filter(|&&v| v).count() as i64;
    let inside = (bt..bb)
        .map(|y| (cl..cr).filter(|&x| m[idx(x, y)]).count() as i64)
        .sum::<i64>();
    if outside > 0 && (total - inside) * 100 > BUSY_PCT * outside {
        return None;
    }
    let mut out = *b;
    if let Some(l) = left {
        out.x0 = (wx0 + l) as f32;
    }
    if let Some(t) = top {
        out.y0 = (wy0 + t) as f32;
    }
    if let Some(r) = right {
        out.x1 = (wx0 + r + 1) as f32;
    }
    if let Some(bm) = bot {
        out.y1 = (wy0 + bm + 1) as f32;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn area_weights_sum_to_one() {
        for (n, m) in [(1920, 960), (1000, 960), (544, 1080), (7, 3)] {
            for taps in axis(n, m) {
                assert_eq!(taps.iter().map(|t| t.1).sum::<i64>(), Q14, "{n}->{m}");
            }
        }
    }

    #[test]
    fn resize_keeps_flat_images_flat() {
        let g = vec![77u8; 50 * 30];
        assert!(resize(&g, 50, 30, 23, 11).iter().all(|&v| v == 77));
        assert!(resize(&g, 50, 30, 120, 70).iter().all(|&v| v == 77));
    }

    #[test]
    fn refine_snaps_to_ink() {
        // A dark 60x12 bar of "ink" on a light frame, detected loosely.
        let (w, h) = (200, 80);
        let mut g = vec![220u8; w * h];
        for y in 30..42 {
            for x in 50..110 {
                if x % 4 != 0 {
                    g[y * w + x] = 30;
                }
            }
        }
        let b = TsBox {
            x0: 45.0,
            y0: 27.0,
            x1: 115.0,
            y1: 45.0,
            vertical: false,
        };
        let r = refine_box(&g, w, h, &b, [0, 0, w as i64, h as i64]).expect("refined");
        // Across edges never move inward (shrink_a_pct = 0); along they snap.
        assert_eq!((r.y0, r.y1), (27.0, 45.0));
        assert_eq!((r.x0, r.x1), (50.0, 110.0));
    }
}
