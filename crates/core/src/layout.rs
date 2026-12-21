//! Engine-independent post-processing: direction, glyph boxes, furigana &
//! bouten filter, fragment merge, text normalization, and tiered reading order.
//! Every engine's raw result goes through [`finish`] before it reaches the overlay.

use crate::text::{
    glyph_count, graphemes, has_kanji, is_cjk, is_kana, is_mostly_ruby_with_artifact,
    is_ruby_script, normalize_text,
};
use crate::{Glyph, Line, OcrResult, Quad, Rect};
use serde::{Deserialize, Serialize};

const VOTE_ASPECT: f32 = 1.1;
const NEIGHBOUR_REACH_EM: f32 = 3.0;

const FURIGANA_MIN_CENTRE_OFFSET_EM: f32 = 0.35;
const FURIGANA_GENEROUS_MAX_RATIO: f32 = 1.35;
const FURIGANA_SMALL_PITCH_RATIO: f32 = 0.70;
const FURIGANA_ARTIFACT_MAX_PITCH_RATIO: f32 = 0.65;
const FURIGANA_BODY_MIN_PITCH_RATIO: f32 = 0.75;
const FURIGANA_SAME_PITCH_MIN_RATIO: f32 = 0.55;
const LOW_CONFIDENCE: f32 = 0.5;
const FURIGANA_UNREADABLE_MAX_GLYPHS: usize = 2;
const FURIGANA_TINY_MAX_RATIO: f32 = 0.45;

const MERGE_MAX_SIZE_RATIO: f32 = 2.5;
const MERGE_MIXED_SIZE_RATIO: f32 = 1.8;
const MERGE_GAP_EM: f32 = 0.75;
const MERGE_GAP_MIXED_SIZE_EM: f32 = 0.50;
const MERGE_ALIGNED_GAP_EM: f32 = 1.25;
const MERGE_ALIGNED_SIZE_RATIO: f32 = 1.35;
const MERGE_ALIGNED_START_EM: f32 = 0.3;
const MERGE_LOOSE_GAP_EM: f32 = 1.0;
const MERGE_LOOSE_START_EM: f32 = 0.5;
const MERGE_MIN_MAIN_OVERLAP: f32 = 0.5;
const MERGE_STAGGER_EM: f32 = 2.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LayoutOptions {
    /// Drop small kana/bouten lines that sit beside a bigger kanji line.
    pub filter_furigana: bool,
    /// Furigana is at most this fraction of its base line's thickness.
    pub furigana_ratio: f32,
    /// A line taller than wide by this factor (and ≥2 chars) is vertical.
    pub vertical_aspect: f32,
    /// Multiplier for speech-bubble / paragraph block grouping gap thresholds.
    pub block_gap_scale: f32,
    /// Normalize systematic Japanese OCR character slips (lookalikes, dashes).
    pub normalize_text: bool,
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Self {
            filter_furigana: true,
            furigana_ratio: 0.75,
            vertical_aspect: 1.3,
            block_gap_scale: 1.0,
            normalize_text: true,
        }
    }
}

pub fn finish(result: &mut OcrResult, opts: &LayoutOptions) {
    result.lines.retain_mut(|l| {
        let trimmed = l.text.trim();
        if trimmed.len() != l.text.len() {
            l.text = trimmed.to_string();
            l.glyphs.retain(|g| !g.ch.trim().is_empty());
        }
        !l.text.is_empty()
    });
    for line in &mut result.lines {
        detect_direction(line, opts);
    }
    decide_orientations(&mut result.lines, opts.vertical_aspect);
    for line in &mut result.lines {
        ensure_glyphs(line);
    }
    // Filter furigana BEFORE fragment merging so ruby sitting between columns
    // cannot be glued onto the bottom of a shorter neighboring column.
    if opts.filter_furigana {
        filter_furigana(&mut result.lines, opts.furigana_ratio);
    }
    deduplicate_overlapping(&mut result.lines);
    merge_fragments(&mut result.lines);
    if opts.filter_furigana {
        filter_furigana(&mut result.lines, opts.furigana_ratio);
    }
    if opts.normalize_text {
        for line in &mut result.lines {
            let norm = normalize_text(&line.text);
            if norm != line.text {
                let units = graphemes(&norm);
                if line.glyphs.len() == units.len() {
                    for (g, u) in line.glyphs.iter_mut().zip(units) {
                        g.ch = u;
                    }
                    line.text = norm;
                } else {
                    line.text = norm;
                    ensure_glyphs(line);
                }
            }
        }
    }
    reading_order_with_gap(&mut result.lines, opts.block_gap_scale);
}

fn detect_direction(line: &mut Line, opts: &LayoutOptions) {
    if line.vertical {
        return;
    }
    let n = graphemes(&line.text).len();
    let (w, h) = line.quad.edge_sizes();
    if n >= 2 && h > w * opts.vertical_aspect {
        line.vertical = true;
    }
}

fn edge_aspect(w: f32, h: f32) -> f32 {
    let short = w.min(h);
    if short > 0.0 {
        w.max(h) / short
    } else {
        f32::INFINITY
    }
}

fn box_distance(a: Rect, b: Rect) -> f32 {
    let dx = (a.x.max(b.x) - a.right().min(b.right())).max(0.0);
    let dy = (a.y.max(b.y) - a.bottom().min(b.bottom())).max(0.0);
    dx.hypot(dy)
}

/// Settles orientation for ambiguous / near-square lines (e.g. `"はい"`, `"あ"`,
/// `"え?"`) from their nearest clear neighbor within `3 * max(w, h)`, falling
/// back to the page's area-weighted dominant orientation when clear lines exist
/// (or keeping the line's own orientation on standalone single-line captures).
fn decide_orientations(lines: &mut [Line], ambiguous_aspect: f32) {
    let rects: Vec<Rect> = lines.iter().map(Line::rect).collect();
    let sizes: Vec<(f32, f32)> = lines.iter().map(|l| l.quad.edge_sizes()).collect();
    let is_ambiguous: Vec<bool> = lines
        .iter()
        .zip(&sizes)
        .map(|(l, &(w, h))| glyph_count(&l.text) <= 1 || edge_aspect(w, h) < ambiguous_aspect)
        .collect();

    let clear: Vec<usize> = (0..lines.len()).filter(|&i| !is_ambiguous[i]).collect();

    let (mut v_area, mut h_area) = (0.0f32, 0.0f32);
    for &i in &clear {
        let (w, h) = sizes[i];
        let area = w * h;
        if h > VOTE_ASPECT * w {
            v_area += area;
        } else if w > VOTE_ASPECT * h {
            h_area += area;
        }
    }

    let mut settled = vec![false; lines.len()];
    for i in 0..lines.len() {
        if !is_ambiguous[i] {
            settled[i] = lines[i].vertical;
            continue;
        }
        let r = rects[i];
        let (w, h) = sizes[i];
        let reach = NEIGHBOUR_REACH_EM * w.max(h);
        let mut best: Option<(f32, usize)> = None;
        for &j in &clear {
            let d = box_distance(r, rects[j]);
            if d <= reach && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, j));
            }
        }
        settled[i] = match best {
            Some((_, j)) => lines[j].vertical,
            None if v_area > 0.0 || h_area > 0.0 => v_area >= h_area,
            None => lines[i].vertical,
        };
    }

    for (line, v) in lines.iter_mut().zip(settled) {
        line.vertical = v;
    }
}

/// Makes sure there is exactly one glyph per grapheme. Engine-provided
/// boxes are kept when they line up; otherwise the line box is split along
/// the reading axis, full-width chars getting twice the room of half-width.
pub fn ensure_glyphs(line: &mut Line) {
    let units = graphemes(&line.text);
    let joined: String = line.glyphs.iter().map(|g| g.ch.as_str()).collect();
    if !line.glyphs.is_empty() && line.glyphs.len() == units.len() && joined == line.text {
        return;
    }
    // Engine glyphs that spell the text in other units (e.g. whole words)
    // are re-split inside their own boxes, which beats splitting the line.
    if !line.glyphs.is_empty() && joined == line.text {
        let mut out = Vec::with_capacity(units.len());
        for g in &line.glyphs {
            out.extend(split_rect(g.rect, &graphemes(&g.ch), line.vertical));
        }
        line.glyphs = out;
        return;
    }
    line.glyphs = split_rect(line.rect(), &units, line.vertical);
}

fn split_rect(r: Rect, units: &[String], vertical: bool) -> Vec<Glyph> {
    let weight = |u: &String| {
        if u.chars().next().is_some_and(is_cjk) {
            1.0f32
        } else {
            0.55
        }
    };
    let total: f32 = units.iter().map(weight).sum::<f32>().max(f32::EPSILON);
    let len = if vertical { r.h } else { r.w };
    let mut pos = 0.0;
    units
        .iter()
        .map(|u| {
            let size = len * weight(u) / total;
            let rect = if vertical {
                Rect::new(r.x, r.y + pos, r.w, size)
            } else {
                Rect::new(r.x + pos, r.y, size, r.h)
            };
            pos += size;
            Glyph {
                ch: u.clone(),
                rect,
            }
        })
        .collect()
}

fn fold_dup_char(c: char) -> char {
    match c {
        '―' | '─' | '—' | '-' | 'ｰ' | '－' => 'ー',
        _ => c,
    }
}

/// True when at least half of the shorter line's non-whitespace characters
/// appear in the longer line (treating dash variants as equivalent).
fn texts_similar(a: &str, b: &str) -> bool {
    let mut ca: Vec<char> = a
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(fold_dup_char)
        .collect();
    let mut cb: Vec<char> = b
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(fold_dup_char)
        .collect();
    if ca.is_empty() || cb.is_empty() {
        return false;
    }
    if ca.len() > cb.len() {
        std::mem::swap(&mut ca, &mut cb);
    }
    let mut matched = 0usize;
    for ch in &ca {
        if let Some(pos) = cb.iter().position(|c| c == ch) {
            cb.swap_remove(pos);
            matched += 1;
        }
    }
    matched * 2 >= ca.len()
}

/// Removes duplicate detections of the same text line (two quads overlapping
/// heavily along both local axes and by true polygon area) so `merge_fragments`
/// never concatenates a line with a duplicate copy of itself, while never
/// dropping adjacent tilted columns whose axis-aligned bounds overlap.
fn deduplicate_overlapping(lines: &mut Vec<Line>) {
    if lines.len() < 2 {
        return;
    }
    let rects: Vec<Rect> = lines.iter().map(Line::rect).collect();
    let areas: Vec<f32> = lines.iter().map(|l| l.quad.area()).collect();
    let mut drop_flags = vec![false; lines.len()];
    for i in 0..lines.len() {
        if drop_flags[i] {
            continue;
        }
        for j in (i + 1)..lines.len() {
            if drop_flags[j] {
                continue;
            }
            let (ra, rb) = (rects[i], rects[j]);
            if ra.overlap_x(&rb) <= 0.0 || ra.overlap_y(&rb) <= 0.0 {
                continue;
            }
            let inter = lines[i].quad.intersection_area(&lines[j].quad);
            if inter <= 0.0 {
                continue;
            }
            let min_area = areas[i].min(areas[j]).max(1.0);
            let area_frac = inter / min_area;
            let (u, v) = if areas[i] >= areas[j] {
                lines[i].quad.axes()
            } else {
                lines[j].quad.axes()
            };
            let pa = lines[i].quad.project_rect(u, v);
            let pb = lines[j].quad.project_rect(u, v);
            let fx = pa.overlap_x(&pb) / pa.w.min(pb.w).max(1.0);
            let fy = pa.overlap_y(&pb) / pa.h.min(pb.h).max(1.0);
            let same_dir = lines[i].vertical == lines[j].vertical;
            let near_contained = fx >= 0.80 && fy >= 0.80 && area_frac >= 0.60;
            let text_dup = same_dir
                && fx >= 0.50
                && fy >= 0.50
                && area_frac >= 0.30
                && texts_similar(&lines[i].text, &lines[j].text);
            if !near_contained && !text_dup {
                continue;
            }
            let ti = lines[i].quad.thickness(lines[i].vertical);
            let tj = lines[j].quad.thickness(lines[j].vertical);
            let keep_i = if ti.min(tj) < 0.65 * ti.max(tj) {
                ti >= tj
            } else {
                let score = |idx: usize| {
                    (
                        glyph_count(&lines[idx].text),
                        (lines[idx].confidence.unwrap_or(0.0) * 1000.0) as i32,
                        areas[idx] as i32,
                    )
                };
                score(i) >= score(j)
            };
            if keep_i {
                drop_flags[j] = true;
            } else {
                drop_flags[i] = true;
                break;
            }
        }
    }
    let mut k = 0;
    lines.retain(|_| {
        let keep = !drop_flags[k];
        k += 1;
        keep
    });
}

/// Joins pieces of one line that a detector split apart (e.g. a lone
/// 「一」 stroke, or a quote bracket): same direction, the smaller piece's
/// cross-axis center inside the bigger one's band, and a small gap along
/// the reading axis.
fn merge_fragments(lines: &mut Vec<Line>) {
    loop {
        let mut merged = false;
        'outer: for i in 0..lines.len() {
            for j in 0..lines.len() {
                if i == j {
                    continue;
                }
                let (a, b) = (&lines[i], &lines[j]);
                let b_glyphs = graphemes(&b.text).len();
                let small_b = b_glyphs <= 2;
                if a.vertical != b.vertical && !small_b {
                    continue;
                }
                let (u, v_ax) = a.quad.axes();
                let pa = a.quad.project_rect(u, v_ax);
                let pb = b.quad.project_rect(u, v_ax);
                let v = a.vertical;
                let (ta, tb) = if v { (pa.w, pb.w) } else { (pa.h, pb.h) };
                if tb > ta * 1.05 {
                    continue;
                }
                let (center, band) = if v {
                    (pb.cx(), (pa.x, pa.right()))
                } else {
                    (pb.cy(), (pa.y, pa.bottom()))
                };
                if center < band.0 || center > band.1 {
                    continue;
                }
                // Reading-axis gap: b right after a, or right before it.
                let (a0, a1, b0, b1) = if v {
                    (pa.y, pa.bottom(), pb.y, pb.bottom())
                } else {
                    (pa.x, pa.right(), pb.x, pb.right())
                };
                let gap = (b0 - a1).max(a0 - b1);
                let overlap = a1.min(b1) - a0.max(b0);
                let min_len = (a1 - a0).min(b1 - b0);
                let max_overlap = if b_glyphs == 1
                    && ((b0 < a0 && !a.text.starts_with(&b.text))
                        || (b1 > a1 && !a.text.ends_with(&b.text)))
                {
                    0.75 * min_len
                } else {
                    0.35 * min_len
                };
                if gap > 0.6 * ta || (b0 >= a0 && b1 <= a1) || overlap > max_overlap {
                    continue;
                }
                let mut b = lines.remove(j);
                let i = if j < i { i - 1 } else { i };
                let a = &mut lines[i];
                let mut glyphs = std::mem::take(&mut b.glyphs);
                // An isolated 一 stroke is often read as the long-vowel mark,
                // which can never start a line.
                if b0 < a0 && b.text == "ー" {
                    b.text = "一".into();
                    for g in &mut glyphs {
                        g.ch = "一".into();
                    }
                }
                if b0 < a0 {
                    a.text = format!("{}{}", b.text, a.text);
                    glyphs.append(&mut a.glyphs);
                    a.glyphs = glyphs;
                } else {
                    a.text.push_str(&b.text);
                    a.glyphs.append(&mut glyphs);
                }
                a.quad = Quad::from_projected_rect(pa.union(&pb), u, v_ax);
                merged = true;
                break 'outer;
            }
        }
        if !merged {
            break;
        }
    }
}

/// Max thickness ratio this line must stay under to qualify as ruby, or `None`.
fn ruby_max_ratio(line: &Line, default_ratio: f32) -> Option<f32> {
    if is_ruby_script(&line.text) {
        return Some(default_ratio);
    }
    if is_mostly_ruby_with_artifact(&line.text) {
        return Some(default_ratio);
    }
    // Short unreadable/garbled ruby (e.g. `い!` beside `入った会社`, `わた!`
    // for `わたし` beside `私は` where thin vertical `し` was read as `!`):
    // allow when <= 2 glyphs, or >= 2 kana + 1 non-kanji punctuation/OCR slip,
    // gated by either low confidence or strict tiny-width ratio.
    let mut kana_n = 0usize;
    let mut non_ruby_n = 0usize;
    for c in line.text.chars().filter(|c| !c.is_whitespace()) {
        if is_kana(c) {
            kana_n += 1;
        } else if !is_ruby_script(&c.to_string()) {
            non_ruby_n += 1;
        }
    }
    let short_garbled_ruby = glyph_count(&line.text) <= FURIGANA_UNREADABLE_MAX_GLYPHS
        || (kana_n >= 2 && non_ruby_n == 1 && !has_kanji(&line.text));
    if short_garbled_ruby {
        if line.confidence.is_some_and(|c| c < LOW_CONFIDENCE) {
            return Some(default_ratio);
        }
        return Some(FURIGANA_TINY_MAX_RATIO);
    }
    None
}

fn weighted_glyph_count(s: &str, vertical: bool) -> f32 {
    s.chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| {
            if !vertical && c.is_ascii() {
                0.55
            } else {
                1.0f32
            }
        })
        .sum::<f32>()
        .max(1.0)
}

/// True when `s` can legally carry furigana/katakana ruby: either it contains
/// kanji, or it is a Latin/English word (`>= 3` ASCII letters, no kana, e.g.
/// `STUDENT`, `*STORY*`, `CHERRY`).
fn is_ruby_base_text(s: &str) -> bool {
    if has_kanji(s) {
        return true;
    }
    let mut ascii_alpha = 0usize;
    for c in s.chars().filter(|c| !c.is_whitespace()) {
        if is_kana(c) {
            return false;
        }
        if c.is_ascii_alphabetic() {
            ascii_alpha += 1;
        }
    }
    ascii_alpha >= 3
}

/// Whether line `i`, read as `vertical` (or horizontal), sits like ruby
/// beside one or more kanji/Latin base lines: thinner (or smaller glyph pitch),
/// right next to it (right of a column, above a row), along most of its length.
/// Evaluates relative geometry in each candidate base line's oriented `(u, v)`
/// frame so tilted lines neither inflate base thickness nor shift inline text.
fn beside_base(lines: &[Line], i: usize, vertical: bool, max_ratio: f32) -> bool {
    let raw_ti = lines[i].quad.thickness(vertical);
    let raw_len_i = lines[i].quad.length(vertical);
    if raw_ti <= 0.0 || raw_len_i <= 0.0 {
        return false;
    }

    let readable = is_ruby_script(&lines[i].text);
    let artifact_ruby = !readable && is_mostly_ruby_with_artifact(&lines[i].text);
    let has_kana = lines[i].text.chars().any(is_kana);
    let glyphs_i = glyph_count(&lines[i].text);

    let (mut frac_lo, mut frac_hi, mut min_ratio) = (1.0f32, 0.0f32, f32::MAX);
    let mut found = false;
    let mut small_glyphs_hit = false;

    for j in 0..lines.len() {
        if j == i || !is_ruby_base_text(&lines[j].text) {
            continue;
        }
        let latin_only_base = !has_kanji(&lines[j].text);
        if latin_only_base && !readable {
            continue;
        }
        if lines[j].vertical != vertical && glyph_count(&lines[j].text) > 1 {
            continue;
        }
        let (u, v_ax) = lines[j].quad.axes();
        let pi = lines[i].quad.project_rect(u, v_ax);
        let pj = lines[j].quad.project_rect(u, v_ax);
        let box_ti = raw_ti.min(if vertical { pi.w } else { pi.h });
        let len_i = if vertical { pi.h } else { pi.w };
        let box_tj = if vertical { pj.w } else { pj.h };
        let len_j = if vertical { pj.h } else { pj.w };
        if box_ti <= 0.0 || len_i <= 0.0 || box_tj <= 0.0 || len_j <= 0.0 {
            continue;
        }

        let box_ratio = box_ti / box_tj;
        let ink_ratio = match (lines[i].ink_thickness, lines[j].ink_thickness) {
            (Some(ink_i), Some(ink_j)) if ink_i > 0.0 && ink_j > 0.0 => Some(ink_i / ink_j),
            _ => None,
        };
        let ratio = ink_ratio.unwrap_or(box_ratio);
        let glyphs_j = glyph_count(&lines[j].text);
        let (pitch_i, pitch_j) = match (lines[i].char_pitch, lines[j].char_pitch) {
            (Some(pi_c), Some(pj_c)) if pi_c > 0.0 && pj_c > 0.0 => (pi_c, pj_c),
            _ => (
                raw_len_i / weighted_glyph_count(&lines[i].text, vertical),
                len_j / weighted_glyph_count(&lines[j].text, vertical),
            ),
        };

        // Centre of ruby must sit genuinely on the ruby side (right for vertical,
        // above for horizontal), OR the ruby box is a thin duplicate nested inside
        // the ruby half of a base box that absorbed its own furigana.
        let offset = if vertical {
            pi.cx() - pj.cx()
        } else {
            pj.cy() - pi.cy()
        };
        let (gap, is0, ie0, js0, je0, along_i) = if vertical {
            (
                pi.x - pj.right(),
                pi.y,
                pi.bottom(),
                pj.y,
                pj.bottom(),
                pi.overlap_y(&pj),
            )
        } else {
            (
                pj.y - pi.bottom(),
                pi.x,
                pi.right(),
                pj.x,
                pj.right(),
                pi.overlap_x(&pj),
            )
        };
        let nested_in_ruby_half = readable
            && ratio.min(box_ratio) <= 0.50
            && offset > 0.0
            && along_i >= 0.7 * len_i
            && lines[i].quad.intersects_quad(&lines[j].quad)
            && if vertical {
                pi.x >= pj.cx() - 0.1 * box_ti && pi.right() <= pj.right() + 0.5 * box_ti
            } else {
                pi.bottom() <= pj.cy() + 0.1 * box_ti && pi.y >= pj.y - 0.5 * box_ti
            };
        if !nested_in_ruby_half
            && (offset < FURIGANA_MIN_CENTRE_OFFSET_EM * box_tj
                || gap < -0.75 * box_ti
                || gap > 0.6 * box_tj
                || along_i <= 0.0)
        {
            continue;
        }

        // Spread-out 1-to-1 ruby (e.g. `ゆな` beside `結奈`) can match the base
        // kanji's pitch while having truly half-width pixel ink (<= 0.52×) on
        // full-width kana — do not let DB box padding rescue it, while still
        // protecting genuinely narrow-glyph body columns like `くくく`.
        let all_narrow_glyphs = lines[i]
            .text
            .chars()
            .filter(|c| !c.is_whitespace())
            .all(|c| {
                matches!(
                    c,
                    'く' | 'し'
                        | 'り'
                        | 'い'
                        | 'へ'
                        | 'ノ'
                        | 'リ'
                        | 'ー'
                        | '―'
                        | '…'
                        | '!'
                        | '！'
                        | '?'
                        | '？'
                )
            });
        let tiny_fullwidth_ruby_ink = ink_ratio.is_some_and(|ir| ir <= 0.52) && !all_narrow_glyphs;
        let same_ink_body = has_kana
            && glyphs_i >= 2
            && ink_ratio.is_some_and(|ir| ir >= 0.78)
            && pitch_i > FURIGANA_SMALL_PITCH_RATIO * pitch_j;
        let same_size_body = same_ink_body
            || (!tiny_fullwidth_ruby_ink
                && has_kana
                && glyphs_i >= 2
                && glyphs_j >= 2
                && ratio.max(box_ratio) > FURIGANA_SAME_PITCH_MIN_RATIO
                && pitch_i >= FURIGANA_BODY_MIN_PITCH_RATIO * pitch_j);
        if same_size_body {
            continue;
        }

        let pitch_hit = if artifact_ruby {
            ratio <= FURIGANA_GENEROUS_MAX_RATIO
                && glyphs_j >= 2
                && pitch_i <= FURIGANA_ARTIFACT_MAX_PITCH_RATIO * pitch_j
        } else {
            readable
                && ratio <= FURIGANA_GENEROUS_MAX_RATIO
                && glyphs_i >= 2
                && glyphs_j >= 1
                && pitch_i <= FURIGANA_SMALL_PITCH_RATIO * pitch_j
        };

        if artifact_ruby && !pitch_hit {
            continue;
        }
        if latin_only_base && ratio >= 0.65 {
            continue;
        }
        if ratio >= 1.0 && !pitch_hit {
            continue;
        }

        let fl = ((js0 - is0) / (ie0 - is0)).clamp(0.0, 1.0);
        let fh = ((je0 - is0) / (ie0 - is0)).clamp(0.0, 1.0);
        frac_lo = frac_lo.min(fl);
        frac_hi = frac_hi.max(fh);
        min_ratio = min_ratio.min(ratio);
        found = true;
        if pitch_hit {
            small_glyphs_hit = true;
        }
    }

    if !found || (min_ratio >= max_ratio && !small_glyphs_hit) {
        return false;
    }

    (frac_hi - frac_lo).max(0.0) >= 0.5
}

fn filter_furigana(lines: &mut Vec<Line>, ratio: f32) {
    let is_ruby: Vec<bool> = (0..lines.len())
        .map(|i| {
            let Some(limit) = ruby_max_ratio(&lines[i], ratio) else {
                return false;
            };
            let (w, h) = lines[i].quad.edge_sizes();
            // Short ruby (ほこ) gets a near-square box, not tall enough to
            // be called vertical: try it both ways.
            let short = glyph_count(&lines[i].text) <= 3 && h >= w * 0.8 && w >= h * 0.5;
            let ways: &[bool] = if short {
                &[true, false]
            } else if lines[i].vertical {
                &[true]
            } else {
                &[false]
            };
            ways.iter()
                .any(|&vertical| beside_base(lines, i, vertical, limit))
        })
        .collect();
    let mut k = 0;
    lines.retain(|_| {
        k += 1;
        !is_ruby[k - 1]
    });
}

/// Tiered geometry check for whether two same-orientation lines belong to the
/// same speech bubble / paragraph block (prevents vertically stacked bubbles
/// and giant SFX from merging).
fn should_merge(a: &Line, b: &Line, gap_scale: f32) -> bool {
    if a.vertical != b.vertical {
        return false;
    }
    let (u, v_ax) = if a.quad.length(a.vertical) >= b.quad.length(b.vertical) {
        a.quad.axes()
    } else {
        b.quad.axes()
    };
    let ra = a.quad.project_rect(u, v_ax);
    let rb = b.quad.project_rect(u, v_ax);
    let (am0, am1, ac0, ac1) = if a.vertical {
        (ra.y, ra.bottom(), ra.x, ra.right())
    } else {
        (ra.x, ra.right(), ra.y, ra.bottom())
    };
    let (bm0, bm1, bc0, bc1) = if a.vertical {
        (rb.y, rb.bottom(), rb.x, rb.right())
    } else {
        (rb.x, rb.right(), rb.y, rb.bottom())
    };
    let (ta, tb) = (ac1 - ac0, bc1 - bc0);
    if ta <= 0.0 || tb <= 0.0 {
        return false;
    }
    let em = ta.max(tb);
    let min_t = ta.min(tb);
    let ratio = em / min_t;
    if ratio > MERGE_MAX_SIZE_RATIO {
        return false;
    }

    let gap = -(ac1.min(bc1) - ac0.max(bc0));
    let main_overlap = am1.min(bm1) - am0.max(bm0);
    let min_len = (am1 - am0).min(bm1 - bm0);

    // Same-column stitched pieces (stacked closely along the reading axis).
    if ratio <= 1.6 && -gap >= 0.7 * min_t && -main_overlap <= 0.6 * em * gap_scale {
        return true;
    }

    // Side-by-side columns/rows must overlap along the reading axis.
    if main_overlap < MERGE_MIN_MAIN_OVERLAP * min_len {
        return false;
    }

    let start_diff = (am0 - bm0).abs();
    let end_diff = (am1 - bm1).abs();
    if start_diff > MERGE_STAGGER_EM * em && end_diff > MERGE_STAGGER_EM * em {
        return false;
    }

    let mean_t = f32::midpoint(ta, tb);
    let tier1 = if ratio > MERGE_MIXED_SIZE_RATIO {
        MERGE_GAP_MIXED_SIZE_EM
    } else {
        MERGE_GAP_EM
    };
    if gap < tier1 * mean_t * gap_scale {
        return true;
    }
    if ratio < MERGE_ALIGNED_SIZE_RATIO
        && gap < MERGE_ALIGNED_GAP_EM * mean_t * gap_scale
        && start_diff < MERGE_ALIGNED_START_EM * em
    {
        return true;
    }
    gap < MERGE_LOOSE_GAP_EM * mean_t * gap_scale && start_diff < MERGE_LOOSE_START_EM * em
}

/// Groups lines into blocks, then orders blocks top-to-bottom (right-to-left
/// within a band of vertical blocks) and lines within each block in
/// tategaki (columns right→left) or yokogaki (rows top→bottom) order.
pub fn reading_order(lines: &mut Vec<Line>) {
    reading_order_with_gap(lines, 1.0);
}

fn reading_order_with_gap(lines: &mut Vec<Line>, gap_scale: f32) {
    fn find(p: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while p[r] != r {
            r = p[r];
        }
        let mut c = i;
        while p[c] != r {
            let next = p[c];
            p[c] = r;
            c = next;
        }
        r
    }
    let n = lines.len();
    if n < 2 {
        for l in lines.iter_mut() {
            l.block = Some(0);
        }
        return;
    }
    let rects: Vec<Rect> = lines.iter().map(Line::rect).collect();
    let mut parent: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in i + 1..n {
            if should_merge(&lines[i], &lines[j], gap_scale) {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                parent[a] = b;
            }
        }
    }
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut index_of = vec![usize::MAX; n];
    for i in 0..n {
        let root = find(&mut parent, i);
        if index_of[root] == usize::MAX {
            index_of[root] = blocks.len();
            blocks.push(Vec::new());
        }
        blocks[index_of[root]].push(i);
    }
    for b in &mut blocks {
        order_block(b, lines);
    }
    // Every block holds at least one line.
    let bounds: Vec<(Rect, bool)> = blocks
        .iter()
        .map(|b| match b.split_first() {
            Some((&first, rest)) => (
                rest.iter().fold(rects[first], |a, &i| a.union(&rects[i])),
                lines[first].vertical,
            ),
            None => (Rect::default(), false),
        })
        .collect();
    let mut order: Vec<usize> = (0..blocks.len()).collect();
    let bands = bands(
        &order.iter().map(|&i| bounds[i].0).collect::<Vec<_>>(),
        false,
    );
    order.clear();
    for band in bands {
        let mut band = band;
        let vertical = band.iter().filter(|&&i| bounds[i].1).count() * 2 > band.len();
        band.sort_by(|&a, &b| {
            let (ra, rb) = (bounds[a].0, bounds[b].0);
            if vertical {
                rb.cx().total_cmp(&ra.cx())
            } else {
                ra.cx().total_cmp(&rb.cx())
            }
        });
        order.extend(band);
    }
    let mut taken: Vec<Option<Line>> = std::mem::take(lines).into_iter().map(Some).collect();
    for (k, bi) in order.into_iter().enumerate() {
        for &li in &blocks[bi] {
            if let Some(mut l) = taken[li].take() {
                l.block = Some(k as i32);
                lines.push(l);
            }
        }
    }
}

/// Computes the dominant orthonormal `(u_right, v_down)` frame across a block's
/// lines so tilted paragraphs (both horizontal and vertical) band cleanly along
/// their true cross-axis instead of collapsing in axis-aligned projections.
fn block_axes(block: &[usize], lines: &[Line], vertical: bool) -> ([f32; 2], [f32; 2]) {
    let (mut sx, mut sy) = (0.0f32, 0.0f32);
    for &i in block {
        let (u, _) = lines[i].quad.axes();
        let w = lines[i].quad.length(vertical).max(1.0);
        sx += u[0] * w;
        sy += u[1] * w;
    }
    let len = sx.hypot(sy);
    if len < 1e-4 {
        return ([1.0, 0.0], [0.0, 1.0]);
    }
    let u = [sx / len, sy / len];
    if u[1].abs() < 0.04 {
        ([1.0, 0.0], [0.0, 1.0])
    } else {
        (u, [-u[1], u[0]])
    }
}

fn order_block(block: &mut Vec<usize>, lines: &[Line]) {
    let vertical = lines[block[0]].vertical;
    let (u, v_ax) = block_axes(block, lines, vertical);
    let rs: Vec<Rect> = block
        .iter()
        .map(|&i| lines[i].quad.project_rect(u, v_ax))
        .collect();
    // Columns (vertical) or rows (horizontal) of lines sharing a band.
    let groups = bands(&rs, vertical);
    let mut groups: Vec<Vec<usize>> = groups;
    let key = |g: &Vec<usize>| -> f32 {
        let c = g
            .iter()
            .map(|&k| if vertical { rs[k].cx() } else { rs[k].cy() })
            .sum::<f32>()
            / g.len() as f32;
        if vertical { -c } else { c }
    };
    groups.sort_by(|a, b| key(a).total_cmp(&key(b)));
    let mut out = Vec::with_capacity(block.len());
    for mut g in groups {
        g.sort_by(|&a, &b| {
            if vertical {
                rs[a].y.total_cmp(&rs[b].y)
            } else {
                rs[a].x.total_cmp(&rs[b].x)
            }
        });
        out.extend(g.into_iter().map(|k| block[k]));
    }
    *block = out;
}

/// Clusters rects into bands that overlap along the cross axis
/// (`columns`: x ranges; otherwise y ranges). Returns indices.
fn bands(rs: &[Rect], columns: bool) -> Vec<Vec<usize>> {
    let mut idx: Vec<usize> = (0..rs.len()).collect();
    let start = |r: &Rect| if columns { r.x } else { r.y };
    let end = |r: &Rect| if columns { r.right() } else { r.bottom() };
    idx.sort_by(|&a, &b| start(&rs[a]).total_cmp(&start(&rs[b])));
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut band_end = f32::MIN;
    let mut band_size = 0.0f32;
    for i in idx {
        let r = &rs[i];
        let size = end(r) - start(r);
        // Join the band when at least half of the smaller extent overlaps.
        let overlap = band_end - start(r);
        if let Some(band) = out.last_mut()
            && overlap >= 0.5 * size.min(band_size)
        {
            band.push(i);
            band_end = band_end.max(end(r));
            band_size = band_size.min(size);
        } else {
            out.push(vec![i]);
            band_end = end(r);
            band_size = size;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Quad;

    fn line(text: &str, x: f32, y: f32, w: f32, h: f32) -> Line {
        Line::new(text, Quad::from_rect(Rect::new(x, y, w, h)))
    }

    #[test]
    fn vertical_columns_read_right_to_left() {
        let mut r = OcrResult {
            width: 300,
            height: 300,
            lines: vec![
                line("左の列です", 100.0, 10.0, 30.0, 150.0),
                line("右の列です", 140.0, 10.0, 30.0, 150.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert!(r.lines.iter().all(|l| l.vertical));
        assert_eq!(r.text(), "右の列です\n左の列です");
        assert_eq!(r.lines[0].glyphs.len(), 5);
        assert!((r.lines[0].glyphs[1].rect.y - 40.0).abs() < 0.01);
    }

    #[test]
    fn horizontal_rows_top_to_bottom() {
        let mut r = OcrResult {
            width: 300,
            height: 300,
            lines: vec![
                line("二行目", 10.0, 50.0, 90.0, 30.0),
                line("一行目", 10.0, 10.0, 90.0, 30.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "一行目\n二行目");
        assert!(!r.lines[0].vertical);
    }

    #[test]
    fn furigana_is_dropped() {
        let mut r = OcrResult {
            width: 300,
            height: 300,
            lines: vec![
                line("漢字を読む", 100.0, 10.0, 30.0, 150.0),
                // ruby beside 漢字, to the right, half as thick
                line("かんじ", 131.0, 12.0, 12.0, 45.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "漢字を読む");
    }

    #[test]
    fn gloss_beside_spread_out_base_is_dropped() {
        // Real boxes from a vertical ebook page: 平　和　省 spread out to fit
        // ミニストリー·オブ·ピース, OCR'd as "…平", a lone "和", "省…";
        // and a gloss two thirds as thick as its column, between two others.
        let mut r = OcrResult {
            width: 1920,
            height: 1080,
            lines: vec![
                line("物だった。真理省は報道", 734.0, 121.0, 59.0, 790.0),
                line("ミニストリー·オブ·ピース", 712.0, 377.0, 28.0, 320.0),
                line("及び芸術を、平", 668.0, 127.0, 49.0, 350.0),
                line("和", 667.0, 513.0, 46.0, 56.0),
                line("省は戦争を管", 668.0, 608.0, 49.0, 300.0),
                line("掌。愛情省は法と秩序", 596.0, 127.0, 54.0, 806.0),
                line("ミニストリー·オブ·プレンテイ", 571.0, 238.0, 35.0, 360.0),
                line("当し、潤沢", 527.0, 123.0, 53.0, 337.0),
                line("省は経済問題を引", 528.0, 509.0, 51.0, 396.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert!(!r.text().contains("ミニ"), "{}", r.text());
        assert!(r.text().contains("平"));
    }

    #[test]
    fn square_ruby_and_ruby_beside_a_gap_are_dropped() {
        // Real boxes: ほこ beside 誇 (a near-square box), and a gloss beside
        // 愛情省 whose 愛 OCR missed ("掌。", "情", "省は…").
        let mut r = OcrResult {
            width: 1920,
            height: 1080,
            lines: vec![
                line(
                    "曲の建物を圧倒する大きさを誇ってい",
                    1083.0,
                    131.0,
                    53.0,
                    771.0,
                ),
                line("ほこ", 1122.0, 722.0, 37.0, 46.0),
                line("掌。", 599.0, 127.0, 49.0, 81.0),
                line("情", 601.0, 323.0, 45.0, 43.0),
                line("省は法と秩序の維持を担", 592.0, 400.0, 61.0, 534.0),
                line("ミニストりーオブ·ラヴ", 641.0, 193.0, 38.0, 295.0),
                // a scrap of gloss biting into a column OCR drew too wide
                line("及び芸術を、平和、省は戦争を管", 653.0, 118.0, 72.0, 797.0),
                line("ニス", 718.0, 425.0, 13.0, 40.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        let t = r.text();
        assert!(
            !t.contains("ほこ") && !t.contains("ミニ") && !t.contains("ニス"),
            "{t}"
        );
    }

    #[test]
    fn split_fragment_is_merged() {
        let mut r = OcrResult {
            width: 900,
            height: 300,
            lines: vec![
                line("緒に公園へ", 62.0, 100.0, 200.0, 40.0),
                // a thin 一 detected on its own, just left of the line
                line("ー", 22.0, 116.0, 34.0, 6.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "一緒に公園へ");
        assert_eq!(r.lines[0].glyphs.len(), 6);
    }

    #[test]
    fn kana_line_alone_is_kept() {
        let mut r = OcrResult {
            width: 300,
            height: 300,
            lines: vec![line("ひらがな", 10.0, 10.0, 120.0, 30.0)],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "ひらがな");
    }

    #[test]
    fn hiragana_dialogue_beside_hiragana_is_kept() {
        let mut r = OcrResult {
            width: 990,
            height: 1402,
            lines: vec![
                line("ありがとう", 841.0, 115.0, 25.0, 125.0),
                line("ございます", 799.0, 108.0, 36.0, 136.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "ありがとう\nございます");
    }

    #[test]
    fn kana_dialogue_beside_furigana_widened_kanji_column_is_kept() {
        let mut r = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("ちっちゃいクロトの", 1060.9, 1177.7, 32.6, 258.9),
                line("【保管】から出した…", 1009.6, 1175.0, 45.1, 272.9),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "ちっちゃいクロトの\n【保管】から出した…");

        let mut p14 = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("さすがに", 1013.4, 116.7, 37.5, 138.1),
                line("速いな", 969.3, 111.8, 40.0, 126.4),
            ],
        };
        finish(&mut p14, &LayoutOptions::default());
        assert_eq!(p14.text(), "さすがに\n速いな");

        let mut p11 = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("スキルは", 871.7, 132.6, 31.3, 120.5),
                line("S級", 828.3, 130.0, 32.3, 71.4),
            ],
        };
        finish(&mut p11, &LayoutOptions::default());
        assert_eq!(p11.text(), "スキルは\nS級");

        let mut p5 = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("いちど", 985.0, 1189.1, 28.2, 60.3),
                line("一度ならず", 956.6, 1196.1, 34.5, 150.7),
            ],
        };
        finish(&mut p5, &LayoutOptions::default());
        assert_eq!(p5.text(), "一度ならず");
    }

    #[test]
    fn nested_duplicate_ruby_inside_widened_base_box_is_dropped() {
        let mut r = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("長い間", 339.1, 1338.7, 69.9, 108.3),
                line("なが", 377.8, 1348.1, 20.6, 29.6),
                line("おつかれさん", 318.1, 1350.3, 29.0, 168.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "長い間\nおつかれさん");
    }

    #[test]
    fn furigana_with_single_background_artifact_is_dropped_but_body_line_kept() {
        let mut r = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("ようかくしき目", 315.4, 254.7, 182.0, 44.9),
                line("第40話昇格式I", 111.1, 296.6, 389.5, 49.6),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "第40話昇格式I");

        let mut body = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("耐えられな", 396.9, 1040.3, 34.5, 135.1),
                line("邪賢老樹の杖…", 356.0, 1038.4, 37.0, 194.7),
            ],
        };
        finish(&mut body, &LayoutOptions::default());
        assert_eq!(body.text(), "耐えられな\n邪賢老樹の杖…");
    }

    #[test]
    fn overlapping_duplicate_line_detections_are_deduplicated_not_concatenated() {
        let mut r = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("つかれた―ッ", 669.1, 115.0, 60.0, 260.0),
                line("つかれたーッ", 675.0, 140.0, 60.4, 282.6),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.lines.len(), 1);
        assert_eq!(r.text(), "つかれたーッ");

        let mut nested = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("昇格式", 200.0, 200.0, 64.0, 180.0),
                line("しょうかくしき", 244.0, 210.0, 18.0, 160.0),
            ],
        };
        finish(
            &mut nested,
            &LayoutOptions {
                filter_furigana: false,
                ..LayoutOptions::default()
            },
        );
        assert_eq!(nested.text(), "昇格式");

        let mut slanted = OcrResult {
            width: 1125,
            height: 1600,
            lines: vec![
                line("ちょっ", 132.0, 1110.0, 53.0, 75.0),
                line("シルヴィア", 101.0, 1126.0, 57.0, 129.0),
            ],
        };
        finish(&mut slanted, &LayoutOptions::default());
        assert_eq!(slanted.lines.len(), 2);
        assert_eq!(slanted.text(), "ちょっ\nシルヴィア");
    }

    #[test]
    fn ruby_between_columns_does_not_merge_onto_shorter_column() {
        let mut r = OcrResult {
            width: 990,
            height: 1402,
            lines: vec![
                line("素直に", 662.0, 1089.0, 31.0, 85.0),
                line("んせい", 662.0, 1180.0, 12.0, 50.0),
                line("第二の人生を", 627.0, 1089.0, 30.0, 154.0),
                line("楽しんでくれ", 591.0, 1090.0, 32.0, 150.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "素直に\n第二の人生を\n楽しんでくれ");
    }

    #[test]
    fn single_char_and_near_square_inherit_vertical_orientation() {
        let mut r = OcrResult {
            width: 990,
            height: 1402,
            lines: vec![
                line("あ", 849.5, 481.0, 23.5, 25.0),
                line("そうだ!", 808.0, 476.0, 27.0, 114.0),
                line("はい", 104.0, 487.0, 35.5, 40.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert!(r.lines.iter().all(|l| l.vertical));
        assert_eq!(r.lines[0].block, r.lines[1].block);
    }

    #[test]
    fn vertically_stacked_bubbles_stay_separate() {
        let mut r = OcrResult {
            width: 990,
            height: 1402,
            lines: vec![
                line("上の吹き出し", 170.0, 460.0, 32.0, 140.0),
                line("続きの列", 130.0, 462.0, 32.0, 130.0),
                line("下の吹き出し", 170.0, 640.0, 32.0, 140.0),
                line("二番目の列", 130.0, 642.0, 32.0, 130.0),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.lines[0].block, r.lines[1].block);
        assert_eq!(r.lines[2].block, r.lines[3].block);
        assert_ne!(r.lines[0].block, r.lines[2].block);
    }

    #[test]
    fn word_glyphs_are_split() {
        let mut l = line("今日は", 0.0, 0.0, 90.0, 30.0);
        l.glyphs = vec![
            Glyph {
                ch: "今日".into(),
                rect: Rect::new(0.0, 0.0, 60.0, 30.0),
            },
            Glyph {
                ch: "は".into(),
                rect: Rect::new(60.0, 0.0, 30.0, 30.0),
            },
        ];
        ensure_glyphs(&mut l);
        assert_eq!(l.glyphs.len(), 3);
        assert!((l.glyphs[1].rect.x - 30.0).abs() < 0.01);
    }

    #[test]
    fn spread_one_to_one_ruby_dropped_but_narrow_kana_body_kept() {
        let mut yuna = line("ゆな", 905.6, 1268.1, 18.4, 43.8);
        yuna.ink_thickness = Some(10.0);
        yuna.char_pitch = Some(28.0);
        let mut yuna_base = line("結奈", 883.1, 1260.2, 27.2, 58.2);
        yuna_base.ink_thickness = Some(22.0);
        yuna_base.char_pitch = Some(29.0);
        let mut r = OcrResult {
            width: 1019,
            height: 1600,
            lines: vec![yuna, yuna_base],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.text(), "結奈");

        let mut kukuku = line("くくく", 905.0, 100.0, 22.0, 90.0);
        kukuku.ink_thickness = Some(12.0);
        kukuku.char_pitch = Some(29.0);
        let mut ku_base = line("分かって", 870.0, 100.0, 29.0, 120.0);
        ku_base.ink_thickness = Some(24.0);
        ku_base.char_pitch = Some(30.0);
        let mut p53 = OcrResult {
            width: 1019,
            height: 1600,
            lines: vec![kukuku, ku_base],
        };
        finish(&mut p53, &LayoutOptions::default());
        assert_eq!(p53.text(), "くくく\n分かって");
    }

    #[test]
    fn garbled_three_char_ruby_dropped_and_body_kept() {
        let mut watashi_ruby = line("わた!", 268.0, 138.0, 11.0, 42.0);
        watashi_ruby.vertical = true;
        let mut watashi_base = line("私は", 236.0, 138.0, 30.0, 74.0);
        watashi_base.vertical = true;
        let mut naino = line("ないの!", 130.0, 530.0, 30.0, 120.0);
        naino.vertical = true;
        let mut hima = line("暇じゃ", 96.0, 530.0, 32.0, 110.0);
        hima.vertical = true;
        let mut r = OcrResult {
            width: 1019,
            height: 1600,
            lines: vec![watashi_ruby, watashi_base, naino, hima],
        };
        finish(&mut r, &LayoutOptions::default());
        let t = r.text();
        assert!(t.contains("私は") && !t.contains("わた!"), "{t}");
        assert!(t.contains("ないの!") && t.contains("暇じゃ"), "{t}");
    }

    #[test]
    fn tilted_parallel_columns_and_tilted_blocks_preserve_order() {
        let mut a = Line::new(
            "お前らの全て",
            Quad([
                [132.8, 261.6],
                [201.7, 248.7],
                [249.3, 569.8],
                [180.5, 582.7],
            ]),
        );
        a.vertical = true;
        let mut b = Line::new(
            "俺が受け止めてみせる!!",
            Quad([
                [64.5, 270.6],
                [141.6, 256.0],
                [229.4, 823.7],
                [152.2, 836.9],
            ]),
        );
        b.vertical = true;
        let mut r = OcrResult {
            width: 1019,
            height: 1600,
            lines: vec![b, a],
        };
        finish(&mut r, &LayoutOptions::default());
        assert_eq!(r.lines.len(), 2);
        assert_eq!(r.text(), "お前らの全て\n俺が受け止めてみせる!!");

        let mk = |text: &str, quad: [[f32; 2]; 4], v: bool| {
            let mut l = Line::new(text, Quad(quad));
            l.vertical = v;
            l
        };
        let mut h = OcrResult {
            width: 1019,
            height: 1600,
            lines: vec![
                mk(
                    "こと」と語る熱血新任教師。",
                    [
                        [505.3, 559.2],
                        [775.2, 607.2],
                        [768.5, 643.6],
                        [498.6, 595.6],
                    ],
                    false,
                ),
                mk(
                    "業までに「全員と愛し合う",
                    [
                        [509.3, 522.9],
                        [779.4, 561.8],
                        [776.0, 601.4],
                        [506.0, 563.9],
                    ],
                    false,
                ),
                mk(
                    "1年E組の担任。目標は卒",
                    [
                        [528.4, 483.6],
                        [792.5, 528.6],
                        [785.9, 565.0],
                        [521.7, 521.4],
                    ],
                    false,
                ),
            ],
        };
        finish(&mut h, &LayoutOptions::default());
        assert_eq!(
            h.text(),
            "1年E組の担任。目標は卒\n業までに「全員と愛し合う\nこと」と語る熱血新任教師。"
        );
    }

    #[test]
    fn label_above_tilted_text_kept_and_latin_gloss_stripped() {
        let mut r = OcrResult {
            width: 1019,
            height: 1600,
            lines: vec![
                Line::new(
                    "O型",
                    Quad([
                        [339.2, 334.7],
                        [375.9, 340.4],
                        [373.0, 358.1],
                        [336.2, 353.8],
                    ]),
                ),
                Line::new(
                    "貧乳がコンプレックスの、",
                    Quad([
                        [161.3, 352.6],
                        [373.3, 388.0],
                        [370.0, 414.5],
                        [157.9, 377.7],
                    ]),
                ),
                Line::new(
                    "スチューデント",
                    Quad::from_rect(Rect::new(490.0, 250.0, 90.0, 14.0)),
                ),
                Line::new(
                    "STUDENT",
                    Quad::from_rect(Rect::new(458.0, 266.0, 153.0, 33.0)),
                ),
            ],
        };
        finish(&mut r, &LayoutOptions::default());
        let t = r.text();
        assert!(
            t.contains("O型") && t.contains("貧乳がコンプレックスの、"),
            "{t}"
        );
        assert!(
            t.contains("STUDENT") && !t.contains("スチューデント"),
            "{t}"
        );
    }
}
