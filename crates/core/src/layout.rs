//! Engine-independent post-processing: direction, glyph boxes, furigana
//! filter and reading order. Every engine's raw result goes through
//! [`finish`] before it reaches the overlay.

use crate::text::{graphemes, is_cjk, is_kana};
use crate::{Glyph, Line, OcrResult, Rect};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LayoutOptions {
    /// Drop small kana-only lines that sit beside a bigger line.
    pub filter_furigana: bool,
    /// Furigana is at most this fraction of its base line's thickness.
    pub furigana_ratio: f32,
    /// A line taller than wide by this factor (and ≥2 chars) is vertical.
    pub vertical_aspect: f32,
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Self {
            filter_furigana: true,
            furigana_ratio: 0.75,
            vertical_aspect: 1.3,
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
        ensure_glyphs(line);
    }
    merge_fragments(&mut result.lines);
    if opts.filter_furigana {
        filter_furigana(&mut result.lines, opts.furigana_ratio);
    }
    reading_order(&mut result.lines);
}

/// Thickness across the reading direction.
fn thickness(l: &Line) -> f32 {
    let r = l.rect();
    if l.vertical { r.w } else { r.h }
}

fn detect_direction(line: &mut Line, opts: &LayoutOptions) {
    if line.vertical {
        return;
    }
    let n = graphemes(&line.text).len();
    let r = line.rect();
    if n >= 2 && r.h > r.w * opts.vertical_aspect {
        line.vertical = true;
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
                let (ra, rb) = (a.rect(), b.rect());
                // `a` is the thicker line (or a single glyph whose direction is open).
                let small_b = graphemes(&b.text).len() <= 2;
                if a.vertical != b.vertical && !small_b {
                    continue;
                }
                let v = a.vertical;
                let (ta, tb) = if v { (ra.w, rb.w) } else { (ra.h, rb.h) };
                if tb > ta * 1.05 {
                    continue;
                }
                let (center, band) = if v {
                    (rb.cx(), (ra.x, ra.right()))
                } else {
                    (rb.cy(), (ra.y, ra.bottom()))
                };
                if center < band.0 || center > band.1 {
                    continue;
                }
                // Reading-axis gap: b right after a, or right before it.
                let (a0, a1, b0, b1) = if v {
                    (ra.y, ra.bottom(), rb.y, rb.bottom())
                } else {
                    (ra.x, ra.right(), rb.x, rb.right())
                };
                let gap = (b0 - a1).max(a0 - b1);
                if gap > 0.6 * ta || (b0 >= a0 && b1 <= a1) {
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
                    glyphs.iter_mut().for_each(|g| g.ch = "一".into());
                }
                if b0 < a0 {
                    a.text = format!("{}{}", b.text, a.text);
                    glyphs.append(&mut a.glyphs);
                    a.glyphs = glyphs;
                } else {
                    a.text.push_str(&b.text);
                    a.glyphs.append(&mut glyphs);
                }
                a.quad = crate::Quad::from_rect(ra.union(&rb));
                merged = true;
                break 'outer;
            }
        }
        if !merged {
            break;
        }
    }
}

/// Ruby text: kana, plus the dots and long marks of katakana glosses
/// (ミニストリー・オブ・ピース; OCR often reads the dot as "·").
fn ruby_char(c: char) -> bool {
    is_kana(c) || matches!(c, '・' | '·' | '･' | '.' | 'ー' | '〜' | '~')
}

/// Whether line `i`, read as `vertical` (or horizontal), sits like ruby
/// beside a base line: thinner, right next to it (right of a column, above
/// a row), along most of its length. The base may be several pieces
/// (spread-out jukugo 「平　和　省」 is OCR'd as "…平", "和", "省…", and OCR
/// may miss a character of it): the column's extent, first piece to last,
/// is what the ruby runs along.
fn beside_base(lines: &[Line], rects: &[Rect], i: usize, vertical: bool, ratio: f32) -> bool {
    let ri = rects[i];
    let ti = if vertical { ri.w } else { ri.h };
    let (mut lo, mut hi, mut base_t) = (f32::MAX, f32::MIN, 0f32);
    for j in 0..lines.len() {
        if j == i || (lines[j].vertical != vertical && graphemes(&lines[j].text).len() > 1) {
            continue;
        }
        let rj = rects[j];
        let tj = if vertical { rj.w } else { rj.h };
        if ti >= tj {
            continue;
        }
        let (gap, a, b, along_i) = if vertical {
            // Ruby sits to the right of a vertical base line...
            (ri.x - rj.right(), rj.y, rj.bottom(), ri.overlap_y(&rj))
        } else {
            // ...and above a horizontal one.
            (rj.y - ri.bottom(), rj.x, rj.right(), ri.overlap_x(&rj))
        };
        if gap >= -0.75 * ti && gap <= 0.6 * tj && along_i > 0.0 {
            lo = lo.min(a);
            hi = hi.max(b);
            base_t = base_t.max(tj);
        }
    }
    // Thinner than the column (its thickest piece: "掌。" alone is narrow).
    if ti >= base_t * ratio {
        return false;
    }
    let (s, e) = if vertical {
        (ri.y, ri.bottom())
    } else {
        (ri.x, ri.right())
    };
    let along = (e.min(hi) - s.max(lo)).max(0.0);
    along >= 0.6 * (e - s)
}

fn filter_furigana(lines: &mut Vec<Line>, ratio: f32) {
    let rects: Vec<Rect> = lines.iter().map(Line::rect).collect();
    let is_ruby: Vec<bool> = (0..lines.len())
        .map(|i| {
            let l = &lines[i];
            if !l.text.chars().any(is_kana) || !l.text.chars().all(ruby_char) {
                return false;
            }
            let ri = rects[i];
            // Short ruby (ほこ) gets a near-square box, not tall enough to
            // be called vertical: try it both ways.
            let short = graphemes(&l.text).len() <= 3 && ri.h >= ri.w * 0.8 && ri.w >= ri.h * 0.5;
            let ways: &[bool] = if short {
                &[true, false]
            } else if l.vertical {
                &[true]
            } else {
                &[false]
            };
            ways.iter()
                .any(|&vertical| beside_base(lines, &rects, i, vertical, ratio))
        })
        .collect();
    let mut k = 0;
    lines.retain(|_| {
        k += 1;
        !is_ruby[k - 1]
    });
}

/// Groups lines into blocks, then orders blocks top-to-bottom (right-to-left
/// within a band of vertical blocks) and lines within each block in
/// tategaki (columns right→left) or yokogaki (rows top→bottom) order.
pub fn reading_order(lines: &mut Vec<Line>) {
    let n = lines.len();
    if n < 2 {
        lines.iter_mut().for_each(|l| l.block = Some(0));
        return;
    }
    let rects: Vec<Rect> = lines.iter().map(Line::rect).collect();
    // Union-find over lines that touch (inflated by a fraction of thickness).
    let mut parent: Vec<usize> = (0..n).collect();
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
    for i in 0..n {
        for j in i + 1..n {
            if lines[i].vertical != lines[j].vertical {
                continue;
            }
            let d = 0.8 * thickness(&lines[i]).min(thickness(&lines[j]));
            if rects[i]
                .inflate(d / 2.0)
                .intersects(&rects[j].inflate(d / 2.0))
            {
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
        order_block(b, lines, &rects);
    }
    let bounds: Vec<(Rect, bool)> = blocks
        .iter()
        .map(|b| {
            (
                b.iter()
                    .map(|&i| rects[i])
                    .reduce(|a, r| a.union(&r))
                    .unwrap(),
                lines[b[0]].vertical,
            )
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
            let mut l = taken[li].take().unwrap();
            l.block = Some(k as i32);
            lines.push(l);
        }
    }
}

fn order_block(block: &mut Vec<usize>, lines: &[Line], rects: &[Rect]) {
    let vertical = lines[block[0]].vertical;
    let rs: Vec<Rect> = block.iter().map(|&i| rects[i]).collect();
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
        if !out.is_empty() && overlap >= 0.5 * size.min(band_size) {
            out.last_mut().unwrap().push(i);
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
}
