//! PP-OCRv6_manga v0.3's optional character n-gram LM (`lm/manga_lm3.npz`)
//! with CTC prefix beam search, ported from the model's `ctc_lm.py` with
//! its defaults (alpha 0.35, beta 2.0, beam 10, 8 candidates per frame,
//! veto "1mrs"; gate, lock, adapt and LODR off). It only runs on lines
//! with kana, and a veto keeps the greedy reading for edits to marks,
//! repeated characters, small kana and punctuation.
//!
//! Unlike the reference, each character keeps the frame it was first
//! emitted at, so glyph boxes still line up after a rescoring.

use anyhow::{Context, Result, bail};
use ndarray::ArrayView2;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

const ALPHA: f64 = 0.35;
const BETA: f64 = 2.0;
const BEAM: usize = 10;
const CAND: usize = 8;
const TOP: usize = 12;
const NEG: f64 = -1e30;
const BOS: char = '\u{2}';
const EOS: char = '\u{3}';
/// Longest history the packed keys allow (5 chars × 12 bits).
const MAX_HIST: usize = 4;

type Hist = [Option<u16>; MAX_HIST];

/// n-gram probabilities (`gk`/`gv`) or backoff weights (`ck`/`cv`), keys
/// sorted for binary search.
struct Table {
    keys: Vec<u64>,
    vals: Vec<f32>,
}

impl Table {
    fn new(keys: Vec<u64>, logs: Vec<f32>) -> Result<Self> {
        if keys.len() != logs.len() {
            bail!("LM table: {} keys, {} values", keys.len(), logs.len());
        }
        let mut kv: Vec<(u64, f32)> = keys
            .into_iter()
            .zip(logs.into_iter().map(f32::exp))
            .collect();
        kv.sort_unstable_by_key(|p| p.0);
        Ok(Self {
            keys: kv.iter().map(|p| p.0).collect(),
            vals: kv.iter().map(|p| p.1).collect(),
        })
    }

    fn get(&self, key: u64) -> Option<f64> {
        self.keys
            .binary_search(&key)
            .ok()
            .map(|i| f64::from(self.vals[i]))
    }
}

pub(crate) struct CtcLm {
    /// n-gram order.
    n: usize,
    v: f64,
    ids: HashMap<char, u16>,
    a: Table,
    b: Table,
    /// Each recognizer class, folded (NFKC, dashes/tildes/dots unified, no
    /// spaces) as LM ids; `None` for characters the LM doesn't know.
    fv: Vec<Vec<Option<u16>>>,
    /// The recognizer's own strings, for the output and the veto.
    vocab: Vec<Vec<char>>,
}

impl CtcLm {
    pub(crate) fn load(path: &Path, vocab: &[String]) -> Result<Self> {
        let file =
            std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut zip =
            zip::ZipArchive::new(file).with_context(|| format!("reading {}", path.display()))?;
        let mut arr = |name: &str| -> Result<Npy> {
            let mut f = zip
                .by_name(&format!("{name}.npy"))
                .with_context(|| format!("{name}.npy missing from {}", path.display()))?;
            let mut buf = Vec::new();
            f.read_to_end(&mut buf)?;
            Npy::parse(&buf).with_context(|| format!("{name}.npy"))
        };
        let chars = arr("chars")?.chars()?;
        let n = arr("N")?.i64s()?.first().copied().context("N is empty")? as usize;
        let v = arr("V")?.i64s()?.first().copied().context("V is empty")? as f64;
        if !(1..=MAX_HIST + 1).contains(&n) || chars.len() >= 4095 || v <= 0.0 {
            bail!("unsupported LM (N = {n}, {} chars)", chars.len());
        }
        let a = Table::new(arr("gk")?.u64s()?, arr("gv")?.f16s()?)?;
        let b = Table::new(arr("ck")?.u64s()?, arr("cv")?.f16s()?)?;
        let ids: HashMap<char, u16> = chars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u16 + 1))
            .collect();
        let fv = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| {
                if i == 0 {
                    return Vec::new();
                }
                fold(s).chars().map(|c| ids.get(&c).copied()).collect()
            })
            .collect();
        Ok(Self {
            n,
            v,
            ids,
            a,
            b,
            fv,
            vocab: vocab.iter().map(|s| s.chars().collect()).collect(),
        })
    }

    fn start(&self) -> Hist {
        let mut h = [None; MAX_HIST];
        let bos = self.ids.get(&BOS).copied();
        for slot in h.iter_mut().take(self.n - 1) {
            *slot = bos;
        }
        h
    }

    /// ln P(w | h), interpolated backoff as in `_lp_compact`.
    fn lp(&self, h: &Hist, w: Option<u16>) -> f64 {
        let hl = self.n - 1;
        let mut p = 1.0 / self.v;
        for order in 1..=self.n {
            let ctx = &h[hl + 1 - order..hl];
            let Some(b) = key(ctx.iter().copied()).and_then(|k| self.b.get(k)) else {
                continue;
            };
            let a = key(ctx.iter().copied().chain([w]))
                .and_then(|k| self.a.get(k))
                .unwrap_or(0.0);
            p = a + b * p;
        }
        p.max(1e-12).ln()
    }

    fn lm_seq(&self, mut h: Hist, s: &[Option<u16>]) -> (f64, Hist) {
        let hl = self.n - 1;
        let mut lp = 0.0;
        for &c in s {
            lp += self.lp(&h, c);
            if hl > 0 {
                h.copy_within(1..hl, 0);
                h[hl - 1] = c;
            }
        }
        (lp, h)
    }

    /// Rescores one line. `probs`: [T, classes] probabilities; `greedy`:
    /// the greedy reading as (class, first frame). Returns the new reading
    /// as (character, frame) when it differs.
    pub(crate) fn rescore(
        &self,
        probs: &ArrayView2<f32>,
        greedy: &[(usize, usize)],
    ) -> Option<Vec<(char, usize)>> {
        let g: Vec<(char, usize)> = greedy
            .iter()
            .flat_map(|&(i, t)| {
                self.vocab
                    .get(i)
                    .into_iter()
                    .flatten()
                    .map(move |&c| (c, t))
            })
            .collect();
        if !g.iter().any(|&(c, _)| is_kana(c)) || probs.shape()[1] != self.vocab.len() {
            return None;
        }
        let best = self.beam_search(probs);
        let p: Vec<(char, usize)> = best
            .iter()
            .flat_map(|&(i, t)| self.vocab[i].iter().map(move |&c| (c, t)))
            .collect();
        let out = veto(&g, &p);
        let same = out.len() == g.len() && out.iter().zip(&g).all(|(x, y)| x.0 == y.0);
        (!same).then_some(out)
    }

    fn beam_search(&self, probs: &ArrayView2<f32>) -> Vec<(usize, usize)> {
        #[derive(Clone)]
        struct Beam {
            pb: f64,
            pnb: f64,
            lm: f64,
            h: Hist,
            /// First frame of each prefix character.
            frames: Vec<usize>,
        }
        let mut beams: Vec<(Vec<usize>, Beam)> = vec![(
            Vec::new(),
            Beam {
                pb: 0.0,
                pnb: NEG,
                lm: 0.0,
                h: self.start(),
                frames: Vec::new(),
            },
        )];
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(TOP + 1);
        for (t, row) in probs.outer_iter().enumerate() {
            top.clear();
            for (c, &p) in row.iter().enumerate() {
                if top.len() == TOP && p <= top[TOP - 1].1 {
                    continue;
                }
                let at = top.partition_point(|x| x.1 >= p);
                top.insert(at, (c, p));
                top.truncate(TOP);
            }
            let lps: Vec<(usize, f64)> = top
                .iter()
                .map(|&(c, p)| (c, (f64::from(p) + 1e-12).ln()))
                .collect();
            let cand: Vec<(usize, f64)> = lps
                .iter()
                .take(CAND)
                .copied()
                .filter(|&(_, l)| l > -9.0)
                .collect();
            let pblank = lps.iter().find(|x| x.0 == 0).map_or(-20.0, |x| x.1);
            // In insertion order, like the reference's dict, so equal
            // scores keep its order after the (stable) sort.
            let mut next: Vec<(Vec<usize>, Beam)> = Vec::new();
            let mut index: HashMap<Vec<usize>, usize> = HashMap::new();
            // Merges into `key`'s entry, or makes one (prefix and beam
            // only built for new entries).
            let mut add = |key: &[usize], pb: f64, pnb: f64, make: &dyn Fn() -> Beam| {
                if let Some(&at) = index.get(key) {
                    let x = &mut next[at].1;
                    x.pb = lae(x.pb, pb);
                    x.pnb = lae(x.pnb, pnb);
                } else {
                    let mut b = make();
                    b.pb = pb;
                    b.pnb = pnb;
                    index.insert(key.to_vec(), next.len());
                    next.push((key.to_vec(), b));
                }
            };
            let mut p2: Vec<usize> = Vec::new();
            for (pref, beam) in &beams {
                let tot = lae(beam.pb, beam.pnb);
                add(pref, tot + pblank, NEG, &|| beam.clone());
                let last = pref.last().copied();
                p2.clear();
                p2.extend_from_slice(pref);
                p2.push(0);
                for &(i, l) in &cand {
                    if i == 0 {
                        continue;
                    }
                    if let Some(slot) = p2.last_mut() {
                        *slot = i;
                    }
                    let make = || {
                        let (dl, h2) = self.lm_seq(beam.h, &self.fv[i]);
                        let mut frames = beam.frames.clone();
                        frames.push(t);
                        Beam {
                            pb: NEG,
                            pnb: NEG,
                            lm: beam.lm + dl,
                            h: h2,
                            frames,
                        }
                    };
                    if Some(i) == last {
                        add(pref, NEG, beam.pnb + l, &|| beam.clone());
                        if beam.pb > NEG / 2.0 {
                            add(&p2, NEG, beam.pb + l, &make);
                        }
                    } else {
                        add(&p2, NEG, tot + l, &make);
                    }
                }
            }
            // Scores computed once, not in every comparison.
            let mut scored: Vec<(f64, (Vec<usize>, Beam))> = next
                .into_iter()
                .map(|(pref, b)| {
                    let s = lae(b.pb, b.pnb) + ALPHA * b.lm + BETA * pref.len() as f64;
                    (s, (pref, b))
                })
                .collect();
            scored.sort_by(|x, y| y.0.total_cmp(&x.0));
            scored.truncate(BEAM);
            beams = scored.into_iter().map(|x| x.1).collect();
        }
        let eos = self.ids.get(&EOS).copied();
        // The first of equal scores, as Python's max().
        let mut best: Option<(f64, &(Vec<usize>, Beam))> = None;
        for x in &beams {
            let b = &x.1;
            let s =
                lae(b.pb, b.pnb) + ALPHA * (b.lm + self.lp(&b.h, eos)) + BETA * x.0.len() as f64;
            if best.is_none_or(|(bs, _)| s > bs) {
                best = Some((s, x));
            }
        }
        best.map_or_default(|(_, (pref, b))| {
            pref.iter().copied().zip(b.frames.iter().copied()).collect()
        })
    }
}

/// Packs a context (+ word) the way the npz keys are: length in the top
/// 4 bits, 12 bits per character id, first character lowest.
fn key(chars: impl Iterator<Item = Option<u16>>) -> Option<u64> {
    let mut k = 0u64;
    let mut n = 0u64;
    for c in chars {
        k |= u64::from(c?) << (12 * n);
        n += 1;
    }
    Some(k | (n << 60))
}

fn lae(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

fn is_kana(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c) || ('\u{30a1}'..='\u{30fa}').contains(&c)
}

fn fold(t: &str) -> String {
    let mut out = String::new();
    for c in t.nfkc().filter(|c| !c.is_whitespace()) {
        let n: String = std::iter::once(c).nfkc().collect();
        let mut it = n.chars();
        match (it.next(), it.next()) {
            (Some(c), None) => out.push(match c {
                'ー' | '―' | '─' | '—' | '–' | '‐' | '-' => 'ー',
                '~' | '〜' | '～' => '〜',
                '・' | '…' | '‥' | '.' => '・',
                c => c,
            }),
            _ => out.push_str(&n),
        }
    }
    out
}

fn is_prot(c: char) -> bool {
    ('!'..='~').contains(&c) || "ー〜~♡♥❤…・.,!?！？、。「」『』()（）-―".contains(c)
}

fn is_mark(c: char) -> bool {
    "♡♥❤♪♫☆★〜～".contains(c)
}

fn small_pair(x: char, y: char) -> bool {
    const SMALL: &str = "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ";
    const BIG: &str = "あいうえおつやゆよわアイウエオツヤユヨワ";
    SMALL
        .chars()
        .zip(BIG.chars())
        .any(|(s, b)| (x, y) == (s, b) || (x, y) == (b, s))
}

fn is_roman_or_ascii(c: char) -> bool {
    c.is_ascii_alphanumeric() || ('\u{2160}'..='\u{217F}').contains(&c)
}

fn is_protected_ascii_span(gc: &[char], i1: usize, i2: usize) -> bool {
    let gs = &gc[i1..i2];
    if gs.is_empty() || !gs.iter().all(|&c| is_roman_or_ascii(c)) {
        return false;
    }
    if gs.len() >= 2 {
        return true;
    }
    let ch = gs[0];
    if ('\u{2160}'..='\u{217F}').contains(&ch) {
        return true;
    }
    let at_edge = i1 == 0 || i2 == gc.len();
    let near_ascii = (i1 > 0 && gc[i1 - 1].is_ascii()) || (i2 < gc.len() && gc[i2].is_ascii());
    if at_edge || near_ascii {
        return true;
    }
    !matches!(ch, 'I' | 'l' | '1' | 'O' | '0')
}

/// Keeps the greedy reading where the LM only touched marks, repeated
/// characters, small kana, ASCII/Roman numerals, or punctuation.
fn veto(g: &[(char, usize)], p: &[(char, usize)]) -> Vec<(char, usize)> {
    let gc: Vec<char> = g.iter().map(|x| x.0).collect();
    let pc: Vec<char> = p.iter().map(|x| x.0).collect();
    let mut out = Vec::new();
    for (op, i1, i2, j1, j2) in opcodes(&gc, &pc) {
        let (gs, ps) = (&gc[i1..i2], &pc[j1..j2]);
        let both = || gs.iter().chain(ps);
        let keep_greedy = match op {
            Op::Equal => false,
            _ if both().any(|&c| is_mark(c)) => true,
            _ if is_protected_ascii_span(&gc, i1, i2) => true,
            _ if {
                let first = both().next();
                first.is_some_and(|f| both().all(|&c| c == *f))
            } =>
            {
                true
            }
            _ if gs.len() == ps.len()
                && gs.iter().zip(ps).all(|(&x, &y)| x == y || small_pair(x, y)) =>
            {
                true
            }
            _ => both().all(|&c| is_prot(c)),
        };
        if keep_greedy {
            out.extend_from_slice(&g[i1..i2]);
        } else {
            out.extend_from_slice(&p[j1..j2]);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Equal,
    Replace,
    Delete,
    Insert,
}

/// difflib.SequenceMatcher(None, a, b, `autojunk=False).get_opcodes()`.
fn opcodes(a: &[char], b: &[char]) -> Vec<(Op, usize, usize, usize, usize)> {
    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (j, &c) in b.iter().enumerate() {
        b2j.entry(c).or_default().push(j);
    }
    let longest = |alo: usize, ahi: usize, blo: usize, bhi: usize| {
        let (mut bi, mut bj, mut bs) = (alo, blo, 0usize);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for (i, c) in a.iter().enumerate().take(ahi).skip(alo) {
            let mut new = HashMap::new();
            for &j in b2j.get(c).map_or(&[][..], Vec::as_slice) {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let k = j
                    .checked_sub(1)
                    .and_then(|p| j2len.get(&p))
                    .copied()
                    .unwrap_or(0)
                    + 1;
                new.insert(j, k);
                if k > bs {
                    (bi, bj, bs) = (i + 1 - k, j + 1 - k, k);
                }
            }
            j2len = new;
        }
        (bi, bj, bs)
    };
    let mut queue = vec![(0, a.len(), 0, b.len())];
    let mut blocks = Vec::new();
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = longest(alo, ahi, blo, bhi);
        if k > 0 {
            blocks.push((i, j, k));
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    blocks.sort_unstable();
    let mut merged: Vec<(usize, usize, usize)> = Vec::new();
    for (i, j, k) in blocks {
        match merged.last_mut() {
            Some(m) if m.0 + m.2 == i && m.1 + m.2 == j => m.2 += k,
            _ => merged.push((i, j, k)),
        }
    }
    merged.push((a.len(), b.len(), 0));
    let (mut i, mut j) = (0, 0);
    let mut ops = Vec::new();
    for (ai, bj, size) in merged {
        let op = match (i < ai, j < bj) {
            (true, true) => Some(Op::Replace),
            (true, false) => Some(Op::Delete),
            (false, true) => Some(Op::Insert),
            _ => None,
        };
        if let Some(op) = op {
            ops.push((op, i, ai, j, bj));
        }
        (i, j) = (ai + size, bj + size);
        if size > 0 {
            ops.push((Op::Equal, ai, i, bj, j));
        }
    }
    ops
}

/// Just enough of the .npy format for the LM's arrays.
struct Npy {
    descr: String,
    data: Vec<u8>,
}

impl Npy {
    fn parse(buf: &[u8]) -> Result<Self> {
        if buf.len() < 10 || &buf[..6] != b"\x93NUMPY" {
            bail!("not an .npy file");
        }
        let (hlen, start) = match buf[6] {
            1 => (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10),
            2 | 3 if buf.len() >= 12 => (
                u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize,
                12,
            ),
            v => bail!(".npy version {v}"),
        };
        let header = std::str::from_utf8(buf.get(start..start + hlen).context("short .npy")?)?;
        if header.contains("'fortran_order': True") {
            bail!("Fortran-order .npy");
        }
        let descr = header
            .split("'descr':")
            .nth(1)
            .and_then(|s| s.split('\'').nth(1))
            .context(".npy header without descr")?
            .to_string();
        Ok(Self {
            descr,
            data: buf[start + hlen..].to_vec(),
        })
    }

    fn words<const N: usize>(&self, want: &[&str]) -> Result<impl Iterator<Item = [u8; N]> + '_> {
        if !want.contains(&self.descr.as_str()) {
            bail!("dtype {} (expected {})", self.descr, want.join(" or "));
        }
        Ok(self.data.as_chunks::<N>().0.iter().copied())
    }

    fn chars(&self) -> Result<Vec<char>> {
        self.words::<4>(&["<U1"])?
            .map(|w| char::from_u32(u32::from_le_bytes(w)).context("bad character in LM"))
            .collect()
    }

    fn u64s(&self) -> Result<Vec<u64>> {
        Ok(self.words::<8>(&["<u8"])?.map(u64::from_le_bytes).collect())
    }

    fn i64s(&self) -> Result<Vec<i64>> {
        Ok(self.words::<8>(&["<i8"])?.map(i64::from_le_bytes).collect())
    }

    fn f16s(&self) -> Result<Vec<f32>> {
        Ok(self
            .words::<2>(&["<f2"])?
            .map(|w| half::f16::from_le_bytes(w).to_f32())
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ops(a: &str, b: &str) -> Vec<(Op, usize, usize, usize, usize)> {
        let a: Vec<char> = a.chars().collect();
        let b: Vec<char> = b.chars().collect();
        opcodes(&a, &b)
    }

    #[test]
    fn opcodes_match_difflib() {
        // difflib.SequenceMatcher(None, "qabxcd", "abycdf", autojunk=False).get_opcodes()
        assert_eq!(
            ops("qabxcd", "abycdf"),
            vec![
                (Op::Delete, 0, 1, 0, 0),
                (Op::Equal, 1, 3, 0, 2),
                (Op::Replace, 3, 4, 2, 3),
                (Op::Equal, 4, 6, 3, 5),
                (Op::Insert, 6, 6, 5, 6),
            ]
        );
        assert_eq!(ops("", ""), vec![]);
        assert_eq!(ops("ab", ""), vec![(Op::Delete, 0, 2, 0, 0)]);
    }

    #[test]
    fn veto_keeps_greedy_for_small_kana_and_marks() {
        let s = |t: &str| t.chars().map(|c| (c, 0)).collect::<Vec<_>>();
        let txt = |v: Vec<(char, usize)>| v.into_iter().map(|x| x.0).collect::<String>();
        assert_eq!(txt(veto(&s("ちょっと"), &s("ちよっと"))), "ちょっと");
        assert_eq!(txt(veto(&s("すき♡"), &s("すき"))), "すき♡");
        assert_eq!(txt(veto(&s("ああ"), &s("あああ"))), "ああ");
        assert_eq!(txt(veto(&s("ねえ!"), &s("ねえ?"))), "ねえ!");
        assert_eq!(txt(veto(&s("はなち"), &s("はなし"))), "はなし");
    }

    /// Against the reference `ctc_lm.py`: `PPOCR_HF` is a folder with
    /// `ppocrv6_dict.txt` and `lm/manga_lm3.npz`, `PPOCR_LM_CASES` one with
    /// cases.json and <n>.f32 probability dumps.
    #[test]
    #[ignore = "needs PPOCR_HF and the reference dumps"]
    #[allow(clippy::print_stderr, reason = "lists the cases that differ")]
    fn parity_with_reference() {
        let hf = std::path::PathBuf::from(std::env::var("PPOCR_HF").unwrap());
        let dir = std::path::PathBuf::from(std::env::var("PPOCR_LM_CASES").unwrap());
        let dict = std::fs::read_to_string(hf.join("ppocrv6_dict.txt")).unwrap();
        let mut vocab = vec![String::new()];
        vocab.extend(dict.lines().map(|l| l.trim_end_matches('\r').to_string()));
        vocab.push(" ".into());
        let lm = CtcLm::load(&hf.join("lm/manga_lm3.npz"), &vocab).unwrap();
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap())
                .unwrap();
        let mut bad = 0;
        for (n, c) in cases.iter().enumerate() {
            let t = c["t"].as_u64().unwrap() as usize;
            let raw = std::fs::read(dir.join(format!("{n}.f32"))).unwrap();
            let p: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let probs = ndarray::ArrayView2::from_shape((t, vocab.len()), &p).unwrap();
            let g: Vec<(usize, usize)> = c["greedy"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| {
                    (
                        x[0].as_u64().unwrap() as usize,
                        x[1].as_u64().unwrap() as usize,
                    )
                })
                .collect();
            let got: String = match lm.rescore(&probs, &g) {
                Some(v) => v.into_iter().map(|x| x.0).collect(),
                None => c["greedy_text"].as_str().unwrap().to_string(),
            };
            if got != c["ref"].as_str().unwrap() {
                bad += 1;
                eprintln!("{n}: got {got:?}, reference {:?}", c["ref"]);
            }
        }
        assert_eq!(bad, 0, "{bad} of {} differ", cases.len());
    }

    #[test]
    fn fold_like_reference() {
        assert_eq!(fold("ア ～…"), "ア〜・・・");
        assert_eq!(fold("ｶ"), "カ");
    }
}
