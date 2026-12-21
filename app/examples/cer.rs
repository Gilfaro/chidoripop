//! Character error rate of engines against hand-checked transcripts:
//! `cargo run --release --example cer -- <gt.json> <image root> [engine...]`.
//! An engine can also be `json:<file>`: another pipeline's output, mapping
//! each image to its lines.
//! gt.json maps an image path (relative to the root) to its lines. Each
//! line is matched against its best substring of the OCR text (whitespace
//! removed), so reading order and extra UI text don't count as errors;
//! `extra` is how many OCR characters no line matched.
//! Variants: `vocr-textspot`, `vocr-ppv` / `vocr-mv` (PP-OCR's / meiki's
//! recognizer for vertical lines) and combinations (`vocr-textspot-mv`);
//! `meiki-ppocr` (meiki's detector, PP-OCR's recognizer), `meiki-mida`,
//! `vocr-mida` (rtr46/mida's detector) and `meiki-mida-ppocr`;
//! `CER_MIDA=<file>` picks another mida model in the meiki folder.
#![allow(clippy::print_stdout, reason = "a command-line tool")]
use anyhow::Context;
use chidoripop::config::{Config, EngineKind};
use chidoripop_core::BgraImage;
use std::collections::BTreeMap;

/// Edits to turn `a` into the closest substring of `b`, and that substring's length.
fn sub_lev(a: &[char], b: &[char]) -> (usize, usize) {
    // Row j: best cost of matching a[..i] ending at b[..j], with its start.
    let mut prev: Vec<(usize, usize)> = (0..=b.len()).map(|j| (0, j)).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![(i + 1, 0); b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            let sub = (prev[j].0 + usize::from(ca != cb), prev[j].1);
            let del = (prev[j + 1].0 + 1, prev[j + 1].1);
            let ins = (cur[j].0 + 1, cur[j].1);
            // The first of the cheapest, as `min_by_key` picks.
            cur[j + 1] = [del, ins]
                .into_iter()
                .fold(sub, |best, x| if x.0 < best.0 { x } else { best });
        }
        prev = cur;
    }
    // `prev` holds b.len() + 1 >= 1 entries.
    let (j, &(cost, start)) = prev
        .iter()
        .enumerate()
        .min_by_key(|(_, x)| x.0)
        .unwrap_or((0, &(a.len(), 0)));
    (cost, j - start)
}

/// Whitespace dropped, ellipsis runs (…, ･･･, ・・・, ...) as one …, and
/// dash runs (――, ——, ーー, ––) as ――: games draw these as joined glyphs
/// that engines split differently.
fn norm(s: &str) -> Vec<char> {
    const DOTS: &str = "…‥･・.·";
    const DASHES: &str = "―—─－–ー-";
    let cs: Vec<char> = s.chars().filter(|c| !c.is_whitespace()).collect();
    let mut out = Vec::with_capacity(cs.len());
    let mut i = 0;
    while i < cs.len() {
        let run = |set: &str| cs[i..].iter().take_while(|c| set.contains(**c)).count();
        let (d, h) = (run(DOTS), run(DASHES));
        if d >= 2 || (d == 1 && matches!(cs[i], '…' | '･' | '·')) {
            out.push('…');
            i += d;
        } else if h >= 2 {
            out.extend(['―', '―']);
            i += h;
        } else {
            out.push(cs[i]);
            i += 1;
        }
    }
    out.into_iter()
        .map(|c| match c {
            // Half-width ASCII punctuation the engines emit for full-width.
            '!' => '！',
            '?' => '？',
            ',' => '，',
            ':' => '：',
            '(' => '（',
            ')' => '）',
            _ => c,
        })
        .collect()
}

type Source = Box<dyn FnMut(&str) -> anyhow::Result<String>>;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: cer <gt.json> <image root> [engine...]";
    let gt_path = args.next().context(usage)?;
    let root = std::path::PathBuf::from(args.next().context(usage)?);
    let names: Vec<String> = args.collect();
    let gt: BTreeMap<String, Vec<String>> =
        serde_json::from_str(&std::fs::read_to_string(&gt_path)?)?;
    let verbose = std::env::var_os("CER_VERBOSE").is_some();
    let mut cfg = Config::load(&chidoripop::config::default_path()).unwrap_or_default();
    if let Ok(m) = std::env::var("CER_MIDA") {
        cfg.meiki.mida_model = m;
    }
    for name in names {
        let mut source: Source = if let Some(path) = name.strip_prefix("json:") {
            let out: BTreeMap<String, Vec<String>> =
                serde_json::from_str(&std::fs::read_to_string(path)?)?;
            Box::new(move |rel| Ok(out.get(rel).map_or_default(|l| l.concat())))
        } else {
            let mut cfg = cfg.clone();
            let kind: EngineKind = match name.as_str() {
                n if n.starts_with("meiki-") => {
                    for opt in n["meiki-".len()..].split('-') {
                        match opt {
                            "ppocr" => {
                                cfg.meiki.recognizer = chidoripop_ocr_onnx::MeikiRecognizer::Ppocr;
                            }
                            "mida" => cfg.meiki.detector = chidoripop_ocr_onnx::MeikiDetector::Mida,
                            o => anyhow::bail!("meiki option {o:?}: ppocr, mida"),
                        }
                    }
                    EngineKind::Meiki
                }
                n if n.starts_with("vocr-") => {
                    use chidoripop_ocr_onnx::{VocrDetector, VocrVertical};
                    for opt in n["vocr-".len()..].split('-') {
                        match opt {
                            "textspot" => cfg.vocr.detector = VocrDetector::Textspot,
                            "mida" => cfg.vocr.detector = VocrDetector::Mida,
                            "ppv" => cfg.vocr.vertical = VocrVertical::Ppocr,
                            "mv" => cfg.vocr.vertical = VocrVertical::Meiki,
                            o => anyhow::bail!("vocr option {o:?}: textspot, mida, ppv, mv"),
                        }
                    }
                    EngineKind::Vocr
                }
                n => n.parse()?,
            };
            let mut engine = chidoripop::engines::create(kind, &cfg)?;
            let root = root.clone();
            Box::new(move |rel| {
                let img = BgraImage::load(root.join(rel))?;
                let (res, _) = chidoripop::engines::run(engine.as_mut(), &img, &cfg)?;
                Ok(res.lines.iter().map(|l| l.text.as_str()).collect())
            })
        };
        let (mut errs, mut total, mut ms, mut extra) = (0usize, 0usize, 0u128, 0usize);
        let mut per = Vec::new();
        for (rel, lines) in &gt {
            let t = std::time::Instant::now();
            let got_s = source(rel)?;
            ms += t.elapsed().as_millis();
            let got = norm(&got_s);
            let (mut e, mut n, mut used) = (0, 0, 0);
            for line in lines {
                let want = norm(line);
                let (c, len) = sub_lev(&want, &got);
                if verbose && c > 0 {
                    println!(
                        "  {rel}: {c}/{} {}",
                        want.len(),
                        want.iter().collect::<String>()
                    );
                }
                e += c;
                n += want.len();
                used += len;
            }
            if verbose {
                println!("  {rel} got: {}", got.iter().collect::<String>());
            }
            errs += e;
            total += n;
            extra += got.len().saturating_sub(used);
            per.push(format!("{e}/{n}"));
        }
        println!(
            "{:<8} CER {:>6.2}%  ({errs}/{total})  extra {extra:>4}  {:>4} ms/image  [{}]",
            name.rsplit(['/', '\\']).next().unwrap_or(&name),
            100.0 * errs as f64 / total.max(1) as f64,
            ms / gt.len().max(1) as u128,
            per.join(" ")
        );
    }
    Ok(())
}
