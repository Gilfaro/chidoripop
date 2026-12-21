//! chidoripop-bench: run OCR engines on images, windows or screen regions and
//! print text + timings. Used to pick defaults for this machine.
//!
//!   chidoripop-bench fixtures/*.png
//!   chidoripop-bench --engine all --repeat 5 `fixtures/h_textbox.png`
//!   chidoripop-bench --engine ppocr --json `fixtures/v_columns.png`
//!   chidoripop-bench --window "notepad" --engine oneocr
//!   chidoripop-bench --screen 0,0,800,200
//!   chidoripop-bench --encode `fixtures/h_textbox.png`      (WebP/AVIF timings)
//!   chidoripop-bench --draw out/ fixtures/*.png            (glyph boxes drawn)
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool"
)]

use anyhow::{Context, Result, bail};
use chidoripop::config::{Config, EngineKind};
use chidoripop::engines;
use chidoripop_capture::ScreenRect;
use chidoripop_core::BgraImage;
use std::time::{Duration, Instant};

struct Args {
    engines: Vec<EngineKind>,
    repeat: usize,
    json: bool,
    encode: bool,
    max_side: Option<u32>,
    sources: Vec<Source>,
    config: Option<String>,
    set: Vec<(String, String)>,
    draw: Option<String>,
}

enum Source {
    File(String),
    Window(String),
    Screen(ScreenRect),
}

fn parse() -> Result<Args> {
    let mut a = Args {
        engines: vec![],
        repeat: 3,
        json: false,
        encode: false,
        max_side: None,
        sources: vec![],
        config: None,
        set: vec![],
        draw: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--engine" | "-e" => {
                let v = it.next().context("--engine needs a value")?;
                if v == "all" {
                    a.engines = vec![
                        EngineKind::OneOcr,
                        EngineKind::ScreenAi,
                        EngineKind::PpOcr,
                        EngineKind::Meiki,
                        EngineKind::Vocr,
                    ];
                } else {
                    for e in v.split(',') {
                        a.engines.push(e.parse()?);
                    }
                }
            }
            "--repeat" | "-n" => a.repeat = it.next().context("--repeat N")?.parse()?,
            "--json" => a.json = true,
            "--draw" => a.draw = Some(it.next().context("--draw DIR")?),
            "--encode" => a.encode = true,
            "--max-side" => a.max_side = Some(it.next().context("--max-side N")?.parse()?),
            "--config" => a.config = Some(it.next().context("--config PATH")?),
            "--set" => {
                // --set ppocr.det_limit=640
                let kv = it.next().context("--set key=value")?;
                let (k, v) = kv.split_once('=').context("--set key=value")?;
                a.set.push((k.to_string(), v.to_string()));
            }
            "--window" => a
                .sources
                .push(Source::Window(it.next().context("--window TITLE")?)),
            "--screen" => {
                let v: Vec<i32> = it
                    .next()
                    .context("--screen x,y,w,h")?
                    .split(',')
                    .map(|s| s.trim().parse())
                    .collect::<Result<_, _>>()?;
                if v.len() != 4 {
                    bail!("--screen x,y,w,h");
                }
                a.sources
                    .push(Source::Screen(ScreenRect::new(v[0], v[1], v[2], v[3])));
            }
            "-h" | "--help" => {
                println!(
                    "{}",
                    include_str!("main.rs")
                        .lines()
                        .take(10)
                        .collect::<Vec<_>>()
                        .join("\n")
                );
                std::process::exit(0);
            }
            f => a.sources.push(Source::File(f.to_string())),
        }
    }
    if a.engines.is_empty() {
        a.engines.push(EngineKind::OneOcr);
    }
    if a.sources.is_empty() {
        bail!("give image files, --window TITLE or --screen x,y,w,h (see --help)");
    }
    Ok(a)
}

/// Applies `section.key=value` overrides through a TOML round trip.
fn apply_overrides(cfg: Config, set: &[(String, String)]) -> Result<Config> {
    if set.is_empty() {
        return Ok(cfg);
    }
    let mut doc: toml::Value = toml::Value::try_from(&cfg)?;
    for (k, v) in set {
        let (section, key) = k.split_once('.').context("--set section.key=value")?;
        let value: toml::Value = toml::from_str::<toml::Table>(&format!("v = {v}"))
            .map_or_else(|_| toml::Value::String(v.clone()), |t| t["v"].clone());
        doc.get_mut(section)
            .and_then(|s| s.as_table_mut())
            .context("unknown section")?
            .insert(key.into(), value);
    }
    Ok(doc.try_into()?)
}

fn load_source(s: &Source) -> Result<(String, BgraImage)> {
    match s {
        Source::File(f) => Ok((f.clone(), BgraImage::load(f)?)),
        Source::Window(title) => {
            let w = chidoripop_capture::window::find(Some(title), None)
                .with_context(|| format!("no window matching {title:?}"))?;
            let t = Instant::now();
            let img = chidoripop_capture::gdi::capture_window(w.hwnd, w.client.w, w.client.h)
                .ok()
                .filter(|i| !i.is_blank())
                .map_or_else(
                    || chidoripop_capture::wgc::capture_window(w.hwnd, w.frame, w.client),
                    Ok,
                )?;
            eprintln!(
                "captured {:?} ({}) in {:.1} ms",
                w.title,
                w.exe,
                ms(t.elapsed())
            );
            Ok((format!("window:{}", w.title), img))
        }
        Source::Screen(r) => {
            let t = Instant::now();
            let img = chidoripop_capture::gdi::capture_screen(*r)?;
            eprintln!("captured screen {r:?} in {:.1} ms", ms(t.elapsed()));
            Ok((format!("screen:{:?}", r.to_array()), img))
        }
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(std::env::var("RUST_LOG").unwrap_or_else(|_| "warn".into()))
        .init();
    chidoripop_capture::set_dpi_aware();
    let args = parse()?;
    let mut cfg = match &args.config {
        Some(p) => Config::load(p.as_ref())?,
        None => Config::load(&chidoripop::config::default_path())?,
    };
    if let Some(m) = args.max_side {
        cfg.ocr.max_side = m;
    }
    let cfg = apply_overrides(cfg, &args.set)?;
    let images: Vec<(String, BgraImage)> = args
        .sources
        .iter()
        .map(load_source)
        .collect::<Result<_>>()?;

    if args.encode {
        for (name, img) in &images {
            for fmt in [
                chidoripop_anki::ImageFormat::Webp,
                chidoripop_anki::ImageFormat::Avif,
            ] {
                let t = Instant::now();
                let bytes = chidoripop_anki::encode(
                    img,
                    fmt,
                    cfg.anki.quality,
                    cfg.anki.max_width,
                    cfg.anki.max_height,
                    cfg.anki.avif_speed,
                )?;
                println!(
                    "{name}: {:?} {} bytes in {:.1} ms",
                    fmt,
                    bytes.len(),
                    ms(t.elapsed())
                );
            }
        }
    }

    for kind in &args.engines {
        let t = Instant::now();
        let mut engine = match engines::create(*kind, &cfg) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("{kind:?}: unavailable: {e:#}");
                continue;
            }
        };
        let load = ms(t.elapsed());
        if !args.json {
            println!("== {} (load {:.0} ms)", engine.name(), load);
        }
        for (name, img) in &images {
            let mut totals = Vec::new();
            let mut ocr = Vec::new();
            let mut last = None;
            for _ in 0..args.repeat.max(1) {
                let t = Instant::now();
                let (res, timings) = engines::run(engine.as_mut(), img, &cfg)?;
                totals.push(ms(t.elapsed()));
                ocr.push(ms(timings.ocr));
                last = Some((res, timings));
            }
            let Some((res, timings)) = last else {
                continue;
            };
            if let Some(dir) = &args.draw {
                let file = std::path::Path::new(dir).join(format!(
                    "{}_{}.png",
                    std::path::Path::new(name)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("capture")
                        .replace([':', ' '], "_"),
                    engine.name()
                ));
                std::fs::create_dir_all(dir)?;
                draw(img, &res).save_png(&file)?;
            }
            if args.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "engine": engine.name(), "source": name, "load_ms": load,
                        "first_ms": totals[0], "median_ms": median(totals.clone()),
                        "pre_ms": ms(timings.pre), "post_ms": ms(timings.post),
                        "result": res,
                    })
                );
            } else {
                println!(
                    "-- {name} [{}x{}]: first {:.0} ms, median {:.0} ms (ocr {:.0}, pre {:.1}, post {:.1})",
                    img.width,
                    img.height,
                    totals[0],
                    median(totals.clone()),
                    median(ocr),
                    ms(timings.pre),
                    ms(timings.post)
                );
                for l in &res.lines {
                    println!("   {} {}", if l.vertical { "|" } else { "-" }, l.text);
                }
            }
        }
    }
    Ok(())
}

/// Line boxes in green, glyph boxes alternating red/blue.
fn draw(img: &BgraImage, res: &chidoripop_core::OcrResult) -> BgraImage {
    let mut out = img.clone();
    let mut rect = |r: chidoripop_core::Rect, c: [u8; 3]| {
        let (x0, y0) = (r.x.round() as i64, r.y.round() as i64);
        let (x1, y1) = (r.right().round() as i64 - 1, r.bottom().round() as i64 - 1);
        let mut put = |x: i64, y: i64| {
            if x >= 0 && y >= 0 && (x as u32) < out.width && (y as u32) < out.height {
                let i = ((y as u32 * out.width + x as u32) * 4) as usize;
                out.data[i..i + 3].copy_from_slice(&c);
            }
        };
        for x in x0..=x1 {
            put(x, y0);
            put(x, y1);
        }
        for y in y0..=y1 {
            put(x0, y);
            put(x1, y);
        }
    };
    for l in &res.lines {
        rect(l.rect().inflate(2.0), [0, 200, 0]);
        for (i, g) in l.glyphs.iter().enumerate() {
            rect(g.rect, if i % 2 == 0 { [0, 0, 255] } else { [255, 0, 0] });
        }
    }
    out
}
