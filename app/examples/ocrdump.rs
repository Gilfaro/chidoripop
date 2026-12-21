//! Prints raw engine lines (before layout) and the final ones for an image:
//! `cargo run --release --example ocrdump -- <png> [engine]`.
#![allow(clippy::print_stdout, reason = "a command-line tool")]
use anyhow::Context;
use chidoripop::config::Config;
use chidoripop_core::BgraImage;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().context("usage: ocrdump <png> [engine]")?;
    let mut cfg = Config::load(&chidoripop::config::default_path()).unwrap_or_default();
    if let Some(e) = args.next() {
        cfg.general.engine = e.parse().map_err(|_| anyhow::anyhow!("engine"))?;
    }
    let img = BgraImage::load(&path)?;
    let mut engine = chidoripop::engines::create(cfg.general.engine, &cfg)?;
    let (work, scale) = img.fit_within(cfg.ocr.max_side)?;
    let mut raw = engine.recognize(&work)?;
    #[allow(clippy::float_cmp, reason = "exactly 1.0 when nothing scales")]
    if scale != 1.0 {
        raw.scale(scale, scale);
    }
    for l in &raw.lines {
        let b = l.quad.bounds();
        println!(
            "RAW {:>5.0} {:>5.0} {:>4.0}x{:<4.0} v={} {}",
            b.x, b.y, b.w, b.h, l.vertical, l.text
        );
    }
    let (res, _) = chidoripop::engines::run(engine.as_mut(), &img, &cfg)?;
    for l in &res.lines {
        let b = l.quad.bounds();
        println!(
            "FIN {:>5.0} {:>5.0} {:>4.0}x{:<4.0} v={} {}",
            b.x, b.y, b.w, b.h, l.vertical, l.text
        );
    }
    Ok(())
}
