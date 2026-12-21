//! Times change polling of a screen rect via Desktop Duplication:
//! cargo run --release -p chidoripop-capture --example pollbench -- x y w h
#![allow(clippy::print_stdout, reason = "a command-line tool")]
use anyhow::{Context, Result};
use chidoripop_capture::{DirtyWatcher, ScreenRect};
use std::time::{Duration, Instant};

fn cpu() -> f64 {
    use std::mem::zeroed;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(h: isize, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
    }
    unsafe {
        let (mut c, mut e, mut k, mut u): (u64, u64, u64, u64) =
            (zeroed(), zeroed(), zeroed(), zeroed());
        GetProcessTimes(
            GetCurrentProcess(),
            &raw mut c,
            &raw mut e,
            &raw mut k,
            &raw mut u,
        );
        (k + u) as f64 / 1e4 // ms
    }
}

fn main() -> Result<()> {
    let a: Vec<i32> = std::env::args()
        .skip(1)
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let [x, y, rw, rh] = a[..] else {
        anyhow::bail!("usage: pollbench x y w h");
    };
    let r = ScreenRect::new(x, y, rw, rh);
    let mut w = DirtyWatcher::new().context("no DXGI")?;
    w.dirty(r);
    let (mut td, mut tr, mut n, mut nd) = (0.0, 0.0, 0, 0);
    let c0 = cpu();
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(10) {
        let t = Instant::now();
        let d = w.dirty(r).unwrap_or_default();
        td += t.elapsed().as_secs_f64() * 1000.0;
        if !d.is_empty() {
            if nd < 6 {
                println!("dirty {d:?}");
            }
            nd += 1;
            let t = Instant::now();
            let _ = w.read(&d);
            tr += t.elapsed().as_secs_f64() * 1000.0;
        }
        n += 1;
        std::thread::sleep(Duration::from_millis(250));
    }
    println!(
        "{n} polls, {nd} dirty: dirty() avg {:.2} ms, read() avg {:.2} ms, CPU {:.0} ms total",
        td / f64::from(n),
        tr / f64::from(nd.max(1)),
        cpu() - c0
    );
    Ok(())
}
