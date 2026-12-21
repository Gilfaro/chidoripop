//! Prints an ONNX model's inputs/outputs: cargo run -p chidoripop-ocr-onnx --example onnxinfo -- model.onnx...
#![allow(clippy::print_stdout, reason = "a command-line tool")]
use anyhow::{Result, anyhow};
use ort::session::Session;

fn main() -> Result<()> {
    let env = ort::init_from("runtime/chidoripop_onnxruntime.dll")
        .map_err(|e| anyhow!("{e}"))?
        .with_name("info")
        .build()
        .map_err(|e| anyhow!("{e}"))?;
    for p in std::env::args().skip(1) {
        let s = Session::builder(&env)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(&p)
            .map_err(|e| anyhow!("{e}"))?;
        println!("{p}");
        for i in s.inputs() {
            println!("  in  {} {:?}", i.name(), i.dtype());
        }
        for o in s.outputs() {
            println!("  out {} {:?}", o.name(), o.dtype());
        }
    }
    Ok(())
}
