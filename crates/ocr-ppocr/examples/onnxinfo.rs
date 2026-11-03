//! Prints an ONNX model's inputs/outputs: cargo run -p chidoripop-ocr-ppocr --example onnxinfo -- model.onnx...
use ort::session::Session;
fn main() {
    let env = ort::init_from("runtime/chidoripop_onnxruntime.dll")
        .unwrap()
        .with_name("info")
        .build()
        .unwrap();
    for p in std::env::args().skip(1) {
        let s = Session::builder(&env)
            .unwrap()
            .commit_from_file(&p)
            .unwrap();
        println!("{p}");
        for i in s.inputs() {
            println!("  in  {} {:?}", i.name(), i.dtype());
        }
        for o in s.outputs() {
            println!("  out {} {:?}", o.name(), o.dtype());
        }
    }
}
