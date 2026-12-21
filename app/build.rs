//! Embeds the app icon, and on windows-gnu (where wry's `WebView2` loader is a
//! DLL import, not linked statically like on MSVC) puts WebView2Loader.dll
//! next to chidoripop.exe.
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../assets/chidoripop.rc");
    println!("cargo:rerun-if-changed=../assets/chidoripop.ico");
    embed_resource::compile("../assets/chidoripop.rc", embed_resource::NONE).manifest_optional()?;
    if std::env::var("CARGO_FEATURE_WEBVIEW").is_err()
        || std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("gnu")
    {
        return Ok(());
    }
    let arch = match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86_64") => "x64",
        Ok("aarch64") => "arm64",
        _ => "x86",
    };
    let out = std::env::var("OUT_DIR")?;
    // OUT_DIR = target/<profile>/build/chidoripop-<hash>/out
    let Some(build) = Path::new(&out).ancestors().nth(2) else {
        return Ok(());
    };
    let Some(profile) = build.parent() else {
        return Ok(());
    };
    let Ok(entries) = std::fs::read_dir(build) else {
        return Ok(());
    };
    let mut found = entries
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("webview2-com-sys-")
        })
        .map(|e| e.path().join("out").join(arch).join("WebView2Loader.dll"))
        .filter(|p| p.exists())
        .collect::<Vec<_>>();
    found.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
    if let Some(dll) = found.last() {
        let _ = std::fs::copy(dll, profile.join("WebView2Loader.dll"));
    } else {
        println!("cargo:warning=WebView2Loader.dll not found; copy it next to chidoripop.exe");
    }
    Ok(())
}
