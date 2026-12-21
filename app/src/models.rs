//! Which OCR engines have their files, and downloading the ONNX ones.
//!
//! `OneOCR` and Screen AI are Microsoft's and Google's own binaries: they are
//! never shipped or fetched here; owocr's instructions set them up.
//! PP-OCR (Apache-2.0), meiki (LGPL-3.0) and VOCR (GPL-3.0-or-later,
//! weights for non-commercial use) models, and ONNX Runtime (MIT),
//! are downloaded on request into %APPDATA%\popup, using the curl.exe and
//! tar.exe that come with Windows 10 and later. Sources are pinned (model
//! repo commits, the ONNX Runtime wheel from `PyPI`) and every file's SHA-256
//! is checked before it's kept.

use crate::config::{Config, EngineKind};
use anyhow::{Context, Result, bail};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// owocr's setup instructions for `OneOCR` and Screen AI.
pub const OWOCR_URL: &str = "https://github.com/AuroraWright/owocr";

const PPOCR_URL: &str = "https://huggingface.co/Kellenok/PP-OCRv6_manga/resolve/dc5deb951a8818bfa4d067e0f84a300dd824a5cc";
const MEIKI_DET_URL: &str = "https://huggingface.co/rtr46/meiki.text.detect.v0/resolve/a9cffa4f60cbf72ddb87edf19c6f98a01cd042e6";
const MEIKI_REC_URL: &str = "https://huggingface.co/rtr46/meiki.txt.recognition.v0/resolve/a28cf5874dc2438ebb1c86336be26bcec51e3375";
/// mida, the opt-in `detector = "mida"` of the meiki and VOCR engines
/// (experimental; its licence is not stated).
const MIDA_URL: &str =
    "https://huggingface.co/rtr46/mida/resolve/5b4f82070625df0ea1c3479d9b16380b78bb4535";
/// vita-vn-ocr's ONNX recognizers (a GitHub release; its assets are immutable).
const VOCR_URL: &str = "https://github.com/bee-san/vita-vn-ocr/releases/download/v0.5.1-onnx.2";
/// textspot-desktop, the opt-in `[vocr] detector = "textspot"`.
const TEXTSPOT_URL: &str =
    "https://github.com/bee-san/vita-vn-ocr/releases/download/v0.5.3-textspot-desktop.1";

/// ONNX Runtime 1.27.0's `WebGPU` build from `PyPI` (MIT): carries
/// `onnxruntime.dll`, `dxcompiler.dll`, `dxil.dll`, and
/// `onnxruntime_providers_shared.dll`. Runs on GPU (D3D12 via Dawn) and
/// on the CPU (`[ppocr] webgpu = false`). Replaces older CPU-only and
/// `DirectML` 1.24.4 builds automatically on startup.
const ORT_VERSION: &str = "1.27.0 (WebGPU)";
const ORT_WHEEL: &str = "https://files.pythonhosted.org/packages/df/28/016260c51c877ba5b3eba823b43107e894659e73e0ecf250eb07e801e3c2/onnxruntime_webgpu-1.27.0-cp312-cp312-win_amd64.whl";
const ORT_WHEEL_SHA256: &str = "7ef99275b13e8cb9584bd0db7a6f00ebf76095601eeccf7d34749b89ee991c19";

/// SHA-256 of the files at the pinned commits, by file name.
const HASHES: [(&str, &str); 12] = [
    (
        "mida_l_alpha_v0.0.3.onnx",
        "b3cb966fdc221891337a6c3f04b5a862f73f788ff38b1cec829918297c888738",
    ),
    (
        "textspot_desktop.onnx",
        "01fe745bf662c136711bafc759e36410a07a12e2c6242a25413b08ab28a1e993",
    ),
    (
        "manga_det_v0.3.onnx",
        "97c434ae8deaad83513fb132b605d5085a3af8ffac2cb15e2aa096815c206172",
    ),
    (
        "manga_rec_v0.3.onnx",
        "5288bd221a9a047c6b7d1ff56bb98de8c875fb613df98ebe8754946448bda540",
    ),
    // v0.3's (19,053 symbols). v0.2's had the same name, so a copy that
    // doesn't match is fetched again.
    (
        "ppocrv6_dict.txt",
        "4f0f8971ecb95e3a4d278985d6eaac154413e81fda0b4c941db17389580e9e9b",
    ),
    (
        "manga_lm3.npz",
        "2ebdc0a75861e0809a3940da3aa8fc049ff600d029ce4ec5594b518533e38580",
    ),
    (
        "meiki.text.detect.v0.1.960x544.onnx",
        "40b6a016667745cae7d3055929ae3b8b1e7716aac795f5904cd3c2c7c3b8404b",
    ),
    (
        "meiki.text.rec.v0.960x32.onnx",
        "3e96bc772fbee9717e536a6353032bb944c3382dd2f6960ef4890decda43b000",
    ),
    (
        "meiki.text.rec.v0.vertical.32x480.onnx",
        "2c2a83a23bc3b7e6c63962175f507ecc6c5e85cc174f17bdec37d9bbd0bf895a",
    ),
    (
        "VOCR6.2_L_fast.onnx",
        "3084fb3bd1332832c872009d869d267d5acd1bd69d26c80f742aa2f31a80c938",
    ),
    (
        "VOCR6.2_N_fast.onnx",
        "087d4ce2456c7ffd4e532e934421efd0691dd43e8c801ed8ca03f949c8827cc1",
    ),
    (
        "VOCR6.2_S_fast.onnx",
        "816bdfad4441d67fdcda23e4555fe585649384032a334687eb954bddcc4f1ab1",
    ),
];

fn known_hash(path: &str) -> Option<&'static str> {
    let name = path.rsplit('/').next()?;
    HASHES.iter().find(|(n, _)| *n == name).map(|(_, h)| *h)
}

/// Whether `kind` is compiled in and has everything it needs on disk.
pub fn available(kind: EngineKind, cfg: &Config) -> bool {
    let _ = cfg;
    match kind {
        #[cfg(feature = "oneocr")]
        EngineKind::OneOcr => {
            let dir = cfg
                .oneocr
                .dir
                .clone()
                .unwrap_or_else(chidoripop_ocr_oneocr::default_dir);
            ["oneocr.dll", "oneocr.onemodel", "onnxruntime.dll"]
                .iter()
                .all(|f| dir.join(f).is_file())
        }
        #[cfg(feature = "screenai")]
        EngineKind::ScreenAi => {
            let dir = cfg
                .screenai
                .dir
                .clone()
                .unwrap_or_else(chidoripop_ocr_screenai::default_dir);
            dir.join("chrome_screen_ai.dll").is_file()
        }
        #[cfg(feature = "onnx")]
        EngineKind::PpOcr => {
            chidoripop_ocr_onnx::runtime_present(&cfg.ppocr)
                && chidoripop_ocr_onnx::ppocr_models_present(&cfg.ppocr)
        }
        #[cfg(feature = "onnx")]
        EngineKind::Meiki => {
            chidoripop_ocr_onnx::runtime_present(&cfg.ppocr)
                && chidoripop_ocr_onnx::meiki_models_present(&cfg.meiki, &cfg.ppocr)
        }
        #[cfg(feature = "onnx")]
        EngineKind::Vocr => {
            chidoripop_ocr_onnx::runtime_present(&cfg.ppocr)
                && chidoripop_ocr_onnx::vocr_models_present(&cfg.vocr, &cfg.meiki, &cfg.ppocr)
        }
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Engines chidoripop can download itself.
pub fn downloadable(kind: EngineKind) -> bool {
    cfg!(feature = "onnx")
        && matches!(
            kind,
            EngineKind::PpOcr | EngineKind::Meiki | EngineKind::Vocr
        )
}

/// Rough download size for the menu text.
pub fn download_size(kind: EngineKind, cfg: &Config) -> &'static str {
    let ort = !runtime_ok(cfg);
    match (kind, ort) {
        // PP-OCR 23 MB, its LM 3.5; ONNX Runtime 25.
        (EngineKind::PpOcr, true) => ppocr_lm(cfg, "52 MB", "48 MB"),
        (EngineKind::PpOcr, false) => ppocr_lm(cfg, "27 MB", "23 MB"),
        // VOCR 2.6 MB, meiki's detector 14.5, the vertical recognizer
        // PP-OCR's (default) or meiki's 12.9.
        (EngineKind::Vocr, ort) => match (vocr_parts(cfg).2, ort) {
            (true, true) => ppocr_lm(cfg, "69 MB", "65 MB"),
            (true, false) => ppocr_lm(cfg, "44 MB", "40 MB"),
            (false, true) => "55 MB",
            (false, false) => "30 MB",
        },
        (_, true) => "71 MB",
        (_, false) => "46 MB",
    }
}

/// `with` when the PP-OCR LM is on (and downloaded), else `without`.
fn ppocr_lm(cfg: &Config, with: &'static str, without: &'static str) -> &'static str {
    #[cfg(feature = "onnx")]
    return if cfg.ppocr.lm { with } else { without };
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (cfg, with);
        without
    }
}

/// ONNX Runtime's `WebGPU` build is installed. An older CPU-only or `DirectML`
/// runtime still works (falling back to CPU) and is replaced on startup or
/// the next download.
fn runtime_ok(cfg: &Config) -> bool {
    #[cfg(feature = "onnx")]
    return chidoripop_ocr_onnx::runtime_present(&cfg.ppocr)
        && chidoripop_ocr_onnx::runtime_has_webgpu(&cfg.ppocr);
    #[cfg(not(feature = "onnx"))]
    {
        let _ = cfg;
        false
    }
}

/// Downloads what `kind` is missing (models, and ONNX Runtime if absent).
/// `step` reports progress ("downloading `manga_rec_v0.3.onnx`").
pub fn download(kind: EngineKind, cfg: &Config, step: &dyn Fn(&str)) -> Result<()> {
    if !downloadable(kind) {
        bail!("{kind:?} can't be downloaded");
    }
    let root = crate::config::config_dir();
    let mut files: Vec<Download> = Vec::new();
    let mut with_ppocr = false;
    let mut ppocr = |files: &mut Vec<Download>| {
        files.extend(ppocr_files(cfg));
        with_ppocr = true;
    };
    let meiki_dir = cfg
        .meiki
        .model_dir
        .clone()
        .unwrap_or_else(|| root.join("models").join("meiki"));
    match kind {
        EngineKind::PpOcr => ppocr(&mut files),
        EngineKind::Vocr => {
            let m = &cfg.meiki;
            let textspot = vocr_textspot(cfg);
            let (meiki_det, meiki_vrec, pp) = vocr_parts(cfg);
            if meiki_det {
                files.push((
                    format!("{MEIKI_DET_URL}/{}", m.det_model),
                    meiki_dir.join(&m.det_model),
                    known_hash(&m.det_model),
                ));
            }
            if meiki_vrec {
                files.push((
                    format!("{MEIKI_REC_URL}/{}", m.vrec_model),
                    meiki_dir.join(&m.vrec_model),
                    known_hash(&m.vrec_model),
                ));
            }
            if vocr_mida(cfg) {
                files.push(mida_file(cfg, &meiki_dir));
            }
            if pp {
                ppocr(&mut files);
            }
            let vdir = cfg
                .vocr
                .model_dir
                .clone()
                .unwrap_or_else(|| root.join("models").join("vocr"));
            files.push((
                format!("{VOCR_URL}/{}", vocr_model(cfg)),
                vdir.join(vocr_model(cfg)),
                known_hash(vocr_model(cfg)),
            ));
            if let Some(det) = textspot {
                files.push((
                    format!("{TEXTSPOT_URL}/{det}"),
                    vdir.join(det),
                    known_hash(det),
                ));
            }
        }
        _ => {
            let dir = meiki_dir;
            let m = &cfg.meiki;
            if meiki_mida(cfg) {
                files.push(mida_file(cfg, &dir));
            } else {
                files.push((
                    format!("{MEIKI_DET_URL}/{}", m.det_model),
                    dir.join(&m.det_model),
                    known_hash(&m.det_model),
                ));
            }
            #[cfg(feature = "onnx")]
            let own_rec = m.recognizer == chidoripop_ocr_onnx::MeikiRecognizer::Meiki;
            #[cfg(not(feature = "onnx"))]
            let own_rec = true;
            if own_rec {
                files.push((
                    format!("{MEIKI_REC_URL}/{}", m.rec_model),
                    dir.join(&m.rec_model),
                    known_hash(&m.rec_model),
                ));
                files.push((
                    format!("{MEIKI_REC_URL}/{}", m.vrec_model),
                    dir.join(&m.vrec_model),
                    known_hash(&m.vrec_model),
                ));
            } else {
                ppocr(&mut files);
            }
        }
    }
    fetch_all(&files, step)?;
    if with_ppocr {
        remove_legacy_ppocr(cfg);
    }
    if !runtime_ok(cfg) {
        let dest = cfg
            .ppocr
            .runtime
            .clone()
            .unwrap_or_else(|| root.join("runtime").join("chidoripop_onnxruntime.dll"));
        step(&format!("downloading ONNX Runtime {ORT_VERSION}"));
        fetch_runtime(&dest)?;
    }
    Ok(())
}

/// (URL, destination, SHA-256 if pinned).
type Download = (String, PathBuf, Option<&'static str>);

/// Where PP-OCR's models are downloaded to.
fn ppocr_dir(cfg: &Config) -> PathBuf {
    #[cfg(feature = "onnx")]
    if let Some(d) = &cfg.ppocr.model_dir {
        return d.clone();
    }
    let _ = cfg;
    crate::config::config_dir().join("models").join("ppocr")
}

/// PP-OCR's detector, recognizer, dictionary and (if on) LM.
fn ppocr_files(cfg: &Config) -> Vec<Download> {
    #[cfg(feature = "onnx")]
    {
        let dir = ppocr_dir(cfg);
        cfg.ppocr
            .files()
            .into_iter()
            .map(|f| (format!("{PPOCR_URL}/{f}"), dir.join(f), known_hash(f)))
            .collect()
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = cfg;
        Vec::new()
    }
}

/// Fetches the files that are missing, or whose checksum doesn't match
/// (an older release's file under the same name).
fn fetch_all(files: &[Download], step: &dyn Fn(&str)) -> Result<()> {
    for (url, dest, sha) in files {
        if dest.metadata().is_ok_and(|m| m.len() > 0)
            && sha.is_none_or(|want| {
                file_sha256(dest).is_ok_and(|got| got.eq_ignore_ascii_case(want))
            })
        {
            continue;
        }
        step(&format!(
            "downloading {}",
            dest.file_name().and_then(|n| n.to_str()).unwrap_or("model")
        ));
        fetch(url, dest, *sha)?;
    }
    Ok(())
}

/// Downloaded PP-OCR models from an older release that the config no
/// longer uses.
fn legacy_ppocr(cfg: &Config) -> Vec<PathBuf> {
    #[cfg(feature = "onnx")]
    {
        let dir = ppocr_dir(cfg);
        let used = cfg.ppocr.files();
        chidoripop_ocr_onnx::LEGACY_MODELS
            .iter()
            .filter(|f| !used.contains(f))
            .map(|f| dir.join(f))
            .filter(|p| p.is_file())
            .collect()
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = cfg;
        Vec::new()
    }
}

fn remove_legacy_ppocr(cfg: &Config) {
    for p in legacy_ppocr(cfg) {
        match std::fs::remove_file(&p) {
            Ok(()) => tracing::info!("removed the old model {}", p.display()),
            Err(e) => tracing::warn!("removing {}: {e}", p.display()),
        }
    }
}

/// PP-OCR models from an older release were downloaded here before.
pub fn ppocr_upgrade_pending(cfg: &Config) -> bool {
    !legacy_ppocr(cfg).is_empty()
}

/// A CPU-only or `DirectML` ONNX Runtime that an older release downloaded
/// (into %APPDATA%), to replace with the `WebGPU` build. A runtime set in the
/// config or put elsewhere by hand is left alone.
fn legacy_runtime(cfg: &Config) -> Option<PathBuf> {
    #[cfg(feature = "onnx")]
    {
        if cfg.ppocr.runtime.is_some() || chidoripop_ocr_onnx::runtime_has_webgpu(&cfg.ppocr) {
            return None;
        }
        let p = chidoripop_ocr_onnx::runtime_path(&cfg.ppocr)?;
        let ours = crate::config::config_dir().join("runtime");
        p.parent()
            .is_some_and(|d| {
                d.as_os_str().eq_ignore_ascii_case(ours.as_os_str()) || same_dir(d, &ours)
            })
            .then_some(p)
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = cfg;
        None
    }
}

#[cfg(feature = "onnx")]
fn same_dir(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(x), Ok(y)) if x == y)
}

/// Downloaded files from an older release to replace at startup: what
/// the toast names, or None.
pub fn upgrade_pending(cfg: &Config) -> Option<&'static str> {
    match (ppocr_upgrade_pending(cfg), legacy_runtime(cfg).is_some()) {
        (true, true) => Some("the PP-OCR models (v0.3) and ONNX Runtime (WebGPU build)"),
        (true, false) => Some("the PP-OCR models (v0.3)"),
        (false, true) => Some("ONNX Runtime (WebGPU build)"),
        (false, false) => None,
    }
}

/// Replaces what `upgrade_pending` found.
pub fn upgrade(cfg: &Config, step: &dyn Fn(&str)) -> Result<()> {
    if ppocr_upgrade_pending(cfg) {
        upgrade_ppocr(cfg, step)?;
    }
    if let Some(p) = legacy_runtime(cfg) {
        step(&format!("downloading ONNX Runtime {ORT_VERSION}"));
        fetch_runtime(&p)?;
    }
    Ok(())
}

/// Deletes runtimes and legacy `DirectML.dll` that were replaced while loaded
/// (they were renamed aside then). Call before ONNX Runtime loads.
pub fn remove_replaced_runtime(cfg: &Config) {
    #[cfg(feature = "onnx")]
    let dir = cfg
        .ppocr
        .runtime
        .as_ref()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| crate::config::config_dir().join("runtime"));
    #[cfg(not(feature = "onnx"))]
    let dir = {
        let _ = cfg;
        crate::config::config_dir().join("runtime")
    };
    let mut stale = vec![
        dir.join(format!("{RUNTIME_FILE}.old")),
        dir.join("DirectML.dll.old"),
    ];
    // Once the WebGPU build is in place, DirectML.dll is no longer needed.
    if dir.join("dxcompiler.dll").is_file() {
        stale.push(dir.join("DirectML.dll"));
    }
    for old in stale {
        if old.is_file() {
            match std::fs::remove_file(&old) {
                Ok(()) => tracing::info!("removed the replaced runtime {}", old.display()),
                Err(e) => tracing::warn!("removing {}: {e}", old.display()),
            }
        }
    }
}

const RUNTIME_FILE: &str = "chidoripop_onnxruntime.dll";

/// Fetches the current PP-OCR models (and dictionary) and deletes the
/// older release's.
pub fn upgrade_ppocr(cfg: &Config, step: &dyn Fn(&str)) -> Result<()> {
    fetch_all(&ppocr_files(cfg), step)?;
    remove_legacy_ppocr(cfg);
    Ok(())
}

fn vocr_model(cfg: &Config) -> &str {
    #[cfg(feature = "onnx")]
    return &cfg.vocr.rec_model;
    #[cfg(not(feature = "onnx"))]
    {
        let _ = cfg;
        "VOCR6.2_L_fast.onnx"
    }
}

/// (meiki detector, meiki vertical recognizer, PP-OCR models) the VOCR
/// engine uses.
fn vocr_parts(cfg: &Config) -> (bool, bool, bool) {
    #[cfg(feature = "onnx")]
    {
        use chidoripop_ocr_onnx::{VocrDetector, VocrVertical};
        let v = &cfg.vocr;
        let pp = v.vertical == VocrVertical::Ppocr;
        (v.detector == VocrDetector::Meiki, !pp, pp)
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = cfg;
        (true, true, false)
    }
}

/// mida's model, into the meiki folder.
fn mida_file(cfg: &Config, meiki_dir: &Path) -> Download {
    #[cfg(feature = "onnx")]
    let f = cfg.meiki.mida_model.as_str();
    #[cfg(not(feature = "onnx"))]
    let f = {
        let _ = cfg;
        "mida_l_alpha_v0.0.3.onnx"
    };
    (format!("{MIDA_URL}/{f}"), meiki_dir.join(f), known_hash(f))
}

/// `[meiki] detector = "mida"`.
fn meiki_mida(cfg: &Config) -> bool {
    #[cfg(feature = "onnx")]
    return cfg.meiki.detector == chidoripop_ocr_onnx::MeikiDetector::Mida;
    #[cfg(not(feature = "onnx"))]
    {
        let _ = cfg;
        false
    }
}

/// `[vocr] detector = "mida"`.
fn vocr_mida(cfg: &Config) -> bool {
    #[cfg(feature = "onnx")]
    return cfg.vocr.detector == chidoripop_ocr_onnx::VocrDetector::Mida;
    #[cfg(not(feature = "onnx"))]
    {
        let _ = cfg;
        false
    }
}

/// The textspot detector's file, when `[vocr] detector = "textspot"`.
fn vocr_textspot(cfg: &Config) -> Option<&str> {
    #[cfg(feature = "onnx")]
    return (cfg.vocr.detector == chidoripop_ocr_onnx::VocrDetector::Textspot)
        .then_some(cfg.vocr.det_model.as_str());
    #[cfg(not(feature = "onnx"))]
    {
        let _ = cfg;
        None
    }
}

/// Runs a console tool without a console window flashing up.
fn run(program: &str, args: &[&std::ffi::OsStr]) -> Result<()> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    // System32's copies: a curl.exe or tar.exe earlier on PATH may differ.
    let exe = std::env::var_os("SystemRoot")
        .map(|r| Path::new(&r).join("System32").join(program))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from(program));
    let out = std::process::Command::new(&exe)
        .args(args)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .with_context(|| format!("running {program} (needs Windows 10 or later)"))?;
    if !out.status.success() {
        bail!("{program}: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(())
}

/// Downloads to a temporary name next to `dest`, checks the SHA-256 when
/// known, then renames: an interrupted or altered download never looks
/// like a finished file.
fn fetch(url: &str, dest: &Path, sha256: Option<&str>) -> Result<()> {
    let dir = dest.parent().context("bad destination")?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let part = dest.with_extension("part");
    let res = run(
        "curl.exe",
        &[
            "-fsSL".as_ref(),
            "--retry".as_ref(),
            "2".as_ref(),
            "-o".as_ref(),
            part.as_os_str(),
            url.as_ref(),
        ],
    );
    if let Err(e) = res {
        let _ = std::fs::remove_file(&part);
        return Err(e.context(format!("downloading {url}")));
    }
    if let Some(want) = sha256 {
        let got = file_sha256(&part)?;
        if !got.eq_ignore_ascii_case(want) {
            let _ = std::fs::remove_file(&part);
            bail!(
                "{} doesn't match its checksum (got {got})",
                dest.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("download")
            );
        }
    }
    std::fs::rename(&part, dest).with_context(|| format!("saving {}", dest.display()))
}

fn file_sha256(p: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    }))
}

/// ONNX Runtime: extracts `onnxruntime.dll` (renamed so it never collides with
/// the one `OneOCR` loads) and the `WebGPU` shader/provider DLLs from the wheel.
fn fetch_runtime(dest: &Path) -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("chidoripop-ort-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let result = (|| {
        let zip = tmp.join("ort.zip");
        fetch(ORT_WHEEL, &zip, Some(ORT_WHEEL_SHA256))?;
        let ort = "onnxruntime/capi/onnxruntime.dll";
        let siblings = [
            "dxil.dll",
            "dxcompiler.dll",
            "onnxruntime_providers_shared.dll",
        ];
        let mut entries: Vec<String> = vec![ort.to_string()];
        entries.extend(siblings.iter().map(|s| format!("onnxruntime/capi/{s}")));
        let mut args: Vec<&std::ffi::OsStr> = vec![
            "-xf".as_ref(),
            zip.as_os_str(),
            "-C".as_ref(),
            tmp.as_os_str(),
        ];
        args.extend(entries.iter().map(std::ffi::OsStr::new));
        run("tar.exe", &args)?;
        let dir = dest.parent().context("bad destination")?;
        std::fs::create_dir_all(dir)?;
        // A loaded DLL can't be overwritten but can be renamed: the old
        // runtime is moved aside (and deleted on the next start), this
        // process keeps using it, the next one loads the new one.
        if dest.exists() {
            let old = dest.with_file_name(format!(
                "{}.old",
                dest.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(RUNTIME_FILE)
            ));
            let _ = std::fs::remove_file(&old);
            std::fs::rename(dest, &old)
                .with_context(|| format!("moving {} aside", dest.display()))?;
        }
        // Clean up DirectML.dll from older builds (move aside if loaded).
        let old_dml = dir.join("DirectML.dll");
        if old_dml.is_file() && std::fs::remove_file(&old_dml).is_err() {
            let aside = dir.join("DirectML.dll.old");
            let _ = std::fs::remove_file(&aside);
            let _ = std::fs::rename(&old_dml, &aside);
        }
        // Sibling DLLs first: the runtime counts as the WebGPU build only
        // once all of them and chidoripop_onnxruntime.dll are in place.
        for s in siblings {
            let s_dest = dir.join(s);
            std::fs::copy(tmp.join("onnxruntime/capi").join(s), &s_dest)
                .with_context(|| format!("saving {}", s_dest.display()))?;
        }
        std::fs::copy(tmp.join(ort), dest).with_context(|| format!("saving {}", dest.display()))?;
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&tmp);
    result
}

#[cfg(all(test, feature = "onnx"))]
mod tests {
    use super::*;

    fn cfg_in(name: &str) -> (Config, PathBuf) {
        let dir = std::env::temp_dir().join(format!("chidoripop-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = Config::default();
        cfg.ppocr.model_dir = Some(dir.clone());
        (cfg, dir)
    }

    #[test]
    fn legacy_models_are_found_and_removed() {
        let (cfg, dir) = cfg_in("legacy");
        assert!(!ppocr_upgrade_pending(&cfg));
        for f in ["det/manga_det_v0.2.onnx", "rec/manga_rec_v0.2_fp16.onnx"] {
            std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
            std::fs::write(dir.join(f), b"old").unwrap();
        }
        std::fs::write(dir.join("keep.onnx"), b"mine").unwrap();
        assert!(ppocr_upgrade_pending(&cfg));
        remove_legacy_ppocr(&cfg);
        assert!(!ppocr_upgrade_pending(&cfg));
        assert!(dir.join("keep.onnx").is_file());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn webgpu_runtime_check_and_stale_directml_cleanup() {
        let (mut cfg, dir) = cfg_in("rt-webgpu");
        let rt_dir = dir.join("runtime");
        std::fs::create_dir_all(&rt_dir).unwrap();
        let ort = rt_dir.join(RUNTIME_FILE);
        std::fs::write(&ort, b"ort").unwrap();
        std::fs::write(rt_dir.join("DirectML.dll"), b"dml").unwrap();
        std::fs::write(rt_dir.join(format!("{RUNTIME_FILE}.old")), b"old").unwrap();
        cfg.ppocr.runtime = Some(ort);

        // DirectML runtime is NOT considered WebGPU-ready.
        assert!(!runtime_ok(&cfg));
        // Before WebGPU DLLs arrive, only .old is removed; DirectML.dll stays.
        remove_replaced_runtime(&cfg);
        assert!(!rt_dir.join(format!("{RUNTIME_FILE}.old")).exists());
        assert!(rt_dir.join("DirectML.dll").is_file());

        // Once all 3 WebGPU sibling DLLs exist, runtime_ok is true and stale
        // DirectML.dll is cleaned up on next startup.
        for dll in [
            "dxcompiler.dll",
            "dxil.dll",
            "onnxruntime_providers_shared.dll",
        ] {
            std::fs::write(rt_dir.join(dll), b"webgpu").unwrap();
        }
        assert!(runtime_ok(&cfg));
        remove_replaced_runtime(&cfg);
        assert!(!rt_dir.join("DirectML.dll").exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Downloads the v0.3 files (27 MB) over a v0.2 install.
    #[test]
    #[ignore = "downloads 27 MB"]
    fn upgrade_replaces_v02() {
        let (cfg, dir) = cfg_in("upgrade");
        std::fs::create_dir_all(dir.join("det")).unwrap();
        std::fs::write(dir.join("det/manga_det_v0.2.onnx"), b"old").unwrap();
        std::fs::write(dir.join("ppocrv6_dict.txt"), b"v0.2 dictionary").unwrap();
        upgrade_ppocr(&cfg, &|s| tracing::info!("{s}")).unwrap();
        assert!(!ppocr_upgrade_pending(&cfg));
        for (url, dest, sha) in ppocr_files(&cfg) {
            let got = file_sha256(&dest).unwrap();
            assert_eq!(Some(got.as_str()), sha, "{url}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}
