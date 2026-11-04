//! Which OCR engines have their files, and downloading the ONNX ones.
//!
//! OneOCR and Screen AI are Microsoft's and Google's own binaries: they are
//! never shipped or fetched here; owocr's instructions set them up.
//! PP-OCR (Apache-2.0), meiki (LGPL-3.0) and VOCR (GPL-3.0-or-later,
//! weights for non-commercial use) models, and ONNX Runtime (MIT),
//! are downloaded on request into %APPDATA%\popup, using the curl.exe and
//! tar.exe that come with Windows 10 and later. Sources are pinned (model
//! repo commits, the ONNX Runtime wheel from PyPI) and every file's SHA-256
//! is checked before it's kept.

use crate::config::{Config, EngineKind};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// owocr's setup instructions for OneOCR and Screen AI.
pub const OWOCR_URL: &str = "https://github.com/AuroraWright/owocr";

const PPOCR_URL: &str = "https://huggingface.co/Kellenok/PP-OCRv6_manga/resolve/02af751fcea728fba69ee421a95838f3e549daa2";
const MEIKI_DET_URL: &str = "https://huggingface.co/rtr46/meiki.text.detect.v0/resolve/a9cffa4f60cbf72ddb87edf19c6f98a01cd042e6";
const MEIKI_REC_URL: &str = "https://huggingface.co/rtr46/meiki.txt.recognition.v0/resolve/a28cf5874dc2438ebb1c86336be26bcec51e3375";
/// vita-vn-ocr's ONNX recognizers (a GitHub release; its assets are immutable).
const VOCR_URL: &str = "https://github.com/bee-san/vita-vn-ocr/releases/download/v0.5.1-onnx.2";
/// textspot-desktop, the opt-in `[vocr] detector = "textspot"`.
const TEXTSPOT_URL: &str =
    "https://github.com/bee-san/vita-vn-ocr/releases/download/v0.5.3-textspot-desktop.1";

/// ONNX Runtime 1.31.1: the PyPI wheel (15 MB) carries the same
/// onnxruntime.dll as the 83 MB GitHub zip.
const ORT_VERSION: &str = "1.31.1";
const ORT_WHEEL: &str = "https://files.pythonhosted.org/packages/45/b2/793b4051d8dc6acb379ead9b72050f0ffa283ca49a6904add2e218b83e2e/onnxruntime-1.31.1-cp312-cp312-win_amd64.whl";
const ORT_WHEEL_SHA256: &str = "ae8a9a351efda685cc59a66226cdefaa37a126c1d66872ca23a2de9425326130";

/// SHA-256 of the files at the pinned commits, by file name.
const HASHES: [(&str, &str); 10] = [
    (
        "textspot_desktop.onnx",
        "01fe745bf662c136711bafc759e36410a07a12e2c6242a25413b08ab28a1e993",
    ),
    (
        "manga_det_v0.2.onnx",
        "d132078c46e292b226fb5a2ca52a7612ad319262dfdf493e7d8e3be435295978",
    ),
    (
        "manga_rec_v0.2.onnx",
        "de12c84c63e62c80339e882e675983d886670dcb6f0147e1ed041afd6fa81888",
    ),
    (
        "ppocrv6_dict.txt",
        "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d",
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
        #[cfg(feature = "ppocr")]
        EngineKind::PpOcr => {
            chidoripop_ocr_ppocr::runtime_present(&cfg.ppocr)
                && chidoripop_ocr_ppocr::ppocr_models_present(&cfg.ppocr)
        }
        #[cfg(feature = "ppocr")]
        EngineKind::Meiki => {
            chidoripop_ocr_ppocr::runtime_present(&cfg.ppocr)
                && chidoripop_ocr_ppocr::meiki_models_present(&cfg.meiki, &cfg.ppocr)
        }
        #[cfg(feature = "ppocr")]
        EngineKind::Vocr => {
            chidoripop_ocr_ppocr::runtime_present(&cfg.ppocr)
                && chidoripop_ocr_ppocr::vocr_models_present(&cfg.vocr, &cfg.meiki, &cfg.ppocr)
        }
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Engines chidoripop can download itself.
pub fn downloadable(kind: EngineKind) -> bool {
    cfg!(feature = "ppocr")
        && matches!(
            kind,
            EngineKind::PpOcr | EngineKind::Meiki | EngineKind::Vocr
        )
}

/// Rough download size for the menu text.
pub fn download_size(kind: EngineKind, cfg: &Config) -> &'static str {
    let ort = !runtime_ok(cfg);
    match (kind, ort) {
        (EngineKind::PpOcr, true) => "38 MB",
        (EngineKind::PpOcr, false) => "23 MB",
        // VOCR 2.6 MB, meiki's detector 14.5, the vertical recognizer
        // PP-OCR's 23 (default) or meiki's 12.9; ONNX Runtime 15.
        (EngineKind::Vocr, ort) => match (vocr_parts(cfg).2, ort) {
            (true, true) => "55 MB",
            (true, false) => "40 MB",
            (false, true) => "45 MB",
            (false, false) => "30 MB",
        },
        (_, true) => "61 MB",
        (_, false) => "46 MB",
    }
}

fn runtime_ok(cfg: &Config) -> bool {
    #[cfg(feature = "ppocr")]
    return chidoripop_ocr_ppocr::runtime_present(&cfg.ppocr);
    #[cfg(not(feature = "ppocr"))]
    {
        let _ = cfg;
        false
    }
}

/// Downloads what `kind` is missing (models, and ONNX Runtime if absent).
/// `step` reports progress ("downloading manga_rec_v0.2.onnx").
pub fn download(kind: EngineKind, cfg: &Config, step: &dyn Fn(&str)) -> Result<()> {
    if !downloadable(kind) {
        bail!("{kind:?} can't be downloaded");
    }
    let root = crate::config::config_dir();
    let mut files: Vec<(String, PathBuf, Option<&str>)> = Vec::new();
    let ppocr_dir = cfg
        .ppocr
        .model_dir
        .clone()
        .unwrap_or_else(|| root.join("models").join("ppocr"));
    let ppocr = |files: &mut Vec<(String, PathBuf, Option<&str>)>| {
        for f in [&cfg.ppocr.det_model, &cfg.ppocr.rec_model, &cfg.ppocr.dict] {
            files.push((format!("{PPOCR_URL}/{f}"), ppocr_dir.join(f), known_hash(f)));
        }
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
            files.push((
                format!("{MEIKI_DET_URL}/{}", m.det_model),
                dir.join(&m.det_model),
                known_hash(&m.det_model),
            ));
            #[cfg(feature = "ppocr")]
            let own_rec = m.recognizer == chidoripop_ocr_ppocr::MeikiRecognizer::Meiki;
            #[cfg(not(feature = "ppocr"))]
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
    for (url, dest, sha) in &files {
        if dest.metadata().is_ok_and(|m| m.len() > 0) {
            continue;
        }
        step(&format!(
            "downloading {}",
            dest.file_name().and_then(|n| n.to_str()).unwrap_or("model")
        ));
        fetch(url, dest, *sha)?;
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

fn vocr_model(cfg: &Config) -> &str {
    #[cfg(feature = "ppocr")]
    return &cfg.vocr.rec_model;
    #[cfg(not(feature = "ppocr"))]
    {
        let _ = cfg;
        "VOCR6.2_L_fast.onnx"
    }
}

/// (meiki detector, meiki vertical recognizer, PP-OCR models) the VOCR
/// engine uses.
fn vocr_parts(cfg: &Config) -> (bool, bool, bool) {
    #[cfg(feature = "ppocr")]
    {
        use chidoripop_ocr_ppocr::{VocrDetector, VocrVertical};
        let v = &cfg.vocr;
        let pp = v.vertical == VocrVertical::Ppocr;
        (v.detector == VocrDetector::Meiki, !pp, pp)
    }
    #[cfg(not(feature = "ppocr"))]
    {
        let _ = cfg;
        (true, true, false)
    }
}

/// The textspot detector's file, when `[vocr] detector = "textspot"`.
fn vocr_textspot(cfg: &Config) -> Option<&str> {
    #[cfg(feature = "ppocr")]
    return (cfg.vocr.detector == chidoripop_ocr_ppocr::VocrDetector::Textspot)
        .then_some(cfg.vocr.det_model.as_str());
    #[cfg(not(feature = "ppocr"))]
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
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// ONNX Runtime: only onnxruntime.dll out of the wheel (a zip), renamed
/// so it never collides with the one OneOCR loads.
fn fetch_runtime(dest: &Path) -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("chidoripop-ort-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let result = (|| {
        let zip = tmp.join("ort.zip");
        fetch(ORT_WHEEL, &zip, Some(ORT_WHEEL_SHA256))?;
        let inner = "onnxruntime/capi/onnxruntime.dll";
        run(
            "tar.exe",
            &[
                "-xf".as_ref(),
                zip.as_os_str(),
                "-C".as_ref(),
                tmp.as_os_str(),
                inner.as_ref(),
            ],
        )?;
        let dir = dest.parent().context("bad destination")?;
        std::fs::create_dir_all(dir)?;
        std::fs::copy(tmp.join(inner), dest)
            .with_context(|| format!("saving {}", dest.display()))?;
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&tmp);
    result
}
