//! `OneOCR` (Windows Snipping Tool OCR) via `oneocr.dll`, loaded at runtime.
//!
//! Files: `oneocr.dll`, `oneocr.onemodel`, `onnxruntime.dll` in
//! `~/.config/oneocr` (same location as owocr). The DLL pulls in its own
//! `onnxruntime.dll` by name; we load it with an altered search path so it
//! resolves from that folder and never from ours.

use anyhow::{Context, Result, anyhow, bail};
use chidoripop_core::{BgraImage, Glyph, Line, OcrEngine, OcrResult, Quad};
use libloading::os::windows::{LOAD_WITH_ALTERED_SEARCH_PATH, Library, Symbol};
use std::ffi::{CStr, CString, c_char};
use std::path::{Path, PathBuf};

const MODEL_KEY: &[u8] = b"kj)TGtrK>f]b[Piow.gU+nC@s\"\"\"\"\"\"4";

#[repr(C)]
struct Img {
    kind: i32,
    width: i32,
    height: i32,
    reserved: i32,
    step: i64,
    data: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BBox {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    x3: f32,
    y3: f32,
    x4: f32,
    y4: f32,
}

type H = i64;
type FCreate = unsafe extern "C" fn(*mut H) -> i64;
type FSetDelay = unsafe extern "C" fn(H, c_char) -> i64;
type FCreatePipeline = unsafe extern "C" fn(*const c_char, *const c_char, H, *mut H) -> i64;
type FSetMaxLines = unsafe extern "C" fn(H, i64) -> i64;
type FRun = unsafe extern "C" fn(H, *const Img, H, *mut H) -> i64;
type FCount = unsafe extern "C" fn(H, *mut i64) -> i64;
type FGet = unsafe extern "C" fn(H, i64, *mut H) -> i64;
type FContent = unsafe extern "C" fn(H, *mut *const c_char) -> i64;
type FBox = unsafe extern "C" fn(H, *mut *const BBox) -> i64;
type FConf = unsafe extern "C" fn(H, *mut f32) -> i64;
type FRelease = unsafe extern "C" fn(H);

struct Api {
    run: Symbol<FRun>,
    line_count: Symbol<FCount>,
    line: Symbol<FGet>,
    line_content: Symbol<FContent>,
    line_box: Symbol<FBox>,
    word_count: Symbol<FCount>,
    word: Symbol<FGet>,
    word_content: Symbol<FContent>,
    word_box: Symbol<FBox>,
    word_conf: Symbol<FConf>,
    release_result: Symbol<FRelease>,
    release_init: Symbol<FRelease>,
    release_pipeline: Symbol<FRelease>,
    release_process: Symbol<FRelease>,
}

pub struct OneOcr {
    api: Api,
    init: H,
    pipeline: H,
    process: H,
    _lib: Library,
}

// The handles are only touched through &mut self.
unsafe impl Send for OneOcr {}

pub fn default_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_default()
        .join(".config")
        .join("oneocr")
}

fn check(code: i64, what: &str) -> Result<()> {
    if code != 0 {
        bail!("OneOCR {what} failed (code {code})")
    }
    Ok(())
}

impl OneOcr {
    pub fn new(dir: Option<&Path>) -> Result<Self> {
        let dir = dir.map_or_else(default_dir, Path::to_path_buf);
        for f in ["oneocr.dll", "oneocr.onemodel", "onnxruntime.dll"] {
            if !dir.join(f).exists() {
                bail!(
                    "{} is missing (copy the Snipping Tool OneOCR files there, as for owocr)",
                    dir.join(f).display()
                );
            }
        }
        let lib = unsafe {
            Library::load_with_flags(dir.join("oneocr.dll"), LOAD_WITH_ALTERED_SEARCH_PATH)
        }
        .with_context(|| format!("loading {}", dir.join("oneocr.dll").display()))?;
        unsafe {
            macro_rules! sym {
                ($name:literal) => {
                    lib.get(concat!($name, "\0").as_bytes())
                        .with_context(|| concat!("oneocr.dll has no ", $name))?
                };
            }
            let create_init: Symbol<FCreate> = sym!("CreateOcrInitOptions");
            let set_delay: Symbol<FSetDelay> = sym!("OcrInitOptionsSetUseModelDelayLoad");
            let create_pipeline: Symbol<FCreatePipeline> = sym!("CreateOcrPipeline");
            let create_process: Symbol<FCreate> = sym!("CreateOcrProcessOptions");
            let set_max_lines: Symbol<FSetMaxLines> =
                sym!("OcrProcessOptionsSetMaxRecognitionLineCount");
            let api = Api {
                run: sym!("RunOcrPipeline"),
                line_count: sym!("GetOcrLineCount"),
                line: sym!("GetOcrLine"),
                line_content: sym!("GetOcrLineContent"),
                line_box: sym!("GetOcrLineBoundingBox"),
                word_count: sym!("GetOcrLineWordCount"),
                word: sym!("GetOcrWord"),
                word_content: sym!("GetOcrWordContent"),
                word_box: sym!("GetOcrWordBoundingBox"),
                word_conf: sym!("GetOcrWordConfidence"),
                release_result: sym!("ReleaseOcrResult"),
                release_init: sym!("ReleaseOcrInitOptions"),
                release_pipeline: sym!("ReleaseOcrPipeline"),
                release_process: sym!("ReleaseOcrProcessOptions"),
            };

            let mut init: H = 0;
            check(create_init(&raw mut init), "CreateOcrInitOptions")?;
            check(set_delay(init, 0), "OcrInitOptionsSetUseModelDelayLoad")?;
            let model = CString::new(dir.join("oneocr.onemodel").to_string_lossy().as_bytes())?;
            let key = CString::new(MODEL_KEY)?;
            let mut pipeline: H = 0;
            check(
                create_pipeline(model.as_ptr(), key.as_ptr(), init, &raw mut pipeline),
                "CreateOcrPipeline",
            )?;
            let mut process: H = 0;
            check(create_process(&raw mut process), "CreateOcrProcessOptions")?;
            check(set_max_lines(process, 1000), "SetMaxRecognitionLineCount")?;
            Ok(Self {
                api,
                init,
                pipeline,
                process,
                _lib: lib,
            })
        }
    }

    unsafe fn text(f: &Symbol<FContent>, h: H) -> Option<String> {
        let mut p: *const c_char = std::ptr::null();
        if unsafe { f(h, &raw mut p) } != 0 || p.is_null() {
            return None;
        }
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }

    unsafe fn quad(f: &Symbol<FBox>, h: H) -> Option<Quad> {
        let mut p: *const BBox = std::ptr::null();
        if unsafe { f(h, &raw mut p) } != 0 || p.is_null() {
            return None;
        }
        let b = unsafe { *p };
        Some(Quad([
            [b.x1, b.y1],
            [b.x2, b.y2],
            [b.x3, b.y3],
            [b.x4, b.y4],
        ]))
    }
}

impl OcrEngine for OneOcr {
    fn name(&self) -> &'static str {
        "oneocr"
    }

    fn recognize(&mut self, img: &BgraImage) -> Result<OcrResult> {
        // OneOCR accepts 50..=10000 px per side: pad tiny crops, shrink huge ones.
        let (mut work, mut scale) = (std::borrow::Cow::Borrowed(img), 1.0f32);
        if img.width.max(img.height) > 10000 {
            let (small, s) = img.fit_within(10000)?;
            work = std::borrow::Cow::Owned(small);
            scale = s;
        }
        if work.width < 50 || work.height < 50 {
            work = std::borrow::Cow::Owned(pad_to(&work, 50, 50));
        }
        let api = &self.api;
        let image = Img {
            kind: 3,
            width: work.width as i32,
            height: work.height as i32,
            reserved: 0,
            step: work.stride() as i64,
            data: work.data.as_ptr(),
        };
        let mut result: H = 0;
        let code = unsafe {
            (api.run)(
                self.pipeline,
                &raw const image,
                self.process,
                &raw mut result,
            )
        };
        if code != 0 {
            return Err(anyhow!("OneOCR RunOcrPipeline failed (code {code})"));
        }
        let mut out = OcrResult {
            width: img.width,
            height: img.height,
            lines: Vec::new(),
        };
        unsafe {
            let mut n = 0i64;
            if (api.line_count)(result, &raw mut n) == 0 {
                for i in 0..n {
                    let mut lh: H = 0;
                    if (api.line)(result, i, &raw mut lh) != 0 {
                        continue;
                    }
                    let Some(text) = Self::text(&api.line_content, lh) else {
                        continue;
                    };
                    let Some(quad) = Self::quad(&api.line_box, lh) else {
                        continue;
                    };
                    let mut line = Line::new(text, quad);
                    let mut wn = 0i64;
                    let mut conf_sum = 0.0f32;
                    if (api.word_count)(lh, &raw mut wn) == 0 {
                        for w in 0..wn {
                            let mut wh: H = 0;
                            if (api.word)(lh, w, &raw mut wh) != 0 {
                                continue;
                            }
                            let (Some(t), Some(q)) = (
                                Self::text(&api.word_content, wh),
                                Self::quad(&api.word_box, wh),
                            ) else {
                                continue;
                            };
                            let mut c = 0.0f32;
                            if (api.word_conf)(wh, &raw mut c) == 0 {
                                conf_sum += c;
                            }
                            line.glyphs.push(Glyph {
                                ch: t,
                                rect: q.bounds(),
                            });
                        }
                    }
                    if wn > 0 {
                        line.confidence = Some(conf_sum / wn as f32);
                    }
                    // OneOCR words of a Japanese line may be separated by
                    // spaces in the line text; glyphs skip them, so join.
                    let joined: String = line.glyphs.iter().map(|g| g.ch.as_str()).collect();
                    if line.text.replace(' ', "") == joined {
                        line.text = joined;
                    }
                    out.lines.push(line);
                }
            }
            (api.release_result)(result);
        }
        #[allow(clippy::float_cmp, reason = "exactly 1.0 when nothing scales")]
        if scale != 1.0 {
            out.scale(scale, scale);
        }
        Ok(out)
    }
}

fn pad_to(img: &BgraImage, min_w: u32, min_h: u32) -> BgraImage {
    let (w, h) = (img.width.max(min_w), img.height.max(min_h));
    // Pad with the top-left pixel so the border looks like background.
    let fill: [u8; 4] = img
        .data
        .get(0..4)
        .map_or([255; 4], |p| [p[0], p[1], p[2], 255]);
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            if x < img.width && y < img.height {
                let s = ((y * img.width + x) * 4) as usize;
                data.extend_from_slice(&img.data[s..s + 4]);
            } else {
                data.extend_from_slice(&fill);
            }
        }
    }
    BgraImage {
        width: w,
        height: h,
        data,
    }
}

impl Drop for OneOcr {
    fn drop(&mut self) {
        unsafe {
            (self.api.release_process)(self.process);
            (self.api.release_pipeline)(self.pipeline);
            (self.api.release_init)(self.init);
        }
    }
}
