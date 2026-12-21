//! Chrome Screen AI OCR via `chrome_screen_ai.dll`, loaded at runtime.
//!
//! Files live in `~/.config/screen_ai/resources` (owocr downloads them from
//! Chromium's CIPD package `chromium/third_party/screen-ai/windows-amd64`).
//! The DLL asks for its model files through two callbacks; results come back
//! as a serialized `chrome_screen_ai.VisualAnnotation` protobuf.

mod proto;

use anyhow::{Context, Result, bail};
use chidoripop_core::{BgraImage, Glyph, Line, OcrEngine, OcrResult, Quad};
use libloading::os::windows::{LOAD_WITH_ALTERED_SEARCH_PATH, Library, Symbol};
use prost::Message;
use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[repr(C)]
struct SkColorInfo {
    color_space: *const c_void,
    color_type: i32,
    alpha_type: i32,
}
#[repr(C)]
struct SkISize {
    width: i32,
    height: i32,
}
#[repr(C)]
struct SkImageInfo {
    color_info: SkColorInfo,
    dimensions: SkISize,
}
#[repr(C)]
struct SkPixmap {
    pixels: *const c_void,
    row_bytes: usize,
    info: SkImageInfo,
}
#[repr(C)]
struct SkBitmap {
    pixel_ref: *const c_void,
    pixmap: SkPixmap,
    flags: u32,
}

const RGBA_8888: i32 = 4;
const PREMUL: i32 = 1;

type SizeCb = extern "C" fn(*const c_char) -> u32;
type ContentCb = extern "C" fn(*const c_char, u32, *mut c_void);

static MODEL_DIR: OnceLock<PathBuf> = OnceLock::new();

fn resolve(name: *const c_char) -> Option<PathBuf> {
    if name.is_null() {
        return None;
    }
    let rel = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    // Requested names are relative to the resources folder; never escape it.
    if rel.contains("..") {
        return None;
    }
    Some(MODEL_DIR.get()?.join(rel))
}

extern "C" fn file_size(name: *const c_char) -> u32 {
    resolve(name)
        .and_then(|p| std::fs::metadata(p).ok())
        .map_or(0, |m| m.len() as u32)
}

extern "C" fn file_content(name: *const c_char, size: u32, out: *mut c_void) {
    let Some(path) = resolve(name) else { return };
    match std::fs::read(&path) {
        Ok(bytes) => {
            let n = bytes.len().min(size as usize);
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.cast::<u8>(), n) };
        }
        Err(e) => tracing::warn!("screen ai: cannot read {}: {e}", path.display()),
    }
}

pub fn default_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_default()
        .join(".config")
        .join("screen_ai")
        .join("resources")
}

pub struct ScreenAi {
    perform: Symbol<unsafe extern "C" fn(*const SkBitmap, *mut u32) -> *mut c_char>,
    free: Symbol<unsafe extern "C" fn(*mut c_char)>,
    max_dim: u32,
    _lib: Library,
}

unsafe impl Send for ScreenAi {}

impl ScreenAi {
    pub fn new(dir: Option<&Path>, light_mode: bool) -> Result<Self> {
        let dir = dir.map_or_else(default_dir, Path::to_path_buf);
        let dll = dir.join("chrome_screen_ai.dll");
        if !dll.exists() {
            bail!(
                "{} is missing (download Screen AI with owocr, or set screenai.dir)",
                dll.display()
            );
        }
        if let Some(existing) = MODEL_DIR.get()
            && existing != &dir
        {
            bail!("Screen AI is already loaded from {}", existing.display());
        }
        let _ = MODEL_DIR.set(dir.clone());
        let lib = unsafe { Library::load_with_flags(&dll, LOAD_WITH_ALTERED_SEARCH_PATH) }
            .with_context(|| format!("loading {}", dll.display()))?;
        unsafe {
            let set_files: Symbol<unsafe extern "C" fn(SizeCb, ContentCb)> =
                lib.get(b"SetFileContentFunctions\0")?;
            let init: Symbol<unsafe extern "C" fn() -> bool> =
                lib.get(b"InitOCRUsingCallback\0")?;
            let set_light: Symbol<unsafe extern "C" fn(bool)> = lib.get(b"SetOCRLightMode\0")?;
            let max_dim: Symbol<unsafe extern "C" fn() -> u32> =
                lib.get(b"GetMaxImageDimension\0")?;
            set_files(file_size, file_content);
            if !init() {
                bail!(
                    "Screen AI InitOCRUsingCallback failed (incomplete files in {}?)",
                    dir.display()
                );
            }
            set_light(light_mode);
            let max_dim = max_dim();
            Ok(Self {
                perform: lib.get(b"PerformOCR\0")?,
                free: lib.get(b"FreeLibraryAllocatedCharArray\0")?,
                max_dim,
                _lib: lib,
            })
        }
    }
}

impl OcrEngine for ScreenAi {
    fn name(&self) -> &'static str {
        "screenai"
    }

    fn recognize(&mut self, img: &BgraImage) -> Result<OcrResult> {
        let (work, scale) = img.fit_within(self.max_dim)?;
        let rgba = work.to_rgba();
        let bitmap = SkBitmap {
            pixel_ref: std::ptr::null(),
            pixmap: SkPixmap {
                pixels: rgba.as_ptr().cast::<c_void>(),
                row_bytes: work.width as usize * 4,
                info: SkImageInfo {
                    color_info: SkColorInfo {
                        color_space: std::ptr::null(),
                        color_type: RGBA_8888,
                        alpha_type: PREMUL,
                    },
                    dimensions: SkISize {
                        width: work.width as i32,
                        height: work.height as i32,
                    },
                },
            },
            flags: 0,
        };
        let mut len = 0u32;
        let ptr = unsafe { (self.perform)(&raw const bitmap, &raw mut len) };
        if ptr.is_null() {
            bail!("Screen AI PerformOCR returned nothing");
        }
        let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) }.to_vec();
        unsafe { (self.free)(ptr) };
        let ann = proto::VisualAnnotation::decode(bytes.as_slice())
            .context("decoding VisualAnnotation")?;

        let mut out = OcrResult {
            width: img.width,
            height: img.height,
            lines: Vec::new(),
        };
        for l in ann.lines {
            let Some(b) = l.bounding_box else { continue };
            let quad = Quad::rotated_rect(
                b.x as f32,
                b.y as f32,
                b.width as f32,
                b.height as f32,
                b.angle,
            );
            let mut line = Line::new(l.utf8_string, quad);
            line.vertical = l.direction == proto::Direction::TopToBottom as i32;
            line.block = Some(l.block_id);
            line.confidence = Some(l.confidence);
            for w in l.words {
                for s in w.symbols {
                    if let Some(sb) = s.bounding_box {
                        let q = Quad::rotated_rect(
                            sb.x as f32,
                            sb.y as f32,
                            sb.width as f32,
                            sb.height as f32,
                            sb.angle,
                        );
                        line.glyphs.push(Glyph {
                            ch: s.utf8_string,
                            rect: q.bounds(),
                        });
                    }
                }
                // A word with a space after it shows up in the line text.
                #[allow(deprecated)]
                if w.has_space_after
                    && let Some(g) = line.glyphs.last()
                {
                    let r = g.rect;
                    line.glyphs.push(Glyph {
                        ch: " ".into(),
                        rect: r,
                    });
                }
            }
            // Spaces Screen AI puts between Japanese words are noise for lookups.
            if chidoripop_core::text::is_japanese_text(&line.text) {
                line.text.retain(|c| c != ' ');
                line.glyphs.retain(|g| g.ch != " ");
            }
            if !line.vertical {
                // Rotated by ~90°: a vertical line reported as rotated horizontal.
                let a = b.angle.rem_euclid(180.0);
                if (60.0..120.0).contains(&a) {
                    line.vertical = true;
                }
            }
            out.lines.push(line);
        }
        #[allow(clippy::float_cmp, reason = "exactly 1.0 when nothing scales")]
        if scale != 1.0 {
            out.scale(scale, scale);
        }
        Ok(out)
    }
}
