//! `%APPDATA%\popup\config.toml`. Every field has a default, so an empty
//! (or missing) file is a valid config.

use anyhow::{Context, Result};
use chidoripop_core::layout::LayoutOptions;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    OneOcr,
    ScreenAi,
    PpOcr,
    Meiki,
}

impl std::str::FromStr for EngineKind {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "oneocr" => Ok(Self::OneOcr),
            "screenai" | "screen_ai" => Ok(Self::ScreenAi),
            "ppocr" | "pp-ocr" | "onnx" => Ok(Self::PpOcr),
            "meiki" | "meikiocr" => Ok(Self::Meiki),
            _ => anyhow::bail!("unknown engine {s:?} (oneocr, screenai, ppocr, meiki)"),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub general: General,
    pub hotkeys: Hotkeys,
    pub target: Target,
    pub capture: CaptureCfg,
    pub auto: AutoCfg,
    pub ocr: OcrCfg,
    pub oneocr: OneOcrCfg,
    pub screenai: ScreenAiCfg,
    pub ppocr: chidoripop_ppocr_cfg::PpOcrConfig,
    pub meiki: chidoripop_ppocr_cfg::MeikiConfig,
    pub layout: LayoutOptions,
    pub overlay: OverlayCfg,
    pub anki: chidoripop_anki::AnkiConfig,
}

// Re-exported so the config file layout lives in one place.
#[cfg(feature = "ppocr")]
mod chidoripop_ppocr_cfg {
    pub use chidoripop_ocr_ppocr::{MeikiConfig, PpOcrConfig};
}
#[cfg(not(feature = "ppocr"))]
mod chidoripop_ppocr_cfg {
    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    pub struct PpOcrConfig {}
    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    pub struct MeikiConfig {}
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct General {
    pub engine: EngineKind,
    /// Load the engine at startup instead of on the first capture.
    pub preload_engine: bool,
    /// chidoripop.log detail: "off" (no log file at all), "error", "warn",
    /// "info" (default; includes the OCR'd text), "debug", "trace".
    /// The CHIDORIPOP_LOG environment variable overrides it.
    pub log: String,
}
impl Default for General {
    fn default() -> Self {
        Self {
            engine: EngineKind::OneOcr,
            preload_engine: true,
            log: "info".into(),
        }
    }
}

/// Hotkey strings like "Ctrl+Shift+Q" / "Alt+F1".
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Hotkeys {
    pub capture: String,
    pub pick_region: String,
    pub pick_window: String,
    pub toggle_auto: String,
    pub toggle_overlay: String,
}
impl Default for Hotkeys {
    fn default() -> Self {
        Self {
            capture: "Ctrl+Shift+Q".into(),
            pick_region: "Ctrl+Shift+R".into(),
            pick_window: "Ctrl+Shift+W".into(),
            toggle_auto: "Ctrl+Shift+A".into(),
            toggle_overlay: "Ctrl+Shift+H".into(),
        }
    }
}

/// What to capture. Rects are physical pixels.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Target {
    /// Whatever window is in the foreground when the hotkey is pressed.
    #[default]
    Foreground,
    /// A window matched by title substring and/or exe name, optionally
    /// only a sub-rectangle of its client area (e.g. the textbox).
    Window {
        #[serde(default)]
        title: Option<String>,
        #[serde(default)]
        exe: Option<String>,
        #[serde(default)]
        rect: Option<[i32; 4]>,
    },
    /// A fixed screen region.
    Region { rect: [i32; 4] },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CaptureMethod {
    /// GDI first (cheap, no yellow border); WGC when GDI returns black.
    Auto,
    Gdi,
    Wgc,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CaptureCfg {
    pub method: CaptureMethod,
}
impl Default for CaptureCfg {
    fn default() -> Self {
        Self {
            method: CaptureMethod::Auto,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoCfg {
    pub enabled: bool,
    pub poll_ms: u64,
    /// The frame must stay unchanged this long before OCR (typewriter text).
    pub settle_ms: u64,
    /// Luma step (0-255) of a grid cell (~4–8 px) that counts as changed.
    pub cell_delta: u8,
    /// Changed cells needed to count as a change (a text line is dozens).
    pub min_cells: usize,
    /// Cells changing in more than this share of recent polls are treated
    /// as animation (blinking cursor, sparkles) and ignored.
    pub flicker: f32,
    /// Changes never settle (video, endless animation): OCR anyway after
    /// this long. Changes that turn out not to be text are learned and
    /// ignored afterwards.
    pub max_wait_ms: u64,
}
impl Default for AutoCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            poll_ms: 250,
            settle_ms: 350,
            cell_delta: 12,
            min_cells: 3,
            flicker: 0.2,
            max_wait_ms: 2500,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OcrCfg {
    /// Downscale captures whose longer side exceeds this before OCR (0 = never).
    pub max_side: u32,
}
impl Default for OcrCfg {
    fn default() -> Self {
        Self { max_side: 1920 }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct OneOcrCfg {
    pub dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct ScreenAiCfg {
    pub dir: Option<PathBuf>,
    pub light_mode: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OverlayHost {
    /// WebView2 inside chidoripop.exe (lightest).
    Webview,
    /// Separate Electron process (overlay/electron), connected over WebSocket.
    Electron,
    /// No overlay; OCR text goes to the clipboard / log only.
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayCfg {
    pub host: OverlayHost,
    /// The prepared Hachidori extension (scripts/prepare-hachidori.mjs).
    pub extension_dir: Option<PathBuf>,
    /// Draw glyph boxes / text visibly (debugging the alignment).
    pub debug: bool,
    /// Localhost WebSocket port for the Electron host.
    pub ws_port: u16,
    /// Copy recognized text to the clipboard too (for other tools).
    pub clipboard: bool,
}
impl Default for OverlayCfg {
    fn default() -> Self {
        Self {
            host: OverlayHost::Webview,
            extension_dir: None,
            debug: false,
            ws_port: 47821,
            clipboard: false,
        }
    }
}

pub fn config_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("chidoripop")
}

pub fn default_path() -> PathBuf {
    config_dir().join("config.toml")
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(text) => {
                toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }
}
