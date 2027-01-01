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
    /// meiki's detector + vita-vn-ocr's VOCR recognizer.
    Vocr,
}

impl std::str::FromStr for EngineKind {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "oneocr" => Ok(Self::OneOcr),
            "screenai" | "screen_ai" => Ok(Self::ScreenAi),
            "ppocr" | "pp-ocr" | "onnx" => Ok(Self::PpOcr),
            "meiki" | "meikiocr" => Ok(Self::Meiki),
            "vocr" | "vita-vn-ocr" => Ok(Self::Vocr),
            _ => anyhow::bail!("unknown engine {s:?} (oneocr, screenai, ppocr, meiki, vocr)"),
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
    pub vocr: chidoripop_ppocr_cfg::VocrConfig,
    pub layout: LayoutOptions,
    pub overlay: OverlayCfg,
    pub dictionary: DictionaryCfg,
    pub anki: chidoripop_anki::AnkiConfig,
    pub relay: RelayCfg,
}

// Re-exported so the config file layout lives in one place.
#[cfg(feature = "onnx")]
mod chidoripop_ppocr_cfg {
    pub use chidoripop_ocr_onnx::{MeikiConfig, PpOcrConfig, VocrConfig};
}
#[cfg(not(feature = "onnx"))]
mod chidoripop_ppocr_cfg {
    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    pub struct PpOcrConfig {}
    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    pub struct MeikiConfig {}
    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    pub struct VocrConfig {}
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct General {
    pub engine: EngineKind,
    /// Load the engine at startup instead of on the first capture.
    pub preload_engine: bool,
    /// chidoripop.log detail: "off" (no log file at all), "error", "warn",
    /// "info" (default; includes the OCR'd text), "debug", "trace".
    /// The `CHIDORIPOP_LOG` environment variable overrides it.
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
    /// `WebView2` inside chidoripop.exe (lightest).
    Webview,
    /// Separate Electron process (overlay/electron), connected over WebSocket.
    Electron,
    /// No overlay; OCR text goes to the clipboard / log only.
    None,
}

/// Options of chidoripop's own Hachidori copy. They stay local to it: the
/// linked (sharing) Hachidori keeps its own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DictionaryCfg {
    /// How long the cursor must rest on a word inside a dictionary popup
    /// before it opens a nested popup, so that moving the mouse across a
    /// popup doesn't open others. Hachidori's own default is 0.
    pub definition_scan_delay_ms: u32,
    /// Popup size (Hachidori's limits: 280–1200 × 200–900). 0 follows the
    /// Hachidori this one links to, and its own default when unlinked.
    pub popup_width_px: u32,
    pub popup_height_px: u32,
}
impl Default for DictionaryCfg {
    fn default() -> Self {
        Self {
            definition_scan_delay_ms: 500,
            popup_width_px: 0,
            popup_height_px: 0,
        }
    }
}
impl DictionaryCfg {
    /// The Hachidori options patch (its `reader-options.js` names). A popup
    /// size is only sent when set, so a linked popup keeps following the
    /// Hachidori in the reader's browser until chidoripop overrides it.
    pub fn options(&self) -> serde_json::Value {
        let mut patch = serde_json::json!({
            "definitionScanDelayMs": self.definition_scan_delay_ms.min(5000),
        });
        if self.popup_width_px != 0 {
            patch["popupWidthPx"] = serde_json::json!(self.popup_width_px.clamp(280, 1200));
        }
        if self.popup_height_px != 0 {
            patch["popupHeightPx"] = serde_json::json!(self.popup_height_px.clamp(200, 900));
        }
        patch
    }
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

/// The Hachidori relay run inside chidoripop, in place of the Hachidori
/// Relay Anki add-on. When enabled, it overrides the endpoints: the overlay
/// links to this relay and `[anki] relay_api_url` is its API.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RelayCfg {
    pub enabled: bool,
    /// The relay's WebSocket port (Hachidori Sharing's port).
    pub port: u16,
    /// The Yomitan-compatible API port (0 = off).
    pub api_port: u16,
}
impl Default for RelayCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            port: hachidori_relay::DEFAULT_PORT,
            api_port: hachidori_relay::DEFAULT_API_PORT,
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

    /// Moves settings an older version wrote with its defaults (the PP-OCR
    /// v0.2 and mida v0.0.1 model names, and the legacy `directml` flag) to
    /// the current ones. Returns whether anything changed, so the file can be saved.
    pub fn migrate(&mut self) -> bool {
        #[cfg(feature = "onnx")]
        return self.ppocr.migrate() | self.meiki.migrate();
        #[cfg(not(feature = "onnx"))]
        false
    }

    /// The config as the app uses it: a hosted relay replaces the relay
    /// endpoints. Never saved (the file keeps the user's own values).
    #[must_use]
    pub fn effective(&self) -> Self {
        let mut c = self.clone();
        if c.relay.enabled {
            c.anki.relay_api_url = match c.relay.api_port {
                0 => String::new(),
                port => format!("http://127.0.0.1:{port}"),
            };
        }
        c
    }

    /// Writes the config into the file in place: values that changed are
    /// replaced, keys and sections it lacks are added, and the user's
    /// comments, order and formatting are kept.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.write_merged(path, true).map(|_| ())
    }

    /// Adds the keys and sections the file lacks (with their defaults), so a
    /// config from an older version shows the new options. Values already in
    /// the file are left alone. Returns whether the file changed.
    pub fn add_missing(&self, path: &Path) -> Result<bool> {
        self.write_merged(path, false)
    }

    fn write_merged(&self, path: &Path, overwrite: bool) -> Result<bool> {
        let fresh = toml::to_string_pretty(self)?;
        let old = match std::fs::read_to_string(path) {
            Ok(t) => Some(t),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let text = match old.as_deref().map(str::parse::<toml_edit::DocumentMut>) {
            Some(Ok(mut doc)) => {
                let fresh: toml_edit::DocumentMut = fresh.parse()?;
                let mut next = max_position(doc.as_table()) + 1;
                merge_table(doc.as_table_mut(), fresh.as_table(), overwrite, &mut next);
                doc.to_string()
            }
            // Unreadable TOML: only a save replaces it (load reports the error).
            Some(Err(_)) if !overwrite => return Ok(false),
            _ => fresh,
        };
        if old.as_deref() == Some(text.as_str()) {
            return Ok(false);
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
        Ok(true)
    }
}

/// The largest section position in `t` (sections are printed in that order).
fn max_position(t: &toml_edit::Table) -> isize {
    t.iter()
        .filter_map(|(_, item)| item.as_table())
        .map(|sub| sub.position().unwrap_or(0).max(max_position(sub)))
        .max()
        .unwrap_or(0)
}

/// A value without its surrounding whitespace and comment, for comparing.
fn bare(v: &toml_edit::Value) -> String {
    let mut v = v.clone();
    v.decor_mut().clear();
    v.to_string()
}

/// Merges `fresh` (the serialized config) into the user's table `user`.
/// Missing keys are appended; new sections go after the existing ones.
/// With `overwrite`, values that differ are replaced (keeping the comment
/// beside them) and keys `fresh` no longer has (an option set back to
/// unset) are removed.
fn merge_table(
    user: &mut toml_edit::Table,
    fresh: &toml_edit::Table,
    overwrite: bool,
    next: &mut isize,
) {
    use toml_edit::Item;
    for (key, item) in fresh {
        match (user.get_mut(key), item) {
            (Some(Item::Table(u)), Item::Table(f)) => merge_table(u, f, overwrite, next),
            (Some(Item::Value(u)), Item::Value(f)) => {
                if overwrite && bare(u) != bare(f) {
                    let decor = u.decor().clone();
                    *u = f.clone();
                    *u.decor_mut() = decor;
                }
            }
            (Some(u), f) => {
                if overwrite && u.to_string() != f.to_string() {
                    *u = f.clone();
                }
            }
            (None, Item::Table(f)) => {
                let mut t = f.clone();
                renumber(&mut t, next);
                user.insert(key, Item::Table(t));
            }
            (None, f) => {
                let mut f = f.clone();
                if let Some(v) = f.as_value_mut() {
                    v.decor_mut().clear();
                }
                user.insert(key, f);
            }
        }
    }
    if overwrite {
        let gone: Vec<String> = user
            .iter()
            .filter(|(k, _)| !fresh.contains_key(k))
            .map(|(k, _)| k.to_string())
            .collect();
        for k in gone {
            user.remove(&k);
        }
    }
}

/// Places a new section (and its subsections) after all existing ones.
fn renumber(t: &mut toml_edit::Table, next: &mut isize) {
    t.set_position(Some(*next));
    *next += 1;
    for (_, item) in t.iter_mut() {
        if let Some(sub) = item.as_table_mut() {
            renumber(sub, next);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str, text: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("chidoripop-{name}-{}.toml", std::process::id()));
        std::fs::write(&p, text).unwrap();
        p
    }

    const OLD: &str = "# my settings\n[general]\nengine = \"screenai\" # the good one\n\n[target]\nkind = \"window\"\nexe = \"game.exe\"\n";

    #[cfg(feature = "onnx")]
    #[test]
    fn migrate_moves_ppocr_to_v03() {
        let p = tmp(
            "migrate",
            "[ppocr]\ndet_model = \"det/manga_det_v0.2.onnx\"\nrec_model = \"rec\\\\manga_rec_v0.2_fp16.onnx\"\nunclip_ratio = 1.6\n",
        );
        let mut cfg = Config::load(&p).unwrap();
        assert!(cfg.migrate());
        assert_eq!(cfg.ppocr.det_model, chidoripop_ocr_onnx::DET_MODEL);
        assert_eq!(cfg.ppocr.rec_model, chidoripop_ocr_onnx::REC_MODEL);
        cfg.save(&p).unwrap();
        let again = Config::load(&p).unwrap();
        assert_eq!(again.ppocr.det_model, chidoripop_ocr_onnx::DET_MODEL);
        assert_eq!(again.ppocr.unclip_ratio, 1.6);
        assert!(!again.clone().migrate());
        // A model of the user's own is left alone.
        let mut own = again;
        own.ppocr.rec_model = "rec/mine.onnx".into();
        assert!(!own.migrate());
        let _ = std::fs::remove_file(p);
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn migrate_moves_mida_to_v003() {
        let mut cfg: Config =
            toml::from_str("[meiki]\nmida_model = \"mida_l_alpha_v0.0.1.onnx\"\n").unwrap();
        assert!(cfg.migrate());
        assert_eq!(cfg.meiki.mida_model, chidoripop_ocr_onnx::MIDA_MODEL);
        assert!(!cfg.migrate());
        cfg.meiki.mida_model = "mida_s_alpha_v0.0.2.onnx".into();
        assert!(!cfg.migrate());
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn migrate_moves_directml_to_webgpu() {
        for old_val in ["true", "false"] {
            let p = tmp(
                &format!("migrate-dml-{old_val}"),
                &format!("[ppocr]\ndirectml = {old_val}\n"),
            );
            let mut cfg = Config::load(&p).unwrap();
            assert!(cfg.ppocr.webgpu);
            assert!(cfg.migrate());
            cfg.save(&p).unwrap();
            let text = std::fs::read_to_string(&p).unwrap();
            assert!(text.contains("webgpu = true"), "{text}");
            assert!(!text.contains("directml"), "{text}");
            let mut again = Config::load(&p).unwrap();
            assert!(again.ppocr.webgpu);
            assert!(!again.migrate());
            let _ = std::fs::remove_file(p);
        }

        // Explicit `webgpu = false` is preserved untouched.
        let mut cpu_cfg: Config = toml::from_str("[ppocr]\nwebgpu = false\n").unwrap();
        assert!(!cpu_cfg.ppocr.webgpu);
        assert!(!cpu_cfg.migrate());
        assert!(!cpu_cfg.ppocr.webgpu);
    }

    #[test]
    fn add_missing_keeps_the_file_and_appends_new_options() {
        let p = tmp("add", OLD);
        let cfg = Config::load(&p).unwrap();
        assert!(cfg.add_missing(&p).unwrap());
        let text = std::fs::read_to_string(&p).unwrap();
        // The user's lines, comments and section order stay; new keys join
        // their section, new sections follow.
        assert!(
            text.starts_with(
                "# my settings
[general]
engine = \"screenai\" # the good one
"
            ),
            "{text}"
        );
        let (general, target) = (
            text.find("[general]").unwrap(),
            text.find("[target]").unwrap(),
        );
        assert!(general < target && target < text.find("[dictionary]").unwrap());
        assert!(text.contains(
            "[target]
kind = \"window\"
exe = \"game.exe\"
"
        ));
        assert!(text.contains("[dictionary]") && text.contains("definition_scan_delay_ms = 500"));
        assert!(text.contains("preload_engine"), "new key in an old section");
        // Already complete: nothing to do, and it still parses to the same config.
        assert!(!cfg.add_missing(&p).unwrap());
        let again = Config::load(&p).unwrap();
        assert_eq!(
            toml::to_string(&again).unwrap(),
            toml::to_string(&cfg).unwrap()
        );
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn dictionary_popup_size_follows_the_linked_hachidori_until_set() {
        let mut cfg = DictionaryCfg::default();
        assert_eq!(
            cfg.options(),
            serde_json::json!({ "definitionScanDelayMs": 500 })
        );
        cfg.popup_width_px = 700;
        cfg.popup_height_px = 300;
        assert_eq!(
            cfg.options(),
            serde_json::json!({
                "definitionScanDelayMs": 500,
                "popupWidthPx": 700,
                "popupHeightPx": 300,
            })
        );
        cfg.popup_width_px = 5000;
        cfg.popup_height_px = 50;
        assert_eq!(
            cfg.options(),
            serde_json::json!({
                "definitionScanDelayMs": 500,
                "popupWidthPx": 1200,
                "popupHeightPx": 200,
            })
        );
    }

    #[test]
    fn save_changes_values_in_place() {
        let p = tmp("save", OLD);
        let mut cfg = Config::load(&p).unwrap();
        cfg.target = Target::Window {
            title: None,
            exe: Some("other.exe".into()),
            rect: None,
        };
        cfg.general.engine = EngineKind::OneOcr;
        cfg.save(&p).unwrap();
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(
            text.starts_with("# my settings\n[general]\nengine = \"oneocr\" # the good one\n"),
            "{text}"
        );
        assert!(text.contains("exe = \"other.exe\""));
        // Another target kind: the old one's keys go.
        cfg.target = Target::Foreground;
        cfg.save(&p).unwrap();
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(
            text.contains("kind = \"foreground\"") && !text.contains("exe ="),
            "{text}"
        );
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn hosted_relay_overrides_the_api_endpoint_but_is_not_saved() {
        let mut cfg = Config::default();
        cfg.anki.relay_api_url = "http://192.168.1.5:19633".into();
        assert_eq!(
            cfg.effective().anki.relay_api_url,
            "http://192.168.1.5:19633"
        );
        cfg.relay.enabled = true;
        cfg.relay.api_port = 19700;
        assert_eq!(cfg.effective().anki.relay_api_url, "http://127.0.0.1:19700");
        cfg.relay.api_port = 0;
        assert_eq!(cfg.effective().anki.relay_api_url, "");
        assert_eq!(cfg.anki.relay_api_url, "http://192.168.1.5:19633");
    }
}
