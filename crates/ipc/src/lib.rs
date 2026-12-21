//! Messages between chidoripop.exe and the overlay (page or Electron host).
//! The same JSON goes over the in-process `WebView2` bridge and the
//! Electron WebSocket.

use chidoripop_core::OcrResult;
use serde::{Deserialize, Serialize};

/// chidoripop.exe → overlay.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToOverlay {
    /// New OCR result. `bounds`: where the overlay window goes (screen,
    /// physical px). `rect`: the captured area relative to `bounds`; glyph
    /// coordinates are relative to `rect`.
    Ocr {
        frame_id: u64,
        bounds: [i32; 4],
        rect: [i32; 4],
        result: OcrResult,
        /// The source window's client area, relative to `bounds` (toasts
        /// are placed inside it).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window: Option<[i32; 4]>,
    },
    /// Remove all text.
    Clear,
    Options {
        debug: bool,
    },
    Toast {
        text: String,
    },
    OpenExternalResult {
        request_id: String,
        ok: bool,
        error: Option<String>,
    },
    /// Cursor position relative to the overlay (physical px) while the
    /// window is click-through; `None` when outside.
    Pointer {
        x: Option<i32>,
        y: Option<i32>,
    },
    /// Show / hide the overlay (the window, and the page hides its popup).
    Visible {
        on: bool,
    },
    /// Render one hidden popup so its fonts load before the first hover.
    WarmPopup,
    /// Call `popupBridge(id, name, args)` in the extension host page
    /// (Electron host; `WebView2` evaluates it directly).
    BridgeCall {
        id: u64,
        name: String,
        args: serde_json::Value,
    },
}

/// Overlay → chidoripop.exe.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FromOverlay {
    Ready,
    /// The page wants the mouse (pointer over text or a popup) or not.
    Interactive {
        on: bool,
    },
    /// The pointer is over a Hachidori popup: its wheel should scroll the
    /// popup, not the game.
    Wheel {
        on: bool,
    },
    /// Hachidori confirmed a note write (patched `anki-content.js` hook).
    Note {
        note_id: i64,
        frame_id: Option<u64>,
        template_id: Option<String>,
    },
    OpenExternal {
        request_id: String,
        url: String,
    },
    Log {
        text: String,
    },
    /// Reply from the extension bridge page (`chidoripop/host.js`).
    Bridge {
        id: u64,
        ok: bool,
        value: serde_json::Value,
    },
}

impl ToOverlay {
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".into())
    }
}

impl FromOverlay {
    pub fn parse(s: &str) -> Option<Self> {
        serde_json::from_str(s).ok()
    }
}
