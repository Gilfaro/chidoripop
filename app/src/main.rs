//! chidoripop.exe: tray daemon. Hotkey → capture → OCR → overlay with Hachidori
//! lookups; mined notes get the frame's screenshot.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use anyhow::Result;
use chidoripop::config::{self, Config, EngineKind, OverlayHost, Target};
use chidoripop::controller::{Cmd, Controller, Sink};
use chidoripop::keycapture::{self, DialogResult, ShortcutEntry};
use chidoripop::relay::{RelayEvent, RelayHost};
use chidoripop::{models, picker, target};
use chidoripop_capture::ScreenRect;
use chidoripop_ipc::{FromOverlay, ToOverlay};
use global_hotkey::hotkey::HotKey;
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Sender, channel};
use std::time::{Duration, Instant};
use tao::event::{Event, StartCause};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
use tray_icon::menu::{
    CheckMenuItem, Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem, Submenu,
};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};

#[derive(Debug)]
enum Ev {
    Overlay(ToOverlay),
    Status(String),
    /// JSON from the overlay page (or the Electron host).
    Page(String),
    /// JSON from the extension host page.
    Host(String),
    Hotkey(u32),
    Menu(MenuId),
    Picked(Option<ScreenRect>),
    /// Result from the Configure Shortcuts dialog (tray: Configure Shortcuts…).
    Shortcuts(DialogResult),
    /// The cursor watcher saw the mouse over text.
    CursorHit,
    /// A model download finished (tray: OCR engine > Download ...).
    Downloaded(EngineKind, Result<(), String>),
    /// Files from an older release (PP-OCR models, the CPU-only runtime)
    /// were replaced: the configured engine, whether it was usable before,
    /// and the outcome.
    Upgraded(EngineKind, bool, Result<(), String>),
    /// News from the hosted Hachidori relay ([relay] in config.toml).
    Relay(RelayEvent),
}

/// Watches the cursor on its own thread while text is hoverable and the
/// overlay lets the mouse through, waking the event loop only on a hit
/// (a 30 Hz event-loop wake-up cost ~1.5 % CPU; this costs ~0).
#[derive(Clone, Default)]
struct CursorWatch {
    rects: std::sync::Arc<std::sync::Mutex<Vec<[f32; 4]>>>,
    armed: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl CursorWatch {
    fn start(&self, proxy: EventLoopProxy<Ev>) {
        use std::sync::atomic::Ordering;
        let w = self.clone();
        std::thread::Builder::new()
            .name("cursor".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(33));
                    if !w.armed.load(Ordering::Relaxed) {
                        continue;
                    }
                    let Some((x, y)) = cursor_pos() else { continue };
                    let (x, y) = (x as f32, y as f32);
                    let hit = w.rects.lock().is_ok_and(|r| {
                        r.iter()
                            .any(|r| x >= r[0] && y >= r[1] && x < r[0] + r[2] && y < r[1] + r[3])
                    });
                    if hit {
                        w.armed.store(false, Ordering::Relaxed);
                        if proxy.send_event(Ev::CursorHit).is_err() {
                            return;
                        }
                    }
                }
            })
            .ok();
    }

    fn set_rects(&self, rects: &[[f32; 4]]) {
        if let Ok(mut r) = self.rects.lock() {
            r.clear();
            r.extend_from_slice(rects);
        }
    }

    fn arm(&self, on: bool) {
        self.armed.store(on, std::sync::atomic::Ordering::Relaxed);
    }
}

struct ProxySink(EventLoopProxy<Ev>);
impl Sink for ProxySink {
    fn overlay(&self, msg: ToOverlay) {
        let _ = self.0.send_event(Ev::Overlay(msg));
    }
    fn status(&self, text: String) {
        let _ = self.0.send_event(Ev::Status(text));
    }
}

/// Where a pending bridge reply goes.
enum Pending {
    Link,
    Options,
    Note {
        note_id: i64,
        frame_id: Option<u64>,
        template_id: Option<String>,
    },
}

#[derive(PartialEq, Eq, Hash, Clone, Copy, Debug)]
enum Action {
    Capture,
    PickRegion,
    PickWindow,
    ToggleAuto,
    ToggleOverlay,
}

impl Action {
    const ALL: [Action; 5] = [
        Action::Capture,
        Action::PickRegion,
        Action::PickWindow,
        Action::ToggleAuto,
        Action::ToggleOverlay,
    ];

    fn label(self) -> &'static str {
        match self {
            Action::Capture => "Capture Now",
            Action::PickRegion => "Select Region",
            Action::PickWindow => "Target Window Under Cursor",
            Action::ToggleAuto => "Toggle Auto-Recapture",
            Action::ToggleOverlay => "Toggle Overlay",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Action::Capture => "Read text in the target window or region",
            Action::PickRegion => "Drag a rectangle on screen to capture",
            Action::PickWindow => "Follow the window currently under the pointer",
            Action::ToggleAuto => "Re-read automatically when the text changes",
            Action::ToggleOverlay => "Show or hide hoverable text boxes",
        }
    }

    fn default_key(self) -> &'static str {
        match self {
            Action::Capture => "Ctrl+Shift+Q",
            Action::PickRegion => "Ctrl+Shift+R",
            Action::PickWindow => "Ctrl+Shift+W",
            Action::ToggleAuto => "Ctrl+Shift+A",
            Action::ToggleOverlay => "Ctrl+Shift+H",
        }
    }

    fn key(self, hk: &config::Hotkeys) -> &str {
        match self {
            Action::Capture => &hk.capture,
            Action::PickRegion => &hk.pick_region,
            Action::PickWindow => &hk.pick_window,
            Action::ToggleAuto => &hk.toggle_auto,
            Action::ToggleOverlay => &hk.toggle_overlay,
        }
    }

    fn key_mut(self, hk: &mut config::Hotkeys) -> &mut String {
        match self {
            Action::Capture => &mut hk.capture,
            Action::PickRegion => &mut hk.pick_region,
            Action::PickWindow => &mut hk.pick_window,
            Action::ToggleAuto => &mut hk.toggle_auto,
            Action::ToggleOverlay => &mut hk.toggle_overlay,
        }
    }
}

/// Tray text: name, then the combo right-aligned after a tab.
fn with_key(name: &str, key: &str) -> String {
    if key.trim().is_empty() {
        name.to_string()
    } else {
        format!("{name}\t{key}")
    }
}

/// Human-readable status line for the active capture target in the tray menu.
fn target_summary(target: &Target) -> String {
    match target {
        Target::Foreground => "Target: Foreground window".into(),
        Target::Window { exe, title, rect } => {
            let name = exe
                .as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| title.as_deref().filter(|s| !s.is_empty()))
                .unwrap_or("Window");
            match rect {
                Some([_, _, w, h]) => format!("Target: Region in {name} ({w}\u{00d7}{h})"),
                None => format!("Target: {name}"),
            }
        }
        Target::Region { rect: [_, _, w, h] } => {
            format!("Target: Screen region ({w}\u{00d7}{h})")
        }
    }
}

struct Menus {
    root: Menu,
    /// "Relay: …" status line at the top, shown while [relay] is enabled.
    relay: MenuItem,
    /// Current target indicator at the top of the tray menu.
    target_status: MenuItem,
    capture: MenuItem,
    region: MenuItem,
    window: MenuItem,
    auto: CheckMenuItem,
    overlay: CheckMenuItem,
    debug: CheckMenuItem,
    /// OCR engine submenu: only engines whose files are there, then
    /// downloads for missing ONNX ones and owocr's setup for the others.
    engine_menu: Submenu,
    engines: Vec<(EngineKind, CheckMenuItem)>,
    downloads: Vec<(EngineKind, MenuItem)>,
    owocr: MenuItem,
    engine_sep: PredefinedMenuItem,
    /// Opens the unified Configure Shortcuts dialog.
    shortcuts: MenuItem,
    config: MenuItem,
    log: MenuItem,
    reload: MenuItem,
    quit: MenuItem,
}

/// Finds a resource next to the exe (install) or in the repo (dev build).
fn locate(rel: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let mut c = vec![dir.join(rel), dir.join("../..").join(rel)];
    if let Ok(cwd) = std::env::current_dir() {
        c.push(cwd.join(rel));
    }
    c.into_iter()
        .find(|p| p.exists())
        .map(|p| std::fs::canonicalize(&p).map(strip_unc).unwrap_or(p))
}

fn strip_unc(p: PathBuf) -> PathBuf {
    match p.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(s) => PathBuf::from(s),
        None => p,
    }
}

fn init_logging(dir: &Path, level: &str) {
    use tracing_subscriber::{EnvFilter, fmt};
    let level =
        std::env::var("CHIDORIPOP_LOG").unwrap_or_else(|_| level.trim().to_ascii_lowercase());
    if level.is_empty() || level == "off" || level == "none" {
        // Nothing written; an old log (OCR'd text) is removed too.
        let _ = std::fs::remove_file(dir.join("chidoripop.log"));
        return;
    }
    let _ = std::fs::create_dir_all(dir);
    let filter = EnvFilter::try_new(if level.contains(',') || level.contains('=') {
        level
    } else {
        format!("{level},wry=warn,tao=warn")
    })
    .unwrap_or_else(|_| EnvFilter::new("info,wry=warn,tao=warn"));
    match std::fs::File::create(dir.join("chidoripop.log")) {
        Ok(f) => fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(f))
            .init(),
        Err(_) => fmt().with_env_filter(filter).init(),
    }
}

fn tray_icon() -> Option<Icon> {
    // Resource 1 (assets/chidoripop.rc), at the small-icon size for this DPI.
    use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSMICON};
    let n = match unsafe { GetSystemMetrics(SM_CXSMICON) } {
        n if n > 0 => n as u32,
        _ => 16,
    };
    Icon::from_resource(1, Some((n, n)))
        .map_err(|e| tracing::error!("tray icon: {e}"))
        .ok()
}

fn open_path(p: &Path) {
    let _ = std::process::Command::new("explorer").arg(p).spawn();
}

fn open_url(url: &str) -> Result<(), String> {
    use windows::Win32::UI::Shell::ShellExecuteW;
    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
    use windows::core::{HSTRING, w};
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return Err("only http(s) links are opened".into());
    }
    let r = unsafe {
        ShellExecuteW(
            None,
            w!("open"),
            &HSTRING::from(url),
            None,
            None,
            SW_SHOWNORMAL,
        )
    };
    if r.0 as isize > 32 {
        Ok(())
    } else {
        Err(format!("ShellExecute failed ({})", r.0 as isize))
    }
}

/// Starts overlay/electron with its local Electron (npm install there).
fn spawn_electron(port: u16) -> Option<std::process::Child> {
    let dir = locate("overlay/electron")?;
    let exe = dir.join("node_modules/electron/dist/electron.exe");
    if !exe.exists() {
        tracing::warn!(
            "{} missing: run npm install in overlay/electron, or start it yourself",
            exe.display()
        );
        return None;
    }
    match std::process::Command::new(&exe)
        .arg(&dir)
        .arg("--port")
        .arg(port.to_string())
        .spawn()
    {
        Ok(c) => {
            tracing::info!("started the Electron overlay (pid {})", c.id());
            Some(c)
        }
        Err(e) => {
            tracing::error!("starting Electron: {e}");
            None
        }
    }
}

fn cursor_pos() -> Option<(i32, i32)> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
    let mut p = POINT::default();
    unsafe { GetCursorPos(&raw mut p).ok()? };
    Some((p.x, p.y))
}

#[allow(clippy::struct_excessive_bools, reason = "independent state flags")]
struct App {
    cfg: Config,
    cfg_path: PathBuf,
    tx: Sender<Cmd>,
    proxy: EventLoopProxy<Ev>,
    #[cfg(feature = "webview")]
    overlay: Option<chidoripop::webview::Overlay>,
    ws: Option<chidoripop::ws::WsServer>,
    /// The Electron overlay host, when chidoripop.exe started it.
    electron: Option<std::process::Child>,
    tray: Option<TrayIcon>,
    menus: Menus,
    hotkeys: HashMap<u32, Action>,
    hotkey_mgr: Option<GlobalHotKeyManager>,
    /// Registered now (to unregister on a remap).
    registered: Vec<HotKey>,
    /// Waiting for the combo of a remap.
    rebinding: bool,
    /// A model download is running.
    downloading: Option<EngineKind>,
    /// Shown once the tray is up (engine fallback at startup).
    startup_note: Option<String>,
    /// Files from an older release to replace once the tray is up: the
    /// configured engine, whether it was usable at startup, and what the
    /// toast names.
    upgrade: Option<(EngineKind, bool, &'static str)>,
    pending: HashMap<u64, Pending>,
    next_bridge: u64,
    host_ready: bool,
    /// Linked to the sharing Hachidori: the overlay page warms its popup
    /// (one hidden lookup) whenever it (re)loads.
    hachidori_linked: bool,
    /// The hosted Hachidori relay, while [relay] is enabled.
    relay: Option<RelayHost>,
    /// The relay status line is in the tray menu.
    relay_shown: bool,
    host_attempts: u32,
    /// Glyph boxes in screen px, for the click-through hit test.
    hit: Vec<[f32; 4]>,
    cursor: CursorWatch,
    overlay_on: bool,
    /// The controller's view: false while the target window is minimized/covered.
    target_on: bool,
    /// The region picker is open: leave the mouse to it.
    picking: bool,
    /// Re-sent when the page (re)loads.
    last_ocr: Option<ToOverlay>,
    timers: Vec<(Instant, Timer)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Timer {
    LoadHost,
}

impl App {
    fn save_cfg(&self) {
        if let Err(e) = self.cfg.save(&self.cfg_path) {
            tracing::warn!("saving config: {e:#}");
        }
    }

    fn post(&self, msg: &ToOverlay) {
        let json = msg.to_json();
        #[cfg(feature = "webview")]
        if let Some(o) = &self.overlay {
            o.post(&json);
        }
        if let Some(ws) = &self.ws {
            ws.send(json);
        }
    }

    fn toast(&mut self, text: impl Into<String>) {
        let text = text.into();
        tracing::info!("status: {text}");
        if let Some(t) = &mut self.tray {
            let _ = t.set_tooltip(Some(format!("chidoripop — {text}")));
        }
        self.post(&ToOverlay::Toast { text });
    }

    /// config.toml's [dictionary] options into the Hachidori copy.
    fn push_dictionary_options(&mut self) {
        let patch = self.cfg.dictionary.options();
        self.bridge("setOptions", serde_json::json!([patch]), Pending::Options);
    }

    fn bridge(&mut self, name: &str, args: serde_json::Value, then: Pending) -> bool {
        let id = self.next_bridge;
        self.next_bridge += 1;
        let mut sent = false;
        #[cfg(feature = "webview")]
        if let Some(o) = &self.overlay {
            sent = self.host_ready && o.bridge(id, name, &args);
        }
        if !sent && let Some(ws) = &self.ws {
            sent = ws.send(
                ToOverlay::BridgeCall {
                    id,
                    name: name.into(),
                    args,
                }
                .to_json(),
            );
        }
        if sent {
            self.pending.insert(id, then);
        }
        sent
    }

    fn action(&mut self, a: Action) {
        match a {
            Action::Capture => {
                let _ = self.tx.send(Cmd::Capture);
            }
            Action::PickRegion => {
                self.picking = true;
                #[cfg(feature = "webview")]
                if let Some(o) = &mut self.overlay {
                    o.set_click_through(true);
                }
                let p = self.proxy.clone();
                picker::pick_region(move |r| {
                    let _ = p.send_event(Ev::Picked(r));
                });
            }
            Action::PickWindow => {
                // The window under the mouse, else the active one.
                let me = std::process::id();
                let w = cursor_pos()
                    .and_then(|(x, y)| chidoripop_capture::window::at_point(x, y))
                    .filter(|w| w.pid != me)
                    .or_else(|| chidoripop_capture::window::foreground().filter(|w| w.pid != me));
                match w {
                    Some(w) => {
                        let t = target::target_from_window(&w);
                        self.toast(format!("target: {} ({})", w.title, w.exe));
                        self.set_target(t);
                    }
                    None => self.toast("no window under the mouse"),
                }
            }
            Action::ToggleAuto => {
                self.cfg.auto.enabled = !self.cfg.auto.enabled;
                self.menus.auto.set_checked(self.cfg.auto.enabled);
                let _ = self.tx.send(Cmd::SetAuto(self.cfg.auto.enabled));
                self.save_cfg();
            }
            Action::ToggleOverlay => {
                self.overlay_on = !self.overlay_on;
                self.menus.overlay.set_checked(self.overlay_on);
                // Keep `hit`: the last OCR stays on the overlay, and the
                // hover paths already gate on visibility.
                self.apply_visibility();
            }
        }
    }

    fn set_target(&mut self, t: Target) {
        self.cfg.target = t.clone();
        self.menus
            .target_status
            .set_text(target_summary(&self.cfg.target));
        self.save_cfg();
        let _ = self.tx.send(Cmd::SetTarget(t));
    }

    fn apply_visibility(&mut self) {
        let on = self.overlay_on && self.target_on;
        #[cfg(feature = "webview")]
        if let Some(o) = &mut self.overlay {
            o.set_visible(on);
            if !on {
                o.set_click_through(true);
                chidoripop::wheelcapture::set(false, 0);
            }
        }
        if let Some(ws) = &self.ws {
            ws.send(ToOverlay::Visible { on }.to_json());
        }
    }

    fn on_overlay_msg(&mut self, msg: ToOverlay) {
        if let ToOverlay::Visible { on } = msg {
            self.target_on = on;
            self.apply_visibility();
            return;
        }
        if let ToOverlay::Ocr {
            bounds,
            rect,
            result,
            ..
        } = &msg
        {
            let b = ScreenRect::from_array(*bounds);
            #[cfg(feature = "webview")]
            if let Some(o) = &self.overlay {
                o.set_bounds(b);
                o.raise();
            }
            let (ox, oy) = ((b.x + rect[0]) as f32, (b.y + rect[1]) as f32);
            self.hit = result
                .lines
                .iter()
                .flat_map(|l| l.glyphs.iter())
                .map(|g| {
                    [
                        ox + g.rect.x - 2.0,
                        oy + g.rect.y - 2.0,
                        g.rect.w + 4.0,
                        g.rect.h + 4.0,
                    ]
                })
                .collect();
            self.cursor.set_rects(&self.hit);
        }
        self.post(&msg);
        match msg {
            ToOverlay::Ocr { .. } => self.last_ocr = Some(msg),
            ToOverlay::Clear => {
                self.hit.clear();
                self.last_ocr = None;
            }
            _ => {}
        }
    }

    fn on_page(&mut self, json: &str) {
        let Some(msg) = FromOverlay::parse(json) else {
            tracing::debug!("page: unparsed {json}");
            return;
        };
        match msg {
            FromOverlay::Ready => {
                self.post(&ToOverlay::Options {
                    debug: self.cfg.overlay.debug,
                });
                if let Some(m) = self.last_ocr.clone() {
                    self.post(&m);
                }
                if self.hachidori_linked {
                    self.post(&ToOverlay::WarmPopup);
                }
                tracing::info!("overlay page ready");
            }
            FromOverlay::Interactive { on } => {
                tracing::debug!("overlay interactive: {on}");
                #[cfg(feature = "webview")]
                if let Some(o) = &mut self.overlay {
                    // A hidden overlay never takes the mouse.
                    o.set_click_through(!(on && o.visible()));
                    if !on {
                        chidoripop::wheelcapture::set(false, 0);
                    }
                }
            }
            FromOverlay::Wheel { on } => {
                tracing::debug!("popup wheel: {on}");
                #[cfg(feature = "webview")]
                if let Some(o) = &self.overlay {
                    chidoripop::wheelcapture::set(on && o.visible(), o.raw_hwnd());
                }
            }
            FromOverlay::Note {
                note_id,
                frame_id,
                template_id,
            } => {
                tracing::info!(
                    "note {note_id} written (frame {frame_id:?}, template {template_id:?})"
                );
                let args = serde_json::json!([template_id]);
                if !self.bridge(
                    "ankiContext",
                    args,
                    Pending::Note {
                        note_id,
                        frame_id,
                        template_id,
                    },
                ) {
                    let _ = self.tx.send(Cmd::Note {
                        note_id,
                        frame_id,
                        template: None,
                        url: None,
                        key: None,
                    });
                }
            }
            FromOverlay::OpenExternal { request_id, url } => {
                let r = open_url(&url);
                self.post(&ToOverlay::OpenExternalResult {
                    request_id,
                    ok: r.is_ok(),
                    error: r.err(),
                });
            }
            FromOverlay::Log { text } if text.starts_with("popup warm-up") => {
                tracing::info!("{text}");
            }
            FromOverlay::Log { text } => tracing::debug!("page: {text}"),
            FromOverlay::Bridge { .. } => self.on_host(json),
        }
    }

    fn on_host(&mut self, json: &str) {
        let Some(FromOverlay::Bridge { id, ok, value }) = FromOverlay::parse(json) else {
            if let Some(FromOverlay::Log { text }) = FromOverlay::parse(json) {
                tracing::info!("host: {text}");
            }
            return;
        };
        if id == 0 {
            // Host page loaded: the extension is in place; the overlay page
            // was loaded before its content scripts were registered.
            if !self.host_ready {
                self.host_ready = true;
                tracing::info!("extension host ready");
                #[cfg(feature = "webview")]
                if let Some(o) = &self.overlay {
                    o.reload_page();
                }
                self.link();
                self.push_dictionary_options();
            }
            return;
        }
        let Some(p) = self.pending.remove(&id) else {
            return;
        };
        match p {
            Pending::Options => {
                if ok {
                    tracing::info!("dictionary options: {value}");
                } else {
                    tracing::warn!("dictionary options: {value}");
                    self.toast(format!("dictionary options: {value}"));
                }
            }
            Pending::Link => {
                let linked =
                    ok && value.get("linked").and_then(serde_json::Value::as_bool) == Some(true);
                if linked && !self.hachidori_linked {
                    self.hachidori_linked = true;
                    self.post(&ToOverlay::WarmPopup);
                }
                if linked {
                    if value.get("changed").and_then(serde_json::Value::as_bool) == Some(true) {
                        self.toast("linked to the sharing Hachidori");
                    }
                } else {
                    let why = if ok {
                        value
                            .get("error")
                            .and_then(|v| v.as_str())
                            .unwrap_or("not linked")
                            .to_string()
                    } else {
                        value.to_string()
                    };
                    self.toast(format!("Hachidori Sharing: {why}"));
                }
            }
            Pending::Note {
                note_id,
                frame_id,
                template_id,
            } => {
                let s = |k: &str| {
                    value
                        .get(k)
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                };
                let (template, url, key) = if ok {
                    (s("templateName"), s("url"), s("apiKey"))
                } else {
                    (None, None, None)
                };
                tracing::debug!("note {note_id}: template {template:?} (id {template_id:?})");
                let _ = self.tx.send(Cmd::Note {
                    note_id,
                    frame_id,
                    template,
                    url,
                    key,
                });
            }
        }
    }

    fn on_menu(&mut self, id: &MenuId) {
        let m = &self.menus;
        if id == m.capture.id() {
            self.action(Action::Capture);
        } else if id == m.region.id() {
            self.action(Action::PickRegion);
        } else if id == m.window.id() {
            // From the tray the mouse is on the tray: use the last active window.
            let me = std::process::id();
            match chidoripop_capture::window::list()
                .into_iter()
                .find(|w| w.pid != me && !w.minimized && !w.title.is_empty())
            {
                Some(w) => {
                    self.toast(format!("target: {} ({})", w.title, w.exe));
                    self.set_target(target::target_from_window(&w));
                }
                None => self.toast("no window found"),
            }
        } else if id == m.auto.id() {
            self.action(Action::ToggleAuto);
        } else if id == m.overlay.id() {
            self.action(Action::ToggleOverlay);
        } else if id == m.debug.id() {
            self.cfg.overlay.debug = !self.cfg.overlay.debug;
            self.menus.debug.set_checked(self.cfg.overlay.debug);
            self.post(&ToOverlay::Options {
                debug: self.cfg.overlay.debug,
            });
            self.save_cfg();
        } else if id == m.config.id() {
            if !self.cfg_path.exists() {
                self.save_cfg();
            }
            let _ = std::process::Command::new("notepad")
                .arg(&self.cfg_path)
                .spawn();
        } else if id == m.log.id() {
            open_path(&config::config_dir().join("chidoripop.log"));
        } else if id == m.reload.id() {
            match Config::load(&self.cfg_path) {
                Ok(c) => {
                    self.cfg = c.clone();
                    self.sync_menus();
                    self.post(&ToOverlay::Options {
                        debug: self.cfg.overlay.debug,
                    });
                    let _ = self.tx.send(Cmd::Reload(Box::new(c.effective())));
                    self.push_dictionary_options();
                    if self.apply_relay() && self.host_ready {
                        self.link();
                    }
                    self.apply_hotkeys();
                    self.refresh_engines();
                    self.toast("config reloaded");
                }
                Err(e) => self.toast(format!("config: {e:#}")),
            }
        } else if id == m.shortcuts.id() {
            self.open_shortcuts_dialog();
        } else if let Some((k, _)) = m.engines.iter().find(|(_, item)| *item.id() == id) {
            let k = *k;
            self.set_engine(k);
        } else if let Some((k, _)) = m.downloads.iter().find(|(_, item)| *item.id() == id) {
            let k = *k;
            self.start_download(k);
        } else if id == m.owocr.id() {
            let _ = open_url(models::OWOCR_URL);
        }
    }

    fn set_engine(&mut self, k: EngineKind) {
        self.cfg.general.engine = k;
        self.sync_menus();
        self.save_cfg();
        let _ = self.tx.send(Cmd::SetEngine(k));
    }

    /// Tray: OCR engine > Download ... — fetched on a thread; the engine
    /// is selected when it's done.
    fn start_download(&mut self, k: EngineKind) {
        if let Some(d) = self.downloading {
            self.toast(format!("already downloading {}", engine_name(d)));
            return;
        }
        self.downloading = Some(k);
        self.toast(format!("downloading {} models…", engine_name(k)));
        let (cfg, proxy) = (self.cfg.clone(), self.proxy.clone());
        let _ = std::thread::Builder::new()
            .name("download".into())
            .spawn(move || {
                let p = proxy.clone();
                let step = move |s: &str| {
                    let _ = p.send_event(Ev::Status(s.to_string()));
                };
                let r = models::download(k, &cfg, &step).map_err(|e| format!("{e:#}"));
                let _ = proxy.send_event(Ev::Downloaded(k, r));
            });
    }

    fn finish_download(&mut self, k: EngineKind, r: Result<(), String>) {
        self.downloading = None;
        self.refresh_engines();
        match r {
            Ok(()) if models::available(k, &self.cfg) => {
                self.toast(format!("{} ready", engine_name(k)));
                self.set_engine(k);
            }
            Ok(()) => self.toast(format!(
                "{}: files still missing (see chidoripop.log)",
                engine_name(k)
            )),
            Err(e) => {
                tracing::error!("download {k:?}: {e}");
                self.toast(format!("download failed: {e}"));
            }
        }
    }

    /// At startup, when files from an older release are on disk (PP-OCR
    /// models, a CPU-only runtime): fetches the current ones and deletes
    /// the old ones (a loaded runtime on the next start).
    fn start_upgrade(&mut self, wanted: EngineKind, was_ok: bool, what: &str) {
        self.downloading = Some(EngineKind::PpOcr);
        self.toast(format!("updating {what}…"));
        let (cfg, proxy) = (self.cfg.clone(), self.proxy.clone());
        let _ = std::thread::Builder::new()
            .name("download".into())
            .spawn(move || {
                let p = proxy.clone();
                let step = move |s: &str| {
                    let _ = p.send_event(Ev::Status(s.to_string()));
                };
                let r = models::upgrade(&cfg, &step).map_err(|e| format!("{e:#}"));
                let _ = proxy.send_event(Ev::Upgraded(wanted, was_ok, r));
            });
    }

    fn finish_upgrade(&mut self, wanted: EngineKind, was_ok: bool, r: Result<(), String>) {
        self.downloading = None;
        self.refresh_engines();
        match r {
            Ok(()) => {
                self.toast("downloaded files updated".to_string());
                // Back to the configured engine if startup had to fall
                // back, or reload it if it couldn't start.
                if models::available(wanted, &self.cfg)
                    && (self.cfg.general.engine != wanted || !was_ok)
                {
                    self.set_engine(wanted);
                }
            }
            Err(e) => {
                tracing::error!("update: {e}");
                self.toast(format!("update failed: {e}"));
            }
        }
    }

    /// Rebuilds the OCR engine submenu from what's on disk.
    fn refresh_engines(&self) {
        let m = &self.menus;
        for (_, item) in &m.engines {
            let _ = m.engine_menu.remove(item);
        }
        for (_, item) in &m.downloads {
            let _ = m.engine_menu.remove(item);
        }
        let _ = m.engine_menu.remove(&m.engine_sep);
        let _ = m.engine_menu.remove(&m.owocr);
        let mut extras = false;
        for (k, item) in &m.engines {
            if models::available(*k, &self.cfg) {
                let _ = m.engine_menu.append(item);
            }
        }
        let missing: Vec<EngineKind> = m
            .engines
            .iter()
            .map(|(k, _)| *k)
            .filter(|k| !models::available(*k, &self.cfg))
            .collect();
        for (k, item) in &m.downloads {
            if missing.contains(k) {
                if !extras {
                    let _ = m.engine_menu.append(&m.engine_sep);
                    extras = true;
                }
                item.set_text(format!(
                    "Download {} ({})…",
                    engine_name(*k),
                    models::download_size(*k, &self.cfg)
                ));
                let _ = m.engine_menu.append(item);
            }
        }
        if missing.iter().any(|k| !models::downloadable(*k)) {
            if !extras {
                let _ = m.engine_menu.append(&m.engine_sep);
            }
            let _ = m.engine_menu.append(&m.owocr);
        }
    }

    /// Tray: Configure Shortcuts… — opens the unified shortcut configuration
    /// dialog. All hotkeys are unregistered while it is open so pressing any
    /// combo (including existing ones) reaches the dialog cleanly.
    fn open_shortcuts_dialog(&mut self) {
        if self.rebinding {
            keycapture::focus_existing();
            return;
        }
        self.rebinding = true;
        self.unregister_hotkeys();
        let entries: Vec<ShortcutEntry> = Action::ALL
            .into_iter()
            .map(|a| ShortcutEntry {
                label: a.label(),
                description: a.description(),
                current: a.key(&self.cfg.hotkeys).to_string(),
                default: a.default_key(),
            })
            .collect();
        let p = self.proxy.clone();
        keycapture::open_dialog(entries, move |res| {
            let _ = p.send_event(Ev::Shortcuts(res));
        });
    }

    fn finish_shortcuts(&mut self, res: DialogResult) {
        self.rebinding = false;
        let DialogResult::Saved(new_keys) = res else {
            self.apply_hotkeys();
            return;
        };
        if new_keys.len() != Action::ALL.len() {
            self.apply_hotkeys();
            return;
        }
        let changed = Action::ALL
            .into_iter()
            .zip(&new_keys)
            .any(|(a, k)| !keycapture::same_hotkey(a.key(&self.cfg.hotkeys), k));
        let old = self.cfg.hotkeys.clone();
        for (a, k) in Action::ALL.into_iter().zip(new_keys) {
            *a.key_mut(&mut self.cfg.hotkeys) = k;
        }
        let failed = self.apply_hotkeys();
        if !failed.is_empty() {
            let names: Vec<&str> = failed.iter().map(|a| a.label()).collect();
            for &a in &failed {
                *a.key_mut(&mut self.cfg.hotkeys) = a.key(&old).to_string();
            }
            self.apply_hotkeys();
            self.save_cfg();
            self.toast(format!(
                "Could not register shortcut for {} (in use by another application)",
                names.join(", ")
            ));
            return;
        }
        if changed {
            self.save_cfg();
            self.toast("Shortcuts saved");
        }
    }

    fn unregister_hotkeys(&mut self) {
        if let Some(mgr) = &self.hotkey_mgr {
            let _ = mgr.unregister_all(&self.registered);
        }
        self.registered.clear();
        self.hotkeys.clear();
    }

    /// (Re)registers the configured hotkeys and updates the tray texts;
    /// returns the actions whose combo could not be registered.
    fn apply_hotkeys(&mut self) -> Vec<Action> {
        self.unregister_hotkeys();
        let mut failed = Vec::new();
        if let Some(mgr) = &self.hotkey_mgr {
            let (map, keys, f) = register_hotkeys(mgr, &self.cfg);
            self.hotkeys = map;
            self.registered = keys;
            failed = f;
        }
        let hk = &self.cfg.hotkeys;
        let m = &self.menus;
        m.capture.set_text(with_key("Capture Now", &hk.capture));
        m.region
            .set_text(with_key("Select Region\u{2026}", &hk.pick_region));
        m.auto.set_text(with_key("Auto-Recapture", &hk.toggle_auto));
        m.overlay
            .set_text(with_key("Show Overlay", &hk.toggle_overlay));
        failed
    }

    /// Links chidoripop's Hachidori to the sharing one: through the hosted
    /// relay when [relay] is enabled, else the one on this computer's
    /// default port (the Anki add-on's).
    fn link(&mut self) {
        let port = self.cfg.relay.enabled.then_some(self.cfg.relay.port);
        self.bridge("ensureLinked", serde_json::json!([port]), Pending::Link);
    }

    /// Starts, restarts or stops the hosted relay to match [relay].
    /// Returns whether it changed.
    fn apply_relay(&mut self) -> bool {
        let want = self.cfg.relay.enabled.then(|| self.cfg.relay.clone());
        if want.as_ref() == self.relay.as_ref().map(chidoripop::relay::RelayHost::cfg) {
            return false;
        }
        // Dropping joins the relay thread, so the port is free again.
        self.relay = None;
        let Some(cfg) = want else {
            tracing::info!("relay: off");
            self.set_relay_status(None);
            return true;
        };
        self.set_relay_status(Some(format!("Relay: starting on port {}…", cfg.port)));
        let p = self.proxy.clone();
        match RelayHost::start(cfg, move |e| {
            let _ = p.send_event(Ev::Relay(e));
        }) {
            Ok(r) => self.relay = Some(r),
            Err(e) => {
                tracing::error!("relay: {e}");
                self.set_relay_status(Some("Relay: failed to start".into()));
                self.toast(format!("relay: {e}"));
            }
        }
        true
    }

    fn on_relay(&mut self, e: RelayEvent) {
        if self.relay.is_none() {
            return; // from a relay that was just stopped
        }
        match e {
            RelayEvent::Listening { port, api } => {
                let status = match &api {
                    Ok(Some(a)) => format!("Relay: on (port {port}, API {a})"),
                    Ok(None) => format!("Relay: on (port {port}, API off)"),
                    Err(_) => format!("Relay: on (port {port}), API port busy"),
                };
                self.set_relay_status(Some(status));
                if let Err(why) = api {
                    self.toast(format!("relay API: {why}"));
                }
                if self.host_ready {
                    self.link();
                }
            }
            RelayEvent::Failed(why) => {
                let port = self.cfg.relay.port;
                self.set_relay_status(Some(format!("Relay: port {port} busy, retrying")));
                self.toast(format!("relay: {why}; retrying every 10 s"));
            }
        }
    }

    /// Shows (Some) or removes (None) the tray's relay status line.
    fn set_relay_status(&mut self, text: Option<String>) {
        let m = &self.menus;
        match text {
            Some(t) => {
                m.relay.set_text(t);
                if !self.relay_shown {
                    let _ = m.root.prepend(&m.relay);
                    self.relay_shown = true;
                }
            }
            None if self.relay_shown => {
                let _ = m.root.remove(&m.relay);
                self.relay_shown = false;
            }
            None => {}
        }
    }

    fn sync_menus(&self) {
        self.menus
            .target_status
            .set_text(target_summary(&self.cfg.target));
        self.menus.auto.set_checked(self.cfg.auto.enabled);
        self.menus.debug.set_checked(self.cfg.overlay.debug);
        for (k, item) in &self.menus.engines {
            item.set_checked(*k == self.cfg.general.engine);
        }
    }

    /// Click-through hit test: while the mouse passes over text, the
    /// overlay takes the mouse; the page hands it back.
    #[cfg(feature = "webview")]
    /// The cursor thread saw a hit: take the mouse.
    fn cursor_hit(&mut self) {
        let Some(o) = &mut self.overlay else { return };
        if self.picking || !o.click_through() || self.hit.is_empty() || !o.visible() {
            return;
        }
        o.raise();
        o.set_click_through(false);
    }

    /// Keeps the cursor thread's rects and armed state in sync.
    fn sync_cursor_watch(&self) {
        let armed = !self.picking
            && !self.hit.is_empty()
            && self
                .overlay
                .as_ref()
                .is_some_and(|o| o.click_through() && o.visible());
        self.cursor.arm(armed);
    }

    fn run_timers(&mut self, now: Instant) {
        let due: Vec<Timer> = self
            .timers
            .iter()
            .filter(|(t, _)| *t <= now)
            .map(|(_, k)| *k)
            .collect();
        self.timers.retain(|(t, _)| *t > now);
        for t in due {
            match t {
                Timer::LoadHost => {
                    #[cfg(feature = "webview")]
                    if !self.host_ready
                        && let Some(o) = &self.overlay
                    {
                        self.host_attempts += 1;
                        if self.host_attempts > 6 {
                            self.toast("Hachidori extension did not start (see chidoripop.log)");
                        } else {
                            tracing::info!(
                                "loading extension host page (attempt {})",
                                self.host_attempts
                            );
                            o.load_host();
                            self.timers
                                .push((now + Duration::from_secs(4), Timer::LoadHost));
                        }
                    }
                }
            }
        }
    }
}

const ENGINES: [EngineKind; 5] = [
    EngineKind::OneOcr,
    EngineKind::ScreenAi,
    EngineKind::PpOcr,
    EngineKind::Meiki,
    EngineKind::Vocr,
];

fn engine_name(k: EngineKind) -> &'static str {
    match k {
        EngineKind::OneOcr => "OneOCR",
        EngineKind::ScreenAi => "Screen AI",
        EngineKind::PpOcr => "PP-OCR",
        EngineKind::Meiki => "meikiocr",
        EngineKind::Vocr => "VOCR (vita-vn-ocr)",
    }
}

fn build_menus(cfg: &Config) -> (Menu, Menus) {
    let menu = Menu::new();
    let hk = &cfg.hotkeys;
    let m = Menus {
        root: menu.clone(),
        relay: MenuItem::new("Relay", false, None),
        target_status: MenuItem::new(target_summary(&cfg.target), false, None),
        capture: MenuItem::new(with_key("Capture Now", &hk.capture), true, None),
        region: MenuItem::new(
            with_key("Select Region\u{2026}", &hk.pick_region),
            true,
            None,
        ),
        window: MenuItem::new("Target Last Active Window", true, None),
        auto: CheckMenuItem::new(
            with_key("Auto-Recapture", &hk.toggle_auto),
            true,
            cfg.auto.enabled,
            None,
        ),
        overlay: CheckMenuItem::new(
            with_key("Show Overlay", &hk.toggle_overlay),
            true,
            true,
            None,
        ),
        debug: CheckMenuItem::new("Show OCR Boxes", true, cfg.overlay.debug, None),
        engine_menu: Submenu::new("OCR Engine", true),
        engines: ENGINES
            .into_iter()
            .map(|k| {
                (
                    k,
                    CheckMenuItem::new(engine_name(k), true, k == cfg.general.engine, None),
                )
            })
            .collect(),
        downloads: ENGINES
            .into_iter()
            .filter(|k| models::downloadable(*k))
            .map(|k| {
                (
                    k,
                    MenuItem::new(format!("Download {}\u{2026}", engine_name(k)), true, None),
                )
            })
            .collect(),
        owocr: MenuItem::new("Set Up OneOCR / Screen AI (owocr)\u{2026}", true, None),
        engine_sep: PredefinedMenuItem::separator(),
        shortcuts: MenuItem::new("Configure Shortcuts\u{2026}", true, None),
        config: MenuItem::new("Edit Configuration\u{2026}", true, None),
        log: MenuItem::new("Open Log", true, None),
        reload: MenuItem::new("Reload Configuration", true, None),
        quit: MenuItem::new("Quit", true, None),
    };
    let _ = menu.append_items(&[
        &m.target_status,
        &PredefinedMenuItem::separator(),
        &m.capture,
        &m.region,
        &m.window,
        &PredefinedMenuItem::separator(),
        &m.auto,
        &m.overlay,
        &m.debug,
        &PredefinedMenuItem::separator(),
        &m.engine_menu,
        &m.shortcuts,
        &m.config,
        &m.reload,
        &m.log,
        &PredefinedMenuItem::separator(),
        &m.quit,
    ]);
    (menu, m)
}

fn register_hotkeys(
    mgr: &GlobalHotKeyManager,
    cfg: &Config,
) -> (HashMap<u32, Action>, Vec<HotKey>, Vec<Action>) {
    let (mut map, mut keys, mut failed) = (HashMap::new(), Vec::new(), Vec::new());
    for a in Action::ALL {
        let s = a.key(&cfg.hotkeys);
        if s.trim().is_empty() {
            continue;
        }
        match s.parse::<HotKey>() {
            Ok(h) => match mgr.register(h) {
                Ok(()) => {
                    map.insert(h.id(), a);
                    keys.push(h);
                }
                Err(e) => {
                    tracing::warn!("hotkey {s}: {e}");
                    failed.push(a);
                }
            },
            Err(e) => {
                tracing::warn!("hotkey {s:?}: {e}");
                failed.push(a);
            }
        }
    }
    (map, keys, failed)
}

fn main() {
    chidoripop_capture::set_dpi_aware();
    let dir = config::config_dir();

    let mut args = std::env::args().skip(1);
    let mut cfg_path = config::default_path();
    let mut engine: Option<EngineKind> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--config" => cfg_path = args.next().map(PathBuf::from).unwrap_or(cfg_path),
            "--engine" => engine = args.next().and_then(|s| s.parse().ok()),
            _ => {}
        }
    }
    let (mut cfg, load_err) = match Config::load(&cfg_path) {
        Ok(c) => (c, None),
        Err(e) => (Config::default(), Some(e)),
    };
    init_logging(&dir, &cfg.general.log);
    if let Some(e) = &load_err {
        tracing::error!("{e:#}; using defaults");
    }
    if !cfg_path.exists() {
        let _ = cfg.save(&cfg_path);
    } else if load_err.is_none() {
        if cfg.migrate() {
            tracing::info!("config: migrated settings from an older version");
            if let Err(e) = cfg.save(&cfg_path) {
                tracing::warn!("config: {e:#}");
            }
        }
        // After an upgrade: show the new options in the file.
        match cfg.add_missing(&cfg_path) {
            Ok(true) => tracing::info!("config: added the new options with their defaults"),
            Ok(false) => {}
            Err(e) => tracing::warn!("config: {e:#}"),
        }
    }
    if let Some(k) = engine {
        cfg.general.engine = k;
    }
    // PP-OCR models from an older release on disk: fetch the current ones
    // in the background (then the old ones are deleted) and switch back
    // to the configured engine once they're in.
    let wanted = cfg.general.engine;
    // A CPU-only or DirectML ONNX Runtime from an older release: replaced by
    // the WebGPU build the same way (used from the next start).
    models::remove_replaced_runtime(&cfg);
    let upgrade =
        models::upgrade_pending(&cfg).map(|what| (wanted, models::available(wanted, &cfg), what));
    // The configured engine's files are gone: use one that's there, for
    // this run only (the config keeps the choice).
    let mut startup_note = None;
    if !models::available(cfg.general.engine, &cfg)
        && let Some(k) = ENGINES.into_iter().find(|k| models::available(*k, &cfg))
    {
        startup_note = Some(format!(
            "{} files missing: using {}",
            engine_name(cfg.general.engine),
            engine_name(k)
        ));
        tracing::warn!("{}", startup_note.as_deref().unwrap_or_default());
        cfg.general.engine = k;
    }
    if upgrade.is_some() {
        startup_note = None;
    }
    tracing::info!(
        "chidoripop {} starting; config {}",
        env!("CARGO_PKG_VERSION"),
        cfg_path.display()
    );

    let event_loop = EventLoopBuilder::<Ev>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let (tx, rx) = channel();
    {
        let c = Controller::new(cfg.effective(), ProxySink(proxy.clone()));
        let spawned = std::thread::Builder::new()
            .name("ocr".into())
            .spawn(move || c.run(&rx));
        if let Err(e) = spawned {
            tracing::error!("ocr thread: {e}");
            return;
        }
    }

    {
        let p = proxy.clone();
        GlobalHotKeyEvent::set_event_handler(Some(move |e: GlobalHotKeyEvent| {
            if e.state == HotKeyState::Pressed {
                let _ = p.send_event(Ev::Hotkey(e.id));
            }
        }));
        let p = proxy.clone();
        MenuEvent::set_event_handler(Some(move |e: MenuEvent| {
            let _ = p.send_event(Ev::Menu(e.id));
        }));
    }

    let (menu, menus) = build_menus(&cfg);
    let hotkey_mgr = GlobalHotKeyManager::new()
        .inspect_err(|e| tracing::warn!("global hotkeys unavailable: {e}"))
        .ok();
    let (hotkeys, registered) = match &hotkey_mgr {
        Some(mgr) => {
            let (map, keys, _) = register_hotkeys(mgr, &cfg);
            (map, keys)
        }
        None => (HashMap::new(), Vec::new()),
    };

    let mut app = App {
        cfg,
        cfg_path,
        tx,
        proxy: proxy.clone(),
        #[cfg(feature = "webview")]
        overlay: None,
        ws: None,
        electron: None,
        tray: None,
        menus,
        hotkeys,
        hotkey_mgr,
        registered,
        rebinding: false,
        downloading: None,
        startup_note,
        upgrade,
        pending: HashMap::new(),
        next_bridge: 1,
        host_ready: false,
        hachidori_linked: false,
        relay: None,
        relay_shown: false,
        host_attempts: 0,
        hit: Vec::new(),
        cursor: CursorWatch::default(),
        overlay_on: true,
        target_on: true,
        picking: false,
        last_ocr: None,
        timers: Vec::new(),
    };
    app.cursor.start(proxy.clone());
    let mut menu = Some(menu);

    event_loop.run(move |event, target, flow| {
        match event {
            Event::NewEvents(StartCause::Init) => {
                let mut tray =
                    TrayIconBuilder::new().with_tooltip("chidoripop — OCR + Hachidori");
                if let Some(m) = menu.take() {
                    tray = tray.with_menu(Box::new(m));
                }
                if let Some(i) = tray_icon() {
                    tray = tray.with_icon(i);
                }
                app.tray = tray
                    .build()
                    .map_err(|e| tracing::error!("tray: {e}"))
                    .ok();
                app.refresh_engines();
                app.apply_relay();
                if let Some(n) = app.startup_note.take() {
                    app.toast(n);
                }
                if let Some((k, ok, what)) = app.upgrade.take() {
                    app.start_upgrade(k, ok, what);
                }
                match app.cfg.overlay.host {
                    #[cfg(feature = "webview")]
                    OverlayHost::Webview => {
                        let ext = app.cfg.overlay.extension_dir.clone().or_else(|| locate("overlay/extensions"));
                        let ext_id = locate("overlay/chidoripop-extension.json")
                            .and_then(|p| std::fs::read_to_string(p).ok())
                            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                            .and_then(|v| v.get("id")?.as_str().map(String::from));
                        if ext.is_none() || ext_id.is_none() {
                            tracing::warn!("Hachidori not prepared (node scripts/prepare-hachidori.mjs): overlay without lookups");
                        }
                        let web = locate("overlay/web").unwrap_or_else(|| PathBuf::from("overlay/web"));
                        tracing::info!("overlay page {}, extensions {:?}", web.display(), ext);
                        match chidoripop::webview::Overlay::new(
                            target,
                            proxy.clone(),
                            Ev::Page,
                            Ev::Host,
                            web,
                            ext.as_deref(),
                            ext_id,
                            config::config_dir().join("webview"),
                        ) {
                            Ok(mut o) => {
                                let primary = chidoripop_capture::monitor_of(ScreenRect::new(0, 0, 1, 1));
                                o.set_bounds(primary);
                                o.set_click_through(true);
                                let now = Instant::now();
                                if o.has_host() {
                                    app.timers.push((now + Duration::from_millis(1200), Timer::LoadHost));
                                }
                                app.overlay = Some(o);
                            }
                            Err(e) => {
                                tracing::error!("{e:#}");
                                app.toast(format!("overlay failed: {e:#}"));
                            }
                        }
                    }
                    OverlayHost::Electron => {
                        let p = proxy.clone();
                        match chidoripop::ws::WsServer::start(app.cfg.overlay.ws_port, move |t| {
                            let _ = p.send_event(Ev::Page(t));
                        }) {
                            Ok(ws) => {
                                tracing::info!("waiting for the Electron overlay on ws://127.0.0.1:{}", app.cfg.overlay.ws_port);
                                app.ws = Some(ws);
                                app.electron = spawn_electron(app.cfg.overlay.ws_port);
                            }
                            Err(e) => tracing::error!("websocket port {}: {e}", app.cfg.overlay.ws_port),
                        }
                    }
                    _ => {}
                }
            }
            Event::UserEvent(ev) => match ev {
                Ev::Overlay(m) => app.on_overlay_msg(m),
                Ev::CursorHit => {
                    #[cfg(feature = "webview")]
                    app.cursor_hit();
                }
                Ev::Status(s) => app.toast(s),
                Ev::Page(json) => app.on_page(&json),
                Ev::Host(json) => app.on_host(&json),
                Ev::Shortcuts(res) => app.finish_shortcuts(res),
                Ev::Downloaded(k, r) => app.finish_download(k, r),
                Ev::Upgraded(k, ok, r) => app.finish_upgrade(k, ok, r),
                Ev::Relay(e) => app.on_relay(e),
                Ev::Hotkey(id) => {
                    if let Some(a) = app.hotkeys.get(&id).copied() {
                        app.action(a);
                    }
                }
                Ev::Menu(id) => {
                    if id == *app.menus.quit.id() {
                        if let Some(mut c) = app.electron.take() {
                            let _ = c.kill();
                        }
                        app.relay = None;
                        let _ = app.tx.send(Cmd::Quit);
                        *flow = ControlFlow::Exit;
                        return;
                    }
                    app.on_menu(&id);
                }
                Ev::Picked(r) => {
                    app.picking = false;
                    if let Some(r) = r {
                        let t = target::target_from_region(r);
                        let what = match &t {
                            Target::Window { exe, .. } => format!("region in {}", exe.as_deref().unwrap_or("window")),
                            _ => "screen region".into(),
                        };
                        app.toast(format!("target: {what}"));
                        app.set_target(t);
                    } else { tracing::info!("region pick cancelled") }
                }
            },
            _ => {}
        }

        let now = Instant::now();
        app.run_timers(now);
        #[cfg(feature = "webview")]
        app.sync_cursor_watch();

        let next = app.timers.iter().map(|(t, _)| *t).min();
        if *flow != ControlFlow::Exit {
            *flow = match next {
                Some(t) => ControlFlow::WaitUntil(t),
                None => ControlFlow::Wait,
            };
        }
    });
}
