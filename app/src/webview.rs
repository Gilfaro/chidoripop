//! `WebView2` overlay host (wry): a transparent, topmost, click-through,
//! capture-excluded window holding the overlay page, plus a hidden window
//! holding Hachidori's engine/bridge page (`chidoripop/host.html`). Both share
//! one `WebView2` profile, so the extension is loaded once for both.

use anyhow::{Context, Result};
use chidoripop_capture::ScreenRect;
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use tao::dpi::{PhysicalPosition, PhysicalSize};
use tao::event_loop::{EventLoopProxy, EventLoopWindowTarget};
use tao::platform::windows::{WindowBuilderExtWindows, WindowExtWindows};
use tao::window::{Window, WindowBuilder};
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{
    HWND_TOPMOST, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOOWNERZORDER, SWP_NOSIZE,
    SetWindowDisplayAffinity, SetWindowPos, WDA_EXCLUDEFROMCAPTURE,
};
use wry::http::{Request, Response, StatusCode, header::CONTENT_TYPE};
use wry::{WebContext, WebView, WebViewBuilder};

pub const PAGE_URL: &str = "http://chidoripop.localhost/index.html";

pub struct Overlay {
    pub window: Window,
    pub view: WebView,
    _host_window: Window,
    host: Option<WebView>,
    host_url: Option<String>,
    _context: WebContext,
    visible: bool,
    click_through: bool,
}

fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}

fn serve(root: &Path, req: &Request<Vec<u8>>) -> Response<Cow<'static, [u8]>> {
    let rel = req.uri().path().trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    let mut bad = Response::new(Cow::Borrowed(&b""[..]));
    *bad.status_mut() = StatusCode::NOT_FOUND;
    if rel.split(['/', '\\']).any(|c| c == ".." || c.contains(':')) {
        return bad;
    }
    let path = root.join(rel);
    match std::fs::read(&path) {
        Ok(bytes) => Response::builder()
            .header(CONTENT_TYPE, content_type(&path))
            .header("Cache-Control", "no-store")
            .body(Cow::Owned(bytes))
            .unwrap_or(bad),
        Err(_) => bad,
    }
}

fn hwnd(w: &Window) -> HWND {
    HWND(w.hwnd() as *mut _)
}

/// Leave the overlay out of every screen capture (our own OCR captures
/// included). Window styles are tao's: it rewrites them on every change.
fn style_overlay(w: &Window) {
    unsafe {
        let h = hwnd(w);
        if SetWindowDisplayAffinity(h, WDA_EXCLUDEFROMCAPTURE).is_err() {
            tracing::warn!(
                "WDA_EXCLUDEFROMCAPTURE unavailable: the overlay may appear in captures"
            );
        }
    }
}

impl Overlay {
    #[allow(clippy::too_many_arguments)] // one callback or path per page and channel
    pub fn new<T: 'static>(
        target: &EventLoopWindowTarget<T>,
        proxy: EventLoopProxy<T>,
        to_page: impl Fn(String) -> T + 'static,
        to_host: impl Fn(String) -> T + 'static,
        web_dir: PathBuf,
        extensions_dir: Option<&Path>,
        extension_id: Option<String>,
        data_dir: PathBuf,
    ) -> Result<Self> {
        let window = WindowBuilder::new()
            .with_title("chidoripop overlay")
            .with_decorations(false)
            .with_transparent(true)
            .with_always_on_top(true)
            .with_skip_taskbar(true)
            .with_undecorated_shadow(false)
            .with_focused(false)
            // WS_EX_NOACTIVATE, kept by tao whenever it rebuilds styles.
            .with_focusable(false)
            // Created visible (shown without activation, tao's flags stay
            // in sync); it's transparent and click-through until text shows.
            .with_visible(true)
            .with_inner_size(PhysicalSize::new(1, 1))
            .build(target)
            .context("creating the overlay window")?;
        style_overlay(&window);

        let mut context = WebContext::new(Some(data_dir));
        let p = proxy.clone();
        let mut builder = WebViewBuilder::new_with_web_context(&mut context)
            .with_transparent(true)
            .with_focused(false)
            .with_devtools(cfg!(debug_assertions))
            .with_custom_protocol("chidoripop".into(), move |_, req| serve(&web_dir, &req))
            .with_ipc_handler(move |req| {
                let _ = p.send_event(to_page(req.into_body()));
            })
            .with_url(PAGE_URL);
        if let Some(dir) = extensions_dir {
            use wry::WebViewBuilderExtWindows;
            builder = builder
                .with_browser_extensions_enabled(true)
                .with_extensions_path(dir)
                .with_default_context_menus(false);
        }
        let view = builder
            .build(&window)
            .context("creating the overlay WebView2 (is the WebView2 runtime installed?)")?;

        // The engine/bridge page lives on the extension's origin; it is
        // navigated there once the extension finished loading.
        let host_window = WindowBuilder::new()
            .with_title("chidoripop host")
            .with_visible(false)
            .with_skip_taskbar(true)
            .with_inner_size(PhysicalSize::new(320, 240))
            .build(target)
            .context("creating the host window")?;
        let host = match (extensions_dir, &extension_id) {
            (Some(_), Some(_)) => {
                use wry::WebViewBuilderExtWindows;
                let p = proxy;
                Some(
                    // Same environment options as the overlay (WebView2
                    // refuses a second, different environment on one
                    // profile); the extension path is added only once.
                    WebViewBuilder::new_with_web_context(&mut context)
                        .with_browser_extensions_enabled(true)
                        .with_default_context_menus(false)
                        .with_visible(false)
                        .with_ipc_handler(move |req| {
                            let _ = p.send_event(to_host(req.into_body()));
                        })
                        .with_url("about:blank")
                        .build(&host_window)
                        .context("creating the host WebView2")?,
                )
            }
            _ => None,
        };
        let host_url =
            extension_id.map(|id| format!("chrome-extension://{id}/chidoripop/host.html"));
        Ok(Self {
            window,
            view,
            _host_window: host_window,
            host,
            host_url,
            _context: context,
            visible: true,
            click_through: false,
        })
    }

    pub fn has_host(&self) -> bool {
        self.host.is_some()
    }

    /// (Re)load the extension host page.
    pub fn load_host(&self) {
        if let (Some(h), Some(url)) = (&self.host, &self.host_url)
            && let Err(e) = h.load_url(url)
        {
            tracing::warn!("host page: {e}");
        }
    }

    pub fn reload_page(&self) {
        let _ = self.view.load_url(PAGE_URL);
    }

    pub fn post(&self, json: &str) {
        let _ = self.view.evaluate_script(&format!(
            "window.popupReceive && window.popupReceive({json})"
        ));
    }

    pub fn bridge(&self, id: u64, name: &str, args: &serde_json::Value) -> bool {
        let Some(h) = &self.host else { return false };
        let js = format!(
            "globalThis.popupBridge ? globalThis.popupBridge({id}, {}, {args}) : window.ipc.postMessage(JSON.stringify({{type:'bridge',id:{id},ok:false,value:'host page not loaded'}}))",
            serde_json::Value::from(name)
        );
        h.evaluate_script(&js).is_ok()
    }

    /// Back on top of a game that raised itself (or another topmost window).
    pub fn raise(&self) {
        if self.visible {
            unsafe {
                let _ = SetWindowPos(
                    hwnd(&self.window),
                    Some(HWND_TOPMOST),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
                );
            }
        }
    }

    pub fn set_bounds(&self, r: ScreenRect) {
        let pos = self.window.outer_position().ok();
        let size = self.window.inner_size();
        if pos != Some(PhysicalPosition::new(r.x, r.y)) {
            self.window
                .set_outer_position(PhysicalPosition::new(r.x, r.y));
        }
        if size != PhysicalSize::new(r.w as u32, r.h as u32) {
            self.window
                .set_inner_size(PhysicalSize::new(r.w as u32, r.h as u32));
        }
    }

    pub fn bounds(&self) -> Option<ScreenRect> {
        let p = self.window.outer_position().ok()?;
        let s = self.window.inner_size();
        Some(ScreenRect::new(p.x, p.y, s.width as i32, s.height as i32))
    }

    /// Hiding keeps the window (tao re-derives window styles from its own
    /// flags, and showing again could steal focus); the page hides instead.
    pub fn set_visible(&mut self, on: bool) {
        if on == self.visible {
            return;
        }
        self.visible = on;
        // The page hides itself with opacity and closes the popup: plain
        // visibility: hidden here would leave Hachidori's popup on screen
        // (its cards set visibility: visible).
        self.post(&chidoripop_ipc::ToOverlay::Visible { on }.to_json());
        if on {
            self.raise();
        } else {
            self.set_click_through(true);
        }
    }

    pub fn visible(&self) -> bool {
        self.visible
    }

    /// Click-through: mouse goes to the game underneath.
    pub fn set_click_through(&mut self, on: bool) {
        if on == self.click_through {
            return;
        }
        self.click_through = on;
        let r = self.window.set_ignore_cursor_events(on);
        tracing::debug!("click-through {on}: {r:?}");
    }

    /// The overlay's top-level window handle.
    pub fn raw_hwnd(&self) -> isize {
        hwnd(&self.window).0 as isize
    }

    pub fn click_through(&self) -> bool {
        self.click_through
    }
}
