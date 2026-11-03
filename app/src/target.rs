//! Resolves the configured target to a screen area and captures it.

use crate::config::{CaptureMethod, Target};
use anyhow::{Result, bail};
use chidoripop_capture::{ScreenRect, WindowInfo, gdi, wgc, window};
use chidoripop_core::BgraImage;

/// What a capture is about to grab.
#[derive(Debug, Clone)]
pub struct Resolved {
    /// Area in screen coordinates.
    pub area: ScreenRect,
    pub window: Option<WindowInfo>,
    /// Short name for media files / logs.
    pub source: String,
}

fn own_pid() -> u32 {
    std::process::id()
}

/// `resolve`, trying the window found last time first (`hint`): no window
/// enumeration while it still matches.
pub fn resolve_with(target: &Target, hint: Option<isize>) -> Option<Resolved> {
    if let (Target::Window { title, exe, rect }, Some(h)) = (target, hint) {
        let hit = window::info(h).filter(|w| {
            !w.minimized
                && w.client.w > 0
                && title
                    .as_ref()
                    .is_none_or(|t| w.title.to_lowercase().contains(&t.to_lowercase()))
                && exe.as_ref().is_none_or(|e| w.exe.eq_ignore_ascii_case(e))
        });
        if let Some(w) = hit {
            let area = match rect {
                Some(r) => ScreenRect::new(w.client.x + r[0], w.client.y + r[1], r[2], r[3])
                    .clip(&w.client),
                None => w.client,
            };
            if !area.is_empty() {
                return Some(Resolved {
                    area,
                    source: stem(&w.exe),
                    window: Some(w),
                });
            }
        }
    }
    resolve(target)
}

/// Whether the area is what the screen shows (no window, or the window is
/// in front), so screen captures and dirty rectangles apply to it.
pub fn on_screen(r: &Resolved) -> bool {
    r.window.as_ref().is_none_or(is_foreground)
}

pub fn resolve(target: &Target) -> Option<Resolved> {
    match target {
        Target::Foreground => {
            let w = window::foreground().filter(|w| w.pid != own_pid() && !w.minimized)?;
            Some(Resolved {
                area: w.client,
                source: stem(&w.exe),
                window: Some(w),
            })
        }
        Target::Window { title, exe, rect } => {
            let w = window::find(title.as_deref(), exe.as_deref()).filter(|w| !w.minimized)?;
            let area = match rect {
                Some(r) => ScreenRect::new(w.client.x + r[0], w.client.y + r[1], r[2], r[3])
                    .clip(&w.client),
                None => w.client,
            };
            if area.is_empty() {
                return None;
            }
            Some(Resolved {
                area,
                source: stem(&w.exe),
                window: Some(w),
            })
        }
        Target::Region { rect } => {
            let area = ScreenRect::from_array(*rect);
            (!area.is_empty()).then(|| Resolved {
                area,
                window: None,
                source: "screen".into(),
            })
        }
    }
}

fn stem(exe: &str) -> String {
    exe.rsplit_once('.')
        .map(|(s, _)| s)
        .unwrap_or(exe)
        .to_string()
}

fn is_foreground(w: &WindowInfo) -> bool {
    window::foreground().is_some_and(|f| f.hwnd == w.hwnd)
}

/// Small frame for change polling: scaled while copying when the area is
/// on screen (no window, or the window is in front), else a cheap capture
/// that the detector reduces itself.
pub fn capture_poll(r: &Resolved, method: CaptureMethod) -> Result<BgraImage> {
    let on_screen = r.window.as_ref().is_none_or(is_foreground);
    if on_screen {
        let (w, h) = chidoripop_capture::ChangeDetector::grid_size(
            r.area.w.max(1) as u32,
            r.area.h.max(1) as u32,
        );
        return gdi::capture_screen_scaled(r.area, w as i32, h as i32);
    }
    capture(r, method, true)
}

/// Full-quality capture for OCR. `cheap` = for change polling: never WGC.
pub fn capture(r: &Resolved, method: CaptureMethod, cheap: bool) -> Result<BgraImage> {
    let Some(w) = &r.window else {
        return gdi::capture_screen(r.area);
    };
    let wgc_grab = || wgc::capture_window(w.hwnd, w.frame, r.area);
    match method {
        CaptureMethod::Wgc if !cheap => wgc_grab(),
        CaptureMethod::Gdi | CaptureMethod::Wgc => gdi_window(r, w),
        CaptureMethod::Auto => {
            let img = gdi_window(r, w);
            match img {
                Ok(i) if !i.is_blank() => Ok(i),
                _ if cheap => bail!("GDI capture is blank"),
                _ if wgc::is_supported() => wgc_grab(),
                other => other,
            }
        }
    }
}

/// On-screen copy when the window is in front (cheapest); PrintWindow otherwise.
fn gdi_window(r: &Resolved, w: &WindowInfo) -> Result<BgraImage> {
    if is_foreground(w) {
        return gdi::capture_screen(r.area);
    }
    let full = gdi::capture_window(w.hwnd, w.client.w, w.client.h)?;
    Ok(full.crop(
        r.area.x - w.client.x,
        r.area.y - w.client.y,
        r.area.w as u32,
        r.area.h as u32,
    ))
}

/// Turns a dragged screen rectangle into a target: if it lies inside one
/// window's client area it follows that window (exe + relative rect),
/// otherwise it is a fixed screen region.
pub fn target_from_region(rect: ScreenRect) -> Target {
    let cx = rect.x + rect.w / 2;
    let cy = rect.y + rect.h / 2;
    let hit = window::list().into_iter().find(|w| {
        w.pid != own_pid()
            && !w.minimized
            && cx >= w.client.x
            && cy >= w.client.y
            && cx < w.client.x + w.client.w
            && cy < w.client.y + w.client.h
    });
    if let Some(w) = hit {
        let inside = rect.clip(&w.client);
        if inside.w * inside.h * 10 >= rect.w * rect.h * 9 && !w.exe.is_empty() {
            let rel = [
                inside.x - w.client.x,
                inside.y - w.client.y,
                inside.w,
                inside.h,
            ];
            let whole = rel == [0, 0, w.client.w, w.client.h];
            return Target::Window {
                title: None,
                exe: Some(w.exe),
                rect: (!whole).then_some(rel),
            };
        }
    }
    Target::Region {
        rect: rect.to_array(),
    }
}

pub fn target_from_window(w: &WindowInfo) -> Target {
    if w.exe.is_empty() {
        Target::Window {
            title: Some(w.title.clone()),
            exe: None,
            rect: None,
        }
    } else {
        Target::Window {
            title: None,
            exe: Some(w.exe.clone()),
            rect: None,
        }
    }
}
