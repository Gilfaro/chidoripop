use crate::ScreenRect;
use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, POINT, RECT};
use windows::Win32::Graphics::Dwm::{
    DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute,
};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Threading::{
    OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GA_ROOT, GA_ROOTOWNER, GW_HWNDNEXT, GWL_EXSTYLE, GetAncestor, GetClassNameW,
    GetClientRect, GetForegroundWindow, GetTopWindow, GetWindow, GetWindowDisplayAffinity,
    GetWindowLongW, GetWindowRect, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId,
    IsIconic, IsWindow, IsWindowVisible, WDA_NONE, WS_EX_LAYERED, WS_EX_TRANSPARENT,
    WindowFromPoint,
};
use windows::core::{BOOL, PWSTR};

#[derive(Debug, Clone)]
pub struct WindowInfo {
    pub hwnd: isize,
    pub title: String,
    pub exe: String,
    pub pid: u32,
    /// Client area in screen coordinates.
    pub client: ScreenRect,
    /// Visible window bounds (DWM extended frame) in screen coordinates.
    pub frame: ScreenRect,
    pub minimized: bool,
}

fn hwnd(h: isize) -> HWND {
    HWND(h as *mut _)
}

pub fn info(h: isize) -> Option<WindowInfo> {
    unsafe {
        let w = hwnd(h);
        if !IsWindow(Some(w)).as_bool() {
            return None;
        }
        let mut buf = [0u16; 512];
        let n = GetWindowTextW(w, &mut buf);
        let title = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
        let mut pid = 0u32;
        GetWindowThreadProcessId(w, Some(&raw mut pid));
        let exe = exe_name(pid).unwrap_or_default();
        let mut rc = RECT::default();
        let _ = GetClientRect(w, &raw mut rc);
        let mut tl = POINT { x: 0, y: 0 };
        let _ = ClientToScreen(w, &raw mut tl);
        let client = ScreenRect::new(tl.x, tl.y, rc.right - rc.left, rc.bottom - rc.top);
        let mut fr = RECT::default();
        if DwmGetWindowAttribute(
            w,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            (&raw mut fr).cast(),
            std::mem::size_of::<RECT>() as u32,
        )
        .is_err()
        {
            let _ = GetWindowRect(w, &raw mut fr);
        }
        let frame = ScreenRect::new(fr.left, fr.top, fr.right - fr.left, fr.bottom - fr.top);
        Some(WindowInfo {
            hwnd: h,
            title,
            exe,
            pid,
            client,
            frame,
            minimized: IsIconic(w).as_bool(),
        })
    }
}

fn exe_name(pid: u32) -> Option<String> {
    unsafe {
        let p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(
            p,
            PROCESS_NAME_WIN32,
            PWSTR(buf.as_mut_ptr()),
            &raw mut len,
        )
        .is_ok();
        let _ = CloseHandle(p);
        if !ok {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        full.rsplit(['\\', '/']).next().map(str::to_string)
    }
}

pub fn foreground() -> Option<WindowInfo> {
    let h = unsafe { GetForegroundWindow() };
    if h.0.is_null() {
        None
    } else {
        info(h.0 as isize)
    }
}

/// Shown on screen: visible, not minimized, not cloaked (another virtual desktop).
pub fn is_shown(h: isize) -> bool {
    let w = hwnd(h);
    unsafe {
        IsWindow(Some(w)).as_bool()
            && IsWindowVisible(w).as_bool()
            && !IsIconic(w).as_bool()
            && !cloaked(w)
    }
}

/// Parts of `area` hidden by windows above `target` in z-order: focused
/// windows and always-on-top ones (Task Manager) alike. Ignored: our own
/// process, the target's own popups/dialogs, the shell, click-through
/// overlays, and windows excluded from capture (they are not in screen
/// pixels either). Empty when `target` is not found.
pub fn occluders(target: isize, area: ScreenRect, own_pid: u32) -> Vec<ScreenRect> {
    let mut out = Vec::new();
    let target_h = hwnd(target);
    unsafe {
        let mut h = GetTopWindow(None).unwrap_or_default();
        let mut guard = 0;
        while !h.0.is_null() && h != target_h {
            guard += 1;
            if guard > 4096 {
                return Vec::new();
            }
            if let Some(r) = occluding_rect(h, target, own_pid, area) {
                out.push(r);
            }
            h = GetWindow(h, GW_HWNDNEXT).unwrap_or_default();
        }
        if h != target_h {
            return Vec::new();
        }
    }
    out
}

/// `h`'s visible bounds clipped to `area`, if it hides part of it.
unsafe fn occluding_rect(
    h: HWND,
    target: isize,
    own_pid: u32,
    area: ScreenRect,
) -> Option<ScreenRect> {
    unsafe {
        if !IsWindowVisible(h).as_bool() || IsIconic(h).as_bool() {
            return None;
        }
        // Cheap reject first: most windows above the target are elsewhere.
        let mut wr = RECT::default();
        GetWindowRect(h, &raw mut wr).ok()?;
        let outer = ScreenRect::new(wr.left, wr.top, wr.right - wr.left, wr.bottom - wr.top);
        if !overlaps(outer, area) || cloaked(h) {
            return None;
        }
        let ex = GetWindowLongW(h, GWL_EXSTYLE) as u32;
        if ex & WS_EX_TRANSPARENT.0 != 0 && ex & WS_EX_LAYERED.0 != 0 {
            return None;
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(h, Some(&raw mut pid));
        if pid == own_pid || GetAncestor(h, GA_ROOTOWNER).0 as isize == target {
            return None;
        }
        let mut aff = 0u32;
        if GetWindowDisplayAffinity(h, &raw mut aff).is_ok() && aff != WDA_NONE.0 {
            return None;
        }
        let mut buf = [0u16; 64];
        let n = GetClassNameW(h, &mut buf);
        let class = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
        if matches!(
            class.as_str(),
            "Progman" | "WorkerW" | "Shell_TrayWnd" | "Shell_SecondaryTrayWnd"
        ) {
            return None;
        }
        let mut r = wr;
        let _ = DwmGetWindowAttribute(
            h,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            (&raw mut r).cast(),
            std::mem::size_of::<RECT>() as u32,
        );
        let c = clip_rect(
            ScreenRect::new(r.left, r.top, r.right - r.left, r.bottom - r.top),
            area,
        );
        (c.w > 0 && c.h > 0).then_some(c)
    }
}

pub fn overlaps(a: ScreenRect, b: ScreenRect) -> bool {
    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
}

/// `inner` lies entirely within `outer`.
pub fn contains(outer: ScreenRect, inner: ScreenRect) -> bool {
    inner.x >= outer.x
        && inner.y >= outer.y
        && inner.x + inner.w <= outer.x + outer.w
        && inner.y + inner.h <= outer.y + outer.h
}

fn clip_rect(r: ScreenRect, to: ScreenRect) -> ScreenRect {
    let x0 = r.x.max(to.x);
    let y0 = r.y.max(to.y);
    let x1 = (r.x + r.w).min(to.x + to.w);
    let y1 = (r.y + r.h).min(to.y + to.h);
    ScreenRect::new(x0, y0, (x1 - x0).max(0), (y1 - y0).max(0))
}

/// Top-level window under a screen point (for the window picker).
pub fn at_point(x: i32, y: i32) -> Option<WindowInfo> {
    unsafe {
        let h = WindowFromPoint(POINT { x, y });
        if h.0.is_null() {
            return None;
        }
        let root = GetAncestor(h, GA_ROOT);
        info(if root.0.is_null() { h.0 } else { root.0 } as isize)
    }
}

fn cloaked(w: HWND) -> bool {
    let mut c = 0u32;
    unsafe { DwmGetWindowAttribute(w, DWMWA_CLOAKED, (&raw mut c).cast(), 4).is_ok() && c != 0 }
}

/// Visible top-level windows with a title.
pub fn list() -> Vec<WindowInfo> {
    unsafe extern "system" fn cb(h: HWND, l: LPARAM) -> BOOL {
        unsafe {
            let out = &mut *(l.0 as *mut Vec<isize>);
            if IsWindowVisible(h).as_bool() && GetWindowTextLengthW(h) > 0 && !cloaked(h) {
                out.push(h.0 as isize);
            }
        }
        BOOL(1)
    }
    let mut handles: Vec<isize> = Vec::new();
    unsafe {
        let _ = EnumWindows(Some(cb), LPARAM(&raw mut handles as isize));
    }
    handles.into_iter().filter_map(info).collect()
}

/// The visible window whose title contains `title` and/or whose exe name
/// equals `exe` (case-insensitive), topmost first. A shown, non-empty one
/// wins over a minimized one: some engines (`KiriKiri`, for one) keep a
/// minimized "application" window with the game's title and exe.
pub fn find(title: Option<&str>, exe: Option<&str>) -> Option<WindowInfo> {
    let title = title.map(str::to_lowercase);
    let exe = exe.map(str::to_lowercase);
    let all: Vec<WindowInfo> = list()
        .into_iter()
        .filter(|w| {
            title
                .as_ref()
                .is_none_or(|t| w.title.to_lowercase().contains(t))
                && exe.as_ref().is_none_or(|e| w.exe.to_lowercase() == *e)
        })
        .collect();
    // Several windows of one program (a reader app and a browser window,
    // both chrome.exe): the one in front is the one being read.
    if let Some(f) = foreground()
        && let Some(w) = all.iter().find(|w| w.hwnd == f.hwnd)
    {
        return Some(w.clone());
    }
    let mut matches = all.into_iter();
    let first = matches.next()?;
    if !first.minimized && first.client.w > 0 && first.client.h > 0 {
        return Some(first);
    }
    matches
        .find(|w| !w.minimized && w.client.w > 0 && w.client.h > 0)
        .or(Some(first))
}
