//! Single-frame screen capture (no recording) and cheap change detection.
//!
//! * `gdi`: `BitBlt` from the screen or `PrintWindow` — cheap, no border flash.
//! * `wgc`: Windows Graphics Capture, one frame then torn down — works for
//!   covered/GPU windows where GDI returns black.
//!
//! All coordinates are physical pixels: call [`set_dpi_aware`] first.

pub mod change;
pub mod dirty;
pub mod gdi;
pub mod wgc;
pub mod window;

pub use change::{Change, ChangeDetector, ChangeParams, Pixels};
pub use dirty::DirtyWatcher;
pub use window::WindowInfo;

/// Screen rectangle in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl ScreenRect {
    pub fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }
    pub fn from_array(a: [i32; 4]) -> Self {
        Self::new(a[0], a[1], a[2], a[3])
    }
    pub fn to_array(self) -> [i32; 4] {
        [self.x, self.y, self.w, self.h]
    }
    pub fn is_empty(&self) -> bool {
        self.w <= 0 || self.h <= 0
    }
    /// Intersection with `o`.
    #[must_use]
    pub fn clip(&self, o: &Self) -> Self {
        let l = self.x.max(o.x);
        let t = self.y.max(o.y);
        let r = (self.x + self.w).min(o.x + o.w);
        let b = (self.y + self.h).min(o.y + o.h);
        Self::new(l, t, (r - l).max(0), (b - t).max(0))
    }
}

/// Per-monitor DPI awareness so window and screen coordinates are physical.
pub fn set_dpi_aware() {
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

/// Bounds of the monitor that contains most of `r` (physical px).
pub fn monitor_of(r: ScreenRect) -> ScreenRect {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromRect,
    };
    unsafe {
        let rc = RECT {
            left: r.x,
            top: r.y,
            right: r.x + r.w.max(1),
            bottom: r.y + r.h.max(1),
        };
        let mon = MonitorFromRect(&raw const rc, MONITOR_DEFAULTTONEAREST);
        let mut info = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if GetMonitorInfoW(mon, &raw mut info).as_bool() {
            let m = info.rcMonitor;
            ScreenRect::new(m.left, m.top, m.right - m.left, m.bottom - m.top)
        } else {
            virtual_screen()
        }
    }
}

/// Bounds of the whole virtual desktop.
pub fn virtual_screen() -> ScreenRect {
    use windows::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
    };
    unsafe {
        ScreenRect::new(
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        )
    }
}
