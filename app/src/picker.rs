//! Region picker inspired by KDE Spectacle's rectangular selector:
//! a dimmed, topmost layered window over the whole virtual desktop with a
//! clear cutout inside the selection, high-contrast Breeze blue + white
//! border, top instruction banner, and a live `W × H px` dimensions badge.
//! Drag a rectangle to capture; Esc or right-click cancels.
//! Runs its own message loop on a separate thread so the overlay stays live.

use chidoripop_capture::ScreenRect;
use std::sync::Mutex;
use windows::Win32::Foundation::{
    COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM,
};
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
    CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS, CreateCompatibleDC, CreateDIBSection, CreateFontW,
    CreateSolidBrush, DEFAULT_CHARSET, DIB_RGB_COLORS, DT_CALCRECT, DT_CENTER, DT_LEFT,
    DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW, FillRect, GetDC, GetDeviceCaps,
    GetMonitorInfoW, HBITMAP, HDC, HFONT, LOGPIXELSY, MONITOR_DEFAULTTONEAREST, MONITORINFO,
    MonitorFromPoint, OUT_DEFAULT_PRECIS, ReleaseDC, SelectObject, SetBkMode, SetTextColor,
    TRANSPARENT,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    ReleaseCapture, SetCapture, SetFocus, VK_ESCAPE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW,
    IDC_CROSS, LoadCursorW, MSG, PostQuitMessage, RegisterClassW, SW_SHOW, SetForegroundWindow,
    ShowWindow, TranslateMessage, ULW_ALPHA, UpdateLayeredWindow, WM_ACTIVATE, WM_CAPTURECHANGED,
    WM_DESTROY, WM_ERASEBKGND, WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE,
    WM_RBUTTONUP, WNDCLASSW, WS_EX_LAYERED, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};
use windows::core::w;

/// Premultiplied BGRA pixel (`0xAARRGGBB` in little-endian memory).
const fn premul(r: u8, g: u8, b: u8, a: u8) -> u32 {
    let a32 = a as u32;
    let pr = (r as u32 * a32 + 127) / 255;
    let pg = (g as u32 * a32 + 127) / 255;
    let pb = (b as u32 * a32 + 127) / 255;
    (a32 << 24) | (pr << 16) | (pg << 8) | pb
}

const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((r as u32) | ((g as u32) << 8) | ((b as u32) << 16))
}

const SCRIM: u32 = premul(14, 17, 21, 118);
/// Virtually invisible (alpha = 1/255) yet still captures pointer events.
const CUTOUT: u32 = 0x0100_0000;
const BREEZE_BLUE: u32 = premul(61, 174, 233, 255);
const WHITE: u32 = premul(255, 255, 255, 255);
const PILL_BG_RGB: COLORREF = rgb(35, 38, 41);
const PILL_BORDER: u32 = premul(76, 84, 92, 255);
const PILL_TEXT_RGB: COLORREF = rgb(239, 240, 241);

struct Surface {
    dc: HDC,
    bmp: HBITMAP,
    old_bmp: windows::Win32::Graphics::Gdi::HGDIOBJ,
    bits: *mut u32,
    w: i32,
    h: i32,
    font: HFONT,
    font_bold: HFONT,
}

// Handles and DIB memory live strictly on the picker thread.
unsafe impl Send for Surface {}

impl Surface {
    unsafe fn new(w: i32, h: i32, dpi: i32) -> Option<Self> {
        unsafe {
            let screen = GetDC(None);
            let dc = CreateCompatibleDC(Some(screen));
            ReleaseDC(None, screen);
            if dc.is_invalid() {
                return None;
            }
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w,
                    biHeight: -h, // top-down DIB
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut raw: *mut core::ffi::c_void = core::ptr::null_mut();
            let Ok(bmp) = CreateDIBSection(
                Some(dc),
                &raw const bmi,
                DIB_RGB_COLORS,
                &raw mut raw,
                None,
                0,
            ) else {
                let _ = DeleteDC(dc);
                return None;
            };
            if raw.is_null() {
                let _ = DeleteObject(bmp.into());
                let _ = DeleteDC(dc);
                return None;
            }
            let old_bmp = SelectObject(dc, bmp.into());
            let px = |v: i32| v * dpi / 96;
            let font = make_font(px(13), 400);
            let font_bold = make_font(px(13), 600);
            Some(Self {
                dc,
                bmp,
                old_bmp,
                bits: raw.cast::<u32>(),
                w,
                h,
                font,
                font_bold,
            })
        }
    }

    fn pixels_mut(&mut self) -> &mut [u32] {
        let len = (self.w as usize).saturating_mul(self.h as usize);
        unsafe { core::slice::from_raw_parts_mut(self.bits, len) }
    }

    fn fill_rect_px(&mut self, left: i32, top: i32, right: i32, bottom: i32, color: u32) {
        let x0 = left.clamp(0, self.w);
        let x1 = right.clamp(0, self.w);
        let y0 = top.clamp(0, self.h);
        let y1 = bottom.clamp(0, self.h);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let stride = self.w as usize;
        let pix = self.pixels_mut();
        for y in y0..y1 {
            let row = y as usize * stride;
            pix[row + x0 as usize..row + x1 as usize].fill(color);
        }
    }

    fn stroke_rect_px(&mut self, r: RECT, thickness: i32, color: u32) {
        let t = thickness.max(1);
        self.fill_rect_px(r.left, r.top, r.right, r.top + t, color);
        self.fill_rect_px(r.left, r.bottom - t, r.right, r.bottom, color);
        self.fill_rect_px(r.left, r.top, r.left + t, r.bottom, color);
        self.fill_rect_px(r.right - t, r.top, r.right, r.bottom, color);
    }

    /// Draws an opaque Breeze HUD pill with crisp `ClearType` text and 1px border.
    unsafe fn draw_pill(&mut self, r: RECT, text: &str, bold: bool) {
        let x0 = r.left.clamp(0, self.w);
        let x1 = r.right.clamp(0, self.w);
        let y0 = r.top.clamp(0, self.h);
        let y1 = r.bottom.clamp(0, self.h);
        if x0 + 4 >= x1 || y0 + 4 >= y1 {
            return;
        }
        let clipped = RECT {
            left: x0,
            top: y0,
            right: x1,
            bottom: y1,
        };
        unsafe {
            let brush = CreateSolidBrush(PILL_BG_RGB);
            FillRect(self.dc, &raw const clipped, brush);
            let _ = DeleteObject(brush.into());

            SetBkMode(self.dc, TRANSPARENT);
            SelectObject(
                self.dc,
                (if bold { self.font_bold } else { self.font }).into(),
            );
            SetTextColor(self.dc, PILL_TEXT_RGB);
            let mut tr = clipped;
            let mut utf16: Vec<u16> = text.encode_utf16().collect();
            DrawTextW(
                self.dc,
                &mut utf16,
                &raw mut tr,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        // GDI FillRect/DrawTextW clears the alpha byte to 0 on 32-bit DIBs:
        // make the opaque pill pixels alpha=255, with a subtle 1px border and
        // 2px rounded corner trim so it floats cleanly over the dim scrim.
        let stride = self.w as usize;
        let pix = self.pixels_mut();
        for y in y0..y1 {
            let row = y as usize * stride;
            for x in x0..x1 {
                let on_corner = (x == x0 || x == x1 - 1) && (y == y0 || y == y1 - 1);
                if on_corner {
                    pix[row + x as usize] = SCRIM;
                    continue;
                }
                let on_edge = x == x0 || x == x1 - 1 || y == y0 || y == y1 - 1;
                if on_edge {
                    pix[row + x as usize] = PILL_BORDER;
                } else {
                    pix[row + x as usize] |= 0xFF00_0000;
                }
            }
        }
    }

    unsafe fn measure_text(&self, text: &str, bold: bool) -> i32 {
        unsafe {
            SelectObject(
                self.dc,
                (if bold { self.font_bold } else { self.font }).into(),
            );
            let mut r = RECT::default();
            let mut utf16: Vec<u16> = text.encode_utf16().collect();
            DrawTextW(
                self.dc,
                &mut utf16,
                &raw mut r,
                DT_CALCRECT | DT_SINGLELINE | DT_LEFT,
            );
            r.right - r.left
        }
    }

    fn destroy(&self) {
        unsafe {
            SelectObject(self.dc, self.old_bmp);
            let _ = DeleteObject(self.bmp.into());
            let _ = DeleteObject(self.font.into());
            let _ = DeleteObject(self.font_bold.into());
            let _ = DeleteDC(self.dc);
        }
    }
}

struct State {
    origin: ScreenRect,
    /// Work area of the monitor where the picker was launched (client coords).
    hint_area: RECT,
    dpi: i32,
    start: Option<(i32, i32)>,
    cur: (i32, i32),
    result: Option<ScreenRect>,
    surface: Option<Surface>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static BUSY: Mutex<bool> = Mutex::new(false);

fn lparam_xy(l: LPARAM) -> (i32, i32) {
    (
        i32::from((l.0 & 0xffff) as i16),
        i32::from(((l.0 >> 16) & 0xffff) as i16),
    )
}

fn sel(s: &State) -> Option<RECT> {
    let (x0, y0) = s.start?;
    let (x1, y1) = s.cur;
    Some(RECT {
        left: x0.min(x1),
        top: y0.min(y1),
        right: x0.max(x1),
        bottom: y0.max(y1),
    })
}

fn rects_overlap(a: RECT, b: RECT) -> bool {
    a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top
}

fn make_font(px: i32, weight: i32) -> HFONT {
    unsafe {
        CreateFontW(
            -px,
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS,
            CLIP_DEFAULT_PRECIS,
            CLEARTYPE_QUALITY,
            0,
            w!("Segoe UI"),
        )
    }
}

/// Renders the entire layered frame (dim scrim, clear cutout, Breeze border,
/// corner ticks, instruction banner, and live size readout) atomically.
unsafe fn present(hwnd: HWND, s: &mut State) {
    let px = |v: i32| v * s.dpi / 96;
    let selection = sel(s);
    let hint_area = s.hint_area;
    let origin = s.origin;
    let Some(surf) = s.surface.as_mut() else {
        return;
    };

    surf.pixels_mut().fill(SCRIM);

    if let Some(r) = selection {
        let w = r.right - r.left;
        let h = r.bottom - r.top;

        // Clear transparent cutout so the game text stays at full brightness.
        if w > 2 && h > 2 {
            surf.fill_rect_px(r.left, r.top, r.right, r.bottom, CUTOUT);
        }

        // High-contrast double frame: 2px Breeze blue outer + 1px crisp white inner.
        let border_w = px(2).max(2);
        surf.stroke_rect_px(r, border_w, BREEZE_BLUE);
        if w > border_w * 2 + 2 && h > border_w * 2 + 2 {
            let inner = RECT {
                left: r.left + border_w,
                top: r.top + border_w,
                right: r.right - border_w,
                bottom: r.bottom - border_w,
            };
            surf.stroke_rect_px(inner, 1, WHITE);
        }

        // Crisp corner accents for precision feel.
        let arm = px(10).min(w / 3).min(h / 3);
        if arm >= 4 {
            let t = border_w + 1;
            // Top-left
            surf.fill_rect_px(r.left, r.top, r.left + arm, r.top + t, BREEZE_BLUE);
            surf.fill_rect_px(r.left, r.top, r.left + t, r.top + arm, BREEZE_BLUE);
            // Top-right
            surf.fill_rect_px(r.right - arm, r.top, r.right, r.top + t, BREEZE_BLUE);
            surf.fill_rect_px(r.right - t, r.top, r.right, r.top + arm, BREEZE_BLUE);
            // Bottom-left
            surf.fill_rect_px(r.left, r.bottom - t, r.left + arm, r.bottom, BREEZE_BLUE);
            surf.fill_rect_px(r.left, r.bottom - arm, r.left + t, r.bottom, BREEZE_BLUE);
            // Bottom-right
            surf.fill_rect_px(r.right - arm, r.bottom - t, r.right, r.bottom, BREEZE_BLUE);
            surf.fill_rect_px(r.right - t, r.bottom - arm, r.right, r.bottom, BREEZE_BLUE);
        }

        // Live dimensions badge (e.g. "640 × 180 px").
        if w >= 2 && h >= 2 {
            let label = format!("{w} \u{00d7} {h} px");
            let tw = unsafe { surf.measure_text(&label, true) };
            let bw = tw + px(16);
            let bh = px(26);
            let gap = px(8);
            let mut bx = r.right - bw;
            if bx < r.left {
                bx = r.left;
            }
            bx = bx.clamp(px(8), surf.w - bw - px(8));
            let mut by = r.bottom + gap;
            if by + bh + px(8) > surf.h {
                by = (r.top - gap - bh).max(px(8));
            }
            let badge = RECT {
                left: bx,
                top: by,
                right: bx + bw,
                bottom: by + bh,
            };
            unsafe { surf.draw_pill(badge, &label, true) };
        }
    }

    // Top-center instruction pill (hides automatically if the drag overlaps it).
    let hint = "Drag to select a capture region   \u{00b7}   Esc or Right-click to cancel";
    let hw = unsafe { surf.measure_text(hint, false) } + px(28);
    let hh = px(32);
    let hx = (hint_area.left + hint_area.right - hw) / 2;
    let hy = hint_area.top + px(18);
    let hint_rect = RECT {
        left: hx,
        top: hy,
        right: hx + hw,
        bottom: hy + hh,
    };
    let padded_hint = RECT {
        left: hint_rect.left - px(8),
        top: hint_rect.top - px(8),
        right: hint_rect.right + px(8),
        bottom: hint_rect.bottom + px(8),
    };
    if selection.is_none_or(|r| !rects_overlap(r, padded_hint)) {
        unsafe { surf.draw_pill(hint_rect, hint, false) };
    }

    let pt_dst = POINT {
        x: origin.x,
        y: origin.y,
    };
    let pt_src = POINT { x: 0, y: 0 };
    let size = SIZE {
        cx: surf.w,
        cy: surf.h,
    };
    let blend = BLENDFUNCTION {
        BlendOp: AC_SRC_OVER as u8,
        BlendFlags: 0,
        SourceConstantAlpha: 255,
        AlphaFormat: AC_SRC_ALPHA as u8,
    };
    unsafe {
        let _ = UpdateLayeredWindow(
            hwnd,
            None,
            Some(&raw const pt_dst),
            Some(&raw const size),
            Some(surf.dc),
            Some(&raw const pt_src),
            COLORREF(0),
            Some(&raw const blend),
            ULW_ALPHA,
        );
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let mut finish = false;
    {
        // try_lock: SetCapture/ReleaseCapture re-enter with WM_CAPTURECHANGED.
        let Ok(mut guard) = STATE.try_lock() else {
            return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
        };
        let Some(s) = guard.as_mut() else {
            return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
        };
        match msg {
            WM_LBUTTONDOWN => {
                let p = lparam_xy(lp);
                tracing::debug!("picker down {p:?}");
                s.start = Some(p);
                s.cur = p;
                unsafe {
                    SetCapture(hwnd);
                    present(hwnd, s);
                }
            }
            WM_MOUSEMOVE if s.start.is_some() => {
                s.cur = lparam_xy(lp);
                unsafe { present(hwnd, s) };
            }
            WM_LBUTTONUP if s.start.is_some() => {
                s.cur = lparam_xy(lp);
                tracing::debug!("picker up {:?}", s.cur);
                unsafe {
                    let _ = ReleaseCapture();
                }
                if let Some(r) = sel(s) {
                    let (w, h) = (r.right - r.left, r.bottom - r.top);
                    if w >= 8 && h >= 8 {
                        s.result = Some(ScreenRect::new(
                            r.left + s.origin.x,
                            r.top + s.origin.y,
                            w,
                            h,
                        ));
                    }
                }
                finish = true;
            }
            WM_RBUTTONUP | WM_LBUTTONUP => finish = true,
            WM_KEYDOWN if wp.0 as u16 == VK_ESCAPE.0 => finish = true,
            WM_CAPTURECHANGED | WM_ACTIVATE => tracing::trace!("picker msg {msg:#x}"),
            WM_ERASEBKGND => return LRESULT(1),
            WM_DESTROY => {
                unsafe { PostQuitMessage(0) };
                return LRESULT(0);
            }
            _ => {}
        }
    }
    if finish {
        unsafe {
            let _ = DestroyWindow(hwnd);
        }
        return LRESULT(0);
    }
    unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
}

/// Lets the user drag a rectangle; `done` gets the screen rect or `None`.
/// Ignored while a picker is already open.
pub fn pick_region(done: impl FnOnce(Option<ScreenRect>) + Send + 'static) {
    {
        let mut busy = BUSY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *busy {
            return;
        }
        *busy = true;
    }
    let spawned = std::thread::Builder::new()
        .name("region-picker".into())
        .spawn(move || {
            let r = unsafe { run() };
            *BUSY
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = false;
            done(r);
        });
    if let Err(e) = spawned {
        tracing::error!("region picker thread: {e}");
        *BUSY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = false;
    }
}

unsafe fn run() -> Option<ScreenRect> {
    let vs = chidoripop_capture::virtual_screen();
    let (dpi, hint_area) = unsafe {
        let screen = GetDC(None);
        let dpi = GetDeviceCaps(Some(screen), LOGPIXELSY).max(96);
        ReleaseDC(None, screen);

        let mut cur = POINT::default();
        let _ = GetCursorPos(&raw mut cur);
        let mut mi = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        let area = if GetMonitorInfoW(MonitorFromPoint(cur, MONITOR_DEFAULTTONEAREST), &raw mut mi)
            .as_bool()
        {
            RECT {
                left: mi.rcWork.left - vs.x,
                top: mi.rcWork.top - vs.y,
                right: mi.rcWork.right - vs.x,
                bottom: mi.rcWork.bottom - vs.y,
            }
        } else {
            RECT {
                left: 0,
                top: 0,
                right: vs.w,
                bottom: vs.h,
            }
        };
        (dpi, area)
    };

    let surface = unsafe { Surface::new(vs.w, vs.h, dpi) };
    *STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(State {
        origin: vs,
        hint_area,
        dpi,
        start: None,
        cur: (0, 0),
        result: None,
        surface,
    });

    unsafe {
        let inst: HINSTANCE = GetModuleHandleW(None).ok()?.into();
        let class = w!("chidoripop_region_picker");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wndproc),
            hInstance: inst,
            hCursor: LoadCursorW(None, IDC_CROSS).ok()?,
            lpszClassName: class,
            ..Default::default()
        };
        RegisterClassW(&raw const wc); // fails harmlessly when already registered
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TOOLWINDOW,
            class,
            w!("Select Region \u{2014} chidoripop"),
            WS_POPUP,
            vs.x,
            vs.y,
            vs.w,
            vs.h,
            None,
            None,
            Some(inst),
            None,
        )
        .ok()?;

        {
            let mut guard = STATE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(s) = guard.as_mut() {
                present(hwnd, s);
            }
        }

        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetForegroundWindow(hwnd);
        let _ = SetFocus(Some(hwnd));
        let mut msg = MSG::default();
        while GetMessageW(&raw mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&raw const msg);
            DispatchMessageW(&raw const msg);
        }
    }

    let state = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some(s) = &state
        && let Some(surf) = &s.surface
    {
        surf.destroy();
    }
    state.and_then(|s| s.result)
}
