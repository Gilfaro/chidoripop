//! Region picker: a dimmed, topmost window over the whole virtual desktop;
//! drag a rectangle, Esc / right click cancels. Runs its own message loop
//! on a separate thread so the overlay keeps working.

use chidoripop_capture::ScreenRect;
use std::sync::Mutex;
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    ReleaseCapture, SetCapture, SetFocus, VK_ESCAPE,
};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::w;

#[derive(Default)]
struct State {
    origin: ScreenRect,
    start: Option<(i32, i32)>,
    cur: (i32, i32),
    result: Option<ScreenRect>,
    done: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static BUSY: Mutex<bool> = Mutex::new(false);

fn lparam_xy(l: LPARAM) -> (i32, i32) {
    (
        (l.0 & 0xffff) as i16 as i32,
        ((l.0 >> 16) & 0xffff) as i16 as i32,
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
                unsafe { SetCapture(hwnd) };
            }
            WM_MOUSEMOVE if s.start.is_some() => {
                s.cur = lparam_xy(lp);
                unsafe {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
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
            WM_PAINT => unsafe {
                let mut ps = PAINTSTRUCT::default();
                let dc = BeginPaint(hwnd, &mut ps);
                let mut rc = RECT::default();
                let _ = GetClientRect(hwnd, &mut rc);
                FillRect(dc, &rc, HBRUSH(GetStockObject(BLACK_BRUSH).0));
                if let Some(r) = sel(s) {
                    let white = HBRUSH(GetStockObject(WHITE_BRUSH).0);
                    FrameRect(dc, &r, white);
                    let inner = RECT {
                        left: r.left + 1,
                        top: r.top + 1,
                        right: r.right - 1,
                        bottom: r.bottom - 1,
                    };
                    FrameRect(dc, &inner, white);
                }
                let _ = EndPaint(hwnd, &ps);
                return LRESULT(0);
            },
            WM_ERASEBKGND => return LRESULT(1),
            WM_DESTROY => {
                s.done = true;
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
        let mut busy = BUSY.lock().unwrap();
        if *busy {
            return;
        }
        *busy = true;
    }
    std::thread::spawn(move || {
        let r = unsafe { run() };
        *BUSY.lock().unwrap() = false;
        done(r);
    });
}

unsafe fn run() -> Option<ScreenRect> {
    let vs = chidoripop_capture::virtual_screen();
    *STATE.lock().unwrap() = Some(State {
        origin: vs,
        ..Default::default()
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
        RegisterClassW(&wc); // fails harmlessly when already registered
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TOOLWINDOW,
            class,
            w!("chidoripop: drag the text area"),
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
        let _ = SetLayeredWindowAttributes(hwnd, COLORREF(0), 96, LWA_ALPHA);
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetForegroundWindow(hwnd);
        let _ = SetFocus(Some(hwnd));
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    STATE.lock().unwrap().take().and_then(|s| s.result)
}
