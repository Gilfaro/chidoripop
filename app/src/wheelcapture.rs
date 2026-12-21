//! Mouse wheel over a Hachidori popup scrolls the popup, not the game.
//!
//! The overlay never takes focus, so the game stays the foreground window,
//! and many engines read the wheel through raw input or `DirectInput`, which
//! follows the foreground window wherever the pointer is. While the pointer is
//! over a popup, a low-level mouse hook (on its own thread, installed only for
//! that time) swallows wheel events, so the game never sees them, and posts
//! them to the overlay's `WebView` window under the pointer instead.

use std::sync::Mutex;
use std::sync::atomic::{AtomicIsize, Ordering};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_CONTROL, VK_SHIFT};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GA_ROOT, GetAncestor, GetMessageW, HC_ACTION, MSG,
    MSLLHOOKSTRUCT, PM_NOREMOVE, PeekMessageW, PostMessageW, PostThreadMessageW, SetWindowsHookExW,
    UnhookWindowsHookEx, WH_MOUSE_LL, WM_MOUSEHWHEEL, WM_MOUSEWHEEL, WM_QUIT, WindowFromPoint,
};

/// The overlay's top-level window; wheel events over it are redirected.
static OVERLAY: AtomicIsize = AtomicIsize::new(0);
/// The hook thread's id while it runs.
static THREAD: Mutex<Option<u32>> = Mutex::new(None);

/// Starts (`on`) or stops redirecting the wheel to `overlay`.
#[allow(
    clippy::significant_drop_tightening,
    reason = "the lock serializes starting and stopping the hook thread"
)]
pub fn set(on: bool, overlay: isize) {
    let mut thread = THREAD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if on {
        OVERLAY.store(overlay, Ordering::Relaxed);
        if thread.is_none() {
            let (tx, rx) = std::sync::mpsc::channel();
            let spawned = std::thread::Builder::new()
                .name("wheelcapture".into())
                .spawn(move || run(&tx));
            if spawned.is_ok() {
                *thread = rx.recv().ok().flatten();
            }
        }
    } else if let Some(id) = thread.take() {
        unsafe {
            let _ = PostThreadMessageW(id, WM_QUIT, WPARAM(0), LPARAM(0));
        }
    }
}

fn run(started: &std::sync::mpsc::Sender<Option<u32>>) {
    unsafe {
        let Ok(hook) = SetWindowsHookExW(WH_MOUSE_LL, Some(proc), None, 0) else {
            tracing::warn!("wheel hook unavailable");
            let _ = started.send(None);
            return;
        };
        // The queue exists once a message function has run: WM_QUIT can't be lost.
        let mut msg = MSG::default();
        let _ = PeekMessageW(&raw mut msg, None, 0, 0, PM_NOREMOVE);
        let _ = started.send(Some(GetCurrentThreadId()));
        while GetMessageW(&raw mut msg, None, 0, 0).as_bool() {
            DispatchMessageW(&raw const msg);
        }
        let _ = UnhookWindowsHookEx(hook);
    }
}

unsafe extern "system" fn proc(code: i32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let kind = wp.0 as u32;
    if code == HC_ACTION as i32 && matches!(kind, WM_MOUSEWHEEL | WM_MOUSEHWHEEL) {
        let m = unsafe { &*(lp.0 as *const MSLLHOOKSTRUCT) };
        if let Some(to) = overlay_window_at(m.pt) {
            let delta = (m.mouseData >> 16) as u16 as usize;
            let mut keys = 0;
            if unsafe { GetAsyncKeyState(i32::from(VK_CONTROL.0)) } < 0 {
                keys |= 0x0008; // MK_CONTROL
            }
            if unsafe { GetAsyncKeyState(i32::from(VK_SHIFT.0)) } < 0 {
                keys |= 0x0004; // MK_SHIFT
            }
            let at = (m.pt.x as u16 as usize) | ((m.pt.y as u16 as usize) << 16);
            unsafe {
                let _ = PostMessageW(
                    Some(to),
                    kind,
                    WPARAM((delta << 16) | keys),
                    LPARAM(at as isize),
                );
            }
            return LRESULT(1);
        }
    }
    unsafe { CallNextHookEx(None, code, wp, lp) }
}

/// The overlay's (`WebView`) window under `pt`, if the overlay is what's there.
fn overlay_window_at(pt: POINT) -> Option<HWND> {
    let overlay = OVERLAY.load(Ordering::Relaxed);
    if overlay == 0 {
        return None;
    }
    unsafe {
        let h = WindowFromPoint(pt);
        (!h.is_invalid() && GetAncestor(h, GA_ROOT).0 as isize == overlay).then_some(h)
    }
}
