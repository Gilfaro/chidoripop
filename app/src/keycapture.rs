//! Reads a new hotkey combo for the tray's Hotkeys menu: a small topmost
//! window that takes the keyboard focus and shows what it is waiting for,
//! the modifiers held so far, and why a key was not taken. Keys reach it as
//! ordinary window messages, so it doesn't depend on a global keyboard hook
//! (which other programs and the input stack can starve or skip).
//! Esc, the close button or the timeout cancel; Backspace clears the hotkey.

use std::sync::Mutex;
use std::time::Duration;
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::KeyboardAndMouse::*;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::w;

/// What was pressed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Captured {
    /// A combo in the config's format, e.g. "Alt+Shift+Q".
    Combo(String),
    /// Backspace: disable the hotkey.
    Clear,
    /// Esc, closed or timed out.
    Cancel,
}

const CTRL: u8 = 1;
const SHIFT: u8 = 2;
const ALT: u8 = 4;
const WIN: u8 = 8;

struct State {
    /// "Capture now".
    action: String,
    /// The combo it has now ("" = none).
    current: String,
    /// Feedback on the last key, or the held modifiers.
    note: String,
    active: bool,
    result: Option<Captured>,
    big: HFONT,
    small: HFONT,
}

// Font handles are plain GDI handles, used only on the window's thread.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static BUSY: Mutex<bool> = Mutex::new(false);

/// Opens the window (on a new thread) and hands the result to `done`.
/// Ignored (Cancel) while one is already open.
pub fn capture(
    action: &str,
    current: &str,
    timeout: Duration,
    done: impl FnOnce(Captured) + Send + 'static,
) {
    {
        let mut busy = BUSY.lock().unwrap();
        if *busy {
            return done(Captured::Cancel);
        }
        *busy = true;
    }
    let (action, current) = (action.to_string(), current.to_string());
    std::thread::Builder::new()
        .name("keycapture".into())
        .spawn(move || {
            let r = unsafe { run(action, current, timeout) };
            *BUSY.lock().unwrap() = false;
            done(r);
        })
        .expect("keycapture thread");
}

fn mods_now() -> u8 {
    let down = |vk: VIRTUAL_KEY| unsafe { GetKeyState(vk.0 as i32) } < 0;
    let mut m = 0;
    if down(VK_CONTROL) {
        m |= CTRL;
    }
    if down(VK_SHIFT) {
        m |= SHIFT;
    }
    if down(VK_MENU) {
        m |= ALT;
    }
    if down(VK_LWIN) || down(VK_RWIN) {
        m |= WIN;
    }
    m
}

fn mods_text(mods: u8) -> String {
    let mut s = String::new();
    for (bit, n) in [
        (CTRL, "Ctrl+"),
        (ALT, "Alt+"),
        (SHIFT, "Shift+"),
        (WIN, "Super+"),
    ] {
        if mods & bit != 0 {
            s.push_str(n);
        }
    }
    s
}

fn is_modifier(vk: VIRTUAL_KEY) -> bool {
    matches!(
        vk,
        VK_CONTROL
            | VK_LCONTROL
            | VK_RCONTROL
            | VK_SHIFT
            | VK_LSHIFT
            | VK_RSHIFT
            | VK_MENU
            | VK_LMENU
            | VK_RMENU
            | VK_LWIN
            | VK_RWIN
    )
}

/// Handles one key-down; true when the window should close.
fn key_down(s: &mut State, vk: VIRTUAL_KEY) -> bool {
    let mods = mods_now();
    if is_modifier(vk) {
        s.note = format!("{}…", mods_text(mods));
        return false;
    }
    match decide(vk, mods) {
        Some(r) => {
            s.result = Some(r);
            true
        }
        None => {
            s.note = match key_name(vk) {
                Some(n) => format!("{n} alone would block typing: add Ctrl, Alt or Shift"),
                None => "that key can't be a hotkey: try another".into(),
            };
            false
        }
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let mut close = false;
    {
        // try_lock: DestroyWindow and painting re-enter.
        let Ok(mut guard) = STATE.try_lock() else {
            return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
        };
        let Some(s) = guard.as_mut() else {
            return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
        };
        match msg {
            WM_KEYDOWN | WM_SYSKEYDOWN => {
                close = key_down(s, VIRTUAL_KEY(wp.0 as u16));
                unsafe {
                    let _ = InvalidateRect(Some(hwnd), None, true);
                }
            }
            WM_KEYUP | WM_SYSKEYUP => {
                let mods = mods_now();
                if is_modifier(VIRTUAL_KEY(wp.0 as u16)) {
                    s.note = if mods == 0 {
                        String::new()
                    } else {
                        format!("{}…", mods_text(mods))
                    };
                    unsafe {
                        let _ = InvalidateRect(Some(hwnd), None, true);
                    }
                }
                // No Alt / F10 menu activation.
                return LRESULT(0);
            }
            WM_CHAR | WM_SYSCHAR | WM_DEADCHAR | WM_SYSDEADCHAR => return LRESULT(0),
            WM_SYSCOMMAND if (wp.0 & 0xfff0) as u32 == SC_KEYMENU => return LRESULT(0),
            WM_ACTIVATE => {
                s.active = (wp.0 & 0xffff) as u32 != WA_INACTIVE;
                unsafe {
                    let _ = InvalidateRect(Some(hwnd), None, true);
                }
            }
            WM_TIMER | WM_CLOSE => {
                s.result.get_or_insert(Captured::Cancel);
                close = true;
            }
            WM_PAINT => unsafe {
                paint(hwnd, s);
                return LRESULT(0);
            },
            WM_DESTROY => {
                unsafe { PostQuitMessage(0) };
                return LRESULT(0);
            }
            _ => {}
        }
    }
    if close {
        unsafe {
            let _ = DestroyWindow(hwnd);
        }
        return LRESULT(0);
    }
    unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
}

unsafe fn paint(hwnd: HWND, s: &State) {
    unsafe {
        let mut ps = PAINTSTRUCT::default();
        let dc = BeginPaint(hwnd, &mut ps);
        let mut rc = RECT::default();
        let _ = GetClientRect(hwnd, &mut rc);
        FillRect(dc, &rc, GetSysColorBrush(COLOR_WINDOW));
        SetBkMode(dc, TRANSPARENT);
        let pad = rc.bottom / 10;
        let line = (rc.bottom - 2 * pad) / 4;
        let row = |i: i32, text: &str, font: HFONT, color: SYS_COLOR_INDEX| {
            SelectObject(dc, font.into());
            SetTextColor(dc, COLORREF(GetSysColor(color)));
            let mut r = RECT {
                left: pad,
                top: pad + i * line,
                right: rc.right - pad,
                bottom: pad + (i + 1) * line,
            };
            let mut t: Vec<u16> = text.encode_utf16().collect();
            DrawTextW(
                dc,
                &mut t,
                &mut r,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            );
        };
        row(
            0,
            &format!("Press the new hotkey for \"{}\"", s.action),
            s.big,
            COLOR_WINDOWTEXT,
        );
        let status = if !s.active {
            "Click this window, then press the hotkey".to_string()
        } else if s.note.is_empty() {
            "Listening… (e.g. Ctrl+Shift+Q, F9)".to_string()
        } else {
            s.note.clone()
        };
        row(1, &status, s.big, COLOR_HOTLIGHT);
        let now = if s.current.is_empty() {
            "none"
        } else {
            &s.current
        };
        row(2, &format!("Now: {now}"), s.small, COLOR_GRAYTEXT);
        row(
            3,
            "Esc: cancel    Backspace: no hotkey",
            s.small,
            COLOR_GRAYTEXT,
        );
        let _ = EndPaint(hwnd, &ps);
    }
}

fn font(px: i32, weight: i32) -> HFONT {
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

unsafe fn run(action: String, current: String, timeout: Duration) -> Captured {
    unsafe {
        let screen = GetDC(None);
        let dpi = GetDeviceCaps(Some(screen), LOGPIXELSY).max(96);
        ReleaseDC(None, screen);
        let px = |v: i32| v * dpi / 96;
        let (big, small) = (font(px(17), 600), font(px(14), 400));
        *STATE.lock().unwrap() = Some(State {
            action,
            current,
            note: String::new(),
            active: false,
            result: None,
            big,
            small,
        });
        let result = window(px, timeout);
        let s = STATE.lock().unwrap().take();
        let _ = DeleteObject(big.into());
        let _ = DeleteObject(small.into());
        if result.is_none() {
            return Captured::Cancel;
        }
        s.and_then(|s| s.result).unwrap_or(Captured::Cancel)
    }
}

/// Shows the window and runs its message loop; None if it couldn't be made.
unsafe fn window(px: impl Fn(i32) -> i32, timeout: Duration) -> Option<()> {
    unsafe {
        let inst: HINSTANCE = GetModuleHandleW(None).ok()?.into();
        let class = w!("chidoripop_hotkey_capture");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wndproc),
            hInstance: inst,
            hCursor: LoadCursorW(None, IDC_ARROW).ok()?,
            lpszClassName: class,
            ..Default::default()
        };
        RegisterClassW(&wc); // fails harmlessly when already registered
        let (style, ex) = (
            WS_POPUP | WS_CAPTION | WS_SYSMENU,
            WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
        );
        let mut r = RECT {
            left: 0,
            top: 0,
            right: px(480),
            bottom: px(150),
        };
        let _ = AdjustWindowRectEx(&mut r, style, false, ex);
        let (w, h) = (r.right - r.left, r.bottom - r.top);
        // Centred on the monitor with the mouse (where the tray menu was).
        let mut cur = POINT::default();
        let _ = GetCursorPos(&mut cur);
        let mut mi = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        let _ = GetMonitorInfoW(MonitorFromPoint(cur, MONITOR_DEFAULTTONEAREST), &mut mi);
        let wa = mi.rcWork;
        let hwnd = CreateWindowExW(
            ex,
            class,
            w!("chidoripop: new hotkey"),
            style,
            wa.left + (wa.right - wa.left - w) / 2,
            wa.top + (wa.bottom - wa.top - h) / 2,
            w,
            h,
            None,
            None,
            Some(inst),
            None,
        )
        .ok()?;
        let _ = ShowWindow(hwnd, SW_SHOW);
        bring_to_front(hwnd);
        SetTimer(Some(hwnd), 1, timeout.as_millis() as u32, None);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            // No TranslateMessage: keys only, no characters.
            DispatchMessageW(&msg);
        }
        Some(())
    }
}

/// Windows only lets the foreground process hand over the keyboard focus;
/// sharing the foreground window's input state for a moment makes this
/// window's request count as the foreground's own.
unsafe fn bring_to_front(hwnd: HWND) {
    use windows::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
    unsafe {
        let fg = GetForegroundWindow();
        let fg_thread = GetWindowThreadProcessId(fg, None);
        let me = GetCurrentThreadId();
        let attach = fg_thread != 0 && fg_thread != me;
        if attach {
            let _ = AttachThreadInput(me, fg_thread, true);
        }
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        let _ = SetFocus(Some(hwnd));
        if attach {
            let _ = AttachThreadInput(me, fg_thread, false);
        }
    }
}

/// The result of pressing `vk` with `mods` held; None = keep waiting
/// (an unnamed key, or a plain key that would steal ordinary typing).
fn decide(vk: VIRTUAL_KEY, mods: u8) -> Option<Captured> {
    if mods == 0 {
        match vk {
            VK_ESCAPE => return Some(Captured::Cancel),
            VK_BACK => return Some(Captured::Clear),
            _ => {}
        }
    }
    let name = key_name(vk)?;
    if mods == 0 && !standalone(vk) {
        return None;
    }
    Some(Captured::Combo(mods_text(mods) + &name))
}

/// Keys fine as a hotkey on their own: nobody types with them.
fn standalone(vk: VIRTUAL_KEY) -> bool {
    (VK_F1.0..=VK_F24.0).contains(&vk.0)
        || matches!(vk, VK_PAUSE | VK_SCROLL | VK_INSERT)
        || (VK_NUMPAD0.0..=VK_DIVIDE.0).contains(&vk.0)
}

/// The key's name as the config (global-hotkey) spells it.
fn key_name(vk: VIRTUAL_KEY) -> Option<String> {
    let v = vk.0;
    if (b'A' as u16..=b'Z' as u16).contains(&v) || (b'0' as u16..=b'9' as u16).contains(&v) {
        return Some((v as u8 as char).to_string());
    }
    if (VK_F1.0..=VK_F24.0).contains(&v) {
        return Some(format!("F{}", v - VK_F1.0 + 1));
    }
    if (VK_NUMPAD0.0..=VK_NUMPAD9.0).contains(&v) {
        return Some(format!("Numpad{}", v - VK_NUMPAD0.0));
    }
    let n = match vk {
        VK_SPACE => "Space",
        VK_TAB => "Tab",
        VK_RETURN => "Enter",
        VK_BACK => "Backspace",
        VK_ESCAPE => "Escape",
        VK_INSERT => "Insert",
        VK_DELETE => "Delete",
        VK_HOME => "Home",
        VK_END => "End",
        VK_PRIOR => "PageUp",
        VK_NEXT => "PageDown",
        VK_LEFT => "ArrowLeft",
        VK_RIGHT => "ArrowRight",
        VK_UP => "ArrowUp",
        VK_DOWN => "ArrowDown",
        VK_PAUSE => "Pause",
        VK_SCROLL => "ScrollLock",
        VK_MULTIPLY => "NumpadMultiply",
        VK_ADD => "NumpadAdd",
        VK_SUBTRACT => "NumpadSubtract",
        VK_DECIMAL => "NumpadDecimal",
        VK_DIVIDE => "NumpadDivide",
        VK_OEM_3 => "Backquote",
        VK_OEM_MINUS => "Minus",
        VK_OEM_PLUS => "Equal",
        VK_OEM_4 => "BracketLeft",
        VK_OEM_6 => "BracketRight",
        VK_OEM_5 => "Backslash",
        VK_OEM_1 => "Semicolon",
        VK_OEM_7 => "Quote",
        VK_OEM_COMMA => "Comma",
        VK_OEM_PERIOD => "Period",
        VK_OEM_2 => "Slash",
        _ => return None,
    };
    Some(n.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use global_hotkey::hotkey::HotKey;

    #[test]
    fn combos_parse_back() {
        for (vk, mods) in [
            (VK_Q, CTRL | SHIFT),
            (VK_F9, 0),
            (VK_OEM_3, ALT),
            (VK_NUMPAD5, 0),
            (VK_SPACE, CTRL | WIN),
            (VK_PRIOR, ALT | SHIFT),
        ] {
            let Some(Captured::Combo(s)) = decide(vk, mods) else {
                panic!("{vk:?}")
            };
            assert!(s.parse::<HotKey>().is_ok(), "{s}");
        }
        assert_eq!(decide(VK_Q, 0), None, "plain letters would steal typing");
        assert_eq!(decide(VK_ESCAPE, 0), Some(Captured::Cancel));
        assert_eq!(decide(VK_BACK, 0), Some(Captured::Clear));
    }
}

#[cfg(test)]
mod live {
    use super::*;

    fn send(vk: VIRTUAL_KEY, up: bool) {
        let i = INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    dwFlags: if up {
                        KEYEVENTF_KEYUP
                    } else {
                        KEYBD_EVENT_FLAGS(0)
                    },
                    ..Default::default()
                },
            },
        };
        unsafe { SendInput(&[i], std::mem::size_of::<INPUT>() as i32) };
        std::thread::sleep(Duration::from_millis(60));
    }

    /// Opens the window and types into it: run alone with `--ignored`.
    #[test]
    #[ignore]
    fn captures_typed_keys() {
        let (tx, rx) = std::sync::mpsc::channel();
        let t = tx.clone();
        capture("Test", "Ctrl+Shift+Q", Duration::from_secs(5), move |c| {
            t.send(c).unwrap()
        });
        std::thread::sleep(Duration::from_millis(400));
        send(VK_K, false); // plain letter: refused, keeps waiting
        send(VK_K, true);
        send(VK_MENU, false);
        send(VK_SHIFT, false);
        send(VK_K, false);
        send(VK_K, true);
        send(VK_SHIFT, true);
        send(VK_MENU, true);
        assert_eq!(rx.recv().unwrap(), Captured::Combo("Alt+Shift+K".into()));
        capture("Test", "", Duration::from_secs(5), move |c| {
            tx.send(c).unwrap()
        });
        std::thread::sleep(Duration::from_millis(400));
        send(VK_ESCAPE, false);
        send(VK_ESCAPE, true);
        assert_eq!(rx.recv().unwrap(), Captured::Cancel);
    }
}
