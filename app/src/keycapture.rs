//! Reads the next key combo pressed anywhere (for remapping hotkeys from the
//! tray): a low-level keyboard hook on its own thread, removed as soon as a
//! combo is pressed, Esc/Backspace is pressed, or it times out.
//! The combo's key is swallowed so the game doesn't see it; modifiers pass.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;
use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
use windows::Win32::UI::Input::KeyboardAndMouse::*;
use windows::Win32::UI::WindowsAndMessaging::*;

/// What was pressed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Captured {
    /// A combo in the config's format, e.g. "Alt+Shift+Q".
    Combo(String),
    /// Backspace: disable the hotkey.
    Clear,
    /// Esc or timeout.
    Cancel,
}

const CTRL: u8 = 1;
const SHIFT: u8 = 2;
const ALT: u8 = 4;
const WIN: u8 = 8;

static MODS: AtomicU8 = AtomicU8::new(0);
static RESULT: Mutex<Option<Captured>> = Mutex::new(None);
/// Key-ups of swallowed keys are swallowed too.
static SWALLOWED: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Waits (on a new thread) for the next combo and hands it to `done`.
pub fn capture(timeout: Duration, done: impl FnOnce(Captured) + Send + 'static) {
    std::thread::Builder::new()
        .name("keycapture".into())
        .spawn(move || done(run(timeout)))
        .expect("keycapture thread");
}

fn run(timeout: Duration) -> Captured {
    MODS.store(0, Ordering::Relaxed);
    *RESULT.lock().unwrap() = None;
    unsafe {
        let Ok(hook) = SetWindowsHookExW(WH_KEYBOARD_LL, Some(proc), None, 0) else {
            return Captured::Cancel;
        };
        let timer = SetTimer(None, 0, timeout.as_millis() as u32, None);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            if msg.message == WM_TIMER && msg.wParam.0 == timer {
                break;
            }
            DispatchMessageW(&msg);
        }
        let _ = KillTimer(None, timer);
        let _ = UnhookWindowsHookEx(hook);
    }
    SWALLOWED.lock().unwrap().clear();
    RESULT.lock().unwrap().take().unwrap_or(Captured::Cancel)
}

unsafe extern "system" fn proc(code: i32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if code >= 0 {
        let k = unsafe { &*(lp.0 as *const KBDLLHOOKSTRUCT) };
        let down = matches!(wp.0 as u32, WM_KEYDOWN | WM_SYSKEYDOWN);
        let vk = VIRTUAL_KEY(k.vkCode as u16);
        if let Some(bit) = modifier(vk) {
            if down {
                MODS.fetch_or(bit, Ordering::Relaxed);
            } else {
                MODS.fetch_and(!bit, Ordering::Relaxed);
            }
        } else if down {
            if let Some(r) = decide(vk, MODS.load(Ordering::Relaxed)) {
                *RESULT.lock().unwrap() = Some(r);
                unsafe { PostQuitMessage(0) };
            }
            SWALLOWED.lock().unwrap().push(k.vkCode);
            return LRESULT(1);
        } else {
            let mut s = SWALLOWED.lock().unwrap();
            if let Some(i) = s.iter().position(|v| *v == k.vkCode) {
                s.swap_remove(i);
                drop(s);
                return LRESULT(1);
            }
            drop(s);
        }
    }
    unsafe { CallNextHookEx(None, code, wp, lp) }
}

fn modifier(vk: VIRTUAL_KEY) -> Option<u8> {
    match vk {
        VK_CONTROL | VK_LCONTROL | VK_RCONTROL => Some(CTRL),
        VK_SHIFT | VK_LSHIFT | VK_RSHIFT => Some(SHIFT),
        VK_MENU | VK_LMENU | VK_RMENU => Some(ALT),
        VK_LWIN | VK_RWIN => Some(WIN),
        _ => None,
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
    s.push_str(&name);
    Some(Captured::Combo(s))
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
        std::thread::sleep(Duration::from_millis(30));
    }

    /// Injects keys: run alone with `--ignored`.
    #[test]
    #[ignore]
    fn captures_injected_keys() {
        let (tx, rx) = std::sync::mpsc::channel();
        let t = tx.clone();
        capture(Duration::from_secs(3), move |c| t.send(c).unwrap());
        std::thread::sleep(Duration::from_millis(200));
        send(VK_K, false); // plain letter: ignored, keeps waiting
        send(VK_K, true);
        send(VK_MENU, false);
        send(VK_SHIFT, false);
        send(VK_K, false);
        send(VK_K, true);
        send(VK_SHIFT, true);
        send(VK_MENU, true);
        assert_eq!(rx.recv().unwrap(), Captured::Combo("Alt+Shift+K".into()));
        capture(Duration::from_secs(3), move |c| tx.send(c).unwrap());
        std::thread::sleep(Duration::from_millis(200));
        send(VK_ESCAPE, false);
        send(VK_ESCAPE, true);
        assert_eq!(rx.recv().unwrap(), Captured::Cancel);
    }
}
