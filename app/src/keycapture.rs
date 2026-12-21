//! Unified "Configure Shortcuts" dialog inspired by the KDE Human Interface
//! Guidelines (`KShortcutsDialog` + `KKeySequenceWidget` + `Kirigami.InlineMessage`).
//!
//! All actions are shown together with human-friendly keycap chips, inline
//! Clear and Restore Default icon buttons, live modifier preview, instant
//! intra-app conflict resolution ("Reassign"), live OS hotkey availability
//! probing (`RegisterHotKey`), light/dark theme detection (KDE Breeze Light /
//! Breeze Dark), and full keyboard navigation.
//!
//! Keys arrive as ordinary window messages so capture never depends on a
//! global keyboard hook.

use global_hotkey::hotkey::HotKey;
use std::sync::Mutex;
use std::sync::atomic::{AtomicIsize, Ordering};
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Dwm::{
    DWM_WINDOW_CORNER_PREFERENCE, DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE,
    DWMWCP_ROUND, DwmSetWindowAttribute,
};
use windows::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS, CreateCompatibleBitmap,
    CreateCompatibleDC, CreateFontW, CreatePen, CreateRoundRectRgn, CreateSolidBrush,
    DEFAULT_CHARSET, DT_CALCRECT, DT_CENTER, DT_END_ELLIPSIS, DT_LEFT, DT_SINGLELINE, DT_VCENTER,
    DeleteDC, DeleteObject, DrawTextW, Ellipse, EndPaint, FillRect, GetDC, GetDeviceCaps,
    GetMonitorInfoW, GetStockObject, HBITMAP, HBRUSH, HDC, HFONT, HPEN, InvalidateRect, LOGPIXELSY,
    LineTo, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint, MoveToEx, NULL_BRUSH,
    NULL_PEN, OUT_DEFAULT_PRECIS, PAINTSTRUCT, PS_SOLID, ReleaseDC, RoundRect, SRCCOPY,
    SelectClipRgn, SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN,
    RegisterHotKey, SetFocus, TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent, UnregisterHotKey,
    VIRTUAL_KEY, VK_ADD, VK_BACK, VK_CONTROL, VK_DECIMAL, VK_DELETE, VK_DIVIDE, VK_DOWN, VK_END,
    VK_ESCAPE, VK_F1, VK_F24, VK_HOME, VK_INSERT, VK_LCONTROL, VK_LEFT, VK_LMENU, VK_LSHIFT,
    VK_LWIN, VK_MENU, VK_MULTIPLY, VK_NEXT, VK_NUMPAD0, VK_NUMPAD9, VK_OEM_1, VK_OEM_2, VK_OEM_3,
    VK_OEM_4, VK_OEM_5, VK_OEM_6, VK_OEM_7, VK_OEM_COMMA, VK_OEM_MINUS, VK_OEM_PERIOD, VK_OEM_PLUS,
    VK_PAUSE, VK_PRIOR, VK_RCONTROL, VK_RETURN, VK_RIGHT, VK_RMENU, VK_RSHIFT, VK_RWIN, VK_S,
    VK_SCROLL, VK_SHIFT, VK_SPACE, VK_SUBTRACT, VK_TAB, VK_UP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AdjustWindowRectEx, BringWindowToTop, CreateWindowExW, DefWindowProcW, DestroyWindow,
    DispatchMessageW, GetClientRect, GetCursorPos, GetForegroundWindow, GetMessageW,
    GetWindowThreadProcessId, ICON_BIG, ICON_SMALL, IDC_ARROW, IDC_HAND, IMAGE_ICON,
    LR_DEFAULTSIZE, LR_SHARED, LoadCursorW, LoadImageW, MSG, PostQuitMessage, RegisterClassW,
    SC_KEYMENU, SW_SHOW, SendMessageW, SetCursor, SetForegroundWindow, ShowWindow, WA_INACTIVE,
    WM_ACTIVATE, WM_CHAR, WM_CLOSE, WM_DEADCHAR, WM_DESTROY, WM_ERASEBKGND, WM_KEYDOWN, WM_KEYUP,
    WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_SETCURSOR, WM_SETICON, WM_SYSCHAR,
    WM_SYSCOMMAND, WM_SYSDEADCHAR, WM_SYSKEYDOWN, WM_SYSKEYUP, WNDCLASSW, WS_CAPTION,
    WS_EX_TOPMOST, WS_POPUP, WS_SYSMENU,
};
use windows::core::{PCWSTR, w};

/// One action row displayed in the Configure Shortcuts dialog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortcutEntry {
    /// Short Title Case action name (e.g. "Capture Now").
    pub label: &'static str,
    /// Concise Sentence case description of what the action does.
    pub description: &'static str,
    /// Current binding in config format (`""` = none).
    pub current: String,
    /// Default binding in config format (used by Reset / Restore Defaults).
    pub default: &'static str,
}

/// Outcome of the Configure Shortcuts dialog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DialogResult {
    /// User accepted the dialog: updated bindings in the same order as `entries`.
    Saved(Vec<String>),
    /// User cancelled or closed the dialog without saving.
    Cancelled,
}

const CTRL: u8 = 1;
const SHIFT: u8 = 2;
const ALT: u8 = 4;
const WIN: u8 = 8;

/// Temporary ID used to test whether Windows lets us register a global hotkey.
const PROBE_HOTKEY_ID: i32 = 0x4350;
/// Win32 `WM_MOUSELEAVE` (lives in `Win32_UI_Controls`).
const WM_MOUSELEAVE: u32 = 0x02A3;

const IDLE_TIP: &str =
    "Tip: In visual novels, Ctrl often skips dialogue \u{2014} Alt or F-keys avoid conflicts.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Control {
    Record(usize),
    Clear(usize),
    Reset(usize),
    ConflictReassign,
    ConflictCancel,
    RestoreDefaults,
    Ok,
    Cancel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BannerKind {
    Info,
    Positive,
    Warning,
    Error,
}

#[derive(Debug, Clone)]
struct Banner {
    kind: BannerKind,
    text: String,
}

#[derive(Debug, Clone)]
struct Conflict {
    target_row: usize,
    owner_row: usize,
    combo: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum KeyDecision {
    Combo(String),
    Clear,
    Cancel,
    BareKeyRejected(String),
    Unsupported,
}

#[derive(Clone, Copy)]
struct Palette {
    window_bg: COLORREF,
    card_bg: COLORREF,
    card_border: COLORREF,
    divider: COLORREF,
    row_hover: COLORREF,
    row_recording: COLORREF,
    text_primary: COLORREF,
    text_secondary: COLORREF,
    text_disabled: COLORREF,
    accent: COLORREF,
    accent_hover: COLORREF,
    accent_pressed: COLORREF,
    accent_text: COLORREF,
    btn_bg: COLORREF,
    btn_hover: COLORREF,
    btn_pressed: COLORREF,
    btn_border: COLORREF,
    keycap_bg: COLORREF,
    keycap_border: COLORREF,
    keycap_shadow: COLORREF,
    info_accent: COLORREF,
    info_bg: COLORREF,
    positive_accent: COLORREF,
    positive_bg: COLORREF,
    warning_accent: COLORREF,
    warning_bg: COLORREF,
    error_accent: COLORREF,
    error_bg: COLORREF,
    tooltip_bg: COLORREF,
    tooltip_border: COLORREF,
    tooltip_text: COLORREF,
}

const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((r as u32) | ((g as u32) << 8) | ((b as u32) << 16))
}

impl Palette {
    const LIGHT: Self = Self {
        window_bg: rgb(239, 240, 241),
        card_bg: rgb(252, 252, 252),
        card_border: rgb(206, 211, 216),
        divider: rgb(228, 232, 236),
        row_hover: rgb(243, 246, 249),
        row_recording: rgb(232, 244, 252),
        text_primary: rgb(35, 38, 41),
        text_secondary: rgb(96, 102, 109),
        text_disabled: rgb(164, 171, 178),
        accent: rgb(61, 174, 233),
        accent_hover: rgb(41, 155, 214),
        accent_pressed: rgb(31, 134, 189),
        accent_text: rgb(255, 255, 255),
        btn_bg: rgb(252, 252, 252),
        btn_hover: rgb(238, 242, 246),
        btn_pressed: rgb(224, 231, 237),
        btn_border: rgb(189, 195, 199),
        keycap_bg: rgb(241, 243, 245),
        keycap_border: rgb(194, 200, 206),
        keycap_shadow: rgb(171, 178, 185),
        info_accent: rgb(61, 174, 233),
        info_bg: rgb(234, 245, 252),
        positive_accent: rgb(39, 174, 96),
        positive_bg: rgb(233, 247, 239),
        warning_accent: rgb(246, 116, 0),
        warning_bg: rgb(254, 244, 232),
        error_accent: rgb(218, 68, 83),
        error_bg: rgb(252, 236, 238),
        tooltip_bg: rgb(35, 38, 41),
        tooltip_border: rgb(67, 73, 79),
        tooltip_text: rgb(245, 247, 249),
    };

    const DARK: Self = Self {
        window_bg: rgb(35, 38, 41),
        card_bg: rgb(42, 46, 50),
        card_border: rgb(67, 73, 79),
        divider: rgb(56, 61, 66),
        row_hover: rgb(49, 54, 59),
        row_recording: rgb(32, 54, 68),
        text_primary: rgb(239, 240, 241),
        text_secondary: rgb(161, 169, 177),
        text_disabled: rgb(104, 112, 120),
        accent: rgb(61, 174, 233),
        accent_hover: rgb(78, 186, 240),
        accent_pressed: rgb(45, 149, 204),
        accent_text: rgb(255, 255, 255),
        btn_bg: rgb(49, 54, 59),
        btn_hover: rgb(59, 65, 71),
        btn_pressed: rgb(39, 43, 47),
        btn_border: rgb(80, 88, 95),
        keycap_bg: rgb(55, 61, 67),
        keycap_border: rgb(88, 96, 104),
        keycap_shadow: rgb(26, 29, 32),
        info_accent: rgb(61, 174, 233),
        info_bg: rgb(33, 48, 59),
        positive_accent: rgb(39, 174, 96),
        positive_bg: rgb(30, 51, 41),
        warning_accent: rgb(246, 116, 0),
        warning_bg: rgb(60, 44, 29),
        error_accent: rgb(218, 68, 83),
        error_bg: rgb(60, 34, 38),
        tooltip_bg: rgb(22, 24, 27),
        tooltip_border: rgb(76, 83, 90),
        tooltip_text: rgb(239, 240, 241),
    };

    const fn banner_colors(&self, kind: BannerKind) -> (COLORREF, COLORREF) {
        match kind {
            BannerKind::Info => (self.info_accent, self.info_bg),
            BannerKind::Positive => (self.positive_accent, self.positive_bg),
            BannerKind::Warning => (self.warning_accent, self.warning_bg),
            BannerKind::Error => (self.error_accent, self.error_bg),
        }
    }
}

struct Fonts {
    title: HFONT,
    label: HFONT,
    body: HFONT,
    small: HFONT,
    keycap: HFONT,
}

impl Fonts {
    fn new(dpi: i32) -> Self {
        let px = |v: i32| v * dpi / 96;
        Self {
            title: make_font(px(17), 600),
            label: make_font(px(14), 600),
            body: make_font(px(13), 400),
            small: make_font(px(12), 400),
            keycap: make_font(px(12), 600),
        }
    }

    fn destroy(&self) {
        unsafe {
            let _ = DeleteObject(self.title.into());
            let _ = DeleteObject(self.label.into());
            let _ = DeleteObject(self.body.into());
            let _ = DeleteObject(self.small.into());
            let _ = DeleteObject(self.keycap.into());
        }
    }
}

struct RowRects {
    row: RECT,
    label: RECT,
    desc: RECT,
    record: RECT,
    clear: RECT,
    reset: RECT,
}

struct Layout {
    dpi: i32,
    width: i32,
    height: i32,
    title: RECT,
    subtitle: RECT,
    card: RECT,
    rows: Vec<RowRects>,
    banner: RECT,
    conflict_reassign: RECT,
    conflict_cancel: RECT,
    footer_y: i32,
    restore_defaults: RECT,
    ok: RECT,
    cancel: RECT,
}

impl Layout {
    fn compute(row_count: usize, dpi: i32) -> Self {
        let px = |v: i32| v * dpi / 96;
        let outer = px(16);
        let width = px(616);
        let card_w = width - 2 * outer;

        let title_top = outer;
        let title_h = px(24);
        let subtitle_top = title_top + title_h + px(3);
        let subtitle_h = px(18);

        let card_top = subtitle_top + subtitle_h + px(14);
        let row_h = px(56);
        let card_h = row_h * row_count as i32;
        let card = RECT {
            left: outer,
            top: card_top,
            right: outer + card_w,
            bottom: card_top + card_h,
        };

        let icon_btn = px(28);
        let rec_w = px(188);
        let rec_h = px(32);
        let gap_sm = px(6);
        let gap_md = px(8);
        let pad_x = px(14);

        let mut rows = Vec::with_capacity(row_count);
        for i in 0..row_count {
            let top = card_top + i as i32 * row_h;
            let bottom = top + row_h;
            let row = RECT {
                left: card.left,
                top,
                right: card.right,
                bottom,
            };

            let reset_right = card.right - pad_x;
            let reset_left = reset_right - icon_btn;
            let icon_top = top + (row_h - icon_btn) / 2;
            let reset = RECT {
                left: reset_left,
                top: icon_top,
                right: reset_right,
                bottom: icon_top + icon_btn,
            };

            let clear_right = reset_left - gap_sm;
            let clear_left = clear_right - icon_btn;
            let clear = RECT {
                left: clear_left,
                top: icon_top,
                right: clear_right,
                bottom: icon_top + icon_btn,
            };

            let rec_right = clear_left - gap_md;
            let rec_left = rec_right - rec_w;
            let rec_top = top + (row_h - rec_h) / 2;
            let record = RECT {
                left: rec_left,
                top: rec_top,
                right: rec_right,
                bottom: rec_top + rec_h,
            };

            let text_left = card.left + pad_x;
            let text_right = rec_left - px(12);
            let label = RECT {
                left: text_left,
                top: top + px(9),
                right: text_right,
                bottom: top + px(29),
            };
            let desc = RECT {
                left: text_left,
                top: top + px(29),
                right: text_right,
                bottom: top + px(47),
            };

            rows.push(RowRects {
                row,
                label,
                desc,
                record,
                clear,
                reset,
            });
        }

        let banner_top = card.bottom + px(12);
        let banner_h = px(44);
        let banner = RECT {
            left: outer,
            top: banner_top,
            right: width - outer,
            bottom: banner_top + banner_h,
        };

        let inline_h = px(26);
        let inline_top = banner_top + (banner_h - inline_h) / 2;
        let cc_w = px(64);
        let cr_w = px(78);
        let conflict_cancel = RECT {
            left: banner.right - px(10) - cc_w,
            top: inline_top,
            right: banner.right - px(10),
            bottom: inline_top + inline_h,
        };
        let conflict_reassign = RECT {
            left: conflict_cancel.left - gap_sm - cr_w,
            top: inline_top,
            right: conflict_cancel.left - gap_sm,
            bottom: inline_top + inline_h,
        };

        let footer_y = banner.bottom + px(14);
        let footer_h = px(58);
        let btn_h = px(32);
        let btn_top = footer_y + (footer_h - btn_h) / 2;
        let restore_w = px(132);
        let action_w = px(86);

        let restore_defaults = RECT {
            left: outer,
            top: btn_top,
            right: outer + restore_w,
            bottom: btn_top + btn_h,
        };
        let cancel = RECT {
            left: width - outer - action_w,
            top: btn_top,
            right: width - outer,
            bottom: btn_top + btn_h,
        };
        let ok = RECT {
            left: cancel.left - gap_md - action_w,
            top: btn_top,
            right: cancel.left - gap_md,
            bottom: btn_top + btn_h,
        };

        let height = footer_y + footer_h;

        Self {
            dpi,
            width,
            height,
            title: RECT {
                left: outer,
                top: title_top,
                right: width - outer,
                bottom: title_top + title_h,
            },
            subtitle: RECT {
                left: outer,
                top: subtitle_top,
                right: width - outer,
                bottom: subtitle_top + subtitle_h,
            },
            card,
            rows,
            banner,
            conflict_reassign,
            conflict_cancel,
            footer_y,
            restore_defaults,
            ok,
            cancel,
        }
    }

    fn px(&self, v: i32) -> i32 {
        v * self.dpi / 96
    }

    fn rect_of(&self, c: Control) -> RECT {
        match c {
            Control::Record(i) => self.rows[i].record,
            Control::Clear(i) => self.rows[i].clear,
            Control::Reset(i) => self.rows[i].reset,
            Control::ConflictReassign => self.conflict_reassign,
            Control::ConflictCancel => self.conflict_cancel,
            Control::RestoreDefaults => self.restore_defaults,
            Control::Ok => self.ok,
            Control::Cancel => self.cancel,
        }
    }
}

struct State {
    entries: Vec<ShortcutEntry>,
    values: Vec<String>,
    recording: Option<usize>,
    held_mods: u8,
    conflict: Option<Conflict>,
    banner: Banner,
    hovered: Option<Control>,
    hovered_row: Option<usize>,
    pressed: Option<Control>,
    focused: Option<Control>,
    show_focus: bool,
    tracking_leave: bool,
    active: bool,
    result: Option<DialogResult>,
    layout: Layout,
    palette: Palette,
    fonts: Fonts,
}

// Font handles are plain GDI handles, created and used solely on the dialog thread.
unsafe impl Send for State {}

impl State {
    fn any_non_default(&self) -> bool {
        self.entries
            .iter()
            .zip(&self.values)
            .any(|(e, v)| !same_hotkey(v, e.default))
    }

    fn is_row_modified(&self, i: usize) -> bool {
        !same_hotkey(&self.values[i], &self.entries[i].current)
    }

    fn is_row_non_default(&self, i: usize) -> bool {
        !same_hotkey(&self.values[i], self.entries[i].default)
    }

    fn is_enabled(&self, c: Control) -> bool {
        match c {
            Control::Record(_) | Control::Ok | Control::Cancel => true,
            Control::Clear(i) => !self.values[i].trim().is_empty(),
            Control::Reset(i) => self.is_row_non_default(i),
            Control::ConflictReassign | Control::ConflictCancel => self.conflict.is_some(),
            Control::RestoreDefaults => self.any_non_default(),
        }
    }

    fn focus_order(&self) -> Vec<Control> {
        let mut list = Vec::with_capacity(self.entries.len() * 3 + 5);
        for i in 0..self.entries.len() {
            for c in [Control::Record(i), Control::Clear(i), Control::Reset(i)] {
                if self.is_enabled(c) {
                    list.push(c);
                }
            }
        }
        for c in [
            Control::ConflictReassign,
            Control::ConflictCancel,
            Control::RestoreDefaults,
            Control::Ok,
            Control::Cancel,
        ] {
            if self.is_enabled(c) {
                list.push(c);
            }
        }
        list
    }

    fn hit_test(&self, x: i32, y: i32) -> (Option<Control>, Option<usize>) {
        let row = self
            .layout
            .rows
            .iter()
            .position(|r| pt_in_rect(r.row, x, y));

        if let Some(i) = row {
            let rr = &self.layout.rows[i];
            if pt_in_rect(rr.record, x, y) {
                return (Some(Control::Record(i)), Some(i));
            }
            if pt_in_rect(rr.clear, x, y) {
                return (Some(Control::Clear(i)), Some(i));
            }
            if pt_in_rect(rr.reset, x, y) {
                return (Some(Control::Reset(i)), Some(i));
            }
        }
        if self.conflict.is_some() {
            if pt_in_rect(self.layout.conflict_reassign, x, y) {
                return (Some(Control::ConflictReassign), None);
            }
            if pt_in_rect(self.layout.conflict_cancel, x, y) {
                return (Some(Control::ConflictCancel), None);
            }
        }
        if pt_in_rect(self.layout.restore_defaults, x, y) {
            return (Some(Control::RestoreDefaults), None);
        }
        if pt_in_rect(self.layout.ok, x, y) {
            return (Some(Control::Ok), None);
        }
        if pt_in_rect(self.layout.cancel, x, y) {
            return (Some(Control::Cancel), None);
        }
        (None, row)
    }

    fn start_recording(&mut self, row: usize) {
        self.conflict = None;
        self.recording = Some(row);
        self.held_mods = 0;
        self.focused = Some(Control::Record(row));
        self.banner = Banner {
            kind: BannerKind::Info,
            text: format!(
                "Press the new shortcut for \"{}\". Esc cancels; Backspace clears.",
                self.entries[row].label
            ),
        };
    }

    fn stop_recording(&mut self, idle_message: Option<Banner>) {
        self.recording = None;
        self.held_mods = 0;
        if let Some(b) = idle_message {
            self.banner = b;
        } else {
            self.banner = Banner {
                kind: BannerKind::Info,
                text: IDLE_TIP.into(),
            };
        }
    }

    /// Executes a button action; returns `true` when the dialog should close.
    fn activate(&mut self, c: Control) -> bool {
        if !self.is_enabled(c) {
            return false;
        }
        match c {
            Control::Record(i) => {
                if self.recording == Some(i) {
                    self.stop_recording(None);
                } else {
                    self.start_recording(i);
                }
                false
            }
            Control::Clear(i) => {
                self.conflict = None;
                self.recording = None;
                self.held_mods = 0;
                self.values[i].clear();
                self.banner = Banner {
                    kind: BannerKind::Info,
                    text: format!("Cleared shortcut for \"{}\".", self.entries[i].label),
                };
                if self.focused == Some(Control::Clear(i)) {
                    self.focused = Some(Control::Record(i));
                }
                false
            }
            Control::Reset(i) => {
                self.conflict = None;
                self.recording = None;
                self.held_mods = 0;
                let def = self.entries[i].default.to_string();
                if let Some(owner) = self.find_conflict(i, &def) {
                    self.set_conflict(i, owner, def);
                } else {
                    self.values[i] = def;
                    self.banner = Banner {
                        kind: BannerKind::Info,
                        text: format!(
                            "Restored default ({}) for \"{}\".",
                            format_combo_inline(self.entries[i].default),
                            self.entries[i].label
                        ),
                    };
                    if self.focused == Some(Control::Reset(i)) {
                        self.focused = Some(Control::Record(i));
                    }
                }
                false
            }
            Control::ConflictReassign => {
                if let Some(cf) = self.conflict.take() {
                    self.values[cf.owner_row].clear();
                    self.values[cf.target_row].clone_from(&cf.combo);
                    self.focused = Some(Control::Record(cf.target_row));
                    self.banner = Banner {
                        kind: BannerKind::Positive,
                        text: format!(
                            "Reassigned {} to \"{}\". \"{}\" is now unassigned.",
                            format_combo_inline(&cf.combo),
                            self.entries[cf.target_row].label,
                            self.entries[cf.owner_row].label
                        ),
                    };
                }
                false
            }
            Control::ConflictCancel => {
                if let Some(cf) = self.conflict.take() {
                    self.focused = Some(Control::Record(cf.target_row));
                }
                self.banner = Banner {
                    kind: BannerKind::Info,
                    text: IDLE_TIP.into(),
                };
                false
            }
            Control::RestoreDefaults => {
                self.conflict = None;
                self.recording = None;
                self.held_mods = 0;
                for (val, entry) in self.values.iter_mut().zip(&self.entries) {
                    *val = entry.default.to_string();
                }
                self.banner = Banner {
                    kind: BannerKind::Info,
                    text: "All shortcuts reset to defaults. Click OK to save.".into(),
                };
                if self.focused == Some(Control::RestoreDefaults) {
                    self.focused = Some(Control::Ok);
                }
                false
            }
            Control::Ok => {
                self.result = Some(DialogResult::Saved(self.values.clone()));
                true
            }
            Control::Cancel => {
                self.result = Some(DialogResult::Cancelled);
                true
            }
        }
    }

    fn find_conflict(&self, target_row: usize, combo: &str) -> Option<usize> {
        if combo.trim().is_empty() {
            return None;
        }
        self.values
            .iter()
            .enumerate()
            .find(|(idx, v)| *idx != target_row && same_hotkey(v, combo))
            .map(|(idx, _)| idx)
    }

    fn set_conflict(&mut self, target_row: usize, owner_row: usize, combo: String) {
        let shown = format_combo_inline(&combo);
        self.banner = Banner {
            kind: BannerKind::Warning,
            text: format!(
                "{shown} is already assigned to \"{}\".",
                self.entries[owner_row].label
            ),
        };
        self.conflict = Some(Conflict {
            target_row,
            owner_row,
            combo,
        });
        self.focused = Some(Control::ConflictReassign);
    }

    /// Handles a key-down message; returns `true` when the dialog should close.
    fn on_key_down(&mut self, vk: VIRTUAL_KEY) -> bool {
        let mods = mods_now();

        if let Some(row) = self.recording {
            if is_modifier(vk) {
                self.held_mods = mods;
                return false;
            }
            match decide(vk, mods) {
                KeyDecision::Cancel => {
                    self.stop_recording(None);
                }
                KeyDecision::Clear => {
                    self.values[row].clear();
                    let label = self.entries[row].label;
                    self.stop_recording(Some(Banner {
                        kind: BannerKind::Info,
                        text: format!("Cleared shortcut for \"{label}\"."),
                    }));
                }
                KeyDecision::BareKeyRejected(name) => {
                    self.held_mods = 0;
                    self.banner = Banner {
                        kind: BannerKind::Warning,
                        text: format!(
                            "{name} alone would block typing. Add Ctrl, Alt, or Shift, or use an F-key."
                        ),
                    };
                }
                KeyDecision::Unsupported => {
                    self.held_mods = 0;
                    self.banner = Banner {
                        kind: BannerKind::Warning,
                        text: "That key cannot be used as a global shortcut. Try another.".into(),
                    };
                }
                KeyDecision::Combo(combo) => {
                    self.held_mods = 0;
                    if let Some(owner) = self.find_conflict(row, &combo) {
                        self.recording = None;
                        self.set_conflict(row, owner, combo);
                        return false;
                    }
                    if !probe_os_available(vk, mods) {
                        let shown = format_combo_inline(&combo);
                        self.banner = Banner {
                            kind: BannerKind::Error,
                            text: format!(
                                "{shown} is already in use by another application. Try a different shortcut."
                            ),
                        };
                        return false;
                    }
                    let shown = format_combo_inline(&combo);
                    self.values[row] = combo;
                    let label = self.entries[row].label;
                    self.stop_recording(Some(Banner {
                        kind: BannerKind::Positive,
                        text: format!("Set \"{label}\" to {shown}."),
                    }));
                }
            }
            return false;
        }

        // Standard dialog keyboard navigation (KDE HIG accessibility).
        self.show_focus = true;
        match vk {
            VK_ESCAPE => {
                if self.conflict.is_some() {
                    return self.activate(Control::ConflictCancel);
                }
                self.result = Some(DialogResult::Cancelled);
                true
            }
            VK_S | VK_RETURN if mods == CTRL => self.activate(Control::Ok),
            VK_RETURN | VK_SPACE => {
                if let Some(c) = self.focused {
                    self.activate(c)
                } else if vk == VK_RETURN {
                    self.activate(Control::Ok)
                } else {
                    false
                }
            }
            VK_TAB => {
                let order = self.focus_order();
                if !order.is_empty() {
                    let back = (mods & SHIFT) != 0;
                    let next = match self
                        .focused
                        .and_then(|f| order.iter().position(|x| *x == f))
                    {
                        Some(idx) if back => (idx + order.len() - 1) % order.len(),
                        Some(idx) => (idx + 1) % order.len(),
                        None if back => order.len() - 1,
                        None => 0,
                    };
                    self.focused = Some(order[next]);
                }
                false
            }
            VK_UP | VK_DOWN => {
                let down = vk == VK_DOWN;
                let n = self.entries.len();
                if n > 0 {
                    let cur_row = match self.focused {
                        Some(Control::Record(i) | Control::Clear(i) | Control::Reset(i)) => Some(i),
                        _ => None,
                    };
                    let next = match cur_row {
                        Some(i) if down => (i + 1) % n,
                        Some(i) => (i + n - 1) % n,
                        None if down => 0,
                        None => n - 1,
                    };
                    self.focused = Some(Control::Record(next));
                }
                false
            }
            VK_LEFT | VK_RIGHT => {
                let order = self.focus_order();
                if !order.is_empty() {
                    let back = vk == VK_LEFT;
                    let next = match self
                        .focused
                        .and_then(|f| order.iter().position(|x| *x == f))
                    {
                        Some(idx) if back => (idx + order.len() - 1) % order.len(),
                        Some(idx) => (idx + 1) % order.len(),
                        None => 0,
                    };
                    self.focused = Some(order[next]);
                }
                false
            }
            _ => false,
        }
    }

    fn on_key_up(&mut self, vk: VIRTUAL_KEY) {
        if self.recording.is_some() && is_modifier(vk) {
            self.held_mods = mods_now();
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static BUSY: Mutex<bool> = Mutex::new(false);
static OPEN_HWND: AtomicIsize = AtomicIsize::new(0);

/// If the Configure Shortcuts dialog is currently open, brings it to the front.
pub fn focus_existing() {
    let h = OPEN_HWND.load(Ordering::Relaxed);
    if h != 0 {
        unsafe { bring_to_front(HWND(h as *mut _)) };
    }
}

/// Opens the Configure Shortcuts dialog on its own thread and hands the result
/// to `done`. If a dialog is already open, brings it to the front instead of
/// opening a second one.
pub fn open_dialog(entries: Vec<ShortcutEntry>, done: impl FnOnce(DialogResult) + Send + 'static) {
    {
        let mut busy = BUSY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *busy {
            drop(busy);
            focus_existing();
            return;
        }
        *busy = true;
    }
    let spawned = std::thread::Builder::new()
        .name("shortcuts-dialog".into())
        .spawn(move || {
            let r = unsafe { run_dialog(entries) };
            OPEN_HWND.store(0, Ordering::Relaxed);
            *BUSY
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = false;
            done(r);
        });
    if let Err(e) = spawned {
        tracing::error!("shortcuts dialog thread: {e}");
        OPEN_HWND.store(0, Ordering::Relaxed);
        *BUSY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = false;
    }
}

/// Checks whether Windows is currently set to Dark Mode for apps.
fn system_dark_mode() -> bool {
    let mut value: u32 = 1;
    let mut size = std::mem::size_of::<u32>() as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            w!(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"),
            w!("AppsUseLightTheme"),
            RRF_RT_REG_DWORD,
            None,
            Some((&raw mut value).cast()),
            Some(&raw mut size),
        )
    };
    status.is_ok() && value == 0
}

fn mods_now() -> u8 {
    let down = |vk: VIRTUAL_KEY| unsafe { GetKeyState(i32::from(vk.0)) } < 0;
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

fn mods_to_win32(mods: u8) -> HOT_KEY_MODIFIERS {
    let mut f = MOD_NOREPEAT;
    if mods & CTRL != 0 {
        f |= MOD_CONTROL;
    }
    if mods & ALT != 0 {
        f |= MOD_ALT;
    }
    if mods & SHIFT != 0 {
        f |= MOD_SHIFT;
    }
    if mods & WIN != 0 {
        f |= MOD_WIN;
    }
    f
}

/// Probes whether Windows currently allows registering `(vk, mods)` as a
/// global hotkey (immediately unregisters it if available).
fn probe_os_available(vk: VIRTUAL_KEY, mods: u8) -> bool {
    unsafe {
        if RegisterHotKey(None, PROBE_HOTKEY_ID, mods_to_win32(mods), u32::from(vk.0)).is_ok() {
            let _ = UnregisterHotKey(None, PROBE_HOTKEY_ID);
            true
        } else {
            false
        }
    }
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

/// Compares two hotkey strings canonically.
pub fn same_hotkey(a: &str, b: &str) -> bool {
    let (at, bt) = (a.trim(), b.trim());
    if at.is_empty() && bt.is_empty() {
        return true;
    }
    if at.is_empty() || bt.is_empty() {
        return false;
    }
    match (at.parse::<HotKey>(), bt.parse::<HotKey>()) {
        (Ok(x), Ok(y)) => x.id() == y.id(),
        _ => at.eq_ignore_ascii_case(bt),
    }
}

/// Converts one config key token into a clean human-readable keycap label.
fn pretty_token(token: &str) -> String {
    match token {
        "Super" | "Meta" => "Win".into(),
        "ArrowLeft" => "\u{2190}".into(),
        "ArrowRight" => "\u{2192}".into(),
        "ArrowUp" => "\u{2191}".into(),
        "ArrowDown" => "\u{2193}".into(),
        "PageUp" => "PgUp".into(),
        "PageDown" => "PgDn".into(),
        "ScrollLock" => "ScrLk".into(),
        "Insert" => "Ins".into(),
        "Delete" => "Del".into(),
        "Backspace" => "Bksp".into(),
        "Backquote" => "`".into(),
        "Minus" => "-".into(),
        "Equal" => "=".into(),
        "BracketLeft" => "[".into(),
        "BracketRight" => "]".into(),
        "Backslash" => "\\".into(),
        "Semicolon" => ";".into(),
        "Quote" => "'".into(),
        "Comma" => ",".into(),
        "Period" => ".".into(),
        "Slash" => "/".into(),
        "NumpadMultiply" => "Num *".into(),
        "NumpadAdd" => "Num +".into(),
        "NumpadSubtract" => "Num -".into(),
        "NumpadDecimal" => "Num .".into(),
        "NumpadDivide" => "Num /".into(),
        other => other
            .strip_prefix("Numpad")
            .map_or_else(|| other.to_string(), |d| format!("Num {d}")),
    }
}

/// Splits a combo like `"Ctrl+Shift+ArrowLeft"` into keycap labels.
fn display_tokens(combo: &str) -> Vec<String> {
    combo
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(pretty_token)
        .collect()
}

/// Formats a combo for prose/tooltips, e.g. `"Ctrl+Shift+←"`.
fn format_combo_inline(combo: &str) -> String {
    let tokens = display_tokens(combo);
    if tokens.is_empty() {
        "None".into()
    } else {
        tokens.join("+")
    }
}

fn pt_in_rect(r: RECT, x: i32, y: i32) -> bool {
    x >= r.left && x < r.right && y >= r.top && y < r.bottom
}

fn lparam_xy(lp: LPARAM) -> (i32, i32) {
    (
        i32::from((lp.0 & 0xffff) as i16),
        i32::from(((lp.0 >> 16) & 0xffff) as i16),
    )
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let mut close = false;
    let mut repaint = false;
    {
        // try_lock: DestroyWindow and painting can re-enter.
        let Ok(mut guard) = STATE.try_lock() else {
            return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
        };
        let Some(s) = guard.as_mut() else {
            return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
        };

        match msg {
            WM_KEYDOWN | WM_SYSKEYDOWN => {
                close = s.on_key_down(VIRTUAL_KEY(wp.0 as u16));
                repaint = true;
                // Swallow Alt+F4 and other system combos while recording.
                if msg == WM_SYSKEYDOWN && !close {
                    drop(guard);
                    unsafe {
                        let _ = InvalidateRect(Some(hwnd), None, false);
                    }
                    return LRESULT(0);
                }
            }
            WM_KEYUP | WM_SYSKEYUP => {
                s.on_key_up(VIRTUAL_KEY(wp.0 as u16));
                repaint = true;
                if msg == WM_SYSKEYUP {
                    drop(guard);
                    unsafe {
                        let _ = InvalidateRect(Some(hwnd), None, false);
                    }
                    return LRESULT(0);
                }
            }
            WM_CHAR | WM_SYSCHAR | WM_DEADCHAR | WM_SYSDEADCHAR => return LRESULT(0),
            WM_SYSCOMMAND if (wp.0 & 0xfff0) as u32 == SC_KEYMENU => return LRESULT(0),
            WM_MOUSEMOVE => {
                if !s.tracking_leave {
                    let mut tme = TRACKMOUSEEVENT {
                        cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                        dwFlags: TME_LEAVE,
                        hwndTrack: hwnd,
                        dwHoverTime: 0,
                    };
                    if unsafe { TrackMouseEvent(&raw mut tme) }.is_ok() {
                        s.tracking_leave = true;
                    }
                }
                let (x, y) = lparam_xy(lp);
                let (hit, row) = s.hit_test(x, y);
                if hit != s.hovered || row != s.hovered_row {
                    s.hovered = hit;
                    s.hovered_row = row;
                    repaint = true;
                }
            }
            WM_MOUSELEAVE => {
                s.tracking_leave = false;
                if s.hovered.is_some() || s.hovered_row.is_some() {
                    s.hovered = None;
                    s.hovered_row = None;
                    repaint = true;
                }
            }
            WM_SETCURSOR => {
                let over_button = s.hovered.is_some_and(|c| s.is_enabled(c));
                let cur = if over_button { IDC_HAND } else { IDC_ARROW };
                if let Ok(h) = unsafe { LoadCursorW(None, cur) } {
                    unsafe { SetCursor(Some(h)) };
                    return LRESULT(1);
                }
            }
            WM_LBUTTONDOWN => {
                let (x, y) = lparam_xy(lp);
                let (hit, _) = s.hit_test(x, y);
                s.show_focus = false;
                if let Some(c) = hit
                    && s.is_enabled(c)
                {
                    s.pressed = Some(c);
                    repaint = true;
                } else if s.recording.is_some() {
                    s.stop_recording(None);
                    repaint = true;
                }
            }
            WM_LBUTTONUP => {
                let (x, y) = lparam_xy(lp);
                let (hit, _) = s.hit_test(x, y);
                let was = s.pressed.take();
                if let Some(c) = was
                    && hit == Some(c)
                {
                    s.focused = Some(c);
                    close = s.activate(c);
                }
                repaint = true;
            }
            WM_ACTIVATE => {
                s.active = (wp.0 & 0xffff) as u32 != WA_INACTIVE;
                if !s.active {
                    s.held_mods = 0;
                    s.pressed = None;
                }
                repaint = true;
            }
            WM_CLOSE => {
                s.result.get_or_insert(DialogResult::Cancelled);
                close = true;
            }
            WM_ERASEBKGND => return LRESULT(1),
            WM_PAINT => {
                unsafe { paint(hwnd, s) };
                return LRESULT(0);
            }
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
    if repaint {
        unsafe {
            let _ = InvalidateRect(Some(hwnd), None, false);
        }
    }
    unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
}

// ---------------------------------------------------------------------------
// Double-buffered GDI painting (KDE Breeze Light / Dark aesthetic)
// ---------------------------------------------------------------------------

unsafe fn fill_solid(dc: HDC, r: RECT, color: COLORREF) {
    unsafe {
        let brush = CreateSolidBrush(color);
        FillRect(dc, &raw const r, brush);
        let _ = DeleteObject(brush.into());
    }
}

unsafe fn round_box(
    dc: HDC,
    r: RECT,
    radius: i32,
    fill: Option<COLORREF>,
    stroke: Option<(COLORREF, i32)>,
) {
    unsafe {
        let brush_owned: Option<HBRUSH> = fill.map(|c| CreateSolidBrush(c));
        let old_brush = match brush_owned {
            Some(b) => SelectObject(dc, b.into()),
            None => SelectObject(dc, GetStockObject(NULL_BRUSH)),
        };
        let pen_owned: Option<HPEN> = stroke.map(|(c, w)| CreatePen(PS_SOLID, w.max(1), c));
        let old_pen = match pen_owned {
            Some(p) => SelectObject(dc, p.into()),
            None => SelectObject(dc, GetStockObject(NULL_PEN)),
        };
        let d = radius * 2;
        let _ = RoundRect(dc, r.left, r.top, r.right, r.bottom, d, d);
        SelectObject(dc, old_brush);
        SelectObject(dc, old_pen);
        if let Some(b) = brush_owned {
            let _ = DeleteObject(b.into());
        }
        if let Some(p) = pen_owned {
            let _ = DeleteObject(p.into());
        }
    }
}

unsafe fn draw_text(
    dc: HDC,
    text: &str,
    mut r: RECT,
    font: HFONT,
    color: COLORREF,
    flags: windows::Win32::Graphics::Gdi::DRAW_TEXT_FORMAT,
) {
    unsafe {
        SelectObject(dc, font.into());
        SetTextColor(dc, color);
        let mut utf16: Vec<u16> = text.encode_utf16().collect();
        DrawTextW(dc, &mut utf16, &raw mut r, flags);
    }
}

unsafe fn measure_text_width(dc: HDC, text: &str, font: HFONT) -> i32 {
    unsafe {
        SelectObject(dc, font.into());
        let mut r = RECT::default();
        let mut utf16: Vec<u16> = text.encode_utf16().collect();
        DrawTextW(
            dc,
            &mut utf16,
            &raw mut r,
            DT_CALCRECT | DT_SINGLELINE | DT_LEFT,
        );
        r.right - r.left
    }
}

unsafe fn draw_line(dc: HDC, x0: i32, y0: i32, x1: i32, y1: i32, color: COLORREF, width: i32) {
    unsafe {
        let pen = CreatePen(PS_SOLID, width.max(1), color);
        let old = SelectObject(dc, pen.into());
        let _ = MoveToEx(dc, x0, y0, None);
        let _ = LineTo(dc, x1, y1);
        SelectObject(dc, old);
        let _ = DeleteObject(pen.into());
    }
}

/// Draws a crisp geometric `×` clear icon centered in `r`.
unsafe fn draw_clear_icon(dc: HDC, r: RECT, color: COLORREF, dpi: i32) {
    let cx = i32::midpoint(r.left, r.right);
    let cy = i32::midpoint(r.top, r.bottom);
    let half = (4 * dpi / 96).max(3);
    let stroke = (dpi / 72).max(1);
    unsafe {
        draw_line(
            dc,
            cx - half,
            cy - half,
            cx + half,
            cy + half,
            color,
            stroke,
        );
        draw_line(
            dc,
            cx + half,
            cy - half,
            cx - half,
            cy + half,
            color,
            stroke,
        );
    }
}

/// Draws a crisp geometric undo/reset arrow icon centered in `r`.
unsafe fn draw_reset_icon(dc: HDC, r: RECT, color: COLORREF, dpi: i32) {
    let cx = i32::midpoint(r.left, r.right);
    let cy = i32::midpoint(r.top, r.bottom);
    let rad = (5 * dpi / 96).max(4);
    let stroke = (dpi / 72).max(1);
    // Clean three-sided counter-clockwise return loop + arrowhead at top-left.
    let pts = [
        (cx - rad, cy - rad / 2),
        (cx - rad / 2, cy - rad),
        (cx + rad / 2, cy - rad),
        (cx + rad, cy - rad / 2),
        (cx + rad, cy + rad / 2),
        (cx + rad / 2, cy + rad),
        (cx - rad / 2, cy + rad),
    ];
    unsafe {
        let pen = CreatePen(PS_SOLID, stroke, color);
        let old = SelectObject(dc, pen.into());
        let _ = MoveToEx(dc, pts[0].0, pts[0].1, None);
        for &(x, y) in &pts[1..] {
            let _ = LineTo(dc, x, y);
        }
        // Arrowhead pointing down-left at pts[0]
        let ah = (3 * dpi / 96).max(2);
        let _ = MoveToEx(dc, pts[0].0, pts[0].1, None);
        let _ = LineTo(dc, pts[0].0, pts[0].1 - ah - 1);
        let _ = MoveToEx(dc, pts[0].0, pts[0].1, None);
        let _ = LineTo(dc, pts[0].0 + ah + 1, pts[0].1);
        SelectObject(dc, old);
        let _ = DeleteObject(pen.into());
    }
}

/// Draws a crisp circular status badge icon (`i`, `✓`, `!`, `×`) for the inline banner.
unsafe fn draw_banner_icon(dc: HDC, cx: i32, cy: i32, kind: BannerKind, color: COLORREF, dpi: i32) {
    let rad = (8 * dpi / 96).max(6);
    let stroke = (dpi / 72).max(1);
    unsafe {
        let pen = CreatePen(PS_SOLID, stroke, color);
        let old_pen = SelectObject(dc, pen.into());
        let old_brush = SelectObject(dc, GetStockObject(NULL_BRUSH));
        let _ = Ellipse(dc, cx - rad, cy - rad, cx + rad, cy + rad);
        SelectObject(dc, old_brush);
        SelectObject(dc, old_pen);
        let _ = DeleteObject(pen.into());

        match kind {
            BannerKind::Info => {
                let d = (dpi / 96).max(1);
                fill_solid(
                    dc,
                    RECT {
                        left: cx - d,
                        top: cy - rad / 2,
                        right: cx + d,
                        bottom: cy - rad / 2 + d * 2,
                    },
                    color,
                );
                draw_line(dc, cx, cy - 1, cx, cy + rad / 2, color, stroke.max(2));
            }
            BannerKind::Warning => {
                draw_line(dc, cx, cy - rad / 2, cx, cy + 1, color, stroke.max(2));
                let d = (dpi / 96).max(1);
                fill_solid(
                    dc,
                    RECT {
                        left: cx - d,
                        top: cy + rad / 2 - d,
                        right: cx + d,
                        bottom: cy + rad / 2 + d,
                    },
                    color,
                );
            }
            BannerKind::Positive => {
                let pen = CreatePen(PS_SOLID, stroke.max(2), color);
                let old = SelectObject(dc, pen.into());
                let _ = MoveToEx(dc, cx - rad / 2 + 1, cy, None);
                let _ = LineTo(dc, cx - 1, cy + rad / 2 - 1);
                let _ = LineTo(dc, cx + rad / 2, cy - rad / 2 + 2);
                SelectObject(dc, old);
                let _ = DeleteObject(pen.into());
            }
            BannerKind::Error => {
                let h = (rad / 2).max(3);
                draw_line(
                    dc,
                    cx - h + 1,
                    cy - h + 1,
                    cx + h - 1,
                    cy + h - 1,
                    color,
                    stroke.max(2),
                );
                draw_line(
                    dc,
                    cx + h - 1,
                    cy - h + 1,
                    cx - h + 1,
                    cy + h - 1,
                    color,
                    stroke.max(2),
                );
            }
        }
    }
}

/// Draws a standard push button (primary accent or secondary surface).
unsafe fn draw_button(
    dc: HDC,
    r: RECT,
    text: &str,
    s: &State,
    ctrl: Control,
    primary: bool,
    font: HFONT,
) {
    let enabled = s.is_enabled(ctrl);
    let hovered = enabled && s.hovered == Some(ctrl);
    let pressed = enabled && s.pressed == Some(ctrl);
    let focused = enabled && s.show_focus && s.focused == Some(ctrl);
    let p = &s.palette;
    let radius = s.layout.px(5);

    let (fill, border, fg) = if !enabled {
        (p.window_bg, p.divider, p.text_disabled)
    } else if primary {
        let bg = if pressed {
            p.accent_pressed
        } else if hovered {
            p.accent_hover
        } else {
            p.accent
        };
        (bg, bg, p.accent_text)
    } else {
        let bg = if pressed {
            p.btn_pressed
        } else if hovered {
            p.btn_hover
        } else {
            p.btn_bg
        };
        let bd = if hovered { p.accent } else { p.btn_border };
        (bg, bd, p.text_primary)
    };

    unsafe {
        round_box(dc, r, radius, Some(fill), Some((border, 1)));
        if focused {
            let ring = RECT {
                left: r.left - 2,
                top: r.top - 2,
                right: r.right + 2,
                bottom: r.bottom + 2,
            };
            round_box(dc, ring, radius + 2, None, Some((p.accent, 2)));
        }
        draw_text(
            dc,
            text,
            r,
            font,
            fg,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
    }
}

/// Draws keycap chips centered inside `r`, e.g. `[Ctrl] + [Shift] + [Q]`.
unsafe fn draw_keycaps(dc: HDC, r: RECT, tokens: &[String], trailing_ellipsis: bool, s: &State) {
    let p = &s.palette;
    let pad_x = s.layout.px(7);
    let chip_h = s.layout.px(22);
    let plus_w = s.layout.px(11);
    let min_chip_w = s.layout.px(22);
    let radius = s.layout.px(4);

    let widths: Vec<i32> = tokens
        .iter()
        .map(|t| unsafe { measure_text_width(dc, t, s.fonts.keycap) + pad_x * 2 }.max(min_chip_w))
        .collect();
    let ellipsis_w = if trailing_ellipsis {
        unsafe { measure_text_width(dc, "\u{2026}", s.fonts.keycap) + s.layout.px(4) }
    } else {
        0
    };
    let mut total_w: i32 = widths.iter().sum();
    if !tokens.is_empty() {
        total_w += (tokens.len() as i32 - 1) * plus_w;
    }
    if trailing_ellipsis {
        total_w += plus_w + ellipsis_w;
    }

    let avail = r.right - r.left - s.layout.px(10);
    // Fallback to plain centered text if a very long combo would overflow.
    if total_w > avail {
        let joined = if trailing_ellipsis {
            format!("{}+\u{2026}", tokens.join("+"))
        } else {
            tokens.join("+")
        };
        unsafe {
            draw_text(
                dc,
                &joined,
                r,
                s.fonts.keycap,
                p.text_primary,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            );
        }
        return;
    }

    let mut x = r.left + (r.right - r.left - total_w) / 2;
    let top = r.top + (r.bottom - r.top - chip_h) / 2;

    for (idx, (tok, &w)) in tokens.iter().zip(&widths).enumerate() {
        if idx > 0 {
            let plus_r = RECT {
                left: x,
                top: r.top,
                right: x + plus_w,
                bottom: r.bottom,
            };
            unsafe {
                draw_text(
                    dc,
                    "+",
                    plus_r,
                    s.fonts.small,
                    p.text_secondary,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                );
            }
            x += plus_w;
        }
        let chip = RECT {
            left: x,
            top,
            right: x + w,
            bottom: top + chip_h,
        };
        let shadow = RECT {
            left: chip.left,
            top: chip.top + 1,
            right: chip.right,
            bottom: chip.bottom + 1,
        };
        unsafe {
            round_box(dc, shadow, radius, Some(p.keycap_shadow), None);
            round_box(
                dc,
                chip,
                radius,
                Some(p.keycap_bg),
                Some((p.keycap_border, 1)),
            );
            draw_text(
                dc,
                tok,
                chip,
                s.fonts.keycap,
                p.text_primary,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }
        x += w;
    }

    if trailing_ellipsis {
        let plus_r = RECT {
            left: x,
            top: r.top,
            right: x + plus_w,
            bottom: r.bottom,
        };
        unsafe {
            draw_text(
                dc,
                "+",
                plus_r,
                s.fonts.small,
                p.text_secondary,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }
        x += plus_w;
        let el_r = RECT {
            left: x,
            top: r.top,
            right: x + ellipsis_w,
            bottom: r.bottom,
        };
        unsafe {
            draw_text(
                dc,
                "\u{2026}",
                el_r,
                s.fonts.keycap,
                p.accent,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }
    }
}

/// Draws a floating KDE Breeze tooltip above `anchor`.
unsafe fn draw_tooltip(dc: HDC, anchor: RECT, text: &str, s: &State) {
    let p = &s.palette;
    let pad_x = s.layout.px(9);
    let h = s.layout.px(24);
    let tw = unsafe { measure_text_width(dc, text, s.fonts.small) };
    let w = tw + pad_x * 2;
    let margin = s.layout.px(8);

    let mut left = (anchor.left + anchor.right - w) / 2;
    left = left.clamp(margin, s.layout.width - margin - w);
    let mut top = anchor.top - h - s.layout.px(6);
    if top < margin {
        top = anchor.bottom + s.layout.px(6);
    }
    let box_r = RECT {
        left,
        top,
        right: left + w,
        bottom: top + h,
    };
    unsafe {
        round_box(
            dc,
            box_r,
            s.layout.px(4),
            Some(p.tooltip_bg),
            Some((p.tooltip_border, 1)),
        );
        draw_text(
            dc,
            text,
            box_r,
            s.fonts.small,
            p.tooltip_text,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
    }
}

unsafe fn paint(hwnd: HWND, s: &State) {
    unsafe {
        let mut ps = PAINTSTRUCT::default();
        let screen_dc = BeginPaint(hwnd, &raw mut ps);
        let mut rc = RECT::default();
        let _ = GetClientRect(hwnd, &raw mut rc);
        let w = (rc.right - rc.left).max(1);
        let h = (rc.bottom - rc.top).max(1);

        // Double buffer: zero flicker on hover, focus, and live key presses.
        let dc = CreateCompatibleDC(Some(screen_dc));
        let bmp: HBITMAP = CreateCompatibleBitmap(screen_dc, w, h);
        let old_bmp = SelectObject(dc, bmp.into());

        SetBkMode(dc, TRANSPARENT);
        let p = &s.palette;
        let l = &s.layout;

        // 1. Window background
        fill_solid(dc, rc, p.window_bg);

        // 2. Header
        draw_text(
            dc,
            "Configure Shortcuts",
            l.title,
            s.fonts.title,
            p.text_primary,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            dc,
            "Click a shortcut to record a new key combination, then click OK to save.",
            l.subtitle,
            s.fonts.small,
            p.text_secondary,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );

        // 3. Shortcut list card (clipped to rounded corners so row fills stay crisp)
        let card_r = l.px(7);
        round_box(
            dc,
            l.card,
            card_r,
            Some(p.card_bg),
            Some((p.card_border, 1)),
        );
        let clip_rgn = CreateRoundRectRgn(
            l.card.left,
            l.card.top,
            l.card.right + 1,
            l.card.bottom + 1,
            card_r * 2,
            card_r * 2,
        );
        SelectClipRgn(dc, Some(clip_rgn));

        for (i, (entry, rr)) in s.entries.iter().zip(&l.rows).enumerate() {
            let is_rec = s.recording == Some(i);
            let is_hover = s.hovered_row == Some(i);

            // Subtle row highlight inset by 1px inside card border.
            let inner_row = RECT {
                left: rr.row.left + 1,
                top: rr.row.top + 1,
                right: rr.row.right - 1,
                bottom: rr.row.bottom - i32::from(i + 1 == s.entries.len()),
            };
            if is_rec {
                fill_solid(dc, inner_row, p.row_recording);
                // Breeze accent left bar on the actively recording row.
                fill_solid(
                    dc,
                    RECT {
                        left: inner_row.left,
                        top: inner_row.top,
                        right: inner_row.left + l.px(3),
                        bottom: inner_row.bottom,
                    },
                    p.accent,
                );
            } else if is_hover {
                fill_solid(dc, inner_row, p.row_hover);
            }

            if i > 0 {
                draw_line(
                    dc,
                    l.card.left + l.px(12),
                    rr.row.top,
                    l.card.right - l.px(12),
                    rr.row.top,
                    p.divider,
                    1,
                );
            }

            // Action label + modified indicator dot (if changed in this session).
            draw_text(
                dc,
                entry.label,
                rr.label,
                s.fonts.label,
                p.text_primary,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            );
            if s.is_row_modified(i) {
                let lw = measure_text_width(dc, entry.label, s.fonts.label);
                let dot_r = l.px(3).max(2);
                let dx = (rr.label.left + lw + l.px(8)).min(rr.label.right - dot_r);
                let dy = i32::midpoint(rr.label.top, rr.label.bottom);
                let brush = CreateSolidBrush(p.accent);
                let old_b = SelectObject(dc, brush.into());
                let old_p = SelectObject(dc, GetStockObject(NULL_PEN));
                let _ = Ellipse(dc, dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r);
                SelectObject(dc, old_b);
                SelectObject(dc, old_p);
                let _ = DeleteObject(brush.into());
            }

            // Action description
            draw_text(
                dc,
                entry.description,
                rr.desc,
                s.fonts.small,
                p.text_secondary,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            );

            // Shortcut recorder button (KKeySequenceWidget style)
            let rec_ctrl = Control::Record(i);
            let rec_hover = s.hovered == Some(rec_ctrl);
            let rec_pressed = s.pressed == Some(rec_ctrl);
            let rec_focus = s.show_focus && s.focused == Some(rec_ctrl);
            let rec_bg = if is_rec {
                p.row_recording
            } else if rec_pressed {
                p.btn_pressed
            } else if rec_hover {
                p.btn_hover
            } else {
                p.btn_bg
            };
            let (rec_border, rec_bw) = if is_rec || rec_focus {
                (p.accent, 2)
            } else if rec_hover {
                (p.accent, 1)
            } else {
                (p.btn_border, 1)
            };
            round_box(
                dc,
                rr.record,
                l.px(5),
                Some(rec_bg),
                Some((rec_border, rec_bw)),
            );

            if is_rec {
                if !s.active {
                    draw_text(
                        dc,
                        "Click window to focus",
                        rr.record,
                        s.fonts.small,
                        p.warning_accent,
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                    );
                } else if s.held_mods != 0 {
                    let live_tokens = display_tokens(&mods_text(s.held_mods));
                    draw_keycaps(dc, rr.record, &live_tokens, true, s);
                } else {
                    draw_text(
                        dc,
                        "Press shortcut\u{2026}",
                        rr.record,
                        s.fonts.label,
                        p.accent,
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                    );
                }
            } else {
                let tokens = display_tokens(&s.values[i]);
                if tokens.is_empty() {
                    draw_text(
                        dc,
                        "None",
                        rr.record,
                        s.fonts.body,
                        p.text_secondary,
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                    );
                } else {
                    draw_keycaps(dc, rr.record, &tokens, false, s);
                }
            }

            // Clear icon button
            let clear_ctrl = Control::Clear(i);
            let clear_en = s.is_enabled(clear_ctrl);
            let clear_bg = if !clear_en {
                None
            } else if s.pressed == Some(clear_ctrl) {
                Some(p.btn_pressed)
            } else if s.hovered == Some(clear_ctrl) {
                Some(p.btn_hover)
            } else {
                None
            };
            let clear_bd = if clear_en && s.show_focus && s.focused == Some(clear_ctrl) {
                Some((p.accent, 2))
            } else if clear_en && s.hovered == Some(clear_ctrl) {
                Some((p.btn_border, 1))
            } else {
                None
            };
            if clear_bg.is_some() || clear_bd.is_some() {
                round_box(dc, rr.clear, l.px(5), clear_bg, clear_bd);
            }
            let clear_fg = if clear_en {
                if s.hovered == Some(clear_ctrl) {
                    p.error_accent
                } else {
                    p.text_secondary
                }
            } else {
                p.text_disabled
            };
            draw_clear_icon(dc, rr.clear, clear_fg, l.dpi);

            // Restore Default icon button
            let reset_ctrl = Control::Reset(i);
            let reset_en = s.is_enabled(reset_ctrl);
            let reset_bg = if !reset_en {
                None
            } else if s.pressed == Some(reset_ctrl) {
                Some(p.btn_pressed)
            } else if s.hovered == Some(reset_ctrl) {
                Some(p.btn_hover)
            } else {
                None
            };
            let reset_bd = if reset_en && s.show_focus && s.focused == Some(reset_ctrl) {
                Some((p.accent, 2))
            } else if reset_en && s.hovered == Some(reset_ctrl) {
                Some((p.btn_border, 1))
            } else {
                None
            };
            if reset_bg.is_some() || reset_bd.is_some() {
                round_box(dc, rr.reset, l.px(5), reset_bg, reset_bd);
            }
            let reset_fg = if reset_en {
                if s.hovered == Some(reset_ctrl) {
                    p.accent
                } else {
                    p.text_primary
                }
            } else {
                p.text_disabled
            };
            draw_reset_icon(dc, rr.reset, reset_fg, l.dpi);
        }

        SelectClipRgn(dc, None);
        let _ = DeleteObject(clip_rgn.into());
        // Re-stroke card outer border cleanly over row fills so corners stay crisp.
        round_box(dc, l.card, card_r, None, Some((p.card_border, 1)));

        // 4. Inline message banner (Kirigami.InlineMessage style)
        let (b_kind, b_text) = if let Some(row) = s.recording
            && !s.active
        {
            (
                BannerKind::Warning,
                format!(
                    "Click this window to resume recording for \"{}\".",
                    s.entries[row].label
                ),
            )
        } else {
            (s.banner.kind, s.banner.text.clone())
        };
        let (b_accent, b_bg) = p.banner_colors(b_kind);
        round_box(dc, l.banner, l.px(5), Some(b_bg), Some((b_accent, 1)));
        // 3px semantic accent strip on left edge.
        fill_solid(
            dc,
            RECT {
                left: l.banner.left + 1,
                top: l.banner.top + l.px(4),
                right: l.banner.left + l.px(4),
                bottom: l.banner.bottom - l.px(4),
            },
            b_accent,
        );
        draw_banner_icon(
            dc,
            l.banner.left + l.px(19),
            i32::midpoint(l.banner.top, l.banner.bottom),
            b_kind,
            b_accent,
            l.dpi,
        );
        let text_right = if s.conflict.is_some() {
            l.conflict_reassign.left - l.px(10)
        } else {
            l.banner.right - l.px(12)
        };
        let banner_text_r = RECT {
            left: l.banner.left + l.px(34),
            top: l.banner.top + l.px(4),
            right: text_right,
            bottom: l.banner.bottom - l.px(4),
        };
        draw_text(
            dc,
            &b_text,
            banner_text_r,
            s.fonts.small,
            p.text_primary,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );

        if s.conflict.is_some() {
            draw_button(
                dc,
                l.conflict_reassign,
                "Reassign",
                s,
                Control::ConflictReassign,
                true,
                s.fonts.small,
            );
            draw_button(
                dc,
                l.conflict_cancel,
                "Cancel",
                s,
                Control::ConflictCancel,
                false,
                s.fonts.small,
            );
        }

        // 5. Footer divider + standard KDE HIG dialog buttons
        draw_line(dc, 0, l.footer_y, w, l.footer_y, p.divider, 1);
        draw_button(
            dc,
            l.restore_defaults,
            "Restore Defaults",
            s,
            Control::RestoreDefaults,
            false,
            s.fonts.body,
        );
        draw_button(dc, l.ok, "OK", s, Control::Ok, true, s.fonts.label);
        draw_button(
            dc,
            l.cancel,
            "Cancel",
            s,
            Control::Cancel,
            false,
            s.fonts.body,
        );

        // 6. Hover tooltip for icon buttons (drawn last so it floats above everything)
        match s.hovered {
            Some(Control::Clear(i)) => {
                let tip = if s.is_enabled(Control::Clear(i)) {
                    "Clear shortcut"
                } else {
                    "No shortcut assigned"
                };
                draw_tooltip(dc, l.rect_of(Control::Clear(i)), tip, s);
            }
            Some(Control::Reset(i)) => {
                let def = format_combo_inline(s.entries[i].default);
                let tip = if s.is_enabled(Control::Reset(i)) {
                    format!("Restore default ({def})")
                } else {
                    format!("Already default ({def})")
                };
                draw_tooltip(dc, l.rect_of(Control::Reset(i)), &tip, s);
            }
            _ => {}
        }

        let _ = BitBlt(screen_dc, 0, 0, w, h, Some(dc), 0, 0, SRCCOPY);
        SelectObject(dc, old_bmp);
        let _ = DeleteObject(bmp.into());
        let _ = DeleteDC(dc);
        let _ = EndPaint(hwnd, &raw mut ps);
    }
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

unsafe fn run_dialog(entries: Vec<ShortcutEntry>) -> DialogResult {
    unsafe {
        let screen = GetDC(None);
        let dpi = GetDeviceCaps(Some(screen), LOGPIXELSY).max(96);
        ReleaseDC(None, screen);

        let dark = system_dark_mode();
        let palette = if dark { Palette::DARK } else { Palette::LIGHT };
        let fonts = Fonts::new(dpi);
        let layout = Layout::compute(entries.len(), dpi);
        let values: Vec<String> = entries.iter().map(|e| e.current.clone()).collect();
        let (win_w, win_h) = (layout.width, layout.height);

        *STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(State {
            entries,
            values,
            recording: None,
            held_mods: 0,
            conflict: None,
            banner: Banner {
                kind: BannerKind::Info,
                text: IDLE_TIP.into(),
            },
            hovered: None,
            hovered_row: None,
            pressed: None,
            focused: Some(Control::Record(0)),
            show_focus: false,
            tracking_leave: false,
            active: true,
            result: None,
            layout,
            palette,
            fonts,
        });

        let ok = show_window(win_w, win_h, dark);
        let s = STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(st) = &s {
            st.fonts.destroy();
        }
        if ok.is_none() {
            return DialogResult::Cancelled;
        }
        s.and_then(|st| st.result)
            .unwrap_or(DialogResult::Cancelled)
    }
}

/// Creates the window, applies native dark title bar / rounded corners, and
/// pumps messages until destroyed.
unsafe fn show_window(client_w: i32, client_h: i32, dark: bool) -> Option<()> {
    unsafe {
        let inst: HINSTANCE = GetModuleHandleW(None).ok()?.into();
        let class = w!("chidoripop_configure_shortcuts");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wndproc),
            hInstance: inst,
            hCursor: LoadCursorW(None, IDC_ARROW).ok()?,
            lpszClassName: class,
            ..Default::default()
        };
        RegisterClassW(&raw const wc); // fails harmlessly when already registered

        let style = WS_POPUP | WS_CAPTION | WS_SYSMENU;
        let ex = WS_EX_TOPMOST;
        let mut r = RECT {
            left: 0,
            top: 0,
            right: client_w,
            bottom: client_h,
        };
        let _ = AdjustWindowRectEx(&raw mut r, style, false, ex);
        let (w, h) = (r.right - r.left, r.bottom - r.top);

        // Centered on the monitor with the cursor (where the tray menu was).
        let mut cur = POINT::default();
        let _ = GetCursorPos(&raw mut cur);
        let mut mi = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        let _ = GetMonitorInfoW(MonitorFromPoint(cur, MONITOR_DEFAULTTONEAREST), &raw mut mi);
        let wa = mi.rcWork;

        let hwnd = CreateWindowExW(
            ex,
            class,
            w!("Configure Shortcuts \u{2014} chidoripop"),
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

        OPEN_HWND.store(hwnd.0 as isize, Ordering::Relaxed);

        // Set embedded app icon (resource 1) on the window title bar.
        if let Ok(icon) = LoadImageW(
            Some(inst),
            PCWSTR(core::ptr::without_provenance(1)),
            IMAGE_ICON,
            0,
            0,
            LR_DEFAULTSIZE | LR_SHARED,
        ) {
            let _ = SendMessageW(
                hwnd,
                WM_SETICON,
                Some(WPARAM(ICON_SMALL as usize)),
                Some(LPARAM(icon.0 as isize)),
            );
            let _ = SendMessageW(
                hwnd,
                WM_SETICON,
                Some(WPARAM(ICON_BIG as usize)),
                Some(LPARAM(icon.0 as isize)),
            );
        }

        // Native dark title bar & Windows 11 rounded corners when available.
        let use_dark: i32 = i32::from(dark);
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&raw const use_dark).cast(),
            std::mem::size_of::<i32>() as u32,
        );
        let corner: DWM_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&raw const corner).cast(),
            std::mem::size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
        );

        let _ = ShowWindow(hwnd, SW_SHOW);
        bring_to_front(hwnd);

        let mut msg = MSG::default();
        while GetMessageW(&raw mut msg, None, 0, 0).as_bool() {
            // No TranslateMessage: we process raw virtual keys directly.
            DispatchMessageW(&raw const msg);
        }
        Some(())
    }
}

/// Windows only lets the foreground process hand over keyboard focus;
/// sharing the foreground window's input state for a moment makes this
/// dialog's request count as the foreground's own.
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

/// Decides how a recorded key press should be interpreted.
fn decide(vk: VIRTUAL_KEY, mods: u8) -> KeyDecision {
    if mods == 0 {
        match vk {
            VK_ESCAPE => return KeyDecision::Cancel,
            VK_BACK | VK_DELETE => return KeyDecision::Clear,
            _ => {}
        }
    }
    let Some(name) = key_name(vk) else {
        return KeyDecision::Unsupported;
    };
    if mods == 0 && !standalone(vk) {
        return KeyDecision::BareKeyRejected(pretty_token(&name));
    }
    KeyDecision::Combo(mods_text(mods) + &name)
}

/// Keys fine as a global hotkey on their own: nobody types ordinary text with them.
fn standalone(vk: VIRTUAL_KEY) -> bool {
    (VK_F1.0..=VK_F24.0).contains(&vk.0)
        || matches!(vk, VK_PAUSE | VK_SCROLL | VK_INSERT)
        || (VK_NUMPAD0.0..=VK_DIVIDE.0).contains(&vk.0)
}

/// The key's name as the config (`global-hotkey`) spells it.
fn key_name(vk: VIRTUAL_KEY) -> Option<String> {
    let v = vk.0;
    if (u16::from(b'A')..=u16::from(b'Z')).contains(&v)
        || (u16::from(b'0')..=u16::from(b'9')).contains(&v)
    {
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
    use windows::Win32::UI::Input::KeyboardAndMouse::{VK_F9, VK_NUMPAD5, VK_Q};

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
            let KeyDecision::Combo(s) = decide(vk, mods) else {
                panic!("{vk:?}");
            };
            assert!(s.parse::<HotKey>().is_ok(), "{s}");
        }
        assert_eq!(
            decide(VK_Q, 0),
            KeyDecision::BareKeyRejected("Q".into()),
            "plain letters would steal typing"
        );
        assert_eq!(decide(VK_ESCAPE, 0), KeyDecision::Cancel);
        assert_eq!(decide(VK_BACK, 0), KeyDecision::Clear);
        assert_eq!(decide(VK_DELETE, 0), KeyDecision::Clear);
    }

    #[test]
    fn pretty_tokens_format_cleanly() {
        assert_eq!(
            display_tokens("Ctrl+Shift+ArrowLeft"),
            vec!["Ctrl", "Shift", "\u{2190}"]
        );
        assert_eq!(display_tokens("Super+Numpad5"), vec!["Win", "Num 5"]);
        assert_eq!(format_combo_inline("Alt+PageUp"), "Alt+PgUp");
        assert_eq!(format_combo_inline(""), "None");
    }

    #[test]
    fn canonical_hotkey_equality() {
        assert!(same_hotkey("Ctrl+Shift+Q", "shift+ctrl+q"));
        assert!(same_hotkey("", "   "));
        assert!(!same_hotkey("Ctrl+Shift+Q", "Alt+Shift+Q"));
        assert!(!same_hotkey("Ctrl+Shift+Q", ""));
    }

    fn sample_state() -> State {
        let entries = vec![
            ShortcutEntry {
                label: "Capture Now",
                description: "Read text",
                current: "Ctrl+Shift+Q".into(),
                default: "Ctrl+Shift+Q",
            },
            ShortcutEntry {
                label: "Select Region",
                description: "Drag a rectangle",
                current: "Alt+R".into(),
                default: "Ctrl+Shift+R",
            },
        ];
        let values = entries.iter().map(|e| e.current.clone()).collect();
        State {
            entries,
            values,
            recording: None,
            held_mods: 0,
            conflict: None,
            banner: Banner {
                kind: BannerKind::Info,
                text: IDLE_TIP.into(),
            },
            hovered: None,
            hovered_row: None,
            pressed: None,
            focused: Some(Control::Record(0)),
            show_focus: false,
            tracking_leave: false,
            active: true,
            result: None,
            layout: Layout::compute(2, 96),
            palette: Palette::LIGHT,
            fonts: Fonts {
                title: HFONT::default(),
                label: HFONT::default(),
                body: HFONT::default(),
                small: HFONT::default(),
                keycap: HFONT::default(),
            },
        }
    }

    #[test]
    fn conflict_reassign_moves_shortcut_and_clears_previous_owner() {
        let mut s = sample_state();
        assert_eq!(s.find_conflict(1, "Ctrl+Shift+Q"), Some(0));
        s.set_conflict(1, 0, "Ctrl+Shift+Q".into());
        assert!(s.is_enabled(Control::ConflictReassign));
        assert!(s.is_enabled(Control::ConflictCancel));

        assert!(!s.activate(Control::ConflictReassign));
        assert!(s.conflict.is_none());
        assert_eq!(s.values[0], "");
        assert_eq!(s.values[1], "Ctrl+Shift+Q");
        assert!(!s.is_enabled(Control::Clear(0)));
        assert!(s.is_enabled(Control::Reset(0)));
    }

    #[test]
    fn clear_reset_and_restore_defaults_update_state_and_focus_order() {
        let mut s = sample_state();
        // Row 0 is default so Reset(0) is disabled; row 1 differs so Reset(1) & RestoreDefaults are enabled.
        assert!(!s.is_enabled(Control::Reset(0)));
        assert!(s.is_enabled(Control::Reset(1)));
        assert!(s.is_enabled(Control::RestoreDefaults));
        let order = s.focus_order();
        assert!(!order.contains(&Control::Reset(0)));
        assert!(order.contains(&Control::Reset(1)));

        // Clear row 1, then restore all defaults, then OK.
        assert!(!s.activate(Control::Clear(1)));
        assert_eq!(s.values[1], "");
        assert!(!s.is_enabled(Control::Clear(1)));

        assert!(!s.activate(Control::RestoreDefaults));
        assert_eq!(s.values, vec!["Ctrl+Shift+Q", "Ctrl+Shift+R"]);
        assert!(!s.is_enabled(Control::RestoreDefaults));

        assert!(s.activate(Control::Ok));
        assert_eq!(
            s.result,
            Some(DialogResult::Saved(vec![
                "Ctrl+Shift+Q".into(),
                "Ctrl+Shift+R".into(),
            ]))
        );
    }
}
