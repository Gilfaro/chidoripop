use crate::ScreenRect;
use anyhow::{Result, bail};
use chidoripop_core::BgraImage;
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, COLORONCOLOR, CreateCompatibleBitmap,
    CreateCompatibleDC, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetDIBits, HALFTONE,
    HBITMAP, HDC, HGDIOBJ, ReleaseDC, SRCCOPY, SelectObject, SetBrushOrgEx, SetStretchBltMode,
    StretchBlt,
};
use windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PrintWindow};

const PW_CLIENTONLY: u32 = 0x1;
const PW_RENDERFULLCONTENT: u32 = 0x2;

struct MemBitmap {
    dc: HDC,
    bmp: HBITMAP,
    old: HGDIOBJ,
    w: i32,
    h: i32,
}

impl MemBitmap {
    unsafe fn new(src: HDC, w: i32, h: i32) -> Result<Self> {
        unsafe {
            let dc = CreateCompatibleDC(Some(src));
            if dc.is_invalid() {
                bail!("CreateCompatibleDC failed");
            }
            let bmp = CreateCompatibleBitmap(src, w, h);
            if bmp.is_invalid() {
                let _ = DeleteDC(dc);
                bail!("CreateCompatibleBitmap failed");
            }
            let old = SelectObject(dc, bmp.into());
            Ok(Self { dc, bmp, old, w, h })
        }
    }

    unsafe fn read(&self) -> Result<BgraImage> {
        let mut info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: self.w,
                biHeight: -self.h, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut data = vec![0u8; (self.w * self.h * 4) as usize];
        let lines = unsafe {
            GetDIBits(
                self.dc,
                self.bmp,
                0,
                self.h as u32,
                Some(data.as_mut_ptr().cast()),
                &raw mut info,
                DIB_RGB_COLORS,
            )
        };
        if lines == 0 {
            bail!("GetDIBits failed");
        }
        for px in data.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        BgraImage::new(self.w as u32, self.h as u32, data)
    }
}

impl Drop for MemBitmap {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.old);
            let _ = DeleteObject(self.bmp.into());
            let _ = DeleteDC(self.dc);
        }
    }
}

/// Copies a screen rectangle (what is visible on screen right now).
pub fn capture_screen(rect: ScreenRect) -> Result<BgraImage> {
    if rect.is_empty() {
        bail!("empty capture rectangle");
    }
    unsafe {
        let screen = GetDC(None);
        let result = (|| {
            let mem = MemBitmap::new(screen, rect.w, rect.h)?;
            BitBlt(
                mem.dc,
                0,
                0,
                rect.w,
                rect.h,
                Some(screen),
                rect.x,
                rect.y,
                SRCCOPY,
            )?;
            mem.read()
        })();
        ReleaseDC(None, screen);
        result
    }
}

/// Screen rectangle scaled down to `w`×`h` while copying (HALFTONE box
/// filter): change polling of a whole window reads ~40× fewer pixels.
pub fn capture_screen_scaled(rect: ScreenRect, w: i32, h: i32) -> Result<BgraImage> {
    capture_screen_scaled_mode(rect, w, h, true)
}

pub fn capture_screen_scaled_mode(
    rect: ScreenRect,
    w: i32,
    h: i32,
    halftone: bool,
) -> Result<BgraImage> {
    if rect.is_empty() || w <= 0 || h <= 0 {
        bail!("empty capture rectangle");
    }
    unsafe {
        let screen = GetDC(None);
        let result = (|| {
            let mem = MemBitmap::new(screen, w, h)?;
            SetStretchBltMode(mem.dc, if halftone { HALFTONE } else { COLORONCOLOR });
            let _ = SetBrushOrgEx(mem.dc, 0, 0, None);
            if !StretchBlt(
                mem.dc,
                0,
                0,
                w,
                h,
                Some(screen),
                rect.x,
                rect.y,
                rect.w,
                rect.h,
                SRCCOPY,
            )
            .as_bool()
            {
                bail!("StretchBlt failed");
            }
            mem.read()
        })();
        ReleaseDC(None, screen);
        result
    }
}

/// Renders a window's client area with `PrintWindow` (works when covered,
/// for most DirectX windows thanks to `PW_RENDERFULLCONTENT`).
pub fn capture_window(hwnd: isize, client_w: i32, client_h: i32) -> Result<BgraImage> {
    if client_w <= 0 || client_h <= 0 {
        bail!("window has an empty client area");
    }
    unsafe {
        let hwnd = HWND(hwnd as *mut _);
        let wdc = GetDC(Some(hwnd));
        let result = (|| {
            let mem = MemBitmap::new(wdc, client_w, client_h)?;
            if !PrintWindow(
                hwnd,
                mem.dc,
                PRINT_WINDOW_FLAGS(PW_CLIENTONLY | PW_RENDERFULLCONTENT),
            )
            .as_bool()
            {
                bail!("PrintWindow failed");
            }
            mem.read()
        })();
        ReleaseDC(Some(hwnd), wdc);
        result
    }
}
