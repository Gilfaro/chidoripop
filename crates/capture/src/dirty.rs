//! Screen changes from DXGI Desktop Duplication.
//!
//! DWM accumulates dirty rectangles between calls; asking for them costs
//! next to nothing. When something inside the watched area changed, that
//! area is copied GPU-side into a staging texture, from which callers read
//! just the pixels they need. This replaces GDI screen reads, which cost
//! 10–25 ms each on a weak machine however small the rectangle.
//!
//! Windows excluded from capture (our overlay) and the mouse pointer are not
//! in these frames. When duplication is unavailable (remote session, secure
//! desktop, area spanning monitors) `dirty` returns `None`: poll with GDI.

use crate::{Pixels, ScreenRect};
use chidoripop_core::BgraImage;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{HMODULE, RECT};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_MODE_ROTATION_IDENTITY, DXGI_MODE_ROTATION_UNSPECIFIED, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

struct Output {
    rect: ScreenRect,
    output: IDXGIOutput1,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    dup: Option<IDXGIOutputDuplication>,
    /// Desktop-sized CPU-readable copy; valid inside `staged`.
    staging: Option<ID3D11Texture2D>,
    staged: Option<ScreenRect>,
    retry_at: Instant,
}

pub struct DirtyWatcher {
    outputs: Vec<Output>,
    rects: Vec<RECT>,
    moves: Vec<DXGI_OUTDUPL_MOVE_RECT>,
}

const RETRY: Duration = Duration::from_secs(2);

impl DirtyWatcher {
    /// One duplication per monitor (created on first use). `None` when DXGI
    /// is unavailable.
    pub fn new() -> Option<Self> {
        let mut outputs = Vec::new();
        unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
            let mut a = 0;
            while let Ok(adapter) = factory.EnumAdapters1(a) {
                a += 1;
                let mut device = None;
                let mut context = None;
                let made = D3D11CreateDevice(
                    &adapter.cast::<IDXGIAdapter>().ok()?,
                    D3D_DRIVER_TYPE_UNKNOWN,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_FLAG(0),
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                );
                let (Ok(()), Some(device), Some(context)) = (made, device, context) else {
                    continue;
                };
                let mut o = 0;
                while let Ok(out) = adapter.EnumOutputs(o) {
                    o += 1;
                    let Ok(desc) = out.GetDesc() else { continue };
                    let rotated = desc.Rotation != DXGI_MODE_ROTATION_IDENTITY
                        && desc.Rotation != DXGI_MODE_ROTATION_UNSPECIFIED;
                    if !desc.AttachedToDesktop.as_bool() || rotated {
                        continue;
                    }
                    let Ok(output) = out.cast::<IDXGIOutput1>() else {
                        continue;
                    };
                    let d = desc.DesktopCoordinates;
                    outputs.push(Output {
                        rect: ScreenRect::new(d.left, d.top, d.right - d.left, d.bottom - d.top),
                        output,
                        device: device.clone(),
                        context: context.clone(),
                        dup: None,
                        staging: None,
                        staged: None,
                        retry_at: Instant::now(),
                    });
                }
            }
        }
        if outputs.is_empty() {
            return None;
        }
        tracing::debug!("dirty-rect watcher on {} monitor(s)", outputs.len());
        Some(Self {
            outputs,
            rects: Vec::new(),
            moves: Vec::new(),
        })
    }

    fn output_for(&self, area: ScreenRect) -> Option<usize> {
        self.outputs.iter().position(|o| contains(o.rect, area))
    }

    /// Screen rectangles that changed inside `area` since the last call;
    /// afterwards `read` returns `area`'s current pixels. `None`: unknown
    /// right now, poll some other way.
    pub fn dirty(&mut self, area: ScreenRect) -> Option<Vec<ScreenRect>> {
        let i = self.output_for(area)?;
        let o = &mut self.outputs[i];
        let mut fresh = false;
        if o.dup.is_none() {
            if Instant::now() < o.retry_at {
                return None;
            }
            match unsafe { o.output.DuplicateOutput(&o.device) } {
                Ok(d) => {
                    o.dup = Some(d);
                    o.staged = None;
                    fresh = true;
                }
                Err(e) => {
                    tracing::debug!("DuplicateOutput: {e}");
                    o.retry_at = Instant::now() + RETRY;
                    return None;
                }
            }
        }
        let mut out = Vec::new();
        match drain(o, &mut self.rects, &mut self.moves, area, &mut out) {
            Ok(()) => {}
            Err(e) => {
                tracing::debug!("duplication lost: {e}");
                o.dup = None;
                o.staged = None;
                o.retry_at = Instant::now();
                return None;
            }
        }
        // No pixels of the area yet (fresh duplication, nothing presented):
        // can't say what changed.
        if o.staged.is_none_or(|s| !contains(s, area)) {
            return if fresh { Some(vec![area]) } else { None };
        }
        if fresh {
            out = vec![area];
        }
        Some(out)
    }

    /// Calls `f` with views of `rects` (screen coordinates, inside the
    /// last `dirty` area) straight from mapped memory, without copying.
    /// `None` if they are not available.
    pub fn with_pixels<R>(
        &mut self,
        rects: &[ScreenRect],
        f: impl FnOnce(&[Pixels]) -> R,
    ) -> Option<R> {
        let first = *rects.first()?;
        let i = self.output_for(first)?;
        let o = &self.outputs[i];
        let staged = o.staged?;
        if !rects.iter().all(|r| contains(staged, *r)) {
            return None;
        }
        let tex = o.staging.as_ref()?;
        unsafe {
            let mut m = D3D11_MAPPED_SUBRESOURCE::default();
            o.context
                .Map(tex, 0, D3D11_MAP_READ, 0, Some(&mut m))
                .ok()?;
            let pitch = m.RowPitch as usize;
            let (ow, oh) = (o.rect.w as usize, o.rect.h as usize);
            let all = std::slice::from_raw_parts(m.pData as *const u8, pitch * (oh - 1) + ow * 4);
            let views: Vec<Pixels> = rects
                .iter()
                .map(|r| {
                    let off = (r.y - o.rect.y) as usize * pitch + (r.x - o.rect.x) as usize * 4;
                    Pixels {
                        data: &all[off..],
                        stride: pitch,
                        width: r.w as u32,
                        height: r.h as u32,
                    }
                })
                .collect();
            let out = f(&views);
            o.context.Unmap(tex, 0);
            Some(out)
        }
    }

    /// Copies of `rects` (see `with_pixels`), alpha set opaque.
    pub fn read(&mut self, rects: &[ScreenRect]) -> Option<Vec<BgraImage>> {
        let first = *rects.first()?;
        let i = self.output_for(first)?;
        let o = &self.outputs[i];
        let staged = o.staged?;
        if !rects.iter().all(|r| contains(staged, *r)) {
            return None;
        }
        let tex = o.staging.as_ref()?;
        unsafe {
            let mut m = D3D11_MAPPED_SUBRESOURCE::default();
            o.context
                .Map(tex, 0, D3D11_MAP_READ, 0, Some(&mut m))
                .ok()?;
            let pitch = m.RowPitch as usize;
            let base = m.pData as *const u8;
            let imgs = rects
                .iter()
                .map(|r| {
                    let (x, y) = ((r.x - o.rect.x) as usize, (r.y - o.rect.y) as usize);
                    let row = r.w as usize * 4;
                    let mut data = Vec::with_capacity(row * r.h as usize);
                    for yy in 0..r.h as usize {
                        let src =
                            std::slice::from_raw_parts(base.add((y + yy) * pitch + x * 4), row);
                        data.extend_from_slice(src);
                    }
                    for px in data.as_chunks_mut::<4>().0 {
                        px[3] = 255;
                    }
                    BgraImage::new(r.w as u32, r.h as u32, data).ok()
                })
                .collect::<Option<Vec<_>>>();
            o.context.Unmap(tex, 0);
            imgs
        }
    }
}

/// Takes the next frame's metadata (if any); when something in `area`
/// changed, copies `area` into the staging texture.
fn drain(
    o: &mut Output,
    rects: &mut Vec<RECT>,
    moves: &mut Vec<DXGI_OUTDUPL_MOVE_RECT>,
    area: ScreenRect,
    out: &mut Vec<ScreenRect>,
) -> windows::core::Result<()> {
    let Some(dup) = o.dup.clone() else {
        return Ok(());
    };
    unsafe {
        let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
        let mut res: Option<IDXGIResource> = None;
        match dup.AcquireNextFrame(0, &mut info, &mut res) {
            Ok(()) => {}
            Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => return Ok(()),
            Err(e) => return Err(e),
        }
        let result = (|| {
            let origin = o.rect;
            if info.TotalMetadataBufferSize > 0 {
                let cap = info.TotalMetadataBufferSize as usize;
                let mut need = 0u32;
                let msz = std::mem::size_of::<DXGI_OUTDUPL_MOVE_RECT>();
                moves.resize(cap / msz + 1, Default::default());
                dup.GetFrameMoveRects((moves.len() * msz) as u32, moves.as_mut_ptr(), &mut need)?;
                for m in &moves[..need as usize / msz] {
                    let d = m.DestinationRect;
                    out.push(ScreenRect::new(
                        origin.x + d.left,
                        origin.y + d.top,
                        d.right - d.left,
                        d.bottom - d.top,
                    ));
                }
                let rsz = std::mem::size_of::<RECT>();
                rects.resize(cap / rsz + 1, RECT::default());
                dup.GetFrameDirtyRects((rects.len() * rsz) as u32, rects.as_mut_ptr(), &mut need)?;
                for d in &rects[..need as usize / rsz] {
                    out.push(ScreenRect::new(
                        origin.x + d.left,
                        origin.y + d.top,
                        d.right - d.left,
                        d.bottom - d.top,
                    ));
                }
            }
            out.retain_mut(|r| {
                *r = clip(*r, area);
                r.w > 0 && r.h > 0
            });
            let need_copy = info.LastPresentTime != 0
                && (!out.is_empty() || o.staged.is_none_or(|s| !contains(s, area)));
            if need_copy && let Some(res) = &res {
                let tex: ID3D11Texture2D = res.cast()?;
                if o.staging.is_none() {
                    let mut desc = D3D11_TEXTURE2D_DESC::default();
                    tex.GetDesc(&mut desc);
                    let sd = D3D11_TEXTURE2D_DESC {
                        Width: desc.Width,
                        Height: desc.Height,
                        MipLevels: 1,
                        ArraySize: 1,
                        Format: desc.Format,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Usage: D3D11_USAGE_STAGING,
                        BindFlags: 0,
                        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                        MiscFlags: 0,
                    };
                    let mut st = None;
                    o.device.CreateTexture2D(&sd, None, Some(&mut st))?;
                    o.staging = st;
                }
                if let Some(st) = &o.staging {
                    let b = D3D11_BOX {
                        left: (area.x - origin.x) as u32,
                        top: (area.y - origin.y) as u32,
                        front: 0,
                        right: (area.x + area.w - origin.x) as u32,
                        bottom: (area.y + area.h - origin.y) as u32,
                        back: 1,
                    };
                    o.context
                        .CopySubresourceRegion(st, 0, b.left, b.top, 0, &tex, 0, Some(&b));
                    o.staged = Some(area);
                }
            }
            Ok(())
        })();
        drop(res);
        let _ = dup.ReleaseFrame();
        result
    }
}

fn contains(outer: ScreenRect, r: ScreenRect) -> bool {
    r.x >= outer.x
        && r.y >= outer.y
        && r.x + r.w <= outer.x + outer.w
        && r.y + r.h <= outer.y + outer.h
}

fn clip(r: ScreenRect, to: ScreenRect) -> ScreenRect {
    let x0 = r.x.max(to.x);
    let y0 = r.y.max(to.y);
    let x1 = (r.x + r.w).min(to.x + to.w);
    let y1 = (r.y + r.h).min(to.y + to.h);
    ScreenRect::new(x0, y0, (x1 - x0).max(0), (y1 - y0).max(0))
}
