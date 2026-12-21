//! Screen changes from DXGI Desktop Duplication.
//!
//! DWM accumulates dirty rectangles between calls; asking for them costs
//! next to nothing. When something inside the watched area changed, that
//! area is copied VRAM-to-VRAM into a GPU snapshot texture:
//! - for small dirty regions, [`DirtyWatcher::with_pixels`] stages only the
//!   dirty rectangles into CPU memory (tens of KB instead of 8 MB);
//! - for large/full-frame video updates, [`DirtyWatcher::with_luma`] runs a
//!   D3D11 compute shader that point-samples the exact change-detector grid
//!   into an `R8_UNORM` texture (~130 KB at 1080p) — a 64× reduction in `PCIe`
//!   readback bandwidth;
//! - when OCR actually runs, [`DirtyWatcher::read`] stages the requested
//!   full-resolution rectangle on demand with zero extra screen capture.
//!
//! Windows excluded from capture (our overlay) and the mouse pointer are not
//! in these frames. When duplication is unavailable (remote session, secure
//! desktop, area spanning monitors) `dirty` returns `None`: poll with GDI.

use crate::{Pixels, ScreenRect};
use chidoripop_core::BgraImage;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{HMODULE, RECT};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0, ID3DBlob,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_BOX,
    D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_FLAG, D3D11_MAP_READ,
    D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
    D3D11_USAGE_STAGING, D3D11CreateDevice, ID3D11Buffer, ID3D11ComputeShader, ID3D11Device,
    ID3D11DeviceContext, ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_UNKNOWN, DXGI_MODE_ROTATION_IDENTITY, DXGI_MODE_ROTATION_UNSPECIFIED,
    DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO, DXGI_OUTDUPL_MOVE_RECT,
    IDXGIAdapter, IDXGIFactory1, IDXGIOutput1, IDXGIOutputDuplication, IDXGIResource,
};
use windows::core::{Interface, PCSTR};

/// Exact point-sampling + BT.601 luma compute shader matching `change::bgra_luma`.
/// Hardware swizzles `B8G8R8A8_UNORM` into RGBA on `Texture2D::Load`.
const LUMA_CS_HLSL: &str = r"
cbuffer Params : register(b0) {
    uint origin_x;
    uint origin_y;
    uint step;
    uint sw;
    uint sh;
    uint max_x;
    uint max_y;
    uint _pad;
};
Texture2D<float4> src : register(t0);
RWTexture2D<unorm float> dst : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= sw || id.y >= sh) return;
    uint px = min(origin_x + id.x * step, max_x);
    uint py = min(origin_y + id.y * step, max_y);
    float4 c = src.Load(int3(px, py, 0));
    uint r = (uint)(saturate(c.r) * 255.0 + 0.5);
    uint g = (uint)(saturate(c.g) * 255.0 + 0.5);
    uint b = (uint)(saturate(c.b) * 255.0 + 0.5);
    uint y = (77u * r + 150u * g + 29u * b) >> 8u;
    dst[id.xy] = (float)y / 255.0;
}
";

#[repr(C)]
#[derive(Clone, Copy)]
struct LumaParams {
    origin_x: u32,
    origin_y: u32,
    step: u32,
    sw: u32,
    sh: u32,
    max_x: u32,
    max_y: u32,
    pad: u32,
}

struct LumaPipeline {
    shader: ID3D11ComputeShader,
    cbuf: ID3D11Buffer,
    dst_tex: Option<ID3D11Texture2D>,
    dst_uav: Option<ID3D11UnorderedAccessView>,
    dst_staging: Option<ID3D11Texture2D>,
    dst_w: u32,
    dst_h: u32,
}

struct Output {
    rect: ScreenRect,
    dxgi: IDXGIOutput1,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    dup: Option<IDXGIOutputDuplication>,
    /// Desktop-sized VRAM snapshot updated cheaply via VRAM→VRAM copy in `drain`.
    gpu_snap: Option<ID3D11Texture2D>,
    gpu_srv: Option<ID3D11ShaderResourceView>,
    gpu_desc: Option<(u32, u32, DXGI_FORMAT)>,
    gpu_valid: Option<ScreenRect>,
    gpu_gen: u64,
    /// Desktop-sized CPU-readable staging texture, lazily populated per rect.
    staging: Option<ID3D11Texture2D>,
    staged_full: Option<ScreenRect>,
    staging_gen: u64,
    /// Optional D3D11 compute shader for exact point-sampled `R8_UNORM` luma.
    luma: Option<Result<LumaPipeline, ()>>,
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
                    Some(&raw mut device),
                    None,
                    Some(&raw mut context),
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
                        dxgi: output,
                        device: device.clone(),
                        context: context.clone(),
                        dup: None,
                        gpu_snap: None,
                        gpu_srv: None,
                        gpu_desc: None,
                        gpu_valid: None,
                        gpu_gen: 0,
                        staging: None,
                        staged_full: None,
                        staging_gen: 0,
                        luma: None,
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
    /// afterwards `with_luma`, `with_pixels`, or `read` return `area`'s
    /// current data. `None`: unknown right now, poll some other way.
    pub fn dirty(&mut self, area: ScreenRect) -> Option<Vec<ScreenRect>> {
        let i = self.output_for(area)?;
        let o = &mut self.outputs[i];
        let mut fresh = false;
        if o.dup.is_none() {
            if Instant::now() < o.retry_at {
                return None;
            }
            match unsafe { o.dxgi.DuplicateOutput(&o.device) } {
                Ok(d) => {
                    o.dup = Some(d);
                    o.gpu_valid = None;
                    o.staged_full = None;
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
                o.gpu_valid = None;
                o.staged_full = None;
                o.retry_at = Instant::now();
                return None;
            }
        }
        // No pixels of the area yet (fresh duplication, nothing presented):
        // can't say what changed.
        if !o.has_area(area) {
            return if fresh { Some(vec![area]) } else { None };
        }
        if fresh {
            out = vec![area];
        }
        Some(out)
    }

    /// GPU point-samples `area` at stride `step` (`sw`×`sh` `R8_UNORM` luma)
    /// and passes `(luma_bytes, row_pitch)` straight from mapped staging
    /// memory to `f`. Returns `None` if GPU luma is unavailable (caller
    /// falls back to `with_pixels`).
    pub fn with_luma<R>(
        &mut self,
        area: ScreenRect,
        step: u32,
        sw: u32,
        sh: u32,
        f: impl FnOnce(&[u8], usize) -> R,
    ) -> Option<R> {
        if step == 0 || sw == 0 || sh == 0 || area.w <= 0 || area.h <= 0 {
            return None;
        }
        let i = self.output_for(area)?;
        let o = &mut self.outputs[i];
        let valid = o.gpu_valid?;
        if !contains(valid, area) {
            return None;
        }
        let (_, _, fmt) = o.gpu_desc?;
        if fmt != DXGI_FORMAT_B8G8R8A8_UNORM && fmt != DXGI_FORMAT_R8G8B8A8_UNORM {
            return None;
        }
        let srv = o.gpu_srv.clone()?;
        if o.luma.is_none() {
            o.luma = Some(init_luma_pipeline(&o.device).ok_or(()));
        }
        let Ok(pipe) = o.luma.as_mut()?.as_mut() else {
            return None;
        };
        if !ensure_luma_targets(&o.device, pipe, sw, sh) {
            return None;
        }
        let dst_tex = pipe.dst_tex.as_ref()?;
        let dst_uav = pipe.dst_uav.as_ref()?;
        let dst_staging = pipe.dst_staging.as_ref()?;

        let origin_x = (area.x - o.rect.x) as u32;
        let origin_y = (area.y - o.rect.y) as u32;
        let params = LumaParams {
            origin_x,
            origin_y,
            step,
            sw,
            sh,
            max_x: origin_x + area.w as u32 - 1,
            max_y: origin_y + area.h as u32 - 1,
            pad: 0,
        };
        unsafe {
            o.context
                .UpdateSubresource(&pipe.cbuf, 0, None, (&raw const params).cast(), 0, 0);
            o.context.CSSetShader(&pipe.shader, None);
            let cbs = [Some(pipe.cbuf.clone())];
            o.context.CSSetConstantBuffers(0, Some(&cbs));
            let srvs = [Some(srv)];
            o.context.CSSetShaderResources(0, Some(&srvs));
            let uavs = [Some(dst_uav.clone())];
            o.context
                .CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), None);
            o.context.Dispatch(sw.div_ceil(16), sh.div_ceil(16), 1);
            // Unbind SRV/UAV so the next frame's CopySubresourceRegion has no hazard.
            let no_srv: [Option<ID3D11ShaderResourceView>; 1] = [None];
            o.context.CSSetShaderResources(0, Some(&no_srv));
            let no_uav: [Option<ID3D11UnorderedAccessView>; 1] = [None];
            o.context
                .CSSetUnorderedAccessViews(0, 1, Some(no_uav.as_ptr()), None);

            o.context.CopyResource(dst_staging, dst_tex);
            let mut m = D3D11_MAPPED_SUBRESOURCE::default();
            o.context
                .Map(dst_staging, 0, D3D11_MAP_READ, 0, Some(&raw mut m))
                .ok()?;
            let pitch = m.RowPitch as usize;
            let len = pitch * (sh as usize - 1) + sw as usize;
            let slice = std::slice::from_raw_parts(m.pData.cast::<u8>(), len);
            let out = f(slice, pitch);
            o.context.Unmap(dst_staging, 0);
            Some(out)
        }
    }

    /// Calls `f` with views of `rects` (screen coordinates, inside the
    /// last `dirty` area) straight from mapped memory, without copying.
    /// Stages only `rects` from VRAM to CPU memory when needed.
    /// `None` if they are not available.
    pub fn with_pixels<R>(
        &mut self,
        rects: &[ScreenRect],
        f: impl FnOnce(&[Pixels]) -> R,
    ) -> Option<R> {
        let first = *rects.first()?;
        let i = self.output_for(first)?;
        let o = &mut self.outputs[i];
        if !ensure_staged(o, rects) {
            return None;
        }
        let tex = o.staging.as_ref()?;
        unsafe {
            let mut m = D3D11_MAPPED_SUBRESOURCE::default();
            o.context
                .Map(tex, 0, D3D11_MAP_READ, 0, Some(&raw mut m))
                .ok()?;
            let pitch = m.RowPitch as usize;
            let (ow, oh) = (o.rect.w as usize, o.rect.h as usize);
            let all = std::slice::from_raw_parts(m.pData.cast::<u8>(), pitch * (oh - 1) + ow * 4);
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
        let o = &mut self.outputs[i];
        if !ensure_staged(o, rects) {
            return None;
        }
        let tex = o.staging.as_ref()?;
        unsafe {
            let mut m = D3D11_MAPPED_SUBRESOURCE::default();
            o.context
                .Map(tex, 0, D3D11_MAP_READ, 0, Some(&raw mut m))
                .ok()?;
            let pitch = m.RowPitch as usize;
            let base = m.pData.cast::<u8>();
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

impl Output {
    fn has_area(&self, area: ScreenRect) -> bool {
        self.gpu_valid.is_some_and(|s| contains(s, area))
            || self.staged_full.is_some_and(|s| contains(s, area))
    }
}

/// Ensures `rects` are present in `o.staging` for the latest captured frame,
/// copying only the requested rectangles (or their union bbox if many) from
/// `o.gpu_snap` so small dirty updates never read back the full desktop.
fn ensure_staged(o: &mut Output, rects: &[ScreenRect]) -> bool {
    if rects.is_empty() {
        return false;
    }
    if o.staging_gen == o.gpu_gen
        && o.staged_full
            .is_some_and(|s| rects.iter().all(|r| contains(s, *r)))
        && o.staging.is_some()
    {
        return true;
    }
    let Some(valid) = o.gpu_valid else {
        return false;
    };
    if !rects.iter().all(|r| contains(valid, *r)) {
        return false;
    }
    let (Some(snap), Some((w, h, fmt))) = (&o.gpu_snap, o.gpu_desc) else {
        return false;
    };
    if o.staging.is_none() {
        let sd = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: fmt,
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
        if unsafe {
            o.device
                .CreateTexture2D(&raw const sd, None, Some(&raw mut st))
        }
        .is_err()
        {
            return false;
        }
        o.staging = st;
    }
    let Some(st) = &o.staging else {
        return false;
    };
    let origin = o.rect;
    let copy_rect = |r: ScreenRect| {
        let b = D3D11_BOX {
            left: (r.x - origin.x) as u32,
            top: (r.y - origin.y) as u32,
            front: 0,
            right: (r.x + r.w - origin.x) as u32,
            bottom: (r.y + r.h - origin.y) as u32,
            back: 1,
        };
        unsafe {
            o.context
                .CopySubresourceRegion(st, 0, b.left, b.top, 0, snap, 0, Some(&raw const b));
        }
    };
    if rects.len() > 8 {
        let x0 = rects.iter().map(|r| r.x).min().unwrap_or(0);
        let y0 = rects.iter().map(|r| r.y).min().unwrap_or(0);
        let x1 = rects.iter().map(|r| r.x + r.w).max().unwrap_or(0);
        let y1 = rects.iter().map(|r| r.y + r.h).max().unwrap_or(0);
        copy_rect(ScreenRect::new(x0, y0, x1 - x0, y1 - y0));
    } else {
        for &r in rects {
            copy_rect(r);
        }
    }
    o.staging_gen = o.gpu_gen;
    o.staged_full = (rects.len() == 1).then_some(rects[0]);
    true
}

fn init_luma_pipeline(device: &ID3D11Device) -> Option<LumaPipeline> {
    unsafe {
        if device.GetFeatureLevel().0 < D3D_FEATURE_LEVEL_11_0.0 {
            tracing::debug!("GPU luma disabled: D3D feature level < 11.0");
            return None;
        }
        let mut blob: Option<ID3DBlob> = None;
        let mut errs: Option<ID3DBlob> = None;
        let hr = D3DCompile(
            LUMA_CS_HLSL.as_ptr().cast(),
            LUMA_CS_HLSL.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(c"main".as_ptr().cast()),
            PCSTR(c"cs_5_0".as_ptr().cast()),
            0,
            0,
            &raw mut blob,
            Some(&raw mut errs),
        );
        if let Err(e) = hr {
            tracing::debug!("GPU luma shader compile failed: {e}");
            return None;
        }
        let blob = blob?;
        let bytecode =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let mut shader: Option<ID3D11ComputeShader> = None;
        if let Err(e) = device.CreateComputeShader(bytecode, None, Some(&raw mut shader)) {
            tracing::debug!("CreateComputeShader failed: {e}");
            return None;
        }
        let shader = shader?;
        let bd = D3D11_BUFFER_DESC {
            ByteWidth: std::mem::size_of::<LumaParams>() as u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let mut cbuf: Option<ID3D11Buffer> = None;
        if let Err(e) = device.CreateBuffer(&raw const bd, None, Some(&raw mut cbuf)) {
            tracing::debug!("CreateBuffer (luma params) failed: {e}");
            return None;
        }
        tracing::debug!("D3D11 GPU luma compute shader initialized");
        Some(LumaPipeline {
            shader,
            cbuf: cbuf?,
            dst_tex: None,
            dst_uav: None,
            dst_staging: None,
            dst_w: 0,
            dst_h: 0,
        })
    }
}

fn ensure_luma_targets(device: &ID3D11Device, pipe: &mut LumaPipeline, sw: u32, sh: u32) -> bool {
    if pipe.dst_w == sw
        && pipe.dst_h == sh
        && pipe.dst_tex.is_some()
        && pipe.dst_uav.is_some()
        && pipe.dst_staging.is_some()
    {
        return true;
    }
    unsafe {
        let gpu_desc = D3D11_TEXTURE2D_DESC {
            Width: sw,
            Height: sh,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut dst_tex: Option<ID3D11Texture2D> = None;
        if device
            .CreateTexture2D(&raw const gpu_desc, None, Some(&raw mut dst_tex))
            .is_err()
        {
            return false;
        }
        let Some(tex) = dst_tex else {
            return false;
        };
        let mut dst_uav: Option<ID3D11UnorderedAccessView> = None;
        if device
            .CreateUnorderedAccessView(&tex, None, Some(&raw mut dst_uav))
            .is_err()
        {
            return false;
        }
        let st_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            ..gpu_desc
        };
        let mut dst_staging: Option<ID3D11Texture2D> = None;
        if device
            .CreateTexture2D(&raw const st_desc, None, Some(&raw mut dst_staging))
            .is_err()
        {
            return false;
        }
        pipe.dst_tex = Some(tex);
        pipe.dst_uav = dst_uav;
        pipe.dst_staging = dst_staging;
        pipe.dst_w = sw;
        pipe.dst_h = sh;
        true
    }
}

/// Takes the next frame's metadata (if any); when something in `area`
/// changed, copies `area` VRAM-to-VRAM into `o.gpu_snap` (zero `PCIe` traffic).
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
        match dup.AcquireNextFrame(0, &raw mut info, &raw mut res) {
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
                moves.resize(cap / msz + 1, DXGI_OUTDUPL_MOVE_RECT::default());
                dup.GetFrameMoveRects(
                    (moves.len() * msz) as u32,
                    moves.as_mut_ptr(),
                    &raw mut need,
                )?;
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
                dup.GetFrameDirtyRects(
                    (rects.len() * rsz) as u32,
                    rects.as_mut_ptr(),
                    &raw mut need,
                )?;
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
            let need_copy = info.LastPresentTime != 0 && (!out.is_empty() || !o.has_area(area));
            if need_copy && let Some(res) = &res {
                let tex: ID3D11Texture2D = res.cast()?;
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                tex.GetDesc(&raw mut desc);
                let cur_key = (desc.Width, desc.Height, desc.Format);
                if o.gpu_desc != Some(cur_key) {
                    o.gpu_snap = None;
                    o.gpu_srv = None;
                    o.staging = None;
                    o.staged_full = None;
                    o.gpu_valid = None;
                    o.gpu_desc = None;
                    let gd = D3D11_TEXTURE2D_DESC {
                        Width: desc.Width,
                        Height: desc.Height,
                        MipLevels: 1,
                        ArraySize: 1,
                        Format: desc.Format,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Usage: D3D11_USAGE_DEFAULT,
                        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                        CPUAccessFlags: 0,
                        MiscFlags: 0,
                    };
                    let mut snap: Option<ID3D11Texture2D> = None;
                    if o.device
                        .CreateTexture2D(&raw const gd, None, Some(&raw mut snap))
                        .is_ok()
                        && let Some(snap_tex) = snap
                    {
                        let mut srv: Option<ID3D11ShaderResourceView> = None;
                        if desc.Format != DXGI_FORMAT_UNKNOWN {
                            let _ = o.device.CreateShaderResourceView(
                                &snap_tex,
                                None,
                                Some(&raw mut srv),
                            );
                        }
                        o.gpu_snap = Some(snap_tex);
                        o.gpu_srv = srv;
                        o.gpu_desc = Some(cur_key);
                    }
                }
                let b = D3D11_BOX {
                    left: (area.x - origin.x) as u32,
                    top: (area.y - origin.y) as u32,
                    front: 0,
                    right: (area.x + area.w - origin.x) as u32,
                    bottom: (area.y + area.h - origin.y) as u32,
                    back: 1,
                };
                if let Some(snap) = &o.gpu_snap {
                    o.context.CopySubresourceRegion(
                        snap,
                        0,
                        b.left,
                        b.top,
                        0,
                        &tex,
                        0,
                        Some(&raw const b),
                    );
                    o.gpu_valid = Some(area);
                    o.gpu_gen = o.gpu_gen.wrapping_add(1);
                } else {
                    // Fallback: copy directly into CPU staging if GPU snapshot failed.
                    if o.staging.is_none() {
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
                        o.device
                            .CreateTexture2D(&raw const sd, None, Some(&raw mut st))?;
                        o.staging = st;
                    }
                    if let Some(st) = &o.staging {
                        o.context.CopySubresourceRegion(
                            st,
                            0,
                            b.left,
                            b.top,
                            0,
                            &tex,
                            0,
                            Some(&raw const b),
                        );
                        o.gpu_gen = o.gpu_gen.wrapping_add(1);
                        o.staging_gen = o.gpu_gen;
                        o.staged_full = Some(area);
                    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChangeDetector;

    #[test]
    fn gpu_luma_matches_cpu_bgra_luma_when_dxgi_available() {
        let Some(mut watcher) = DirtyWatcher::new() else {
            return;
        };
        let mon = watcher.outputs[0].rect;
        let area = ScreenRect::new(mon.x, mon.y, mon.w.min(1920), mon.h.min(1080));
        // Acquire a frame (retry briefly after DuplicateOutput; skips on headless/RDP).
        let mut img = None;
        for _ in 0..10 {
            let _ = watcher.dirty(area);
            if let Some(mut imgs) = watcher.read(&[area]) {
                img = Some(imgs.remove(0));
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let Some(img) = img else {
            return;
        };
        let (step, sw, sh) = ChangeDetector::sample_layout_for(img.width, img.height);
        let gpu_luma = watcher.with_luma(area, step, sw, sh, |slice, pitch| {
            let mut out = Vec::with_capacity((sw * sh) as usize);
            for y in 0..sh as usize {
                out.extend_from_slice(&slice[y * pitch..y * pitch + sw as usize]);
            }
            out
        });
        let Some(gpu) = gpu_luma else {
            // Monitor may be in HDR format or feature level < 11.0.
            return;
        };
        assert_eq!(gpu.len(), (sw * sh) as usize);
        let mut max_diff = 0u8;
        for sy in 0..sh as usize {
            for sx in 0..sw as usize {
                let px_x = (sx * step as usize).min(img.width as usize - 1);
                let px_y = (sy * step as usize).min(img.height as usize - 1);
                let off = (px_y * img.width as usize + px_x) * 4;
                let b = u32::from(img.data[off]);
                let g = u32::from(img.data[off + 1]);
                let r = u32::from(img.data[off + 2]);
                let cpu = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
                let diff = gpu[sy * sw as usize + sx].abs_diff(cpu);
                max_diff = max_diff.max(diff);
            }
        }
        assert!(
            max_diff <= 1,
            "GPU luma diverged from CPU BGRA luma by {max_diff} (expected <= 1)"
        );
    }
}
