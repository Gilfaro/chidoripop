//! The worker thread: owns the OCR engine (kept warm), captures on demand
//! or when auto-recapture sees the target change, keeps recent frames for
//! mining, and fills screenshots into mined notes.

use crate::config::{Config, EngineKind, Target};
use crate::engines;
use crate::target::{self, Resolved};
use chidoripop_capture::{
    Change, ChangeDetector, ChangeParams, DirtyWatcher, Pixels, ScreenRect, gdi,
};
use chidoripop_core::text::is_japanese_text;
use chidoripop_core::{BgraImage, OcrEngine, OcrResult, Rect};
use chidoripop_ipc::ToOverlay;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

pub enum Cmd {
    Capture,
    SetAuto(bool),
    SetTarget(Target),
    SetEngine(EngineKind),
    /// A note was written; fill its picture from frame `frame_id`.
    Note {
        note_id: i64,
        frame_id: Option<u64>,
        template: Option<String>,
        url: Option<String>,
        key: Option<String>,
    },
    Reload(Box<Config>),
    Quit,
}

/// Where the controller sends overlay updates and status lines.
pub trait Sink: Send + 'static {
    fn overlay(&self, msg: ToOverlay);
    fn status(&self, text: String);
}

struct Frame {
    id: u64,
    image: BgraImage,
    source: String,
}

#[derive(Default, Clone, Copy)]
struct Episode {
    /// Polls in this episode that reported `changed`.
    polls: u32,
    /// Peak watched edge changes in a single poll.
    peak: usize,
    /// Threshold corresponding to `peak`.
    needed: usize,
    /// Whether the peak poll was dominated by background motion.
    jumped: bool,
    /// Whether a high-confidence static/text-loss signal fired.
    had_strong: bool,
    /// True only if every trigger in this episode came solely from
    /// out-of-zone `new_static` (eligible for the Stage-2 detector gate).
    out_of_zone_only: bool,
}

#[allow(clippy::struct_excessive_bools, reason = "independent state flags")]
pub struct Controller<S: Sink> {
    cfg: Config,
    sink: S,
    engine: Option<Box<dyn OcrEngine>>,
    engine_kind: Option<EngineKind>,
    frames: VecDeque<Frame>,
    next_id: u64,
    detector: ChangeDetector,
    /// First and latest change of the current episode.
    pending: Option<(Instant, Instant)>,
    last: Option<(ScreenRect, OcrResult, u64)>,
    shown: bool,
    /// Window the shown text came from.
    last_hwnd: Option<isize>,
    /// False while that window is minimized, hidden or covered: the overlay
    /// is hidden then (text kept) and auto mode stops polling.
    target_visible: bool,
    /// Desktop Duplication dirty rectangles (`Err` once it failed to start).
    dirty: Option<Result<DirtyWatcher, ()>>,
    /// Window matched by the last poll.
    hint: Option<isize>,
    /// Parts of the polled area hidden by windows above the target (an
    /// always-on-top Task Manager): their changes and text are not the game's.
    occluders: Vec<ScreenRect>,
    /// The text under the overlay changed and the overlay was cleared
    /// ahead of the OCR: resend even if that OCR finds the same text.
    stale: bool,
    /// Consecutive polls that saw the text under the overlay change.
    text_streak: u8,
    /// The next poll is the first after an OCR (its interval spans it).
    after_ocr: bool,
    /// Accumulated stats for the currently pending change episode.
    episode: Episode,
    /// Consecutive polls in which nothing at all changed in the area.
    still: u8,
    /// Consecutive polls in a busy scene where the text zone stayed quiet.
    zone_still: u8,
    /// A new static structure just landed (`age == 1`) in a busy scene: poll
    /// faster once to confirm it quickly.
    warming: bool,
    /// True when the last poll used DXGI on a still scene: safe to poll at
    /// low latency (`STILL_DXGI_POLL_MS`) for near-zero CPU.
    dxgi_still: bool,
    /// Consecutive single-poll (instant-cut) episodes seen recently: enables
    /// faster 1-poll settle on instant-text VNs and subtitle cuts.
    instant_streak: u8,
}

const KEEP_FRAMES: usize = 6;

fn change_params(cfg: &Config) -> ChangeParams {
    ChangeParams {
        cell_delta: cfg.auto.cell_delta,
        min_cells: cfg.auto.min_cells.max(1),
        flicker: cfg.auto.flicker,
    }
}

impl<S: Sink> Controller<S> {
    pub fn new(cfg: Config, sink: S) -> Self {
        let params = change_params(&cfg);
        Self {
            cfg,
            sink,
            engine: None,
            engine_kind: None,
            frames: VecDeque::new(),
            next_id: 1,
            detector: ChangeDetector::new(params),
            pending: None,
            last: None,
            shown: false,
            last_hwnd: None,
            target_visible: true,
            occluders: Vec::new(),
            stale: false,
            text_streak: 0,
            after_ocr: false,
            episode: Episode::default(),
            still: 0,
            zone_still: 0,
            warming: false,
            dxgi_still: false,
            instant_streak: 0,
            dirty: None,
            hint: None,
        }
    }

    pub fn run(mut self, rx: &Receiver<Cmd>) {
        if self.cfg.general.preload_engine {
            let _ = self.engine();
        }
        loop {
            let tick = if self.cfg.auto.enabled {
                // Faster while a change is pending, a static candidate is
                // warming up, or DXGI is watching a still scene (clean DXGI
                // polls cost ~0.1 ms, cutting click-to-OCR latency ~3x).
                let ms = if self.pending.is_some() || self.warming {
                    self.cfg.auto.poll_ms.min(PENDING_POLL_MS)
                } else if self.dxgi_still {
                    self.cfg.auto.poll_ms.min(STILL_DXGI_POLL_MS)
                } else {
                    self.cfg.auto.poll_ms
                };
                Some(ms.max(50))
            } else {
                // Only to follow the target window's visibility.
                (self.shown && self.last_hwnd.is_some()).then_some(250)
            };
            let cmd = if let Some(ms) = tick {
                match rx.recv_timeout(Duration::from_millis(ms)) {
                    Ok(c) => Some(c),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            } else {
                match rx.recv() {
                    Ok(c) => Some(c),
                    Err(_) => return,
                }
            };
            match cmd {
                None => {
                    if self.watch_target() && self.cfg.auto.enabled {
                        self.poll();
                    }
                }
                Some(Cmd::Capture) => self.capture_now(),
                Some(Cmd::SetAuto(on)) => {
                    self.cfg.auto.enabled = on;
                    self.detector.reset();
                    self.pending = None;
                    self.warming = false;
                    self.zone_still = 0;
                    self.dxgi_still = false;
                    self.instant_streak = 0;
                    self.sink
                        .status(format!("auto-recapture {}", if on { "on" } else { "off" }));
                }
                Some(Cmd::SetTarget(t)) => {
                    self.cfg.target = t;
                    self.detector.reset();
                    self.pending = None;
                    self.warming = false;
                    self.zone_still = 0;
                    self.dxgi_still = false;
                    self.instant_streak = 0;
                    self.last = None;
                    self.capture_now();
                }
                Some(Cmd::SetEngine(k)) => {
                    self.cfg.general.engine = k;
                    let _ = self.engine();
                    if self.engine_kind == Some(k) {
                        self.sink.status(format!("engine: {k:?}"));
                        self.reread();
                    }
                }
                Some(Cmd::Note {
                    note_id,
                    frame_id,
                    template,
                    url,
                    key,
                }) => self.fill_note(
                    note_id,
                    frame_id,
                    template.as_deref(),
                    url.as_deref(),
                    key.as_deref(),
                ),
                Some(Cmd::Reload(cfg)) => {
                    self.cfg = *cfg;
                    self.detector.params = change_params(&self.cfg);
                    // Re-read with the new settings, as an engine switch does.
                    let _ = self.engine();
                    self.reread();
                }
                Some(Cmd::Quit) => return,
            }
        }
    }

    fn engine(&mut self) -> Option<&mut Box<dyn OcrEngine>> {
        let want = self.cfg.general.engine;
        if self.engine_kind != Some(want) {
            // Drop the old engine first: OCR runtimes are big.
            self.engine = None;
            self.engine_kind = None;
            let t = Instant::now();
            match engines::create(want, &self.cfg) {
                Ok(mut e) => {
                    tracing::info!(
                        "engine {} loaded in {} ms",
                        e.name(),
                        t.elapsed().as_millis()
                    );
                    #[cfg(feature = "onnx")]
                    if matches!(
                        want,
                        EngineKind::PpOcr | EngineKind::Meiki | EngineKind::Vocr
                    ) && self.cfg.ppocr.webgpu
                    {
                        // WebGPU compiles WGSL shaders per input shape on first use:
                        // do it now, on the target's real frame when there is one,
                        // rather than on the first hotkey.
                        let t = Instant::now();
                        let frame = target::resolve(&self.cfg.target)
                            .and_then(|r| target::capture(&r, self.cfg.capture.method, false).ok())
                            .or_else(|| BgraImage::new(960, 320, vec![128; 960 * 320 * 4]).ok());
                        if let Some(img) = frame {
                            let _ = engines::run(e.as_mut(), &img, &self.cfg);
                        }
                        tracing::info!("WebGPU warm-up in {} ms", t.elapsed().as_millis());
                    }
                    self.engine = Some(e);
                    self.engine_kind = Some(want);
                }
                Err(e) => {
                    tracing::error!("engine {want:?}: {e:#}");
                    self.sink
                        .status(format!("OCR engine {want:?} failed: {e:#}"));
                    return None;
                }
            }
        }
        self.engine.as_mut()
    }

    /// Another engine: read the target again with it (when there is one).
    fn reread(&mut self) {
        if target::resolve(&self.cfg.target).is_some() {
            self.detector.reset();
            self.pending = None;
            self.warming = false;
            self.zone_still = 0;
            self.capture_now();
        }
    }

    fn capture_now(&mut self) {
        let Some(r) = target::resolve(&self.cfg.target) else {
            self.sink.status("capture target not found".into());
            self.clear();
            return;
        };
        self.refresh_occluders(&r);
        let t = Instant::now();
        match target::capture(&r, self.cfg.capture.method, false) {
            Ok(img) => {
                tracing::debug!(
                    "capture {}x{} in {} ms",
                    img.width,
                    img.height,
                    t.elapsed().as_millis()
                );
                self.ocr_and_send(&r, img, true);
            }
            Err(e) => {
                tracing::warn!("capture failed: {e:#}");
                self.sink.status(format!("capture failed: {e:#}"));
            }
        }
    }

    /// Hides/shows the overlay with the window its text came from. Returns
    /// whether that window is on screen (always true without text/window).
    fn watch_target(&mut self) -> bool {
        let Some(h) = self.last_hwnd.filter(|_| self.shown) else {
            return true;
        };
        if chidoripop_capture::window::info(h).is_none() {
            self.clear(); // closed
            return true;
        }
        // Hidden when windows above it (focused or always-on-top) cover a
        // real share of the shown lines. Measured per line: a stray
        // "line" OCR'd in the scenery must not stretch the text's extent.
        let lines = self
            .last
            .as_ref()
            .map_or_default(|(area, res, id)| reading_rects(*area, res, self.frame_size(*id)));
        let visible =
            chidoripop_capture::window::is_shown(h) && covered_share(h, &lines) < HIDE_COVERED;
        if visible != self.target_visible {
            tracing::debug!(
                "target window {}",
                if visible {
                    "back: showing overlay"
                } else {
                    "hidden/covered: hiding overlay"
                }
            );
            self.target_visible = visible;
            self.sink.overlay(ToOverlay::Visible { on: visible });
            if visible {
                // It may have moved while away.
                if let (Some(r), Some((_, result, id))) =
                    (target::resolve(&self.cfg.target), self.last.clone())
                {
                    self.send_ocr(&r, id, result);
                }
                self.pending = None;
            }
        }
        visible
    }

    fn poll(&mut self) {
        let Some(r) = target::resolve_with(&self.cfg.target, self.hint) else {
            self.hint = None;
            self.clear();
            return;
        };
        self.hint = r.window.as_ref().map(|w| w.hwnd);
        self.refresh_occluders(&r);
        // The window moved: move the text with it, no OCR needed.
        if let Some((area, result, frame_id)) = &self.last
            && (area.x != r.area.x || area.y != r.area.y)
            && area.w == r.area.w
            && area.h == r.area.h
        {
            let (fid, res) = (*frame_id, result.clone());
            self.send_ocr(&r, fid, res);
        }
        let t = Instant::now();
        let Some((mut change, how)) = self.observe(&r) else {
            return;
        };
        let now = Instant::now();
        tracing::trace!("poll ({how}) in {} µs: {change:?}", t.elapsed().as_micros());
        let using_dxgi = matches!(how, "clean" | "dirty" | "gpu-luma" | "full");
        self.warming = change.warming;
        self.dxgi_still = using_dxgi && !change.busy && !change.warming;
        // The poll after an OCR spans its ~0.5 s: a moving background moved
        // that much further and the edges around the text jump a little. Only
        // a whole new line (or confirmed static/text-loss signal) counts then,
        // or every OCR would start the next.
        let big = (self.detector.params.min_cells * 12).max(change.zone_min * 4);
        // The background jumped: far more changed outside the text than at
        // it. A line appearing as the scene stops changes little outside.
        let jump = change.busy && change.outside_edges >= change.zone * 4;
        let strong = change.text_lost > 0 || change.new_static > 0;
        if std::mem::take(&mut self.after_ocr) && jump && !strong && change.zone < big {
            change.changed = false;
            change.text = false;
        }
        // Subtitle/dialogue disappeared cleanly into empty moving video: clear
        // the stale overlay and skip running OCR on an empty background.
        if change.empty_disappear && self.shown {
            tracing::debug!("text disappeared into empty moving scene: clearing without OCR");
            self.clear();
            self.pending = None;
            self.still = 0;
            self.zone_still = 0;
            self.warming = false;
            self.text_streak = 0;
            self.detector.clear_protected();
            return;
        }
        // The shown line is being replaced: drop its boxes now rather than
        // leave them over the new text until the OCR is done.
        self.text_streak = if change.text && change.changed {
            self.text_streak.saturating_add(1)
        } else {
            0
        };
        if (change.clear_overlay || self.text_streak >= 2) && self.shown && !self.stale {
            tracing::debug!("text under the overlay changed: clearing it");
            self.stale = true;
            self.sink.overlay(ToOverlay::Clear);
        }
        if change.changed {
            if self.pending.is_none() {
                self.episode = Episode {
                    out_of_zone_only: change.out_of_zone_only,
                    ..Episode::default()
                };
            } else {
                self.episode.out_of_zone_only &= change.out_of_zone_only;
            }
            let first = self.pending.map_or(now, |(f, _)| f);
            self.pending = Some((first, now));
            self.episode.polls += 1;
            self.episode.had_strong |= strong;
            if change.zone >= self.episode.peak {
                self.episode.peak = change.zone;
                self.episode.needed = big;
                self.episode.jumped = jump;
            }
        }
        let Some((first, last)) = self.pending else {
            return;
        };
        // Two polls with nothing changing anywhere (or the text zone quiet in
        // a moving scene): done, no need to wait out all of `settle_ms`.
        // On instant-cut games/subtitles (no typewriter), 1 quiet poll >= 80 ms
        // suffices; on `confirmed_static`, 3 consecutive stationary frames were
        // already verified so settle immediately.
        self.still =
            if change.cells == 0 && change.outside_edges == 0 && !change.changed && !change.warming
            {
                self.still.saturating_add(1)
            } else {
                0
            };
        self.zone_still = if change.busy
            && !change.changed
            && !change.warming
            && change.zone == 0
            && !change.text
        {
            self.zone_still.saturating_add(1)
        } else {
            0
        };
        let fast_cut = !change.busy
            && self.instant_streak >= 2
            && self.still >= 1
            && now.duration_since(last) >= Duration::from_millis(80);
        let quiet = fast_cut
            || ((self.still >= 2 || self.zone_still >= 2)
                && now.duration_since(last) >= Duration::from_millis(150));
        let settled = change.confirmed_static
            || quiet
            || now.duration_since(last) >= Duration::from_millis(self.cfg.auto.settle_ms);
        let overdue = now.duration_since(first) >= Duration::from_millis(self.cfg.auto.max_wait_ms);
        if !settled && !overdue {
            return;
        }
        self.pending = None;
        self.zone_still = 0;
        if self.episode.polls <= 1 {
            self.instant_streak = self.instant_streak.saturating_add(1).min(8);
        } else {
            self.instant_streak = 0;
        }
        if overdue && !settled {
            tracing::debug!(
                "changes did not settle in {} ms; OCR anyway",
                self.cfg.auto.max_wait_ms
            );
        } else {
            tracing::debug!(
                "settled after {} ms of changes",
                last.duration_since(first).as_millis()
            );
        }
        // Transient change (eye blink, passing petal, flash) returned to the
        // exact last OCR'd frame before settling: skip OCR completely.
        if self.shown && !self.stale && !self.detector.differs_from_ocr() {
            tracing::debug!("frame returned to last OCR'd state: no OCR");
            self.detector.end_episode();
            return;
        }
        // A few cells blinked once (a sparkle, an icon): learn them as noise
        // without paying for an OCR that would only find the same text.
        if self.shown && self.detector.episode_is_tiny() {
            tracing::debug!("tiny change: learned as noise, no OCR");
            self.detector.episode_useless();
            return;
        }
        // In a moving scene, one poll a bit over the noise, with far more
        // changing outside the text, then quiet: the background jumped (a
        // hitch, a frame drop). Text keeps typing for several polls, or
        // appears at once mostly at the text.
        let ep = self.episode;
        if self.shown && ep.jumped && !ep.had_strong && ep.polls == 1 && ep.peak < ep.needed {
            tracing::debug!(
                "one-poll blip in a moving scene ({} < {}): no OCR",
                ep.peak,
                ep.needed
            );
            self.detector.end_episode();
            return;
        }
        let Some(img) = self.grab(&r) else { return };
        // Stage-2 detector gate: for out-of-zone static candidates in a busy
        // scene (game HUDs, paused video frames, camera cuts), run only the
        // cheap text detector first and veto before paying for recognition/LM.
        if ep.out_of_zone_only
            && let Some([rx, ry, rw, rh]) = self.detector.episode_roi(img.width, img.height)
            && let Some(engine) = self.engine()
        {
            let gate_t = Instant::now();
            match engine.has_text_in_roi(&img, Rect::new(rx, ry, rw, rh)) {
                Ok(Some(false)) => {
                    tracing::debug!(
                        "stage-2 detector vetoed out-of-zone ROI ({rw:.0}x{rh:.0}) in {} ms: no OCR",
                        gate_t.elapsed().as_millis()
                    );
                    self.detector.episode_useless();
                    return;
                }
                Ok(Some(true)) => {
                    tracing::debug!(
                        "stage-2 detector confirmed text in ROI ({rw:.0}x{rh:.0}) in {} ms",
                        gate_t.elapsed().as_millis()
                    );
                }
                Ok(None) => {}
                Err(e) => tracing::debug!("stage-2 gate skipped: {e:#}"),
            }
        }
        // Diagnostics: CHIDORIPOP_DUMP=<dir> saves the frames OCR'd on the timer.
        if overdue
            && !settled
            && let Some(dir) = std::env::var_os("CHIDORIPOP_DUMP")
        {
            let p = std::path::Path::new(&dir).join(format!("overdue-{}.png", chrono_stamp()));
            if let Err(e) = img.save_png(&p) {
                tracing::warn!("dump {}: {e:#}", p.display());
            } else {
                tracing::debug!("dumped {}", p.display());
            }
        }
        self.after_ocr = true;
        match self.ocr_and_send(&r, img, false) {
            Some(false) => {
                tracing::debug!(
                    "same text: learning the changed cells as noise ({} masked)",
                    change.masked
                );
                self.detector.episode_useless();
            }
            _ => self.detector.end_episode(),
        }
    }

    /// `Some(true)` when the text changed (or `force`), `Some(false)` when
    /// it was the same, `None` when OCR did not run.
    /// One change-detection step for `r`, as cheap as possible:
    /// - on screen, with dirty rectangles: read only the dirty parts (or
    ///   nothing at all when nothing in the area changed);
    /// - on screen without them: one scaled-down screen copy;
    /// - covered/background window: `PrintWindow`, reduced by the detector.
    fn observe(&mut self, r: &Resolved) -> Option<(Change, &'static str)> {
        let (aw, ah) = (r.area.w as u32, r.area.h as u32);
        if target::on_screen(r) {
            if self.dirty.is_none() {
                self.dirty = Some(DirtyWatcher::new().ok_or(()));
            }
            let mut rects = match &mut self.dirty {
                Some(Ok(w)) => w.dirty(r.area),
                _ => None,
            };
            // A live window drawn over the area (Task Manager's graphs).
            if let Some(rects) = &mut rects {
                rects.retain(|q| {
                    !self
                        .occluders
                        .iter()
                        .any(|o| chidoripop_capture::window::contains(*o, *q))
                });
            }
            if let Some(rects) = rects {
                let (step, sw, sh) = ChangeDetector::sample_layout_for(aw, ah);
                if !self.detector.has_exact_grid(aw, ah) {
                    let det = &mut self.detector;
                    if let Some(Ok(w)) = &mut self.dirty
                        && let Some(c) = w.with_luma(r.area, step, sw, sh, |luma, pitch| {
                            det.update_luma(aw, ah, step, sw, sh, luma, pitch)
                        })
                    {
                        return Some((c, "gpu-luma"));
                    }
                    let viewed = match &mut self.dirty {
                        Some(Ok(w)) => w.with_pixels(&[r.area], |v| det.update_pixels(&v[0])),
                        _ => None,
                    };
                    let change = match viewed {
                        Some(c) => c,
                        None => self.detector.update(&gdi::capture_screen(r.area).ok()?),
                    };
                    return Some((change, "full"));
                }
                if rects.is_empty() {
                    return Some((self.detector.update_unchanged(), "clean"));
                }
                // Large / full-screen dirty update (video playback, moving 3D
                // game, full-screen fade): GPU point-sampled R8 luma transfers
                // ~130 KB instead of 8.3 MB and skips CPU BGRA→luma conversion.
                let total_area = u64::from(aw) * u64::from(ah);
                let dirty_area: u64 = rects
                    .iter()
                    .map(|q| u64::from(q.w.max(0) as u32) * u64::from(q.h.max(0) as u32))
                    .sum();
                if rects.len() > 8 || dirty_area.saturating_mul(4) >= total_area {
                    let det = &mut self.detector;
                    if let Some(Ok(w)) = &mut self.dirty
                        && let Some(c) = w.with_luma(r.area, step, sw, sh, |luma, pitch| {
                            det.update_luma(aw, ah, step, sw, sh, luma, pitch)
                        })
                    {
                        return Some((c, "gpu-luma"));
                    }
                }
                // Many small rects: one bounding box is cheaper than many copies.
                let rel: Vec<[i32; 4]> = if rects.len() > 8 {
                    let x0 = rects.iter().map(|q| q.x).min()?;
                    let y0 = rects.iter().map(|q| q.y).min()?;
                    let x1 = rects.iter().map(|q| q.x + q.w).max()?;
                    let y1 = rects.iter().map(|q| q.y + q.h).max()?;
                    vec![[x0 - r.area.x, y0 - r.area.y, x1 - x0, y1 - y0]]
                } else {
                    rects
                        .iter()
                        .map(|q| [q.x - r.area.x, q.y - r.area.y, q.w, q.h])
                        .collect()
                };
                let cells: Vec<[u32; 4]> = rel
                    .into_iter()
                    .filter_map(|q| self.detector.patch_rect(q))
                    .collect();
                let screen: Vec<ScreenRect> = cells
                    .iter()
                    .map(|p| {
                        ScreenRect::new(
                            r.area.x + p[0] as i32,
                            r.area.y + p[1] as i32,
                            p[2] as i32,
                            p[3] as i32,
                        )
                    })
                    .collect();
                let det = &mut self.detector;
                let viewed = match &mut self.dirty {
                    Some(Ok(w)) => w.with_pixels(&screen, |views| {
                        let patches: Vec<([u32; 4], Pixels)> =
                            cells.iter().copied().zip(views.iter().copied()).collect();
                        det.update_patches(&patches)
                    }),
                    _ => None,
                };
                if let Some(c) = viewed {
                    return Some((c, "dirty"));
                }
                let imgs = screen
                    .iter()
                    .map(|s| gdi::capture_screen(*s).ok())
                    .collect::<Option<Vec<_>>>()?;
                let patches: Vec<([u32; 4], Pixels)> = cells
                    .iter()
                    .copied()
                    .zip(imgs.iter().map(Pixels::from))
                    .collect();
                return Some((self.detector.update_patches(&patches), "dirty-gdi"));
            }
            let thumb = target::capture_poll(r, self.cfg.capture.method).ok()?;
            return Some((self.detector.update_scaled(&thumb), "scaled"));
        }
        let img = target::capture(r, self.cfg.capture.method, true).ok()?;
        Some((self.detector.update(&img), "window"))
    }

    fn refresh_occluders(&mut self, r: &Resolved) {
        // Only screen copies contain them; PrintWindow/WGC frames don't.
        self.occluders = match &r.window {
            Some(w) if target::on_screen(r) => {
                chidoripop_capture::window::occluders(w.hwnd, r.area, std::process::id())
            }
            _ => Vec::new(),
        };
        let rel: Vec<[f32; 4]> = self
            .occluders
            .iter()
            .map(|o| {
                [
                    (o.x - r.area.x) as f32,
                    (o.y - r.area.y) as f32,
                    o.w as f32,
                    o.h as f32,
                ]
            })
            .collect();
        self.detector
            .hide(r.area.w.max(0) as u32, r.area.h.max(0) as u32, &rel);
    }

    fn frame_size(&self, id: u64) -> Option<(u32, u32)> {
        self.frames
            .iter()
            .find(|f| f.id == id)
            .map(|f| (f.image.width, f.image.height))
    }

    fn dup_read(&mut self, rects: &[ScreenRect]) -> Option<Vec<BgraImage>> {
        match &mut self.dirty {
            Some(Ok(w)) => w.read(rects),
            _ => None,
        }
    }

    /// Full-quality frame for OCR: from the duplication copy when the area
    /// is on screen (no extra screen read), else a regular capture.
    fn grab(&mut self, r: &Resolved) -> Option<BgraImage> {
        if target::on_screen(r)
            && let Some(mut v) = self.dup_read(&[r.area])
        {
            return v.pop();
        }
        target::capture(r, self.cfg.capture.method, false).ok()
    }

    fn ocr_and_send(&mut self, r: &Resolved, img: BgraImage, force: bool) -> Option<bool> {
        let cfg = self.cfg.clone();
        let engine = self.engine()?;
        let t = Instant::now();
        // Diagnostics: CHIDORIPOP_DUMP=<dir> with CHIDORIPOP_DUMP_ALL set saves every OCR'd frame.
        if std::env::var_os("CHIDORIPOP_DUMP_ALL").is_some()
            && let Some(dir) = std::env::var_os("CHIDORIPOP_DUMP")
        {
            let p = std::path::Path::new(&dir).join(format!("ocr-{}.png", chrono_stamp()));
            let _ = img.save_png(&p);
        }
        let mut result = match engines::run(engine.as_mut(), &img, &cfg) {
            Ok((res, _)) => res,
            Err(e) => {
                tracing::warn!("OCR failed: {e:#}");
                self.sink.status(format!("OCR failed: {e:#}"));
                return None;
            }
        };
        // Text of a window drawn over the target is not the target's.
        if !self.occluders.is_empty() {
            let (sx, sy) = (
                r.area.w as f32 / img.width.max(1) as f32,
                r.area.h as f32 / img.height.max(1) as f32,
            );
            let occ = self.occluders.clone();
            result.lines.retain(|l| {
                let b = l.quad.bounds();
                let s = ScreenRect::new(
                    r.area.x + (b.x * sx) as i32,
                    r.area.y + (b.y * sy) as i32,
                    (b.w * sx).ceil() as i32,
                    (b.h * sy).ceil() as i32,
                );
                !occ.iter()
                    .any(|o| chidoripop_capture::window::overlaps(*o, s))
            });
        }
        // Snapshot the OCR'd frame as reference (for manual captures, also
        // initialize/sync the grid so the next auto-poll does not re-OCR it).
        if force {
            self.detector.sync_ocr(&img);
        } else {
            self.detector.commit_ocr();
        }
        // Changes under the text must always count; not under game UI
        // (SAVE/LOAD buttons, icons), whose fades must be learnable as noise.
        let has_jp = result.lines.iter().any(|l| is_japanese_text(&l.text));
        self.detector.protect(
            img.width,
            img.height,
            result
                .lines
                .iter()
                .filter(|l| !has_jp || is_japanese_text(&l.text))
                .map(|l| {
                    let b = l.quad.bounds();
                    [b.x, b.y, b.w, b.h]
                }),
        );
        tracing::info!(
            "OCR {} lines in {} ms: {}",
            result.lines.len(),
            t.elapsed().as_millis(),
            result.text().replace('\n', " / ")
        );
        let same = self.last.as_ref().is_some_and(|(area, res, _)| {
            *area == r.area && reading_text(res) == reading_text(&result)
        });
        if same && !force {
            if self.stale
                && let Some((_, res, id)) = self.last.clone()
            {
                self.send_ocr(r, id, res);
            }
            return Some(false);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.frames.push_back(Frame {
            id,
            image: img,
            source: r.source.clone(),
        });
        while self.frames.len() > KEEP_FRAMES {
            self.frames.pop_front();
        }
        if self.cfg.overlay.clipboard && !result.lines.is_empty() {
            crate::clipboard::set_text(&result.text());
        }
        self.last = Some((r.area, result.clone(), id));
        self.send_ocr(r, id, result);
        Some(true)
    }

    fn send_ocr(&mut self, r: &Resolved, frame_id: u64, result: OcrResult) {
        self.stale = false;
        self.last_hwnd = r.window.as_ref().map(|w| w.hwnd);
        if !self.target_visible {
            self.target_visible = true;
            self.sink.overlay(ToOverlay::Visible { on: true });
        }
        let bounds = chidoripop_capture::monitor_of(r.area);
        let rect = [r.area.x - bounds.x, r.area.y - bounds.y, r.area.w, r.area.h];
        if let Some(last) = &mut self.last {
            last.0 = r.area;
        }
        self.shown = true;
        let window = r.window.as_ref().map(|w| {
            [
                w.client.x - bounds.x,
                w.client.y - bounds.y,
                w.client.w,
                w.client.h,
            ]
        });
        self.sink.overlay(ToOverlay::Ocr {
            frame_id,
            bounds: bounds.to_array(),
            rect,
            result,
            window,
        });
    }

    fn clear(&mut self) {
        self.stale = false;
        if self.shown {
            self.shown = false;
            self.last = None;
            self.last_hwnd = None;
            self.sink.overlay(ToOverlay::Clear);
            if !self.target_visible {
                self.target_visible = true;
                self.sink.overlay(ToOverlay::Visible { on: true });
            }
        }
    }

    fn fill_note(
        &self,
        note_id: i64,
        frame_id: Option<u64>,
        template: Option<&str>,
        url: Option<&str>,
        key: Option<&str>,
    ) {
        if !self.cfg.anki.fill_screenshot {
            return;
        }
        // The frame the text came from; the newest one if the page had none.
        let frame = match frame_id {
            Some(id) => self.frames.iter().find(|f| f.id == id),
            None => self.frames.back(),
        };
        let Some(frame) = frame else {
            self.sink.status(format!("note {note_id}: no frame to add"));
            return;
        };
        // The whole game window, as it is now (the line is still on screen
        // while its word is mined), unless only the OCR'd area is wanted.
        let window_shot = (self.cfg.anki.screenshot_area
            == chidoripop_anki::ScreenshotArea::Window)
            .then(|| target::resolve(&self.cfg.target))
            .flatten()
            .and_then(|r| {
                let w = r.window?;
                let full = target::Resolved {
                    area: w.client,
                    window: Some(w),
                    source: r.source,
                };
                target::capture(&full, self.cfg.capture.method, false).ok()
            });
        let image = window_shot.as_ref().unwrap_or(&frame.image);
        let ctx = chidoripop_anki::NoteContext {
            note_id,
            template,
            url,
            key,
            source: &frame.source,
        };
        let t = Instant::now();
        match chidoripop_anki::fill_note_picture(&self.cfg.anki, &ctx, image) {
            Ok(fields) if fields.is_empty() => tracing::info!("note {note_id}: nothing to fill"),
            Ok(fields) => {
                tracing::info!(
                    "note {note_id}: screenshot in {} ({} ms)",
                    fields.join(", "),
                    t.elapsed().as_millis()
                );
                self.sink
                    .status(format!("screenshot added to {}", fields.join(", ")));
            }
            Err(e) => {
                tracing::warn!("note {note_id}: {e:#}");
                self.sink.status(format!("screenshot not added: {e:#}"));
            }
        }
    }
}

/// What auto-recapture compares: the Japanese lines only, letters and
/// digits only (OCR reads the same "…" as "…·" or "……" now and then), so
/// game UI that fades in and out (`SAVE LOAD QS ▶`) doesn't
/// count as new text. Everything when no line is Japanese.
fn reading_text(res: &OcrResult) -> String {
    let jp = res.lines.iter().any(|l| is_japanese_text(&l.text));
    res.lines
        .iter()
        .filter(|l| !jp || is_japanese_text(&l.text))
        .flat_map(|l| l.text.chars().filter(|c| c.is_alphanumeric()).chain(['\n']))
        .collect()
}

/// Local wall-clock time as HHMMSS-mmm (file names).
fn chrono_stamp() -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let ms = t.as_millis() % 86_400_000;
    format!(
        "{:02}{:02}{:02}-{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// Poll interval while a change is pending or warming up.
const PENDING_POLL_MS: u64 = 80;

/// Poll interval while DXGI watches a still scene (near-zero CPU per poll).
const STILL_DXGI_POLL_MS: u64 = 80;

/// Share of the shown lines' area at which the overlay hides as covered.
const HIDE_COVERED: f32 = 0.2;

/// Screen rectangles of the reading lines of `res` (OCR'd from `area`,
/// from an image of `size` when known).
fn reading_rects(area: ScreenRect, res: &OcrResult, size: Option<(u32, u32)>) -> Vec<ScreenRect> {
    let (sx, sy) = size.map_or((1.0, 1.0), |(w, h)| {
        (
            area.w as f32 / w.max(1) as f32,
            area.h as f32 / h.max(1) as f32,
        )
    });
    let jp = res.lines.iter().any(|l| is_japanese_text(&l.text));
    res.lines
        .iter()
        .filter(|l| !jp || is_japanese_text(&l.text))
        .map(|l| {
            let b = l.quad.bounds();
            ScreenRect::new(
                area.x + (b.x * sx) as i32,
                area.y + (b.y * sy) as i32,
                (b.w * sx).ceil() as i32,
                (b.h * sy).ceil() as i32,
            )
        })
        .filter(|r| r.w > 0 && r.h > 0)
        .collect()
}

/// How much of `lines` (0-1, by area) windows above `target` hide.
fn covered_share(target: isize, lines: &[ScreenRect]) -> f32 {
    let Some(first) = lines.first() else {
        return 0.0;
    };
    let bounds = lines.iter().skip(1).fold(*first, |b, r| {
        let (x0, y0) = (b.x.min(r.x), b.y.min(r.y));
        let (x1, y1) = ((b.x + b.w).max(r.x + r.w), (b.y + b.h).max(r.y + r.h));
        ScreenRect::new(x0, y0, x1 - x0, y1 - y0)
    });
    let occ = chidoripop_capture::window::occluders(target, bounds, std::process::id());
    if occ.is_empty() {
        return 0.0;
    }
    let area = |r: &ScreenRect| i64::from(r.w.max(0)) * i64::from(r.h.max(0));
    let total: i64 = lines.iter().map(area).sum();
    // Lines don't overlap each other; occluders may (counted twice: harmless).
    let hidden: i64 = lines
        .iter()
        .map(|l| {
            occ.iter()
                .map(|o| area(&l.clip(o)))
                .sum::<i64>()
                .min(area(l))
        })
        .sum();
    hidden as f32 / total.max(1) as f32
}
