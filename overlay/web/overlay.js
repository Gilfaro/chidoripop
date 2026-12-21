// chidoripop overlay page: draws OCR glyphs as transparent, absolutely positioned
// spans so Hachidori's content script can scan them, and tells the host
// when the window has to take the mouse.
//
// Transport: WebView2 (wry) exposes window.ipc.postMessage; the Electron
// preload exposes window.popupHost.send. The host calls window.popupReceive.
"use strict";

(() => {
  const textRoot = document.getElementById("text");
  const toastEl = document.getElementById("toast");
  const send = msg => {
    const json = JSON.stringify(msg);
    if (window.ipc?.postMessage) window.ipc.postMessage(json);
    else if (window.popupHost?.send) window.popupHost.send(json);
  };
  const log = text => send({ type: "log", text: String(text).slice(0, 500) });

  let frameId = null;
  let popupShown = false;
  let interactive = false;
  let wheel = false;
  let pointer = null;
  let toastTimer = null;
  let shown = true;

  // Physical pixels from chidoripop.exe → CSS pixels.
  const css = v => v / (window.devicePixelRatio || 1);

  function render(msg) {
    const { rect, result } = msg;
    frameId = msg.frame_id;
    const [ox, oy] = rect;
    placeToast(msg.window ?? rect);
    const frag = document.createDocumentFragment();
    let prevBlock = null;
    for (const line of result.lines) {
      // Hachidori ends a sentence at a "\n" text node: put one between
      // blocks, not between wrapped lines of one block.
      if (prevBlock !== null && line.b !== prevBlock) frag.append(document.createTextNode("\n"));
      prevBlock = line.b;
      for (const g of line.glyphs) {
        const [x, y, w, h] = g.r;
        const span = document.createElement("span");
        span.className = line.vertical ? "g v" : "g";
        span.textContent = g.c;
        const size = Math.max(4, Math.min(w, h));
        span.style.left = `${css(ox + x)}px`;
        span.style.top = `${css(oy + y)}px`;
        span.style.width = `${css(w)}px`;
        span.style.height = `${css(h)}px`;
        span.style.fontSize = `${css(size * 0.92)}px`;
        span.style.lineHeight = `${css(line.vertical ? w : h)}px`;
        frag.append(span);
      }
    }
    textRoot.replaceChildren(frag);
    if (pointer) update(pointer.x, pointer.y);
  }

  function clear() {
    textRoot.replaceChildren();
    frameId = null;
    if (!popupShown) setInteractive(false);
  }

  function setInteractive(on) {
    if (!shown) on = false;
    if (on === interactive) return;
    interactive = on;
    send({ type: "interactive", on });
  }

  // Anything under the pointer that is not the empty page is a glyph or a
  // Hachidori popup: keep the mouse then, give it back otherwise.
  function update(x, y) {
    pointer = x === null ? null : { x, y };
    if (!shown) return;
    const el = x === null ? null : document.elementFromPoint(x, y);
    const overText = !!el && textRoot.contains(el) && el !== textRoot;
    const overPopup = !!el && el !== document.documentElement && el !== document.body
      && el !== textRoot && !textRoot.contains(el) && el !== toastEl;
    setInteractive(overText || overPopup || popupShown);
    // Over a popup the wheel scrolls it (the host keeps it from the game).
    const wantWheel = overPopup && popupShown;
    if (wantWheel !== wheel) {
      wheel = wantWheel;
      send({ type: "wheel", on: wheel });
    }
  }

  // A press outside any popup and away from text dismisses Hachidori's
  // popups (button 3, "back": a left press on text would start a selection).
  function dismissPopup() {
    const root = document.documentElement;
    for (const type of ["mousedown", "mouseup"]) {
      root.dispatchEvent(new MouseEvent(type, {
        bubbles: true, cancelable: true, composed: true, view: window,
        clientX: -500, clientY: -500, button: 3, buttons: 0,
      }));
    }
  }

  // Overlay toggled off: hide everything, close the popup so it neither
  // lingers nor comes back on show, and give the mouse back.
  function setShown(on) {
    if (on === shown) return;
    shown = on;
    document.documentElement.classList.toggle("off", !on);
    if (on) {
      if (pointer) update(pointer.x, pointer.y);
      return;
    }
    if (popupShown) dismissPopup();
    if (wheel) {
      wheel = false;
      send({ type: "wheel", on: false });
    }
    setInteractive(false);
  }

  // Toasts go in the bottom-right corner of the window being captured.
  function placeToast(area) {
    if (!area) {
      toastEl.style.right = toastEl.style.bottom = toastEl.style.maxWidth = "";
      return;
    }
    const [x, y, w, h] = area;
    const right = Math.max(0, window.innerWidth - css(x + w));
    const bottom = Math.max(0, window.innerHeight - css(y + h));
    toastEl.style.right = `${right + 12}px`;
    toastEl.style.bottom = `${bottom + 12}px`;
    toastEl.style.maxWidth = `${Math.max(160, css(w) * 0.6)}px`;
  }

  function toast(text) {
    toastEl.textContent = text;
    toastEl.hidden = false;
    toastEl.classList.add("visible");
    clearTimeout(toastTimer);
    const ms = Math.min(5500, Math.max(3200, 2200 + String(text).length * 35));
    toastTimer = setTimeout(() => { toastEl.classList.remove("visible"); }, ms);
  }

  // Real pointer only: the popup warm-up's synthetic events must not
  // make the window take the mouse.
  window.addEventListener("mousemove", e => { if (e.isTrusted) update(e.clientX, e.clientY); }, { passive: true });
  // Entering the popup's frame: the page gets no mousemove inside it.
  window.addEventListener("mouseover", e => { if (e.isTrusted) update(e.clientX, e.clientY); }, { passive: true });
  document.addEventListener("mouseleave", () => update(null, null));

  window.addEventListener("hachidori-popup-shown", () => {
    popupShown = true;
    if (warming) return;
    log("popup shown");
    setInteractive(true);
  });
  window.addEventListener("hachidori-popup-hidden", () => {
    popupShown = false;
    if (warming) return;
    log("popup hidden");
    if (pointer) update(pointer.x, pointer.y);
    else setInteractive(false);
  });

  // Patched anki-content.js (scripts/prepare-hachidori.mjs) reports writes.
  window.addEventListener("chidoripop-hachidori-note", e => {
    let d = e.detail;
    if (typeof d === "string") { try { d = JSON.parse(d); } catch { return; } }
    if (!d || !Number.isSafeInteger(d.noteId)) return;
    send({ type: "note", note_id: d.noteId, frame_id: frameId, template_id: d.templateId ?? null });
  });

  // Overlay-mode link buttons ask the host to open their URL.
  window.addEventListener("hachidori-open-external", e => {
    const d = e.detail;
    if (!d || typeof d.requestId !== "string") return;
    send({ type: "open_external", request_id: d.requestId, url: String(d.url || "") });
  });

  window.popupReceive = msg => {
    switch (msg.type) {
      case "ocr": render(msg); break;
      case "clear": clear(); break;
      case "options": document.body.classList.toggle("debug", !!msg.debug); break;
      case "toast": toast(msg.text); break;
      case "warm_popup": warmPopup(); break;
      case "visible": setShown(!!msg.on); break;
      case "open_external_result":
        window.dispatchEvent(new CustomEvent("hachidori-open-external-result",
          { detail: { requestId: msg.request_id, ok: msg.ok, error: msg.error ?? undefined } }));
        break;
      case "pointer":
        // Host-polled cursor while the window lets clicks through.
        update(msg.x === null ? null : css(msg.x), msg.y === null ? null : css(msg.y));
        break;
    }
  };

  window.addEventListener("error", e => log(`page error: ${e.message}`));
  // Popup warm-up. The first popup loads every font face, size and fallback
  // it uses, and with a large installed CJK collection (NotoSansCJK.ttc is
  // 117 MB, re-read per face and size) that took 2-3 s of a core on the
  // first hover. chidoripop.exe asks for this once Hachidori is linked: one
  // word on hidden text is looked up, the popup renders while the page is
  // transparent, and is dismissed again. The page's own pointer logic
  // ignores these synthetic events, so the window never takes the mouse.
  let warming = false;
  let warmDone = false;
  function warmPopup() {
    if (warmDone || popupShown || interactive) return;
    warmDone = true;
    warming = true;
    const started = performance.now();
    const root = document.documentElement;
    root.style.opacity = "0";
    const el = document.createElement("span");
    el.textContent = "引く"; // one word, in nearly every term dictionary
    el.style.cssText = "position:fixed;left:0;top:0;margin:0;padding:0;font:24px/1 sans-serif;white-space:pre";
    document.body.append(el);
    const mouse = (type, target, x, y, button = 0) => target.dispatchEvent(new MouseEvent(type, {
      bubbles: true, cancelable: true, composed: true, view: window, clientX: x, clientY: y, button, buttons: 0,
    }));
    let finished = false;
    const finish = why => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      window.removeEventListener("hachidori-popup-shown", onShown);
      el.remove();
      // Dismiss: a press outside the popup and away from text (button 3,
      // "back": a left press on text would start a selection instead).
      dismissPopup();
      const restore = () => {
        clearTimeout(grace);
        root.style.opacity = "";
        warming = false;
        if (pointer) update(pointer.x, pointer.y);
        else if (!popupShown) setInteractive(false);
      };
      const grace = setTimeout(restore, 2000);
      if (!popupShown) restore();
      else window.addEventListener("hachidori-popup-hidden", restore, { once: true });
      log(`popup warm-up: ${why} after ${Math.round(performance.now() - started)} ms`);
    };
    // Shown: give its deferred layout (masonry, dictionary styles) a moment.
    const onShown = () => setTimeout(() => finish("rendered"), 500);
    window.addEventListener("hachidori-popup-shown", onShown);
    const timer = setTimeout(() => finish("no popup (not linked, or no result)"), 8000);
    // Hachidori's content script may still be starting after a reload.
    setTimeout(() => mouse("mousemove", el, 4, 12), 300);
  }

  send({ type: "ready" });
})();
