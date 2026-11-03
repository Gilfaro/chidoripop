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
    if (on === interactive) return;
    interactive = on;
    send({ type: "interactive", on });
  }

  // Anything under the pointer that is not the empty page is a glyph or a
  // Hachidori popup: keep the mouse then, give it back otherwise.
  function update(x, y) {
    pointer = x === null ? null : { x, y };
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
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toastEl.hidden = true; }, 3500);
  }

  window.addEventListener("mousemove", e => update(e.clientX, e.clientY), { passive: true });
  // Entering the popup's frame: the page gets no mousemove inside it.
  window.addEventListener("mouseover", e => update(e.clientX, e.clientY), { passive: true });
  document.addEventListener("mouseleave", () => update(null, null));

  window.addEventListener("hachidori-popup-shown", () => {
    log("popup shown");
    popupShown = true;
    setInteractive(true);
  });
  window.addEventListener("hachidori-popup-hidden", () => {
    log("popup hidden");
    popupShown = false;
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
  send({ type: "ready" });
})();
