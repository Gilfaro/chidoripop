"use strict";
// Electron host for the chidoripop overlay. chidoripop.exe owns capture, OCR and
// mining; this process only shows overlay/web/index.html with Hachidori
// loaded, and relays the same JSON messages the WebView2 host uses over
// ws://127.0.0.1:<port>.
//
//   electron overlay/electron [--port 47821]
const { app, BrowserWindow, ipcMain, screen, session } = require("electron");
const fs = require("node:fs");
const path = require("node:path");

const arg = name => {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] : null;
};
const PORT = Number(arg("--port") ?? process.env.CHIDORIPOP_WS_PORT ?? 47821);
const OVERLAY_DIR = path.resolve(__dirname, "..");
const EXTENSION_DIR = path.join(OVERLAY_DIR, "extensions", "hachidori");
const PAGE = path.join(OVERLAY_DIR, "web", "index.html");

// Same knob as WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS for the WebView2 host.
if (process.env.CHIDORIPOP_DEBUG_PORT) app.commandLine.appendSwitch("remote-debugging-port", process.env.CHIDORIPOP_DEBUG_PORT);

let overlay = null;
let host = null;
let extension = null;
let ws = null;
let hostReady = false;
let ignoring = true; // click-through
let hasText = false;
const outbox = [];

const log = text => console.log(`[chidoripop-electron] ${text}`);

function send(json) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(json);
  else if (outbox.length < 100) outbox.push(json);
}

function connect() {
  ws = new WebSocket(`ws://127.0.0.1:${PORT}`);
  ws.onopen = () => {
    log(`connected to chidoripop.exe on ${PORT}`);
    while (outbox.length) ws.send(outbox.shift());
    // Let chidoripop.exe re-send the current text and start the Sharing link.
    send(JSON.stringify({ type: "ready" }));
    if (hostReady) send(JSON.stringify({ type: "bridge", id: 0, ok: true, value: { ready: true } }));
  };
  ws.onmessage = event => receive(String(event.data));
  ws.onclose = () => {
    ws = null;
    setTimeout(connect, 1000);
  };
  ws.onerror = () => {};
}

// chidoripop.exe → here.
function receive(json) {
  let msg;
  try { msg = JSON.parse(json); } catch { return; }
  switch (msg.type) {
    case "clear":
      hasText = false;
      break;
    case "ocr": {
      hasText = (msg.result?.lines?.length ?? 0) > 0;
      // Physical px → DIP for this display.
      const [x, y, w, h] = msg.bounds;
      const dip = screen.screenToDipRect(null, { x, y, width: w, height: h });
      overlay.setBounds(dip);
      overlay.moveTop();
      break;
    }
    case "visible":
      if (msg.on) overlay.showInactive();
      else overlay.hide();
      break; // the page closes the popup too
    case "bridge_call":
      host?.webContents.executeJavaScript(
        `globalThis.popupBridge && globalThis.popupBridge(${Number(msg.id)}, ${JSON.stringify(msg.name)}, ${JSON.stringify(msg.args ?? [])})`,
      ).catch(e => send(JSON.stringify({ type: "bridge", id: msg.id, ok: false, value: String(e.message) })));
      return;
  }
  overlay?.webContents.executeJavaScript(`window.popupReceive && window.popupReceive(${json})`).catch(() => {});
}

async function loadHachidori() {
  if (!fs.existsSync(path.join(EXTENSION_DIR, "manifest.json"))) {
    throw new Error("Hachidori is not prepared: run node scripts/prepare-hachidori.mjs");
  }
  const api = session.defaultSession.extensions ?? session.defaultSession;
  const ready = new Set();
  const onReady = (_e, ext) => ready.add(ext.id);
  api.on("extension-ready", onReady);
  try {
    extension = await api.loadExtension(EXTENSION_DIR, { allowFileAccess: true });
    const started = Date.now();
    while (!ready.has(extension.id) && Date.now() - started < 15000) await new Promise(r => setTimeout(r, 50));
  } finally {
    api.off?.("extension-ready", onReady);
  }
  log(`Hachidori ${extension.version} loaded (${extension.id})`);
}

function createOverlay() {
  const d = screen.getPrimaryDisplay().bounds;
  overlay = new BrowserWindow({
    x: d.x, y: d.y, width: d.width, height: d.height,
    show: false, frame: false, transparent: true, backgroundColor: "#00000000", hasShadow: false,
    skipTaskbar: true, focusable: false, thickFrame: false, roundedCorners: false, resizable: false,
    alwaysOnTop: true,
    webPreferences: { preload: path.join(__dirname, "preload.js"), contextIsolation: true, nodeIntegration: false,
      backgroundThrottling: false },
  });
  overlay.setAlwaysOnTop(true, "screen-saver");
  // Same as WDA_EXCLUDEFROMCAPTURE: chidoripop.exe's captures never see us.
  overlay.setContentProtection(true);
  overlay.setIgnoreMouseEvents(true, { forward: true });
  overlay.loadFile(PAGE);
  overlay.once("ready-to-show", () => overlay.showInactive());
}

function createHost() {
  host = new BrowserWindow({
    show: false, width: 1, height: 1, skipTaskbar: true,
    webPreferences: { preload: path.join(__dirname, "preload.js"), contextIsolation: true, nodeIntegration: false,
      backgroundThrottling: false },
  });
  host.loadURL(`chrome-extension://${extension.id}/chidoripop/host.html`);
}

ipcMain.on("chidoripop:send", (event, json) => {
  let msg = null;
  try { msg = JSON.parse(json); } catch {}
  if (event.sender === overlay?.webContents && msg?.type === "interactive") {
    ignoring = !msg.on;
    overlay.setIgnoreMouseEvents(ignoring, { forward: true });
    return;
  }
  if (event.sender === host?.webContents && msg?.type === "bridge" && msg.id === 0) {
    if (hostReady && ws) return; // already announced
    hostReady = true;
  }
  send(json);
});

// Like chidoripop.exe's WebView2 host: while the window lets the mouse through it
// gets no events (forward:true needs a low-level hook that synthetic and
// some game input never reaches), so poll the cursor and let the page decide
// whether it is over text.
function pollCursor() {
  if (!overlay || !ignoring || !hasText || !overlay.isVisible()) return;
  const p = screen.getCursorScreenPoint();
  const b = overlay.getBounds();
  if (p.x < b.x || p.y < b.y || p.x >= b.x + b.width || p.y >= b.y + b.height) return;
  const scale = screen.getDisplayMatching(b).scaleFactor;
  const x = Math.round((p.x - b.x) * scale);
  const y = Math.round((p.y - b.y) * scale);
  overlay.webContents.executeJavaScript(`window.popupReceive && window.popupReceive({type:"pointer",x:${x},y:${y}})`).catch(() => {});
}

app.whenReady().then(async () => {
  setInterval(pollCursor, 33);
  try {
    await loadHachidori();
  } catch (e) {
    log(String(e.message));
  }
  createOverlay();
  if (extension) createHost();
  connect();
});

app.on("window-all-closed", () => {});
