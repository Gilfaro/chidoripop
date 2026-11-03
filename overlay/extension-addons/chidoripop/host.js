// chidoripop's page inside the Hachidori extension (copied in by
// scripts/prepare-hachidori.mjs). It runs in a hidden webview and:
//  * hosts Hachidori's offscreen engine document where chrome.offscreen is
//    missing (WebView2/Electron), as a frame — the way Hachidori's own
//    Firefox build holds it;
//  * answers chidoripop.exe's bridge calls: link to the sharing Hachidori, and
//    read the Anki connection + Template names the link mirrors.
// Replies go back through the host transport (WebView2: window.ipc).
import { chromeOffscreenSupported, ensureChromeOffscreen } from "../chrome-offscreen.js";

const SHARING_TARGET = "hachidori-sharing";
let counter = 0;

const reply = msg => {
  const json = JSON.stringify(msg);
  if (window.ipc?.postMessage) window.ipc.postMessage(json);
  else if (window.popupHost?.send) window.popupHost.send(json);
};

async function send(type, fields = {}) {
  counter += 1;
  const r = await chrome.runtime.sendMessage({ target: SHARING_TARGET, type, requestId: `chidoripop-${type}-${counter}`, ...fields });
  if (!r) throw new Error("Hachidori's service worker did not reply");
  return r;
}

async function sharingStatus() {
  const r = await send("hd_sharing_status");
  if (!r.ok) throw new Error(r.error || "the sharing status could not be read");
  return r.sharing;
}

const api = {
  async status() {
    const s = await sharingStatus();
    return { linked: s?.client?.linked === true, enabled: s?.enabled ?? null, connected: s?.connected ?? null };
  },
  async ensureLinked() {
    const s = await sharingStatus();
    if (s?.client?.linked === true) return { linked: true, changed: false };
    const probe = await send("hd_sharing_client_probe", { address: "" });
    if (!probe.ok) return { linked: false, changed: false, error: probe.error || "no sharing Hachidori was found" };
    const link = await send("hd_sharing_client_link", { address: probe.address });
    if (!link.ok) return { linked: false, changed: false, error: link.error || "linking failed" };
    return { linked: true, changed: true, host: probe.display ?? probe.address };
  },
  async ankiContext(templateId) {
    const { options } = await chrome.storage.local.get("options");
    const anki = options?.anki ?? {};
    const templates = Array.isArray(anki.templates) ? anki.templates : [];
    const t = templates.find(e => e?.id === templateId) ?? templates[0] ?? null;
    return {
      url: typeof anki.url === "string" ? anki.url : (typeof t?.url === "string" ? t.url : ""),
      apiKey: typeof anki.apiKey === "string" ? anki.apiKey : (typeof t?.apiKey === "string" ? t.apiKey : ""),
      templateName: typeof t?.name === "string" ? t.name : null,
    };
  },
  engine() {
    return { offscreenSupported: chromeOffscreenSupported(), framed: !!document.getElementById("engine") };
  },
};

// chidoripop.exe calls: popupBridge(id, "ensureLinked", [args...])
globalThis.popupBridge = async (id, name, args = []) => {
  try {
    const value = await api[name](...args);
    reply({ type: "bridge", id, ok: true, value: value ?? null });
  } catch (e) {
    reply({ type: "bridge", id, ok: false, value: String(e?.message ?? e) });
  }
};

if (chromeOffscreenSupported()) {
  ensureChromeOffscreen("offscreen.html").catch(e => console.error("offscreen:", e));
} else {
  const frame = document.createElement("iframe");
  frame.id = "engine";
  frame.src = chrome.runtime.getURL("offscreen.html");
  document.body.append(frame);
}
reply({ type: "bridge", id: 0, ok: true, value: { ready: true } });
