// chidoripop's page inside the Hachidori extension (copied in by
// scripts/prepare-hachidori.mjs). It runs in a hidden webview and:
//  * hosts Hachidori's offscreen engine document where chrome.offscreen is
//    missing (WebView2/Electron), as a frame — the way Hachidori's own
//    Firefox build holds it;
//  * answers chidoripop.exe's bridge calls: link to the sharing Hachidori,
//    read the Anki connection + Template names the link mirrors, and apply
//    config.toml's [dictionary] options (local to this copy, never shared).
// Replies go back through the host transport (WebView2: window.ipc).
import { chromeOffscreenSupported, ensureChromeOffscreen } from "../chrome-offscreen.js";
import { parseLinkAddress } from "../sharing-protocol.js";

const SHARING_TARGET = "hachidori-sharing";
const WORKER_TARGET = "hoshidicts-worker";
let counter = 0;

const reply = msg => {
  const json = JSON.stringify(msg);
  if (window.ipc?.postMessage) window.ipc.postMessage(json);
  else if (window.popupHost?.send) window.popupHost.send(json);
};

async function send(type, fields = {}, target = SHARING_TARGET) {
  counter += 1;
  const r = await chrome.runtime.sendMessage({ target, type, requestId: `chidoripop-${type}-${counter}`, ...fields });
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
  // `port`: chidoripop.exe hosts the relay on this port ([relay] in
  // config.toml), so link there even if linked elsewhere. Without it, keep
  // any link, else look on this computer's default port.
  async ensureLinked(port = null) {
    const address = port ? `127.0.0.1:${port}` : "";
    const s = await sharingStatus();
    const target = port ? parseLinkAddress(address).address : null;
    if (s?.client?.linked === true && (target === null || s.client.address === target)) {
      return { linked: true, changed: false };
    }
    const probe = await send("hd_sharing_client_probe", { address });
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
  // Writes option values that differ from the stored ones (Settings' own
  // hd_options_write), retrying once if another write got in first.
  async setOptions(patch) {
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const { options } = await chrome.storage.local.get("options");
      const changed = Object.fromEntries(Object.entries(patch).filter(([k, v]) => options?.[k] !== v));
      if (Object.keys(changed).length === 0) return { changed: false };
      const r = await send("hd_options_write", { baseRevision: options?.revision ?? 0, options: changed }, WORKER_TARGET);
      if (r.ok !== false) return { changed: true };
      if (attempt === 1) throw new Error(r.error || "the options could not be saved");
    }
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
