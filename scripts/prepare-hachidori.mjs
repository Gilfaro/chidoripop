// Downloads the Hachidori Chrome release and prepares it for the chidoripop
// overlay: overlay mode on, a fixed extension key (stable ID), one hook that
// reports added notes (so chidoripop.exe can add the screenshot), and the
// chidoripop/ add-on pages (engine host + bridge).
//
//   node scripts/prepare-hachidori.mjs                  release your browser's Hachidori runs (via the relay), else latest
//   node scripts/prepare-hachidori.mjs --release 0.4.0
//   node scripts/prepare-hachidori.mjs --source C:\path\to\hachidori\extension
//
// Output: overlay/extensions/hachidori/ (+ chidoripop-extension.json with the ID).
// No npm dependencies: unzips with the tar.exe that ships with Windows 10+.
import { createHash, generateKeyPairSync } from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");
const extensionsDir = path.join(root, "overlay", "extensions");
const target = path.join(extensionsDir, "hachidori");
const keyFile = path.join(root, "overlay", "extension-key.json");
const addons = path.join(root, "overlay", "extension-addons");
const REPOSITORY = "bee-san/hachidori";

const HOOKS = [
  {
    file: "overlay-mode.js",
    edits: [{ find: "export const OVERLAY_MODE = false;", replace: "export const OVERLAY_MODE = true;" }],
  },
  {
    // A confirmed add or update: tell the overlay page which note it was.
    file: "anki-content.js",
    optional: "screenshots will not be added to mined notes",
    edits: [{
      find: "      record.noteIds = [result.noteId];\n",
      replace: "      record.noteIds = [result.noteId];\n"
        + "      window.dispatchEvent(new CustomEvent(\"chidoripop-hachidori-note\", { detail: JSON.stringify({ noteId: result.noteId,\n"
        + "        state: result.state, templateId: record.templateId ?? null }) }));\n",
    }],
  },
  {
    // Popup (nested) lookups: the caret APIs return the nearest caret even
    // from blank space, so hovering past a line's end or between lines looked
    // up the text beside it. Page lookups already require the pointer to be
    // inside the glyph; do the same in the popup.
    file: "content.js",
    optional: "lookups inside the popup can trigger from blank space",
    edits: [{
      find: "    const startNode = caretRange.startContainer;\n"
        + "    if (startNode.nodeType !== Node.TEXT_NODE) {\n"
        + "      return null;\n"
        + "    }\n"
        + "    const lookupText = startNode.parentElement?.closest(DEFINITION_TEXT_SELECTOR);\n",
      replace: "    const startNode = caretRange.startContainer;\n"
        + "    if (startNode.nodeType !== Node.TEXT_NODE) {\n"
        + "      return null;\n"
        + "    }\n"
        + "    {\n"
        + "      // chidoripop: only the glyph under the pointer, not the nearest one.\n"
        + "      let offset = caretRange.startOffset;\n"
        + "      if (offset > 0 && ((startNode.nodeValue || \"\").charCodeAt(offset) & 0xfc00) === 0xdc00) offset -= 1;\n"
        + "      if (!glyphContainsPoint(startNode, offset, clientX, clientY)) return null;\n"
        + "      caretRange.setStart(startNode, offset);\n"
        + "      caretRange.collapse(true);\n"
        + "    }\n"
        + "    const lookupText = startNode.parentElement?.closest(DEFINITION_TEXT_SELECTOR);\n",
    }],
  },
];

const arg = name => {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] : null;
};

async function exists(p) {
  try { await fs.access(p); return true; } catch { return false; }
}

async function hostVersion() {
  try {
    const r = await fetch("http://127.0.0.1:19633/yomitanVersion", { method: "POST", body: "{}", signal: AbortSignal.timeout(3000) });
    const { version } = await r.json();
    return /^\d+\.\d+\.\d+$/.test(version ?? "") ? version : null;
  } catch {
    return null;
  }
}

async function github(url) {
  const headers = { "User-Agent": "chidoripop", Accept: "application/vnd.github+json" };
  if (process.env.GITHUB_TOKEN) headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN}`;
  const r = await fetch(url, { headers });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r;
}

async function download(tag, work) {
  const api = tag ? `releases/tags/${tag}` : "releases/latest";
  const release = await (await github(`https://api.github.com/repos/${REPOSITORY}/${api}`)).json();
  const zip = release.assets.find(a => a.name.endsWith("-chrome.zip"));
  const sums = release.assets.find(a => a.name.endsWith("-SHA256SUMS.txt"));
  if (!zip) throw new Error(`Hachidori ${release.tag_name} has no Chrome zip`);
  console.log(`Downloading ${zip.name}`);
  const bytes = Buffer.from(await (await github(zip.browser_download_url)).arrayBuffer());
  if (sums) {
    const text = await (await github(sums.browser_download_url)).text();
    const expected = text.split("\n").find(l => l.trim().endsWith(zip.name))?.trim().split(/\s+/)[0]?.toLowerCase();
    const actual = createHash("sha256").update(bytes).digest("hex");
    if (expected && expected !== actual) throw new Error(`${zip.name}: SHA-256 mismatch`);
    if (expected) console.log("SHA-256 verified.");
  }
  const file = path.join(work, zip.name);
  await fs.writeFile(file, bytes);
  const out = path.join(work, "unzipped");
  await fs.mkdir(out);
  // Windows ships bsdtar, which reads zips; prefer it over an MSYS/GNU tar on PATH.
  const tar = process.platform === "win32" ? path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe") : "tar";
  execFileSync(tar, ["-xf", file, "-C", out]);
  if (await exists(path.join(out, "manifest.json"))) return { dir: out, tag: release.tag_name };
  for (const e of await fs.readdir(out, { withFileTypes: true })) {
    if (e.isDirectory() && await exists(path.join(out, e.name, "manifest.json"))) return { dir: path.join(out, e.name), tag: release.tag_name };
  }
  throw new Error(`${zip.name} has no manifest.json`);
}

// One RSA key per checkout: the extension keeps one ID, so its storage
// (link, dictionaries) survives updates.
async function extensionKey() {
  if (await exists(keyFile)) return JSON.parse(await fs.readFile(keyFile, "utf8"));
  const { publicKey } = generateKeyPairSync("rsa", { modulusLength: 2048, publicKeyEncoding: { type: "spki", format: "der" },
    privateKeyEncoding: { type: "pkcs8", format: "pem" } });
  const key = publicKey.toString("base64");
  const id = [...createHash("sha256").update(publicKey).digest("hex").slice(0, 32)]
    .map(c => String.fromCharCode(97 + parseInt(c, 16))).join("");
  const value = { key, id };
  await fs.writeFile(keyFile, `${JSON.stringify(value, null, 2)}\n`);
  return value;
}

async function patch(dir) {
  for (const hook of HOOKS) {
    const file = path.join(dir, hook.file);
    let text = (await fs.readFile(file, "utf8")).replaceAll("\r\n", "\n");
    const pending = hook.edits.filter(e => !text.includes(e.replace));
    if (pending.some(e => !text.includes(e.find))) {
      if (hook.optional) { console.warn(`Warning: ${hook.file} changed upstream, so ${hook.optional}.`); continue; }
      throw new Error(`${hook.file} changed upstream: this Hachidori release needs an updated prepare script.`);
    }
    for (const e of pending) text = text.replace(e.find, e.replace);
    await fs.writeFile(file, text);
  }
  const { key, id } = await extensionKey();
  const manifestFile = path.join(dir, "manifest.json");
  const manifest = JSON.parse(await fs.readFile(manifestFile, "utf8"));
  manifest.key = key;
  await fs.writeFile(manifestFile, `${JSON.stringify(manifest, null, 2)}\n`);
  await fs.cp(addons, dir, { recursive: true });
  return { version: manifest.version, id };
}

async function main() {
  const work = await fs.mkdtemp(path.join(os.tmpdir(), "chidoripop-hachidori-"));
  try {
    let from, origin;
    const source = arg("--source");
    if (source) {
      from = path.resolve(source);
      origin = { source: from };
    } else {
      const tag = arg("--release") ?? process.env.HACHIDORI_RELEASE ?? await hostVersion();
      const d = await download(tag, work);
      from = d.dir;
      origin = { repository: `https://github.com/${REPOSITORY}`, release: d.tag };
    }
    const staging = path.join(work, "hachidori");
    await fs.cp(from, staging, { recursive: true });
    const { version, id } = await patch(staging);
    const preparedAt = new Date().toISOString();
    await fs.writeFile(path.join(staging, "SOURCE.json"), `${JSON.stringify({ name: "Hachidori", version, ...origin,
      license: "GPL-3.0-or-later", preparedAt, modifications: [
        "overlay-mode.js enables overlay mode.",
        "manifest.json carries a fixed key so the extension keeps one ID.",
        "anki-content.js dispatches chidoripop-hachidori-note after a confirmed note write.",
        "content.js looks up a word inside the popup only when the pointer is on its glyph.",
        "chidoripop/ holds the chidoripop overlay's engine host and bridge page.",
      ] }, null, 2)}\n`);
    await fs.rm(target, { recursive: true, force: true });
    await fs.mkdir(extensionsDir, { recursive: true });
    await fs.cp(staging, target, { recursive: true });
    // Not inside extensions/: wry loads every entry there as an extension.
    await fs.writeFile(path.join(root, "overlay", "chidoripop-extension.json"),
      `${JSON.stringify({ id, version, preparedAt }, null, 2)}\n`);
    console.log(`Hachidori ${version} ready in ${target} (id ${id})`);
  } finally {
    await fs.rm(work, { recursive: true, force: true });
  }
}

main().catch(e => {
  console.error(`prepare-hachidori: ${e.message}`);
  process.exit(1);
});
