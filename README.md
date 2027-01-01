<div align="center">

<img src="assets/icon.png" width="128" alt="chidoripop icon">

<h1>chidoripop</h1>

<p><b>Hover any Japanese text on your screen and look it up with Hachidori: games, visual novels, ebooks, videos.</b></p>

<a href="https://github.com/Gilfaro/chidoripop/releases/latest"><img src="https://img.shields.io/github/v/release/Gilfaro/chidoripop?color=f5b32a" alt="latest release"></a>
<a href="https://github.com/Gilfaro/chidoripop/actions/workflows/ci.yml"><img src="https://github.com/Gilfaro/chidoripop/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<img src="https://img.shields.io/badge/Windows-10%2B-0078d4" alt="Windows 10+">
<img src="https://img.shields.io/badge/license-GPL--3.0--or--later-7c3aed" alt="GPL-3.0-or-later license">

</div>

chidoripop is a small Windows tray app that reads the text in a window (OCR) and lays it over the window as invisible, hoverable characters. Hover them and [Hachidori](https://github.com/bee-san/hachidori) pops up, right on top of the game. Add the word to Anki with Hachidori's button, and chidoripop adds a screenshot of the scene to the card.

It is built to stay out of the way on a weak laptop: near-zero CPU while idle, no recording, and it re-reads the text only when it actually changes.

# Install

1. Download `chidoripop.zip` from the [latest release](https://github.com/Gilfaro/chidoripop/releases/latest) and unzip it anywhere.
2. Run `chidoripop.exe`. It lives in the tray (the little amber bird).
3. Pick an OCR engine (tray → **OCR engine**):
   - **PP-OCR**, **meikiocr** or **VOCR:** choose **Download …** in the same menu. The models come from Hugging Face and GitHub, are checked against fixed checksums and are stored in `%APPDATA%\chidoripop`.
   - **OneOCR** or **Screen AI:** these are Microsoft's and Google's own engines and can't be redistributed. Set them up with [owocr's instructions](https://github.com/AuroraWright/owocr); chidoripop finds them in the same place owocr does.

   Only engines whose files are present appear in the menu.
4. Focus your game and press **Ctrl+Shift+W** to target it, then **Ctrl+Shift+Q** to read it, or **Ctrl+Shift+A** to re-read automatically whenever the text changes.

**Needs:** Windows 10 2004 or later with the WebView2 runtime (it comes with Edge). For mining: Anki with [AnkiConnect](https://ankiweb.net/shared/info/2055492159), the Hachidori Relay add-on (or `[relay] enabled = true`, see [Config](#config)), and Hachidori in your browser, which the overlay links to on first start so your dictionaries and settings carry over.

# What it does

### Reads text the moment it's done typing
Auto-recapture watches the window through the screen's own change reports and only compares what changed. Blinking cursors, sparkles and animated backgrounds are learned and ignored; when the scene is moving behind a translucent textbox, only sharp edges near the text count. A new line is read about a second after it finishes typing, and the old boxes vanish as soon as the text changes.

### Vertical text and furigana
All engines handle vertical text, with a box per character and the right reading order. Furigana is filtered out, including katakana glosses and ruby squeezed between tightly packed columns.

### Mining with screenshots
When you add a card with Hachidori's Anki button, chidoripop fills the screenshot field (the one your template maps to `{screenshot}`, else `Picture`/`Image`/`Screenshot`) with a **WebP** or **AVIF** of the game window. The overlay never shows up in it.

### Stays out of the way
The overlay never takes focus from the game, is click-through except over text, and is excluded from screen captures. When the game is minimized or covered, the overlay hides and auto-recapture pauses.

# OCR engines

| Engine | Where it comes from | Notes |
|---|---|---|
| **OneOCR** | Windows Snipping Tool, set up via owocr | Accurate, the default. |
| **Screen AI** | Google Chrome's OCR, set up via owocr | Fast to load. |
| **PP-OCR** | [PP-OCRv6_manga](https://huggingface.co/Kellenok/PP-OCRv6_manga) v0.3 (Apache-2.0) and its character language model, downloaded from the tray | Good on manga and stylized text; WebGPU (D3D12) GPU mode on by default. |
| **meikiocr** | [meiki](https://huggingface.co/rtr46) (LGPL-3.0), downloaded from the tray | Trained on game text. |
| **VOCR** | [vita-vn-ocr](https://github.com/bee-san/vita-vn-ocr)'s VOCR6.2-L recognizer (GPL-3.0-or-later, weights for non-commercial use only) with meiki's detector, downloaded from the tray | Trained on visual-novel dialogue; about twice as fast as meikiocr. VOCR reads only horizontal lines, so vertical lines go to PP-OCR's recognizer (downloaded with it). |

PP-OCR, meikiocr and VOCR run on [ONNX Runtime](https://onnxruntime.ai) (MIT), which is downloaded with them: its WebGPU build (1.27.0, D3D12 via Dawn), which also runs on the CPU (`[ppocr] webgpu = false`). A CPU-only or DirectML runtime that an older version downloaded is replaced automatically on the first start after the update and used from the start after that. Switching engines re-reads the current text with the new one.

# Hotkeys

| Hotkey | Action |
|---|---|
| Ctrl+Shift+Q | Read now |
| Ctrl+Shift+R | Drag a region (inside a window, it follows that window) |
| Ctrl+Shift+W | Target the window under the mouse |
| Ctrl+Shift+A | Auto-recapture on/off |
| Ctrl+Shift+H | Show/hide the overlay |

Remap them from the tray: **Configure Shortcuts…** opens a single dialog listing all actions with keycap previews, inline conflict reassignment, clear/reset buttons, and Restore Defaults. In most visual novels Ctrl skips text, so Alt or F-key combos are safer.

# Config

Everything lives in `%APPDATA%\chidoripop\config.toml` (tray → **Edit config**, then **Reload config**). It's created with all defaults on first run, and after an upgrade new options are added with their defaults. Your values, comments and order are kept, including when chidoripop saves a change itself, such as a picked window. The main knobs:

```toml
[general]
engine = "oneocr"            # oneocr | screenai | ppocr | meiki | vocr
log = "info"                 # off (no log file at all) | error | warn | info | debug | trace

[target]                     # written by the hotkeys
kind = "window"              # foreground | window | region
exe = "game.exe"

[auto]
enabled = false
settle_ms = 350              # wait for the text animation to finish
max_wait_ms = 2500           # read anyway if the screen never settles

[layout]
furigana_ratio = 0.75        # ruby is thinner than this share of its column

[ppocr]
webgpu = true                # GPU acceleration via WebGPU/D3D12 (false = CPU)
threads = 0                  # 0 = all cores
lm = true                    # the character language model rescores lines with kana

[meiki]
detector = "meiki"           # meiki | mida (see below)

[vocr]
detector = "meiki"           # meiki | textspot | mida (see below)
vertical = "ppocr"           # vertical lines: ppocr | meiki (no PP-OCR download)

[dictionary]
definition_scan_delay_ms = 500   # rest this long on a word in a popup to open a nested popup
popup_width_px = 0               # 0 follows your browser's Hachidori; else 280–1200
popup_height_px = 0              # 0 follows your browser's Hachidori; else 200–900

[anki]
format = "webp"              # webp | avif
screenshot_area = "window"   # window | capture (only the read area)

[overlay]
debug = false                # draw the OCR boxes (tray: Show OCR boxes)

[relay]
enabled = false              # host the Hachidori relay in chidoripop instead of the Anki add-on
port = 8771                  # Sharing port (set the same one in your browser's Hachidori)
api_port = 19633             # Yomitan API port, 0 = off
```

While chidoripop is linked to the Hachidori in your browser, its popup takes on that Hachidori's popup size and layout, including the headword position and scale. Set `popup_width_px` or `popup_height_px` to override the size for chidoripop alone; leave them 0 to follow your browser's Hachidori, or to use Hachidori's own default when chidoripop isn't linked.

`[relay] enabled = true` runs the Hachidori relay ([hachidori-relay](https://github.com/Gilfaro/hachidori-relay)) inside chidoripop, so the Hachidori Relay Anki add-on isn't needed for lookups. It then overrides the endpoints: chidoripop links to `127.0.0.1:<port>` and finds the screenshot field through `http://127.0.0.1:<api_port>` instead of `[anki] relay_api_url`. The tray menu shows whether it's running at the top. If the port is busy (for example, the add-on is running too), it tries again every 10 s.

`[ppocr] lm` turns PP-OCRv6_manga's character 3-gram language model (3.5 MB) on or off. It rereads lines that contain kana with a CTC beam search and fixes characters the recognizer was unsure of, but keeps the recognizer's reading where the only change is to marks, repeated characters, small kana or punctuation. With `lm = false`, the model is not downloaded.

PP-OCR models from v0.2 are replaced automatically: on the first start after the update, chidoripop downloads the v0.3 models and deletes the old ones.

`[vocr] vertical` picks the recognizer for vertical lines. PP-OCR's recognizer had a 4.7 % character error rate on vertical VN frames, compared with 25 % for meiki's.

`[vocr] detector = "textspot"` swaps meiki's detector for vita-vn-ocr's research detector, textspot-desktop (v0.5.3-textspot-desktop.1, downloaded on the next **Download …** for VOCR). It finds tight boxes around horizontal dialogue and is about 2.5× faster. On 90 visual-novel frames it had a 0.33 % character error rate, compared with 0.88 % for the default. It suits crop OCR of a horizontal VN textbox, but it was not trained on vertical text and it is weak on manga and dense pages: the error rate was 40 % on vertical VN frames and 30 % on a mixed manga set, compared with 4.7 % and 9.4 % for the default. Upstream marks it "not adopted", and its weights are for non-commercial use only.

`detector = "mida"` (in `[meiki]` or `[vocr]`) uses [mida](https://huggingface.co/rtr46/mida), an experimental line detector by meiki's author (1.75 MB, downloaded on the next **Download …** for that engine). It finds horizontal and vertical lines, takes 31–47 ms per frame on the CPU compared with about 110 ms for meiki's detector, and follows `[ppocr] webgpu` (~2.2× faster on GPU). On 13 VN frames (4 of them vertical) the error rate with VOCR went from 4.2 % to 0.26 %, and with meiki's detector and PP-OCR's recognizer from 4.1 % to 0.26 % (OneOCR: 1.75 %). The model is v0.0.3 (`mida_l_alpha_v0.0.3.onnx`), decoded as the author's `infer_mida.py` does; v0.0.1 read the same frames at 0.41 % and 0.51 %, and a config that names v0.0.1 moves to v0.0.3 on the next start. Its author calls it experimental, and its licence is not stated.

With `log = "info"` the log (`%APPDATA%\chidoripop\chidoripop.log`) contains the text that was read; set `log = "off"` to write nothing.

# Performance

Measured on a Windows 10 laptop with a 4-core CPU and an integrated GPU:

| | |
|---|---|
| Idle | ~0 % CPU |
| Auto-recapture on a whole animated 1600×900 window | ~1.4 % of one core |
| OneOCR, one textbox | 180–420 ms |
| PP-OCR, one textbox / a full ebook page | 125–320 ms / 1.2–1.3 s |
| PP-OCR with WebGPU | ~2.5× faster than CPU on dense pages |
| Memory while reading with PP-OCR | ~240 MB |

# Troubleshooting

- **Lookups don't appear:** check that your browser's Hachidori and the Hachidori Relay add-on are running when chidoripop starts.
- **Nothing is read in a fullscreen game:** exclusive fullscreen can't show overlays; use borderless windowed.
- **CPU spikes when a lookup opens:** lower "Maximum results" in the overlay's Hachidori settings.
- **More detail:** set `log = "debug"` and open the log from the tray.

# Building

Rust for `x86_64-pc-windows-gnu` (the MSYS2 MINGW64 toolchain; no Visual Studio needed) and Node 18+.

```sh
cargo build --release -p chidoripop     # also puts WebView2Loader.dll next to the exe
node scripts/prepare-hachidori.mjs      # downloads Hachidori and prepares it for the overlay
pwsh scripts/fetch-models.ps1 -Meiki -Vocr   # optional: PP-OCR, meiki and VOCR models and ONNX Runtime for development
pwsh scripts/package.ps1                # dist/chidoripop.zip, as released
```

Releases are built by GitHub Actions from version tags (`v*`).

# Credits

- [Hachidori](https://github.com/bee-san/hachidori) by bee-san, the dictionary that does all the lookups.
- [owocr](https://github.com/AuroraWright/owocr) by AuroraWright, for showing how to use OneOCR and Screen AI.
- [PP-OCRv6_manga](https://huggingface.co/Kellenok/PP-OCRv6_manga) by Kellenok, built on PaddlePaddle's PP-OCR.
- [meikiocr](https://huggingface.co/rtr46) by rtr46.
- [vita-vn-ocr](https://github.com/bee-san/vita-vn-ocr) by bee-san, for the VOCR recognizer.

chidoripop is licensed under the [GPL-3.0-or-later](LICENSE). The release includes a prepared copy of Hachidori (GPL-3.0-or-later); `scripts/prepare-hachidori.mjs` is the exact change made to it.
