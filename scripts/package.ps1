# Builds chidoripop.exe and collects a portable folder (and zip) in dist/chidoripop:
#   chidoripop.exe (+ WebView2Loader.dll on windows-gnu), overlay/web, overlay/extensions (prepared
#   Hachidori), overlay/chidoripop-extension.json. Models are downloaded at runtime.
# OneOCR / Screen AI files stay where owocr keeps them (~/.config).
param([switch]$NoBuild, [switch]$NoZip)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root "dist\chidoripop"

if (-not $NoBuild) {
    # Panic messages carry source paths: map the machine's own folders
    # (user profile, cargo home, this checkout) to neutral names so the
    # release never contains them.
    $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME ".cargo" }
    $rustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $HOME ".rustup" }
    $remap = @("$cargoHome=cargo", "$rustupHome=rustup", "$root=chidoripop") | ForEach-Object { "--remap-path-prefix=$_" }
    $saved = $env:RUSTFLAGS
    $env:RUSTFLAGS = (@($saved) + $remap | Where-Object { $_ }) -join " "
    Push-Location $root
    try { cargo build --release -p chidoripop; if ($LASTEXITCODE) { throw "cargo build failed" } }
    finally { Pop-Location; $env:RUSTFLAGS = $saved }
}
# Never ship a binary that names this machine's folders.
$exe = Join-Path $root "target\release\chidoripop.exe"
$exeText = [IO.File]::ReadAllText($exe, [Text.Encoding]::GetEncoding(28591))
foreach ($p in @($HOME, $root)) {
    if ($exeText.IndexOf($p, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
        throw "chidoripop.exe contains the local path $p (rebuild without -NoBuild)"
    }
}
if (-not (Test-Path (Join-Path $root "overlay\extensions\hachidori\manifest.json"))) {
    Write-Host "Preparing Hachidori…"
    node (Join-Path $root "scripts\prepare-hachidori.mjs")
    if ($LASTEXITCODE) { throw "prepare-hachidori failed" }
}

# Empty it rather than delete it: a shell or Explorer window may be sitting in it.
if (Test-Path $dist) { Get-ChildItem -Force $dist | Remove-Item -Recurse -Force }
New-Item -ItemType Directory -Force $dist | Out-Null
$rel = Join-Path $root "target\release"
Copy-Item (Join-Path $rel "chidoripop.exe") $dist
# windows-gnu loads WebView2Loader.dll at runtime; MSVC links it into the exe.
$loader = Join-Path $rel "WebView2Loader.dll"
if (Test-Path $loader) { Copy-Item $loader $dist }
New-Item -ItemType Directory -Force (Join-Path $dist "overlay") | Out-Null
Copy-Item -Recurse (Join-Path $root "overlay\web") (Join-Path $dist "overlay\web")
Copy-Item -Recurse (Join-Path $root "overlay\extensions") (Join-Path $dist "overlay\extensions")
Copy-Item (Join-Path $root "overlay\chidoripop-extension.json") (Join-Path $dist "overlay")
# Optional Electron host: sources only (npm install there to use it).
$el = Join-Path $dist "overlay\electron"
New-Item -ItemType Directory -Force $el | Out-Null
Copy-Item (Join-Path $root "overlay\electron\*") $el -Include package.json, main.js, preload.js
# No OCR models or ONNX Runtime: PP-OCR, meiki and VOCR are downloaded from the
# tray (OCR engine > Download ...); OneOCR / Screen AI are set up via owocr.
Copy-Item (Join-Path $root "README.md") $dist -ErrorAction SilentlyContinue

if (-not $NoZip) {
    $zip = Join-Path $root "dist\chidoripop.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    Compress-Archive -Path $dist -DestinationPath $zip
    Write-Host "Wrote $zip"
}
$size = (Get-ChildItem -Recurse $dist | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("dist\chidoripop: {0:N0} MB" -f $size)
