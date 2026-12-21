# Downloads the PP-OCRv6_manga ONNX models and the official ONNX Runtime.
#
#   .\scripts\fetch-models.ps1              # WebGPU runtime (runs on the CPU too) + the models
#   .\scripts\fetch-models.ps1 -Cpu         # the CPU-only runtime instead (no WebGPU DLLs)
#   .\scripts\fetch-models.ps1 -Meiki       # also the meikiocr models (engine = "meiki", LGPL-3.0)
#   .\scripts\fetch-models.ps1 -Vocr        # also VOCR6.2-L and the meiki models it uses (engine = "vocr",
#                                           GPL-3.0-or-later, weights for non-commercial use only)
#   .\scripts\fetch-models.ps1 -Mida        # also rtr46/mida, the experimental detector
#                                           ([meiki] / [vocr] detector = "mida"; licence not stated)
#
# Layout (next to chidoripop.exe, or the repo root while developing):
#   models\ppocr\{det,rec}\*.onnx, models\ppocr\lm\manga_lm3.npz, models\ppocr\ppocrv6_dict.txt
#   models\meiki\*.onnx             (only with -Meiki or -Vocr)
#   models\vocr\VOCR6.2_L_fast.onnx, textspot_desktop.onnx  (only with -Vocr)
#   runtime\chidoripop_onnxruntime.dll   (renamed so it never collides with the
#                                    onnxruntime.dll that oneocr.dll loads)
#   runtime\{dxcompiler,dxil,onnxruntime_providers_shared}.dll   (not with -Cpu)
param(
  [string]$Root = (Resolve-Path "$PSScriptRoot\.."),
  [string]$OrtVersion = "1.31.1",
  [string]$WebGpuOrtWheel = "https://files.pythonhosted.org/packages/df/28/016260c51c877ba5b3eba823b43107e894659e73e0ecf250eb07e801e3c2/onnxruntime_webgpu-1.27.0-cp312-cp312-win_amd64.whl",
  [string]$WebGpuOrtSha256 = "7EF99275B13E8CB9584BD0DB7A6F00EBF76095601EECCF7D34749B89EE991C19",
  [switch]$Cpu,
  [switch]$Meiki,
  [switch]$Vocr,
  [switch]$Mida
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
# PP-OCRv6_manga v0.3 (pinned commit).
$hf = "https://huggingface.co/Kellenok/PP-OCRv6_manga/resolve/dc5deb951a8818bfa4d067e0f84a300dd824a5cc"
$models = Join-Path $Root "models\ppocr"
$runtime = Join-Path $Root "runtime"
New-Item -ItemType Directory -Force "$models\det", "$models\rec", "$models\lm", $runtime | Out-Null

# SHA-256 where the app pins one too. The dictionary kept its name across
# releases, so a copy that doesn't match is fetched again.
$ppocr = [ordered]@{
  "det/manga_det_v0.3.onnx"      = "97C434AE8DEAAD83513FB132B605D5085A3AF8FFAC2CB15E2AA096815C206172"
  "det/manga_det_v0.3_fp16.onnx" = $null
  "rec/manga_rec_v0.3.onnx"      = "5288BD221A9A047C6B7D1FF56BB98DE8C875FB613DF98EBE8754946448BDA540"
  "rec/manga_rec_v0.3_fp16.onnx" = $null
  "ppocrv6_dict.txt"             = "4F0F8971ECB95E3A4D278985D6EAAC154413E81FDA0B4C941DB17389580E9E9B"
  "lm/manga_lm3.npz"             = "2EBDC0A75861E0809A3940DA3AA8FC049FF600D029CE4EC5594B518533E38580"
}
foreach ($f in $ppocr.Keys) {
  $dest = Join-Path $models $f
  $want = $ppocr[$f]
  if ((Test-Path $dest) -and (-not $want -or (Get-FileHash $dest -Algorithm SHA256).Hash -eq $want)) {
    Write-Output "have $f"; continue
  }
  Write-Output "downloading $f"
  Invoke-WebRequest "$hf/$f" -OutFile $dest
  if ($want) {
    $sha = (Get-FileHash $dest -Algorithm SHA256).Hash
    if ($sha -ne $want) { Remove-Item $dest; throw "$f doesn't match its checksum (got $sha)" }
  }
}
# Older releases' models.
foreach ($v in "v0.1", "v0.2") {
  foreach ($f in "det/manga_det_$v.onnx", "det/manga_det_${v}_fp16.onnx",
                 "rec/manga_rec_$v.onnx", "rec/manga_rec_${v}_fp16.onnx") {
    $old = Join-Path $models $f
    if (Test-Path $old) { Write-Output "removing $f"; Remove-Item $old }
  }
}

if ($Meiki -or $Vocr) {
  $meikiDir = Join-Path $Root "models\meiki"
  New-Item -ItemType Directory -Force $meikiDir | Out-Null
  foreach ($f in @("meiki.text.detect.v0/resolve/main/meiki.text.detect.v0.1.960x544.onnx",
                   "meiki.txt.recognition.v0/resolve/main/meiki.text.rec.v0.960x32.onnx",
                   "meiki.txt.recognition.v0/resolve/main/meiki.text.rec.v0.vertical.32x480.onnx")) {
    $name = Split-Path $f -Leaf
    $dest = Join-Path $meikiDir $name
    if (Test-Path $dest) { Write-Output "have $name"; continue }
    Write-Output "downloading $name"
    Invoke-WebRequest "https://huggingface.co/rtr46/$f" -OutFile $dest
  }
}

if ($Vocr) {
  $vocrDir = Join-Path $Root "models\vocr"
  New-Item -ItemType Directory -Force $vocrDir | Out-Null
  $dest = Join-Path $vocrDir "VOCR6.2_L_fast.onnx"
  if (Test-Path $dest) { Write-Output "have VOCR6.2_L_fast.onnx" } else {
    Write-Output "downloading VOCR6.2_L_fast.onnx"
    Invoke-WebRequest "https://github.com/bee-san/vita-vn-ocr/releases/download/v0.5.1-onnx.2/VOCR6.2_L_fast.onnx" -OutFile $dest
    $sha = (Get-FileHash $dest -Algorithm SHA256).Hash
    if ($sha -ne "3084FB3BD1332832C872009D869D267D5ACD1BD69D26C80F742AA2F31A80C938") {
      Remove-Item $dest
      throw "VOCR6.2_L_fast.onnx doesn't match its checksum (got $sha)"
    }
  }
  # The opt-in textspot detector ([vocr] detector = "textspot").
  $dest = Join-Path $vocrDir "textspot_desktop.onnx"
  if (Test-Path $dest) { Write-Output "have textspot_desktop.onnx" } else {
    Write-Output "downloading textspot_desktop.onnx"
    Invoke-WebRequest "https://github.com/bee-san/vita-vn-ocr/releases/download/v0.5.3-textspot-desktop.1/textspot_desktop.onnx" -OutFile $dest
    $sha = (Get-FileHash $dest -Algorithm SHA256).Hash
    if ($sha -ne "01FE745BF662C136711BAFC759E36410A07A12E2C6242A25413B08AB28A1E993") {
      Remove-Item $dest
      throw "textspot_desktop.onnx doesn't match its checksum (got $sha)"
    }
  }
}

if ($Mida) {
  $meikiDir = Join-Path $Root "models\meiki"
  New-Item -ItemType Directory -Force $meikiDir | Out-Null
  $dest = Join-Path $meikiDir "mida_l_alpha_v0.0.3.onnx"
  if (Test-Path $dest) { Write-Output "have mida_l_alpha_v0.0.3.onnx" } else {
    Write-Output "downloading mida_l_alpha_v0.0.3.onnx"
    Invoke-WebRequest "https://huggingface.co/rtr46/mida/resolve/5b4f82070625df0ea1c3479d9b16380b78bb4535/mida_l_alpha_v0.0.3.onnx" -OutFile $dest
    $sha = (Get-FileHash $dest -Algorithm SHA256).Hash
    if ($sha -ne "B3CB966FDC221891337A6C3F04B5A862F73F788FF38B1CEC829918297C888738") {
      Remove-Item $dest
      throw "mida_l_alpha_v0.0.3.onnx doesn't match its checksum (got $sha)"
    }
  }
}

$tmp = Join-Path ([IO.Path]::GetTempPath()) "chidoripop-ort-$([guid]::NewGuid())"
New-Item -ItemType Directory $tmp | Out-Null
try {
  if (-not $Cpu) {
    Write-Output "downloading onnxruntime-webgpu 1.27.0"
    Invoke-WebRequest $WebGpuOrtWheel -OutFile "$tmp\ort.zip"
    $sha = (Get-FileHash "$tmp\ort.zip" -Algorithm SHA256).Hash
    if ($sha -ne $WebGpuOrtSha256) {
      throw "onnxruntime-webgpu wheel doesn't match its checksum (got $sha)"
    }
    Expand-Archive "$tmp\ort.zip" "$tmp\ort"
    foreach ($dll in "dxil.dll", "dxcompiler.dll", "onnxruntime_providers_shared.dll") {
      Copy-Item "$tmp\ort\onnxruntime\capi\$dll" "$runtime\$dll" -Force
    }
    Copy-Item "$tmp\ort\onnxruntime\capi\onnxruntime.dll" "$runtime\chidoripop_onnxruntime.dll" -Force
    $oldDml = Join-Path $runtime "DirectML.dll"
    if (Test-Path $oldDml) { Remove-Item $oldDml -Force }
  } else {
    Write-Output "downloading onnxruntime-win-x64-$OrtVersion"
    Invoke-WebRequest "https://github.com/microsoft/onnxruntime/releases/download/v$OrtVersion/onnxruntime-win-x64-$OrtVersion.zip" -OutFile "$tmp\ort.zip"
    Expand-Archive "$tmp\ort.zip" "$tmp\ort"
    Copy-Item "$tmp\ort\onnxruntime-win-x64-$OrtVersion\lib\onnxruntime.dll" "$runtime\chidoripop_onnxruntime.dll" -Force
  }
} finally {
  Remove-Item -Recurse -Force $tmp
}
Write-Output "models in $models, runtime in $runtime"
