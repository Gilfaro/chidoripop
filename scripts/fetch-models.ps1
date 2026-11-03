# Downloads the PP-OCRv6_manga ONNX models and the official ONNX Runtime.
#
#   .\scripts\fetch-models.ps1              # CPU runtime + fp32 and fp16 models
#   .\scripts\fetch-models.ps1 -DirectML    # DirectML-enabled runtime instead
#   .\scripts\fetch-models.ps1 -Meiki       # also the meikiocr models (engine = "meiki", LGPL-3.0)
#
# Layout (next to chidoripop.exe, or the repo root while developing):
#   models\ppocr\{det,rec}\*.onnx, models\ppocr\ppocrv6_dict.txt
#   models\meiki\*.onnx             (only with -Meiki)
#   runtime\chidoripop_onnxruntime.dll   (renamed so it never collides with the
#                                    onnxruntime.dll that oneocr.dll loads)
#   runtime\DirectML.dll            (only with -DirectML)
param(
  [string]$Root = (Resolve-Path "$PSScriptRoot\.."),
  [string]$OrtVersion = "1.31.1",
  [string]$DirectMLVersion = "1.15.4",
  # The DirectML ORT build ships on NuGet and lags the CPU releases.
  [string]$DmlOrtVersion = "1.24.4",
  [switch]$DirectML,
  [switch]$Meiki
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$hf = "https://huggingface.co/Kellenok/PP-OCRv6_manga/resolve/main"
$models = Join-Path $Root "models\ppocr"
$runtime = Join-Path $Root "runtime"
New-Item -ItemType Directory -Force "$models\det", "$models\rec", $runtime | Out-Null

foreach ($f in @("det/manga_det_v0.2.onnx", "det/manga_det_v0.2_fp16.onnx",
                 "rec/manga_rec_v0.2.onnx", "rec/manga_rec_v0.2_fp16.onnx", "ppocrv6_dict.txt")) {
  $dest = Join-Path $models $f
  if (Test-Path $dest) { Write-Output "have $f"; continue }
  Write-Output "downloading $f"
  Invoke-WebRequest "$hf/$f" -OutFile $dest
}

if ($Meiki) {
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

$tmp = Join-Path ([IO.Path]::GetTempPath()) "chidoripop-ort-$([guid]::NewGuid())"
New-Item -ItemType Directory $tmp | Out-Null
try {
  if ($DirectML) {
    Write-Output "downloading Microsoft.ML.OnnxRuntime.DirectML $DmlOrtVersion"
    Invoke-WebRequest "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/$DmlOrtVersion" -OutFile "$tmp\ort.zip"
    Expand-Archive "$tmp\ort.zip" "$tmp\ort"
    Copy-Item "$tmp\ort\runtimes\win-x64\native\onnxruntime.dll" "$runtime\chidoripop_onnxruntime.dll" -Force
    Write-Output "downloading Microsoft.AI.DirectML $DirectMLVersion"
    Invoke-WebRequest "https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/$DirectMLVersion" -OutFile "$tmp\dml.zip"
    Expand-Archive "$tmp\dml.zip" "$tmp\dml"
    Copy-Item "$tmp\dml\bin\x64-win\DirectML.dll" "$runtime\DirectML.dll" -Force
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
