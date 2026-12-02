# Builds the GlowJob install package in dist\. The APK is the same for every phone; only the models differ,
# and those depend on the phone's chip (SoC), not on the phone model:
#   models\                 shared by every phone: cut-out, depth, text encoder, tokenizer
#   models\npu\<SoC>\       NPU programs, compiled per chip by compile_for_phone.py (models\phone_npu\<SoC>)
#   models\cpu\             CPU set (int8 IC-Light, Real-ESRGAN) for every chip without NPU programs
# The installer (and the app's Import models) reads the phone's chip and copies only what that phone uses.
# Models are hard links to models\ (no extra disk space).
#
# Usage:  .\make_packages.ps1                 -> dist\GlowJob          (every chip + the CPU set)
#         .\make_packages.ps1 -Only SM8845    -> dist\GlowJob-SM8845   (smaller download for one chip)
#         .\make_packages.ps1 -Only cpu       -> dist\GlowJob-cpu      (phones without NPU programs)
param([string[]]$Only)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$m = Join-Path $root "models"
$apk = "C:\ajaja\glowjob-android\app\build\outputs\apk\release\app-release.apk"
$sdkTools = "C:\Android\Sdk\platform-tools"
# chips with NPU programs, for the README (phones are examples - any phone with the chip works)
$chipNames = [ordered]@{
    "SM8845" = "Snapdragon 8 Gen 5 (e.g. Motorola Signature)"
    "SM8650" = "Snapdragon 8 Gen 3 (e.g. Samsung Galaxy S24, Z Flip 6)"
    "SM7750" = "Snapdragon 7 Gen 4 (e.g. OPPO CPH2825)"
}
$shared = [ordered]@{
    "birefnet-general-lite-dc.onnx" = "$m\birefnet-general-lite-dc.onnx"
    "depth.onnx"                    = "$m\depth\onnx\model.onnx"
    "text_encoder.onnx"             = "$m\phone\text_encoder.onnx"
    "tokenizer\vocab.json"          = "$m\phone\tokenizer\vocab.json"
    "tokenizer\merges.txt"          = "$m\phone\tokenizer\merges.txt"
    "eraser\migan_512.onnx"         = "$m\phone\eraser\migan_512.onnx"   # object eraser (export_eraser.py)
    "restore\lowlight_curves_256.onnx" = "$m\restore\lowlight_curves_256.onnx"   # export_restore_models.py (tiny)
}
$cpuSet = [ordered]@{   # export_phone_cpu_models.py
    "cpu\realesrgan_x4_256.onnx" = "$m\phone\realesrgan_x4_256.onnx"
    "cpu\unet_cpu.onnx"          = "$m\phone_cpu\unet_cpu.onnx"
    "cpu\vae_enc.onnx"           = "$m\phone_cpu\vae_enc.onnx"
    "cpu\vae_enc.onnx.data"      = "$m\phone_cpu\vae_enc.onnx.data"
    "cpu\vae_dec.onnx"           = "$m\phone_cpu\vae_dec.onnx"
    "cpu\vae_dec.onnx.data"      = "$m\phone_cpu\vae_dec.onnx.data"
    "cpu\restore\nafnet_denoise_1024.onnx" = "$m\restore\nafnet_denoise_1024.onnx"   # export_restore_models.py
}

function Link($src, $dst) {
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    if (Test-Path $dst) { Remove-Item $dst -Force }
    New-Item -ItemType HardLink -Path $dst -Target $src | Out-Null
}

# chips with complete NPU programs
$chips = @()
foreach ($d in Get-ChildItem (Join-Path $m "phone_npu") -Directory) {
    # Detail 512 UNets required (portrait + landscape); Detail 768 (_b1) is optional: int8 chips (SM7750) have none,
    # and the app then uses the 512 canvas for Detail 768
    $units = Get-ChildItem $d.FullName -Recurse -File -Filter "unet_*.npu_ctx.onnx"   # one shared .bin
    $has512 = ($units | Where-Object { $_.Name -in "unet_384x512.npu_ctx.onnx", "unet_512x384.npu_ctx.onnx" }).Count -eq 2
    if ($has512) { $chips += $d.Name } else { Write-Host "$($d.Name): NPU programs incomplete (no Detail 512 UNets) - left out" }
}
$withCpu = $true
if ($Only) {
    $chips = $chips | Where-Object { $Only -contains $_ }
    $withCpu = $Only -contains "cpu"
    $unknown = $Only | Where-Object { $_ -ne "cpu" -and $chips -notcontains $_ }
    if ($unknown) { throw "No complete NPU programs for: $($unknown -join ', ')" }
}
if ($withCpu) {
    $missing = $cpuSet.Values | Where-Object { -not (Test-Path $_) }
    if ($missing) { throw "CPU models missing ($($missing -join ', ')) - run export_phone_cpu_models.py" }
}

$name = if ($Only) { "GlowJob-" + ($Only -join "-") } else { "GlowJob" }
$out = Join-Path $root "dist\$name"
# empty the folder rather than deleting it (an open Explorer window would lock the folder itself)
if (Test-Path $out) { Get-ChildItem $out -Force | Remove-Item -Recurse -Force } else { New-Item -ItemType Directory $out | Out-Null }
$mo = Join-Path $out "models"
foreach ($k in $shared.Keys) { Link $shared[$k] (Join-Path $mo $k) }
foreach ($c in $chips) {
    $src = Join-Path $m "phone_npu\$c"
    foreach ($p in Get-ChildItem $src -Recurse -File -Filter "*.npu_ctx*") {
        Link $p.FullName (Join-Path $mo ("npu\$c\" + $p.FullName.Substring($src.Length + 1)))
    }
}
if ($withCpu) { foreach ($k in $cpuSet.Keys) { Link $cpuSet[$k] (Join-Path $mo $k) } }
# model licences and use restrictions (CreativeML OpenRAIL-M: every recipient gets a copy): next to the models, so
# they are hosted with them and land on every phone (download, USB install, Import)
Copy-Item (Join-Path $root "packaging\licenses") (Join-Path $mo "LICENSES") -Recurse

# manifest.json for the app's online download: every file with its set, size and SHA-256. Hosting = uploading
# this models folder as it is (manifest.json at its root). Hashes are cached by file size + time.
$cacheFile = Join-Path $m ".sha256-cache.json"
$cache = @{}
if (Test-Path $cacheFile) { (Get-Content $cacheFile -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $cache[$_.Name] = $_.Value } }
$entries = @()
foreach ($f in Get-ChildItem $mo -Recurse -File | Sort-Object FullName) {
    $rel = $f.FullName.Substring($mo.Length + 1).Replace('\', '/')
    $set = if ($rel -match '^npu/([^/]+)/') { "npu/$($Matches[1])" } elseif ($rel -like 'cpu/*') { "cpu" } else { "shared" }
    $key = "$rel|$($f.Length)|$($f.LastWriteTimeUtc.Ticks)"
    if (-not $cache.ContainsKey($key)) { Write-Host "hashing $rel"; $cache[$key] = (Get-FileHash $f.FullName -Algorithm SHA256).Hash.ToLower() }
    $entries += [ordered]@{ path = $rel; size = $f.Length; sha256 = $cache[$key]; set = $set; optional = $false }   # weight sharing: Detail 768 adds only tiny files
}
$cache | ConvertTo-Json | Set-Content $cacheFile -Encoding ascii
[ordered]@{ format = 1; created = (Get-Date).ToUniversalTime().ToString("s") + "Z"; files = $entries } | ConvertTo-Json -Depth 4 |
    Set-Content (Join-Path $mo "manifest.json") -Encoding ascii

Copy-Item $apk (Join-Path $out "GlowJob.apk")
New-Item -ItemType Directory -Force (Join-Path $out "platform-tools") | Out-Null
foreach ($f in "adb.exe", "AdbWinApi.dll", "AdbWinUsbApi.dll", "NOTICE.txt") {
    if (Test-Path "$sdkTools\$f") { Copy-Item "$sdkTools\$f" (Join-Path $out "platform-tools") }
}
Copy-Item (Join-Path $root "packaging\install.ps1") $out
foreach ($f in "LICENSE", "NOTICE") { Copy-Item "C:\ajaja\glowjob-android\$f" (Join-Path $out "$f.txt") }   # the app's licence
Set-Content (Join-Path $out "Install on phone (USB).cmd") "@echo off`r`npowershell -NoProfile -ExecutionPolicy Bypass -File `"%~dp0install.ps1`"" -Encoding ascii

# what a phone receives: the shared models + its chip's NPU programs, or + the CPU set
function SizeOf($dir) { (Get-ChildItem $dir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum }
$sharedSize = (Get-ChildItem $mo -File -Recurse | Where-Object { $_.FullName -notmatch '\\models\\(npu|cpu)\\' } | Measure-Object Length -Sum).Sum
$lines = @()
foreach ($c in $chips) {
    $label = if ($chipNames.Contains($c)) { $chipNames[$c] } else { "" }
    $lines += ("  {0,-7} {1,-58} NPU     {2:N1} GB on the phone" -f $c, $label, (($sharedSize + (SizeOf "$mo\npu\$c")) / 1GB))
}
if ($withCpu) {
    $lines += ("  {0,-7} {1,-58} CPU     {2:N1} GB on the phone" -f "other", "any other chip, and phones on Android 11 or older", (($sharedSize + (SizeOf "$mo\cpu")) / 1GB))
}
$hw = "Supported chips (the installer picks the right models for the connected phone):`r`n" + ($lines -join "`r`n") + "`r`n`r`n" +
    "NPU: AI backgrounds in under a minute on the phone's Hexagon NPU.`r`n" +
    "CPU: everything on the CPU with a compact 8-bit AI background model - several minutes per AI`r`n" +
    "background (Detail 512 only); cut-out and Relight are quick. Find your phone's chip under`r`n" +
    "Settings > About phone, or just run the installer: it shows the chip it found."
$total = SizeOf $mo
(Get-Content (Join-Path $root "packaging\README.txt") -Raw -Encoding UTF8).Replace("{HW_NOTE}", $hw).Replace("{SIZE}", ("{0:N1} GB" -f ($total / 1GB))) |
    Set-Content (Join-Path $out "README.txt") -Encoding utf8
Write-Host ("{0}: chips {1}{2}; {3} files, models {4:N1} GB -> {5}" -f $name, ($chips -join ", "), $(if ($withCpu) { " + CPU set" } else { "" }),
    (Get-ChildItem $out -Recurse -File).Count, ($total / 1GB), $out)
$lines | ForEach-Object { Write-Host $_ }
