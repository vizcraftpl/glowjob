# Developer tool: copies the models the Android app needs from this PC to the phone over USB (adb).
# (For other people's phones use the package from make_packages.ps1.)
# Usage:   .\push_models.ps1            (cut-out, depth, text encoder, upscaler, IC-Light Detail 512)
#          .\push_models.ps1 -With768   (also IC-Light Detail 768)
#
# NPU programs: the phone runs out of memory compiling the big IC-Light UNet itself, so the NPU programs are
# compiled on this PC first (python compile_for_phone.py [--with768]) and copied over from models\phone_npu.
# For every model whose program is copied, the (large) source model is not needed on the phone and is removed.
# Files already on the phone with the same size are skipped.
param([switch]$With768)

$ErrorActionPreference = "Continue"  # adb prints progress on stderr
$adb = "C:\Android\Sdk\platform-tools\adb.exe"
$pkg = "pl.vizcraft.glowjob"
$dest = "/sdcard/Android/data/$pkg/files/models"
$m = Join-Path $PSScriptRoot "models"

$devices = & $adb devices | Select-String "\tdevice$"
if (-not $devices) { Write-Host "No phone found. Plug it in with USB debugging on and accept the prompt on the phone."; exit 1 }

# NPU programs are compiled per chip (compile_for_phone.py --target ...) into models\phone_npu\<SoC>
$soc = "$(& $adb shell getprop ro.soc.model)".Trim()
$npu = Join-Path $m "phone_npu\$soc"
Write-Host "Phone chip: $soc"
# on the phone: shared models in models/, NPU programs in models/npu/<SoC>/, CPU set in models/cpu/
$cpuMode = -not $soc -or -not (Test-Path $npu)
if ($cpuMode) { Write-Host "No NPU programs for '$soc' in $npu - pushing the CPU set (or run compile_for_phone.py for this chip first)." }

# CPU models (always needed)
$files = [ordered]@{
    "$m\birefnet-general-lite-dc.onnx" = "birefnet-general-lite-dc.onnx"   # made by patch_birefnet_deformconv.py
    "$m\depth\onnx\model.onnx"        = "depth.onnx"
    "$m\phone\text_encoder.onnx"      = "text_encoder.onnx"
    "$m\phone\tokenizer\vocab.json"   = "tokenizer/vocab.json"
    "$m\phone\tokenizer\merges.txt"   = "tokenizer/merges.txt"
}

# NPU models: phone-relative name -> local source model
$npuModels = [ordered]@{ "realesrgan_x4_256.onnx" = "$m\phone\realesrgan_x4_256.onnx"
               # cut-out on the NPU (patch_birefnet_npu.py); the DeformConv model above stays as the CPU fallback
               "birefnet-general-lite-npu.onnx" = "$m\birefnet-general-lite-npu.onnx" }
$sizes = @(@("384x512", ""), @("512x384", ""))
if ($With768) { $sizes += , @("576x768", "_b1"); $sizes += , @("768x576", "_b1") }
foreach ($s in $sizes) {
    $npuModels["unet_npu/unet_$($s[0])$($s[1]).onnx"] = "$m\unet_npu\unet_$($s[0])$($s[1]).onnx"
    $npuModels["vae_npu/vae_enc_$($s[0]).onnx"] = "$m\vae_npu\vae_enc_$($s[0]).onnx"
    $npuModels["vae_npu/vae_dec_$($s[0]).onnx"] = "$m\vae_npu\vae_dec_$($s[0]).onnx"
}
$removeOnPhone = @("birefnet-general.onnx", "birefnet-general-lite.onnx", "phone.json")   # replaced / old layout
if ($cpuMode) {
    $npuModels = @{}
    $files["$m\phone\realesrgan_x4_256.onnx"] = "cpu/realesrgan_x4_256.onnx"
    foreach ($f in "unet_cpu.onnx", "vae_enc.onnx", "vae_enc.onnx.data", "vae_dec.onnx", "vae_dec.onnx.data") { $files["$m\phone_cpu\$f"] = "cpu/$f" }
}
foreach ($rel in $npuModels.Keys) {
    $stem = $rel -replace '\.onnx$', ''
    $ctx = Join-Path $npu ($stem + ".npu_ctx.onnx")
    $bin = Join-Path $npu ($stem + ".npu_ctx_qnn.bin")
    if ((Test-Path $ctx) -and (Test-Path $bin)) {      # compiled on the PC: copy the program only
        $files[$ctx] = "npu/$soc/$stem.npu_ctx.onnx"
        $files[$bin] = "npu/$soc/$stem.npu_ctx_qnn.bin"
        $removeOnPhone += $rel, "$rel.data"
    } else {                                            # not compiled: copy the source (compile in the app)
        Write-Host "No PC-compiled NPU program for $rel - copying the source model (run compile_for_phone.py first to avoid this)"
        $files[$npuModels[$rel]] = $rel
        if (Test-Path ($npuModels[$rel] + ".data")) { $files[$npuModels[$rel] + ".data"] = "$rel.data" }
    }
}

& $adb shell mkdir -p "$dest/tokenizer" "$dest/unet_npu" "$dest/vae_npu" "$dest/npu/$soc/unet_npu" "$dest/npu/$soc/vae_npu" "$dest/cpu" | Out-Null
$total = ($files.Keys | ForEach-Object { (Get-Item $_).Length } | Measure-Object -Sum).Sum
$done = 0
$i = 0
foreach ($src in $files.Keys) {
    $i++
    $rel = $files[$src]
    $len = (Get-Item $src).Length
    $remote = "$(& $adb shell "stat -c %s '$dest/$rel' 2>/dev/null")".Trim()
    # same size is not enough for small files (a per-size NPU program and its weight-shared replacement match)
    if ($remote -eq "$len" -and $len -lt 64MB) {
        $remote = if ("$(& $adb shell "sha256sum '$dest/$rel'")".Split(' ')[0] -eq (Get-FileHash $src -Algorithm SHA256).Hash.ToLower()) { $len } else { "" }
    }
    if ($remote -eq "$len") {
        Write-Host ("[{0}/{1}] {2} already on the phone" -f $i, $files.Count, $rel)
    } else {
        Write-Host ("[{0}/{1}] {2} ({3:N0} MB)..." -f $i, $files.Count, $rel, ($len / 1MB))
        & $adb push $src "$dest/$rel" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "adb push failed for $rel" }
    }
    $done += $len
    Write-Progress -Activity "Copying models to the phone" -Status $rel -PercentComplete ([int](100 * $done / $total))
}
foreach ($rel in $removeOnPhone) {   # source models whose NPU program is now on the phone
    $exists = "$(& $adb shell "ls '$dest/$rel' 2>/dev/null")".Trim()
    if ($exists) { & $adb shell rm "'$dest/$rel'" | Out-Null; Write-Host "removed source $rel from the phone (its NPU program is there)" }
}
Write-Host "All models are on the phone. Restart GlowJob."
