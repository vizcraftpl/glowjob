# GlowJob installer: installs the app and copies the models the connected phone uses over USB.
# The app is the same for every phone; the models depend on the phone's chip (SoC):
#   models\ (shared) + models\npu\<SoC>\ if this package has NPU programs for the chip, else models\cpu\.
# Run "Install on phone (USB).cmd" next to this file. Needs: USB debugging on (Settings > About phone > tap
# Build number 7x, then Developer options > USB debugging) and the "Allow USB debugging" prompt accepted.
$ErrorActionPreference = "Continue"   # adb reports progress on stderr
$here = $PSScriptRoot
$adb = Join-Path $here "platform-tools\adb.exe"
$pkg = "pl.vizcraft.glowjob"
$dest = "/sdcard/Android/data/$pkg/files/models"
$models = Join-Path $here "models"

function Stop-Install($msg) { Write-Host $msg -ForegroundColor Red; Read-Host "Press Enter to close"; exit 1 }

Write-Host "GlowJob installer" -ForegroundColor Cyan
& $adb start-server | Out-Null
$dev = & $adb devices | Select-String "\tdevice$"
if (-not $dev) {
    Write-Host "No phone found. Connect it by USB, turn on USB debugging and accept the prompt on the phone." -ForegroundColor Yellow
    Read-Host "Press Enter to close"; exit 1
}
$soc = "$(& $adb shell getprop ro.soc.model)".Trim()     # empty on Android 11 and older
$model = "$(& $adb shell getprop ro.product.model)".Trim()
$chip = if ($soc) { "chip $soc" } else { "chip not reported" }
$pack = $null
if ($soc) { $pack = Get-ChildItem (Join-Path $models "npu") -Directory -ErrorAction SilentlyContinue | Where-Object Name -eq $soc }
$cpuDir = Join-Path $models "cpu"
if ($pack) {
    Write-Host "Connected: $model, $chip - NPU programs for this chip are in the package." -ForegroundColor Green
} elseif (Test-Path $cpuDir) {
    Write-Host "Connected: $model, $chip - no NPU programs for it: installing the CPU set (AI backgrounds take minutes)." -ForegroundColor Yellow
} else {
    Stop-Install "Connected: $model, $chip - this package has neither NPU programs for it nor the CPU set. Use the full GlowJob package."
}

Write-Host "`n1/2 Installing the app..."
$apk = Get-ChildItem $here -Filter *.apk | Select-Object -First 1
& $adb install -r $apk.FullName
if ($LASTEXITCODE -ne 0) { Stop-Install "App install failed." }
& $adb shell am start -n "$pkg/.MainActivity" | Out-Null   # creates the app's folder (and moves models from older versions)
Start-Sleep 3

Write-Host "`n2/2 Copying models (files already on the phone are skipped)..."
# list of (local file, path on the phone): shared models + this chip's NPU programs, or + the CPU set
$copy = @()
foreach ($f in Get-ChildItem $models -File) { $copy += , @($f, $f.Name) }
foreach ($d in Get-ChildItem $models -Directory | Where-Object { $_.Name -ne "npu" -and $_.Name -ne "cpu" }) {
    foreach ($f in Get-ChildItem $d.FullName -Recurse -File) { $copy += , @($f, $f.FullName.Substring($models.Length + 1).Replace('\', '/')) }
}
$setDir = if ($pack) { $pack.FullName } else { $cpuDir }
$setRel = if ($pack) { "npu/$soc" } else { "cpu" }
foreach ($f in Get-ChildItem $setDir -Recurse -File) { $copy += , @($f, ("$setRel/" + $f.FullName.Substring($setDir.Length + 1).Replace('\', '/'))) }   # () needed: "," binds before "+"

# remove the set this phone does not use (left from an earlier install)
if ($pack) {
    & $adb shell "rm -rf '$dest/cpu'" | Out-Null
    foreach ($other in (& $adb shell "ls '$dest/npu' 2>/dev/null")) {
        $other = "$other".Trim()
        if ($other -and $other -ne $soc) { & $adb shell "rm -rf '$dest/npu/$other'" | Out-Null; Write-Host "Removed NPU programs for $other (not this phone's chip)" }
    }
} else {
    & $adb shell "rm -rf '$dest/npu'" | Out-Null
}

$total = ($copy | ForEach-Object { $_[0].Length } | Measure-Object -Sum).Sum
# expected SHA-256 per file (manifest.json, written by make_packages.ps1): a file on the phone with the same size
# can still be an older version (e.g. per-size NPU programs and their weight-shared replacements are the same size)
$sha = @{}
$mf = Join-Path $models "manifest.json"
if (Test-Path $mf) { foreach ($e in (Get-Content $mf -Raw | ConvertFrom-Json).files) { $sha[$e.path] = $e.sha256 } }
$done = 0; $i = 0
foreach ($c in $copy) {
    $i++
    $f = $c[0]; $rel = $c[1]
    $remote = "$(& $adb shell "stat -c %s '$dest/$rel' 2>/dev/null")".Trim()
    $same = $remote -eq "$($f.Length)"
    if ($same) {
        $want = $sha[$f.FullName.Substring($models.Length + 1).Replace('\', '/')]
        if ($want) { $same = "$(& $adb shell "sha256sum '$dest/$rel'")".Trim().Split(' ')[0] -eq $want }
    }
    if (-not $same) {
        Write-Host ("[{0}/{1}] {2} ({3:N0} MB)" -f $i, $copy.Count, $rel, ($f.Length / 1MB))
        $parent = $rel.Substring(0, [Math]::Max(0, $rel.LastIndexOf('/')))
        if ($parent) { & $adb shell "mkdir -p '$dest/$parent'" | Out-Null }
        & $adb push $f.FullName "$dest/$rel" | Out-Null
        if ($LASTEXITCODE -ne 0) { Stop-Install "Copy failed for $rel" }
    }
    $done += $f.Length
    Write-Progress -Activity "Copying models to the phone" -Status $rel -PercentComplete ([int](100 * $done / $total))
}
# files in the set's folder that this package doesn't have (e.g. per-size NPU programs replaced by shared ones)
$keep = @{}; foreach ($c in $copy) { $keep[$c[1]] = $true }
foreach ($r in (& $adb shell "cd '$dest' && find '$setRel' -type f 2>/dev/null")) {
    $r = "$r".Trim()
    if ($r -and -not $keep.ContainsKey($r)) { & $adb shell "rm -f '$dest/$r'" | Out-Null; Write-Host "Removed old $r" }
}
& $adb shell am force-stop $pkg | Out-Null
Write-Host "`nDone. Open 'GlowJob' on the phone." -ForegroundColor Green
Read-Host "Press Enter to close"
