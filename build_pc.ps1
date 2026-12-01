# Builds the GlowJob Windows installer: dist\GlowJob-Setup-<version>-<arch>.exe
#   1. PyInstaller freezes gui.py with ONNX Runtime (+ QNN on ARM64) into dist\GlowJob (no Python needed on the user's PC)
#   2. Inno Setup wraps it into a one-click, per-user installer (Start menu, desktop shortcut, uninstaller)
# The AI models are not inside: the app downloads them on first start (model_download.py).
# Version: 1.3.<commit count of this repository>.
#
# Usage:  .\build_pc.ps1              build (ARM64, with the Python in .venv)
#         .\build_pc.ps1 -Release     build + publish as a GitHub release of vizcraftpl/glowjob
#         .\build_pc.ps1 -Arch x64 -Python <x64 python.exe>
#                                     Intel/AMD build: AI on a graphics card with 4 GB+ (onnxruntime-directml), else the CPU. .github/workflows/windows.yml builds it on
#                                     every published release and attaches it to the release.
# Needs:  Python with the app's packages + pyinstaller; Inno Setup 6 (winget install JRSoftware.InnoSetup)
#         -Version 1.3.8              name the build after an existing release (default: from the commit count)
param([switch]$Release, [ValidateSet("arm64", "x64")][string]$Arch = "arm64", [string]$Python = "", [string]$Version = "")
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root

$count = [int](git rev-list --count HEAD).Trim()
$version = if ($Version) { $Version } else { "1.3.$count" }
$dirty = [bool](git status --porcelain --untracked-files=no)
Write-Host "GlowJob for Windows $version $Arch$(if ($dirty) { ' (uncommitted changes)' })" -ForegroundColor Cyan

$build = Join-Path $root "build\pc"
New-Item -ItemType Directory -Force $build | Out-Null
Set-Content (Join-Path $build "version.txt") $version -Encoding ascii -NoNewline

# Real-ESRGAN ncnn Vulkan (MIT; an x64 program, emulated on ARM64): the program, its runtime and models only
if (-not (Test-Path tools\realesrgan\realesrgan-ncnn-vulkan.exe)) {   # a fresh checkout (tools\ is not in git)
    $zip = Join-Path $build "realesrgan.zip"
    Invoke-WebRequest -UseBasicParsing -OutFile $zip `
        https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip
    Expand-Archive $zip -DestinationPath tools\realesrgan -Force
}
$esr = Join-Path $build "realesrgan"
if (Test-Path $esr) { Remove-Item $esr -Recurse -Force }
New-Item -ItemType Directory -Force "$esr\models" | Out-Null
Copy-Item tools\realesrgan\realesrgan-ncnn-vulkan.exe, tools\realesrgan\vcomp140.dll $esr
Copy-Item tools\realesrgan\models\* "$esr\models"

$py = if ($Python) { $Python } else { Join-Path $root ".venv\Scripts\python.exe" }
# the ttk theme: theme\ is the glowjob-theme repo (git submodule)
git submodule update --init --quiet
if (-not (Test-Path theme\tk\glowjob_ttk\__init__.py)) { throw "theme\ is empty: run  git submodule update --init" }
$sep = ";"
$data = @(
    "theme\tk\glowjob_ttk\tcl${sep}glowjob_ttk\tcl", "theme\NOTICE${sep}glowjob_ttk", "glowjob.ico${sep}.", "LICENSE${sep}.", "NOTICE${sep}.",
    "packaging\licenses${sep}packaging\licenses", "$build\version.txt${sep}.", "$esr${sep}tools\realesrgan"
)
$pyArgs = @("-m", "PyInstaller", "gui.py", "--name", "GlowJob", "--noconfirm", "--clean", "--windowed",
          "--icon", (Join-Path $root "glowjob.ico"), "--distpath", "dist\pc", "--workpath", "build\pyinstaller", "--specpath", "build",
          "--collect-all", "onnxruntime",
          "--paths", (Join-Path $root "theme\tk"), "--hidden-import", "glowjob_ttk.rounding",
          "--exclude-module", "torch", "--exclude-module", "diffusers", "--exclude-module", "transformers",
          "--exclude-module", "safetensors", "--exclude-module", "onnx", "--exclude-module", "matplotlib",
          "--exclude-module", "pytest")
if ($Arch -eq "arm64") { $pyArgs += @("--collect-all", "onnxruntime_qnn") }   # the Snapdragon NPU
foreach ($d in $data) {
    $src, $dst = $d.Split($sep)
    if (-not [IO.Path]::IsPathRooted($src)) { $src = Join-Path $root $src }
    $pyArgs += @("--add-data", "$src$sep$dst")
}
$p = Start-Process $py -ArgumentList $pyArgs -NoNewWindow -PassThru -Wait
if ($p.ExitCode -ne 0) { throw "PyInstaller failed" }
Write-Host ("app: {0:N0} MB" -f ((Get-ChildItem dist\pc\GlowJob -Recurse -File | Measure-Object Length -Sum).Sum / 1MB))

$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
          "$env:ProgramFiles\Inno Setup 6\ISCC.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found (winget install JRSoftware.InnoSetup)" }
& $iscc /Q "/DVersion=$version" "/DArch=$Arch" "/DSrc=$root\dist\pc\GlowJob" packaging\pc\GlowJob.iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
$setup = Join-Path $root "dist\GlowJob-Setup-$version-$Arch.exe"
Write-Host ("installer: {0} ({1:N0} MB)" -f $setup, ((Get-Item $setup).Length / 1MB)) -ForegroundColor Green

if ($Release) {
    if ($dirty) { throw "commit first: the release must match a commit" }
    git push -q origin main
    $gh = (Get-Command gh -ErrorAction SilentlyContinue).Source
    if (-not $gh) { $gh = "C:\Program Files\GitHub CLI\gh.exe" }
    # the x64 installer and the Linux packages are built by .github/workflows/windows.yml and linux.yml when this
    # release is published, and attached to it a few minutes later
    $notes = "## Windows 11`n`n| PC | File |`n|---|---|`n" +
        "| Snapdragon X (ARM64): uses the NPU on Snapdragon X Elite | ``GlowJob-Setup-$version-arm64.exe`` |`n" +
        "| Intel or AMD (x64): AI on the graphics card (4 GB+: NVIDIA, AMD, Intel Arc), else the CPU | ``GlowJob-Setup-$version-x64.exe`` |`n`n" +
        "Not sure which? Settings > System > About > System type. Windows may warn that the app is from an unknown " +
        "publisher (it isn't code-signed yet): click **More info** > **Run anyway**.`n`n" +
        "## Linux (x86_64 and ARM64)`n`n" +
        "| Distribution | File | Install |`n|---|---|---|`n" +
        "| Debian, Ubuntu, Mint | ``glowjob_${version}-1_amd64.deb`` / ``_arm64.deb`` | ``sudo apt install ./glowjob_*.deb`` |`n" +
        "| Fedora, openSUSE, RHEL | ``glowjob-$version-1.x86_64.rpm`` / ``.aarch64.rpm`` | ``sudo dnf install ./glowjob-*.rpm`` |`n" +
        "| Arch, Manjaro, EndeavourOS | ``glowjob-$version-1-x86_64.pkg.tar.zst`` | ``sudo pacman -U glowjob-*.pkg.tar.zst`` |`n" +
        "| Any other | ``GlowJob-$version-x86_64.AppImage`` / ``-aarch64.AppImage`` | make it executable and run it |`n" +
        "| Manual | ``glowjob-$version-linux-<arch>.tar.gz`` | unpack, run ``glowjob/glowjob`` |`n`n" +
        "On Linux GlowJob runs its AI on the CPU (no NPU support there) and upscales through Vulkan.`n`n" +
        "On first start GlowJob downloads its AI models (2-3 GB) once; photos are processed on your computer. See " +
        "the [user guide](https://github.com/vizcraftpl/glowjob/blob/main/docs/USER_GUIDE.md)."
    & $gh release create "v$version" $setup --target (git rev-parse HEAD).Trim() --title "GlowJob $version" --notes $notes --latest
    if ($LASTEXITCODE -ne 0) { throw "release failed" }
}
