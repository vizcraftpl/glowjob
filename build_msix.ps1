# Packages the frozen app (dist\pc\GlowJob, from build_pc.ps1) as an MSIX: dist\GlowJob-<version>-<arch>.msix
#
# Usage:  .\build_msix.ps1                      ARM64, signed with a self-signed test certificate
#         .\build_msix.ps1 -Arch x64 -Src <folder of an x64 build>
#         .\build_msix.ps1 -Sign none           unsigned: for a Microsoft Store upload (the Store signs it)
#         .\build_msix.ps1 -Register            also install the layout on this PC (needs Developer Mode, no cert)
# For the Store, pass the identity Partner Center shows under Product identity:
#         -IdentityName 12345Vizcraft.GlowJob -Publisher "CN=XXXXXXXX-XXXX-..." -PublisherDisplayName "..."
# A self-signed MSIX installs only on PCs that trust its certificate; the Store build needs no certificate at all.
# The tools (makeappx, signtool) come from Microsoft's Microsoft.Windows.SDK.BuildTools NuGet package, so the
# full Windows SDK isn't needed.
param(
    [ValidateSet("arm64", "x64")][string]$Arch = "arm64",
    [string]$Src = "",
    [string]$Version = "",
    [string]$IdentityName = "Vizcraft.GlowJob",
    [string]$Publisher = "CN=Vizcraft.pl Test",
    [string]$PublisherDisplayName = "Vizcraft.pl",
    [ValidateSet("self", "none")][string]$Sign = "self",
    [switch]$Register
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root
if (-not $Src) { $Src = Join-Path $root "dist\pc\GlowJob" }
if (-not (Test-Path "$Src\GlowJob.exe")) { throw "no app in ${Src}: run build_pc.ps1 first" }
if (-not $Version) { $Version = (Get-Content "$Src\_internal\version.txt" -Raw).Trim() }
$msixVersion = "$Version.0"   # MSIX: four parts, the last one 0 for the Store
Write-Host "GlowJob MSIX $msixVersion $Arch" -ForegroundColor Cyan

# makeappx / signtool
$sdkVer = "10.0.28000.2957"
$sdk = Join-Path $root "build\sdk-buildtools\$sdkVer"
if (-not (Test-Path $sdk)) {
    New-Item -ItemType Directory -Force $sdk | Out-Null
    $nupkg = Join-Path $sdk "buildtools.zip"
    Invoke-WebRequest -UseBasicParsing -OutFile $nupkg `
        "https://api.nuget.org/v3-flatcontainer/microsoft.windows.sdk.buildtools/$sdkVer/microsoft.windows.sdk.buildtools.$sdkVer.nupkg"
    Expand-Archive $nupkg -DestinationPath $sdk -Force
}
$hostArch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }
$bin = Get-ChildItem "$sdk\bin" -Directory | Sort-Object Name | Select-Object -Last 1
if (-not (Test-Path (Join-Path $bin.FullName "$hostArch\makeappx.exe"))) { $hostArch = "x64" }
$makeappx = Join-Path $bin.FullName "$hostArch\makeappx.exe"
$makepri = Join-Path $bin.FullName "$hostArch\makepri.exe"
$signtool = Join-Path $bin.FullName "$hostArch\signtool.exe"

# layout: the app + the manifest + the logos
$layout = Join-Path $root "build\msix\$Arch"
if (Test-Path $layout) {
    if ($Register) { Get-AppxPackage -Name $IdentityName | Remove-AppxPackage }   # it may be registered from here
    Remove-Item $layout -Recurse -Force
}
New-Item -ItemType Directory -Force $layout | Out-Null
Copy-Item "$Src\*" $layout -Recurse
Copy-Item packaging\msix\Assets $layout -Recurse
$manifest = (Get-Content packaging\msix\AppxManifest.xml -Raw -Encoding utf8).
    Replace('$IdentityName$', $IdentityName).Replace('$Publisher$', $Publisher).Replace('$Version$', $msixVersion).
    Replace('$Arch$', $Arch).Replace('$PublisherDisplayName$', [Security.SecurityElement]::Escape($PublisherDisplayName))
[IO.File]::WriteAllText((Join-Path $layout "AppxManifest.xml"), $manifest, (New-Object Text.UTF8Encoding $false))

# resources.pri: lets Windows pick the logo size for each scale (Assets\*.scale-200.png, *.targetsize-*.png); only
# Assets\ is indexed, not the app's own files
$pri = Join-Path $root "build\msix\pri-$Arch"
if (Test-Path $pri) { Remove-Item $pri -Recurse -Force }
New-Item -ItemType Directory -Force $pri | Out-Null
Copy-Item packaging\msix\Assets $pri -Recurse
Copy-Item (Join-Path $layout "AppxManifest.xml") $pri
& $makepri createconfig /cf "$pri\priconfig.xml" /dq en-US /o | Out-Null
& $makepri new /pr $pri /cf "$pri\priconfig.xml" /mn "$pri\AppxManifest.xml" /of "$layout\resources.pri" /o | Out-Null
if ($LASTEXITCODE -ne 0) { throw "makepri failed" }

$out = Join-Path $root "dist\GlowJob-$Version-$Arch.msix"
New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
$log = & $makeappx pack /d $layout /p $out /o /h SHA256 2>&1
if ($LASTEXITCODE -ne 0) { $log | Where-Object { "$_" -match "error" } | Out-Host; throw "makeappx failed" }

if ($Sign -eq "self") {
    # a test certificate in the current user's store whose subject is the manifest's Publisher (they must match)
    $cert = Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert | Where-Object Subject -eq $Publisher |
        Sort-Object NotAfter | Select-Object -Last 1
    if (-not $cert) {
        $cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject $Publisher -CertStoreLocation Cert:\CurrentUser\My `
            -KeyUsage DigitalSignature -FriendlyName "GlowJob MSIX test signing" -NotAfter (Get-Date).AddYears(2) `
            -TextExtension @("2.5.29.19={text}")
    }
    & $signtool sign /fd SHA256 /sha1 $cert.Thumbprint /s My $out | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "signtool failed" }
    Export-Certificate -Cert $cert -FilePath (Join-Path $root "dist\GlowJob-test-certificate.cer") | Out-Null
}
Write-Host ("msix: {0} ({1:N0} MB, {2})" -f $out, ((Get-Item $out).Length / 1MB),
    $(if ($Sign -eq "self") { "self-signed: trusted only where dist\GlowJob-test-certificate.cer is installed" } else { "unsigned" })) -ForegroundColor Green

if ($Register) {   # Developer Mode: run the package from the layout folder, as installed, without a certificate
    Add-AppxPackage -Register (Join-Path $layout "AppxManifest.xml")
    Get-AppxPackage -Name $IdentityName | Select-Object Name, Version, Architecture, PackageFamilyName, InstallLocation | Format-List | Out-Host
}
