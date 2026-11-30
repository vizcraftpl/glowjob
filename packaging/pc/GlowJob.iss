; GlowJob for Windows - installer (Inno Setup 6). Built by build_pc.ps1, which passes /DVersion=... /DSrc=...
; Per-user install (no admin rights), Start menu + optional desktop shortcut, uninstaller. The AI models are not in
; the installer: the app downloads them on first start into %LOCALAPPDATA%\GlowJob\models.

#ifndef Version
  #define Version "dev"
#endif
#ifndef Arch
  #define Arch "arm64"
#endif
#ifndef Src
  #define Src "..\..\dist\pc\GlowJob"
#endif

[Setup]
AppId={{6B0F1E2A-5C3D-4E8B-9A7F-2D1C0B9E8A71}
AppName=GlowJob
AppVersion={#Version}
AppVerName=GlowJob {#Version}
AppPublisher=Vizcraft.pl Jacek Jabłonowski
AppPublisherURL=https://github.com/vizcraftpl/glowjob
AppSupportURL=https://github.com/vizcraftpl/glowjob/issues
DefaultDirName={localappdata}\Programs\GlowJob
DefaultGroupName=GlowJob
DisableProgramGroupPage=yes
DisableDirPage=yes
PrivilegesRequired=lowest
; arm64: Windows on Snapdragon (NPU); x64: Intel/AMD (x64compatible: also runs emulated on ARM64, though the arm64
; build is the one to use there)
#if Arch == "x64"
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#else
ArchitecturesAllowed=arm64
ArchitecturesInstallIn64BitMode=arm64
#endif
OutputDir=..\..\dist
OutputBaseFilename=GlowJob-Setup-{#Version}-{#Arch}
SetupIconFile=..\..\glowjob.ico
UninstallDisplayIcon={app}\GlowJob.exe
UninstallDisplayName=GlowJob
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
LicenseFile=..\..\LICENSE

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#Src}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\GlowJob"; Filename: "{app}\GlowJob.exe"
Name: "{autodesktop}\GlowJob"; Filename: "{app}\GlowJob.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\GlowJob.exe"; Description: "Start GlowJob"; Flags: nowait postinstall skipifsilent

[Code]
// The downloaded AI models (2-3 GB) live outside the install folder; offer to remove them too.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Data := ExpandConstant('{localappdata}\GlowJob');
    if DirExists(Data) then
      if UninstallSilent or (MsgBox('Also delete GlowJob''s downloaded AI models (' + Data + ')?' + #13#10 +
         'Keep them if you plan to install GlowJob again.', mbConfirmation, MB_YESNO) = IDYES) then
        DelTree(Data, True, True, True);
  end;
end;
