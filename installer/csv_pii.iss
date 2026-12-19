; Inno Setup script for CSV PII Filter (Inno Setup 6.3 or newer; 7 recommended).
;
; Builds one installer for x64 and ARM64 Windows 10/11 that works without internet access: it
; contains both programs, the PII model and (for x64) the CUDA libraries for NVIDIA GPUs.
; Don't compile it by hand: scripts\build-installer.ps1 builds the programs, collects the files
; into a staging folder and runs ISCC with these defines:
;   AppVersion  version from Cargo.toml
;   StageDir    folder with x64\, arm64\, cuda\, model\, examples\, licenses\
;   OutputDir   where the installer is written
;   HaveArm64   defined when the ARM64 program was built
;   HaveCuda    defined when the x64 program was built with CUDA (cuda\ holds the DLLs)

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef StageDir
  #define StageDir "..\dist\stage"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

#define AppName "CSV PII Filter"
; Which program a machine gets: ARM64 Windows gets the ARM64 program when there is one, and the
; x64 one (emulated, Windows 11 only) otherwise.
#ifdef HaveArm64
  #define X64Check "not IsArm64"
  #define Architectures "x64compatible or arm64"
#else
  #define X64Check "IsX64Compatible"
  #define Architectures "x64compatible"
#endif
#define AppExe "csv_pii.exe"

[Setup]
; Keep this AppId for all versions: it identifies the installation for upgrades and uninstall.
AppId={{AEA92874-A48A-4217-BA57-C187A741474C}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; Per-user install by default (no administrator rights needed); the user can choose all users.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
; A 32-bit installer runs on every Windows, including ARM64 Windows 10 (no x64 emulation there).
; It installs the x64 or the ARM64 program in 64-bit mode.
ArchitecturesAllowed={#Architectures}
ArchitecturesInstallIn64BitMode={#Architectures}
MinVersion=10.0.17763
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
OutputDir={#OutputDir}
OutputBaseFilename=csv_pii-{#AppVersion}-setup
; The model weights barely compress; "fast" keeps build time reasonable at almost the same size.
Compression=lzma2/fast
SolidCompression=yes
LZMAUseSeparateProcess=yes
#ifdef Split
; For media with a file size limit: setup.exe plus csv_pii-...-setup-N.bin files.
DiskSpanning=yes
DiskSliceSize=max
#endif
; Code signing (recommended): configure a sign tool named "signtool" in Inno Setup and compile
; with /DSign, or pass /S"signtool=..." to ISCC.
#ifdef Sign
SignTool=signtool
SignedUninstaller=yes
#endif

[Types]
Name: "full"; Description: "Full installation"
Name: "compact"; Description: "Without NVIDIA GPU support"
Name: "custom"; Description: "Custom installation"; Flags: iscustom

[Components]
Name: "app"; Description: "{#AppName} with its PII detection model"; Types: full compact custom; Flags: fixed
#ifdef HaveCuda
Name: "gpu"; Description: "NVIDIA GPU acceleration (CUDA libraries, about 700 MB; needs an NVIDIA driver from 2025 or newer)"; Types: full; Check: IsX64OS
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; The program for this machine's processor.
Source: "{#StageDir}\x64\{#AppExe}"; DestDir: "{app}"; Check: {#X64Check}; Flags: ignoreversion
#ifdef HaveArm64
Source: "{#StageDir}\arm64\{#AppExe}"; DestDir: "{app}"; Check: IsArm64; Flags: ignoreversion
#endif
#ifdef HaveCuda
; The CUDA runtime is needed for the x64 program to start (it loads without an NVIDIA driver).
Source: "{#StageDir}\cuda\cudart64_*.dll"; DestDir: "{app}"; Check: {#X64Check}; Flags: ignoreversion
; Loaded only when an NVIDIA GPU is used.
Source: "{#StageDir}\cuda\cublas*.dll"; DestDir: "{app}"; Components: gpu; Check: IsX64OS; Flags: ignoreversion
Source: "{#StageDir}\cuda\curand*.dll"; DestDir: "{app}"; Components: gpu; Check: IsX64OS; Flags: ignoreversion
#endif
; The model and the rest are the same on both processors.
Source: "{#StageDir}\model\*"; DestDir: "{app}\model"; Flags: ignoreversion recursesubdirs
Source: "{#StageDir}\examples\*.csv"; DestDir: "{app}\examples"; Flags: ignoreversion
Source: "{#StageDir}\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs

[InstallDelete]
; Without the GPU component, remove CUDA libraries left by an earlier full installation.
#ifdef HaveCuda
Type: files; Name: "{app}\cublas*.dll"; Check: not WizardIsComponentSelected('gpu')
Type: files; Name: "{app}\curand*.dll"; Check: not WizardIsComponentSelected('gpu')
#endif

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
; Offer the program in "Open with" for .csv files, without taking over the default program.
Root: HKA; Subkey: "Software\Classes\Applications\{#AppExe}"; ValueType: string; ValueName: "FriendlyAppName"; ValueData: "{#AppName}"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\Applications\{#AppExe}\SupportedTypes"; ValueType: string; ValueName: ".csv"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\{#AppExe}\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExe}"" ""%1"""
Root: HKA; Subkey: "Software\Classes\.csv\OpenWithList\{#AppExe}"; Flags: uninsdeletekey

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
