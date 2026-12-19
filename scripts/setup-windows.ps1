<#
.SYNOPSIS
  Prepares a Windows x64 machine (for example a Google Cloud Windows Server VM) to develop
  csv_pii and to build its installer, then builds and tests it.

.DESCRIPTION
  Installs only what is missing:
    - Git for Windows
    - Visual Studio 2022 Build Tools: C++ for x64, and the ARM64 cross compiler
    - Rust (stable, MSVC) via rustup, with the aarch64-pc-windows-msvc target
    - Inno Setup (to build the installer with build-installer.ps1)
    - Unless -Cpu: the CUDA Toolkit (needed to build the GPU-enabled x64 version, with or
      without a GPU in this machine)
    - With an NVIDIA GPU on a Compute Engine VM: the NVIDIA driver (Google's installer)
  Then it gets the source and builds: the x64 version (with CUDA unless -Cpu) and the ARM64
  version (cross-compiled; it cannot run here). It exports an example file without a window
  (this downloads the model the first time, ~1.2 GB) and runs the tests.

  It can be run again: finished steps are skipped. If it asks for a restart, restart Windows
  and run it again with the same arguments.

  Run it from PowerShell started with "Run as administrator":
    powershell -ExecutionPolicy Bypass -File setup-windows.ps1 -RepoUrl https://github.com/OWNER/csv_pii.git
  or, after copying the project folder (including vendor\) to C:\src\csv_pii:
    powershell -ExecutionPolicy Bypass -File C:\src\csv_pii\scripts\setup-windows.ps1

.PARAMETER RepoUrl
  Git URL to clone. Leave it out when the source is already in -SourceDir.
.PARAMETER Branch
  Branch to clone. Default: the repository's default branch.
.PARAMETER SourceDir
  Where the source is, or is cloned to. Default: C:\src\csv_pii.
.PARAMETER Cpu
  No CUDA: skip the CUDA Toolkit, the GPU driver and the CUDA build.
.PARAMETER CudaVersion
  CUDA Toolkit version. Default: 12.8.1. The NVIDIA driver on the machines that run the app must
  support it (12.8: driver 570 or newer); with an older driver the app uses the CPU.
.PARAMETER SkipTests
  Skip "cargo test" (the example export still runs).
#>
[CmdletBinding()]
param(
    [string]$RepoUrl,
    [string]$Branch,
    [string]$SourceDir = 'C:\src\csv_pii',
    [switch]$Cpu,
    [string]$CudaVersion = '12.8.1',
    [switch]$SkipTests
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # the progress bar makes downloads very slow in PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Work = Join-Path $env:TEMP 'csv_pii_setup'
New-Item -ItemType Directory -Force -Path $Work | Out-Null
Start-Transcript -Path (Join-Path $Work 'setup.log') -Append | Out-Null

function Step([string]$Message) { Write-Host ''; Write-Host "==> $Message" -ForegroundColor Cyan }
function Info([string]$Message) { Write-Host "    $Message" }

function Stop-ForRestart([string]$Why) {
    Write-Host ''
    Write-Host "$Why Restart Windows (Restart-Computer), then run this script again with the same arguments." -ForegroundColor Yellow
    Stop-Transcript | Out-Null
    exit 2
}

# Downloads once into the work folder and returns the local path.
function Get-Download([string]$Url, [string]$Name) {
    $path = Join-Path $Work $Name
    if (-not (Test-Path $path)) {
        Info "Downloading $Url"
        Invoke-WebRequest -Uri $Url -OutFile "$path.part" -UseBasicParsing
        Move-Item -Force "$path.part" $path
    }
    return $path
}

# Runs an installer (or any program) and waits for it. Arguments with spaces are quoted.
function Invoke-Installer([string]$Exe, [string[]]$Arguments, [int[]]$OkCodes = @(0)) {
    $quoted = $Arguments | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    $p = Start-Process -FilePath $Exe -ArgumentList $quoted -Wait -PassThru -NoNewWindow
    if ($OkCodes -notcontains $p.ExitCode) { throw "$(Split-Path -Leaf $Exe) failed with exit code $($p.ExitCode)" }
    return $p.ExitCode
}

# Runs a command-line program and stops the script if it fails.
function Invoke-Native([string]$Exe) {
    & $Exe @args
    if ($LASTEXITCODE -ne 0) { throw "'$Exe $args' failed with exit code $LASTEXITCODE" }
}

# Reloads PATH and CUDA_PATH after installers changed them.
function Update-Environment {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
                [Environment]::GetEnvironmentVariable('Path', 'User')
    $cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
    if ((Test-Path $cargoBin) -and ($env:Path -notlike "*$cargoBin*")) { $env:Path = "$cargoBin;$env:Path" }
    $cuda = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
    if ($cuda) { $env:CUDA_PATH = $cuda }
}

function Find-NvidiaSmi {
    foreach ($p in "$env:SystemRoot\System32\nvidia-smi.exe",
                   "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe") {
        if (Test-Path $p) { return $p }
    }
    return $null
}

# --- Checks -------------------------------------------------------------------------------

$identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this script from PowerShell started with "Run as administrator".'
}
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    throw "This script is for x64 Windows (this machine: $env:PROCESSOR_ARCHITECTURE). It cross-compiles the ARM64 version."
}
Update-Environment

$HasGpu = $false
if (-not $Cpu) {
    $HasGpu = [bool](Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPDeviceID -like 'PCI\VEN_10DE*' })
    if ($HasGpu) { Info 'NVIDIA GPU found: the GPU version will also be tested on it.' }
    else { Info 'No NVIDIA GPU found: the CUDA version is built, but runs on the CPU here.' }
}

# --- Git ----------------------------------------------------------------------------------

Step 'Git'
if (Get-Command git -ErrorAction SilentlyContinue) {
    Info 'Already installed.'
} else {
    $release = Invoke-RestMethod -Uri 'https://api.github.com/repos/git-for-windows/git/releases/latest' -UseBasicParsing
    $asset = $release.assets | Where-Object { $_.name -match '^Git-[\d.]+-64-bit\.exe$' } | Select-Object -First 1
    if (-not $asset) { throw 'Could not find the Git for Windows installer in the latest release.' }
    $exe = Get-Download $asset.browser_download_url $asset.name
    Invoke-Installer $exe @('/VERYSILENT', '/NORESTART', '/NOCANCEL', '/SP-', '/SUPPRESSMSGBOXES') | Out-Null
    Update-Environment
}

# --- Visual Studio Build Tools ------------------------------------------------------------

Step 'Visual Studio 2022 Build Tools (C++ for x64 and ARM64)'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$VsComponents = @('Microsoft.VisualStudio.Component.VC.Tools.x86.x64', 'Microsoft.VisualStudio.Component.VC.Tools.ARM64')
function Find-VsInstall([string[]]$Requires) {
    if (-not (Test-Path $vswhere)) { return $null }
    $path = & $vswhere -latest -products '*' -requires $Requires -property installationPath
    if ($path) { return ($path | Select-Object -First 1).Trim() }
    return $null
}
$vs = Find-VsInstall $VsComponents
if ($vs) {
    Info "Already installed: $vs"
} else {
    $exe = Get-Download 'https://aka.ms/vs/17/release/vs_BuildTools.exe' 'vs_BuildTools.exe'
    $existing = Find-VsInstall @($VsComponents[0])
    $vsArgs = @('--quiet', '--wait', '--norestart', '--nocache',
                '--add', 'Microsoft.VisualStudio.Workload.VCTools', '--includeRecommended',
                '--add', 'Microsoft.VisualStudio.Component.VC.Tools.ARM64')
    if ($existing) {
        Info 'Adding the ARM64 compiler to the existing Build Tools...'
        $vsArgs = @('modify', '--installPath', $existing) + $vsArgs
    } else {
        Info 'Installing (this takes 5-15 minutes)...'
    }
    $code = Invoke-Installer $exe $vsArgs -OkCodes @(0, 3010)
    $vs = Find-VsInstall $VsComponents
    if (-not $vs) { throw 'The Build Tools installer finished, but the C++ tools for x64 and ARM64 were not found.' }
    if ($code -eq 3010) { Info 'The installer asked for a restart; continuing anyway (restart later if a build fails).' }
}

# Runs $Block with the 64-bit MSVC environment (cl.exe, INCLUDE, LIB) loaded, then restores the
# environment. nvcc needs cl.exe on PATH; the other builds find MSVC by themselves and must not
# see the x64 INCLUDE/LIB (the ARM64 build would link against x64 libraries).
function Invoke-WithVsEnvironment([scriptblock]$Block) {
    $saved = @{}
    Get-ChildItem env: | ForEach-Object { $saved[$_.Name] = $_.Value }
    $bat = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    $cmd = Join-Path $Work 'vsenv.cmd'
    Set-Content -Path $cmd -Value "@call `"$bat`" >nul`r`n@set" -Encoding ASCII
    & cmd.exe /d /c $cmd | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw "Could not load the MSVC environment from $bat" }
    try { & $Block }
    finally {
        Get-ChildItem env: | Where-Object { -not $saved.ContainsKey($_.Name) } |
            ForEach-Object { [Environment]::SetEnvironmentVariable($_.Name, $null, 'Process') }
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') }
    }
}

# --- Rust ---------------------------------------------------------------------------------

Step 'Rust'
if (Get-Command rustup -ErrorAction SilentlyContinue) {
    Info 'Already installed; updating the stable toolchain.'
    Invoke-Native rustup update stable --no-self-update
} else {
    $exe = Get-Download 'https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-msvc/rustup-init.exe' 'rustup-init.exe'
    Invoke-Installer $exe @('-y', '--default-toolchain', 'stable', '--profile', 'minimal') | Out-Null
    Update-Environment
}
Invoke-Native rustup target add aarch64-pc-windows-msvc
Invoke-Native cargo --version

# --- Inno Setup ---------------------------------------------------------------------------

Step 'Inno Setup'
$iscc = @("$env:ProgramFiles\Inno Setup 7\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 7\ISCC.exe",
          "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($iscc) {
    Info "Already installed: $iscc"
} else {
    $release = Invoke-RestMethod -Uri 'https://api.github.com/repos/jrsoftware/issrc/releases/latest' -UseBasicParsing
    $asset = $release.assets | Where-Object { $_.name -match '^innosetup-[\d.]+-x64\.exe$' } | Select-Object -First 1
    if (-not $asset) { throw 'Could not find the Inno Setup installer in the latest release.' }
    $exe = Get-Download $asset.browser_download_url $asset.name
    Invoke-Installer $exe @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/SP-', '/ALLUSERS') | Out-Null
}

# --- NVIDIA driver and CUDA ---------------------------------------------------------------

$ComputeCap = '61'   # PTX for Pascal (GTX 10xx) runs on all newer NVIDIA GPUs too
if ($HasGpu) {
    Step 'NVIDIA driver'
    $smi = Find-NvidiaSmi
    if ($smi) {
        Info 'Already installed.'
    } else {
        $onGce = $false
        try {
            Invoke-RestMethod -Uri 'http://metadata.google.internal/computeMetadata/v1/instance/id' `
                -Headers @{ 'Metadata-Flavor' = 'Google' } -TimeoutSec 3 -UseBasicParsing | Out-Null
            $onGce = $true
        } catch { }
        if (-not $onGce) {
            throw 'Install the NVIDIA driver for this GPU (nvidia.com/drivers), then run this script again. Or use -Cpu.'
        }
        Info "Running Google's driver installer for Compute Engine..."
        $driverScript = Get-Download 'https://raw.githubusercontent.com/GoogleCloudPlatform/compute-gpu-installation/main/windows/install_gpu_driver.ps1' 'install_gpu_driver.ps1'
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $driverScript
        $smi = Find-NvidiaSmi
        if (-not $smi) { Stop-ForRestart 'The driver was installed but nvidia-smi is not available yet.' }
    }
    & $smi -L
    if ($LASTEXITCODE -ne 0) { Stop-ForRestart 'nvidia-smi cannot talk to the GPU yet.' }
}

if (-not $Cpu) {
    Step "CUDA Toolkit $CudaVersion"
    $cudaShort = (($CudaVersion -split '\.')[0..1]) -join '.'          # 12.8.1 -> 12.8
    $cudaHome = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA\v$cudaShort"
    $nvcc = Join-Path $cudaHome 'bin\nvcc.exe'
    if (Test-Path $nvcc) {
        Info "Already installed: $cudaHome"
    } else {
        $exe = Get-Download "https://developer.download.nvidia.com/compute/cuda/$CudaVersion/network_installers/cuda_${CudaVersion}_windows_network.exe" "cuda_${CudaVersion}_windows_network.exe"
        # Only what the build needs: the compiler, the static runtime, and the cuBLAS(Lt) and cuRAND
        # libraries the app loads (and the installer ships). No display driver.
        $packages = 'nvcc', 'cudart', 'nvrtc', 'nvrtc_dev', 'cublas', 'cublas_dev', 'curand', 'curand_dev',
                    'thrust', 'cuda_profiler_api' | ForEach-Object { "${_}_$cudaShort" }
        Info 'Installing (downloads about 1.5 GB)...'
        Invoke-Installer $exe (@('-s') + $packages + @('-n')) -OkCodes @(0, 3010) | Out-Null
        if (-not (Test-Path $nvcc)) { throw "The CUDA installer finished, but $nvcc was not found." }
    }
    Update-Environment
    $env:CUDA_PATH = $cudaHome
    $env:Path = "$cudaHome\bin;$env:Path"
}

# --- Source -------------------------------------------------------------------------------

Step 'Source'
if (Test-Path (Join-Path $SourceDir 'Cargo.toml')) {
    Info "Using the existing source in $SourceDir"
} elseif ($RepoUrl) {
    New-Item -ItemType Directory -Force -Path (Split-Path $SourceDir) | Out-Null
    if ($Branch) { Invoke-Native git clone --branch $Branch $RepoUrl $SourceDir }
    else { Invoke-Native git clone $RepoUrl $SourceDir }
} else {
    throw "No project in $SourceDir. Pass -RepoUrl, or copy the project folder (including vendor\) there."
}
if (-not (Test-Path (Join-Path $SourceDir 'vendor\gliner2'))) {
    throw "$SourceDir\vendor\gliner2 is missing; the build needs the patched crates in vendor\."
}

# --- Build --------------------------------------------------------------------------------

# The program is a GUI program: start it with Start-Process -Wait so the script waits for it.
function Invoke-App([string]$Exe, [string[]]$Arguments) {
    Invoke-Installer $Exe $Arguments | Out-Null
}

Push-Location $SourceDir
try {
    Step 'Build: ARM64 version (cross-compiled, CPU only, no download code)'
    Invoke-Native cargo build --release --no-default-features --target aarch64-pc-windows-msvc --target-dir target-arm64
    $arm64Exe = Join-Path $SourceDir 'target-arm64\aarch64-pc-windows-msvc\release\csv_pii.exe'

    if ($Cpu) {
        Step 'Build: x64 version'
        Invoke-Native cargo build --release
        $x64Exe = Join-Path $SourceDir 'target\release\csv_pii.exe'
        $testArgs = @('test', '--release')
    } else {
        Step 'Build: x64 version with CUDA'
        $env:CUDA_COMPUTE_CAP = $ComputeCap
        # Each CUDA release accepts only some MSVC versions; newer Build Tools still work.
        $env:NVCC_APPEND_FLAGS = '-allow-unsupported-compiler'
        Invoke-WithVsEnvironment { Invoke-Native cargo build --release --features cuda --target-dir target-cuda }
        $x64Exe = Join-Path $SourceDir 'target-cuda\release\csv_pii.exe'
        $testArgs = @('test', '--release', '--features', 'cuda', '--target-dir', 'target-cuda')
    }

    Step 'Check: export an example file without a window (downloads the model the first time)'
    $out = Join-Path $Work 'customers_filtered.csv'
    Invoke-App $x64Exe @('examples\customers.csv', '--export', $out)
    if ($HasGpu) {
        Step 'Check: the same on the GPU'
        Invoke-App $x64Exe @('examples\support_tickets.csv', '--export', (Join-Path $Work 'tickets_filtered.csv'), '--device', 'cuda')
    }
    Get-Content $out -TotalCount 3 | ForEach-Object { Info $_ }

    if (-not $SkipTests) {
        Step 'Tests'
        if ($Cpu) { Invoke-Native cargo @testArgs }
        else { Invoke-WithVsEnvironment { Invoke-Native cargo @testArgs } }
    }
} finally {
    Pop-Location
}

Step 'Done'
Info "x64 app:   $x64Exe"
Info "ARM64 app: $arm64Exe (copy it to an ARM64 PC to try it)"
Info "Installer: powershell -ExecutionPolicy Bypass -File $SourceDir\scripts\build-installer.ps1"
Info "Log:       $(Join-Path $Work 'setup.log')"
Stop-Transcript | Out-Null
