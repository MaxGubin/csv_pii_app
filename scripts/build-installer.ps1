<#
.SYNOPSIS
  Builds the offline Windows installer of CSV PII Filter (x64 + ARM64 in one setup.exe).

.DESCRIPTION
  Run it on an x64 Windows machine prepared with setup-windows.ps1 (Rust with the ARM64 target,
  Visual Studio Build Tools with the ARM64 compiler, CUDA Toolkit, Inno Setup). No administrator
  rights needed. It:
    1. builds the ARM64 program (CPU) and the x64 program (CPU + NVIDIA CUDA), both without the
       download code: the installed program never uses the network;
    2. collects the programs, the model, the CUDA DLLs, the example files and the licenses in
       dist\stage;
    3. checks the x64 program on an example file with the staged model;
    4. compiles installer\csv_pii.iss with Inno Setup into dist\csv_pii-VERSION-setup.exe.

.PARAMETER ModelDir
  Folder with the model (config.json, encoder_config\config.json, tokenizer.json,
  model.safetensors). Default: $env:CSV_PII_MODEL_DIR, else the Hugging Face cache (where
  setup-windows.ps1 downloaded it).
.PARAMETER NoCuda
  Build the x64 program without CUDA (smaller installer, CPU only everywhere).
.PARAMETER NoArm64
  Leave out the ARM64 program (ARM64 Windows 11 then runs the x64 program emulated).
.PARAMETER ComputeCap
  Lowest NVIDIA GPU generation to support, as CUDA_COMPUTE_CAP. Default 61 (Pascal, GTX 10xx);
  newer GPUs run the same code.
.PARAMETER Split
  Split the installer into setup.exe and .bin files (for media with a file size limit).
#>
[CmdletBinding()]
param(
    [string]$ModelDir,
    [switch]$NoCuda,
    [switch]$NoArm64,
    [string]$ComputeCap = '61',
    [switch]$Split
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Dist = Join-Path $Root 'dist'
$Stage = Join-Path $Dist 'stage'
$ModelRepo = 'fastino/gliner2-privacy-filter-PII-multi'

function Step([string]$Message) { Write-Host ''; Write-Host "==> $Message" -ForegroundColor Cyan }
function Info([string]$Message) { Write-Host "    $Message" }

function Invoke-Native([string]$Exe) {
    & $Exe @args
    if ($LASTEXITCODE -ne 0) { throw "'$Exe $args' failed with exit code $LASTEXITCODE" }
}

# Runs $Block with the 64-bit MSVC environment loaded (nvcc needs cl.exe), then restores the
# environment, so the ARM64 build never sees the x64 INCLUDE/LIB.
function Invoke-WithVsEnvironment([scriptblock]$Block) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw 'Visual Studio Build Tools with C++ not found: run setup-windows.ps1 first.' }
    $bat = Join-Path ($vs | Select-Object -First 1).Trim() 'VC\Auxiliary\Build\vcvars64.bat'
    $saved = @{}
    Get-ChildItem env: | ForEach-Object { $saved[$_.Name] = $_.Value }
    $cmd = Join-Path $env:TEMP 'csv_pii_vsenv.cmd'
    Set-Content -Path $cmd -Value "@call `"$bat`" >nul`r`n@set" -Encoding ASCII
    & cmd.exe /d /c $cmd | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
    }
    try { & $Block }
    finally {
        Get-ChildItem env: | Where-Object { -not $saved.ContainsKey($_.Name) } |
            ForEach-Object { [Environment]::SetEnvironmentVariable($_.Name, $null, 'Process') }
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') }
    }
}

function Test-ModelDir([string]$Dir) {
    if (-not $Dir) { return $false }
    foreach ($f in 'config.json', 'encoder_config\config.json', 'tokenizer.json', 'model.safetensors') {
        if (-not (Test-Path (Join-Path $Dir $f) -PathType Leaf)) { return $false }
    }
    return $true
}

function Find-ModelDir {
    if ($ModelDir) {
        if (Test-ModelDir $ModelDir) { return $ModelDir }
        throw "-ModelDir $ModelDir does not contain the model files."
    }
    if (Test-ModelDir $env:CSV_PII_MODEL_DIR) { return $env:CSV_PII_MODEL_DIR }
    $hub = if ($env:HF_HUB_CACHE) { $env:HF_HUB_CACHE }
           elseif ($env:HF_HOME) { Join-Path $env:HF_HOME 'hub' }
           else { Join-Path $env:USERPROFILE '.cache\huggingface\hub' }
    $repo = Join-Path $hub ('models--' + $ModelRepo.Replace('/', '--'))
    $snapshots = Join-Path $repo 'snapshots'
    $candidates = @()
    $ref = Join-Path $repo 'refs\main'
    if (Test-Path $ref) { $candidates += Join-Path $snapshots (Get-Content $ref -Raw).Trim() }
    if (Test-Path $snapshots) { $candidates += Get-ChildItem $snapshots -Directory | ForEach-Object { $_.FullName } }
    foreach ($c in $candidates) { if (Test-ModelDir $c) { return $c } }
    throw "Model not found. Pass -ModelDir, or run the app once with internet access to download it to $hub."
}

# --- Checks -------------------------------------------------------------------------------

Step 'Checking tools'
$iscc = @("$env:ProgramFiles\Inno Setup 7\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 7\ISCC.exe",
          "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw 'Inno Setup not found: run setup-windows.ps1 first.' }
Info "Inno Setup: $iscc"
Invoke-Native cargo --version
if (-not $NoCuda) {
    if (-not $env:CUDA_PATH) { $env:CUDA_PATH = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine') }
    if (-not $env:CUDA_PATH -or -not (Test-Path (Join-Path $env:CUDA_PATH 'bin\nvcc.exe'))) {
        throw 'CUDA Toolkit not found (CUDA_PATH): run setup-windows.ps1 first, or use -NoCuda.'
    }
    Info "CUDA: $env:CUDA_PATH"
    $env:Path = "$env:CUDA_PATH\bin;$env:Path"
}
$model = Find-ModelDir
Info "Model: $model"
$version = (Select-String -Path (Join-Path $Root 'Cargo.toml') -Pattern '^version\s*=\s*"([^"]+)"' |
            Select-Object -First 1).Matches[0].Groups[1].Value
Info "Version: $version"

# --- Build --------------------------------------------------------------------------------

Push-Location $Root
try {
    if (-not $NoArm64) {
        Step 'Building the ARM64 program'
        Invoke-Native rustup target add aarch64-pc-windows-msvc
        Invoke-Native cargo build --release --no-default-features --target aarch64-pc-windows-msvc --target-dir target-win
    }
    $x64Target = 'x86_64-pc-windows-msvc'
    if ($NoCuda) {
        Step 'Building the x64 program (CPU)'
        Invoke-Native cargo build --release --no-default-features --target $x64Target --target-dir target-win
    } else {
        Step "Building the x64 program (CPU + CUDA, GPUs from compute capability $ComputeCap)"
        $env:CUDA_COMPUTE_CAP = $ComputeCap
        $env:NVCC_APPEND_FLAGS = '-allow-unsupported-compiler'
        Invoke-WithVsEnvironment {
            Invoke-Native cargo build --release --no-default-features --features cuda --target $x64Target --target-dir target-win
        }
    }
} finally {
    Pop-Location
}

# --- Stage --------------------------------------------------------------------------------

Step "Collecting files in $Stage"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
foreach ($d in 'x64', 'arm64', 'cuda', 'model', 'examples', 'licenses') {
    New-Item -ItemType Directory -Force -Path (Join-Path $Stage $d) | Out-Null
}
Copy-Item (Join-Path $Root "target-win\$x64Target\release\csv_pii.exe") (Join-Path $Stage 'x64')
if (-not $NoArm64) {
    Copy-Item (Join-Path $Root 'target-win\aarch64-pc-windows-msvc\release\csv_pii.exe') (Join-Path $Stage 'arm64')
}
if (-not $NoCuda) {
    $bin = Join-Path $env:CUDA_PATH 'bin'
    foreach ($pattern in 'cudart64_*.dll', 'cublas64_*.dll', 'cublasLt64_*.dll', 'curand64_*.dll') {
        $files = @(Get-ChildItem -Path $bin -Filter $pattern)
        if ($files.Count -eq 0) { throw "$pattern not found in $bin" }
        $files | Copy-Item -Destination (Join-Path $Stage 'cuda')
    }
    $eula = Join-Path $env:CUDA_PATH 'EULA.txt'
    if (Test-Path $eula) { Copy-Item $eula (Join-Path $Stage 'licenses\CUDA-EULA.txt') }
}
foreach ($f in 'config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors') {
    $src = Join-Path $model $f
    if (Test-Path $src) { Copy-Item $src (Join-Path $Stage 'model') }
}
New-Item -ItemType Directory -Force -Path (Join-Path $Stage 'model\encoder_config') | Out-Null
Copy-Item (Join-Path $model 'encoder_config\config.json') (Join-Path $Stage 'model\encoder_config')
Copy-Item (Join-Path $Root 'examples\*.csv') (Join-Path $Stage 'examples')
Copy-Item (Join-Path $Root 'installer\licenses\*') (Join-Path $Stage 'licenses')
# Names and licenses of all Rust libraries in the x64 program (full texts: consider cargo-about).
Push-Location $Root
try {
    $features = if ($NoCuda) { @() } else { @('--features', 'cuda') }
    $crates = & cargo tree --no-default-features @features --target $x64Target -e normal --prefix none --format '{p}  {l}'
    if ($LASTEXITCODE -ne 0) { throw 'cargo tree failed' }
    $crates | Where-Object { $_ -notmatch '\(\*\)$' } | Sort-Object -Unique |
        Set-Content -Path (Join-Path $Stage 'licenses\third-party-crates.txt') -Encoding UTF8
} finally {
    Pop-Location
}

# --- Check --------------------------------------------------------------------------------

Step 'Checking the x64 program with the staged model'
$exe = Join-Path $Stage 'x64\csv_pii.exe'
$out = Join-Path $Dist 'check_customers.csv'
# The program is a GUI program: Start-Process -Wait waits for it; its output still shows here.
$p = Start-Process -FilePath $exe -Wait -PassThru -NoNewWindow -WorkingDirectory $Root -ArgumentList @(
    'examples\customers.csv', '--export', "`"$out`"", '--model-dir', "`"$(Join-Path $Stage 'model')`"")
if ($p.ExitCode -ne 0) { throw "The x64 program failed on the example file (exit code $($p.ExitCode))." }
Get-Content $out -TotalCount 2 | ForEach-Object { Info $_ }

# --- Installer ----------------------------------------------------------------------------

Step 'Compiling the installer (compressing ~2 GB takes a few minutes)'
$defines = @("/DAppVersion=$version", "/DStageDir=$Stage", "/DOutputDir=$Dist")
if (-not $NoArm64) { $defines += '/DHaveArm64' }
if (-not $NoCuda) { $defines += '/DHaveCuda' }
if ($Split) { $defines += '/DSplit' }
Invoke-Native $iscc @defines (Join-Path $Root 'installer\csv_pii.iss')

$setup = Join-Path $Dist "csv_pii-$version-setup.exe"
Step 'Done'
Get-ChildItem $Dist -Filter "csv_pii-$version-setup*" | ForEach-Object {
    Info ('{0}  {1:N0} MB' -f $_.FullName, ($_.Length / 1MB))
}
Info "Silent install: $(Split-Path -Leaf $setup) /VERYSILENT /SUPPRESSMSGBOXES [/ALLUSERS] [/COMPONENTS=app]"
