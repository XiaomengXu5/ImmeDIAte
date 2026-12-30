# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.
# Native Windows PowerShell bootstrap (for CMD / PowerShell / Anaconda PowerShell Prompt)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== [1/5] GPU Environment Audit ===" -ForegroundColor Cyan
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
}

Write-Host "=== [2/5] Locating Python (>=3.10) & Installing Dependencies ===" -ForegroundColor Cyan
$PythonExe = $null
$Candidates = @()
if ($env:CONDA_PREFIX) {
    $Candidates += (Join-Path $env:CONDA_PREFIX "python.exe")
}
if (Test-Path "W:\rtdia_env\python.exe") {
    $Candidates += "W:\rtdia_env\python.exe"
}
$Candidates += @("python", "py")

foreach ($cand in $Candidates) {
    if ((Test-Path $cand) -or (Get-Command $cand -ErrorAction SilentlyContinue)) {
        try {
            $ver = & $cand -c "import sys; assert sys.version_info >= (3,10); print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver) {
                $PythonExe = $cand
                Write-Host "Using Python: $ver"
                break
            }
        } catch {}
    }
}
if (-not $PythonExe) {
    throw "Python >= 3.10 not found in PATH. Please create W:\rtdia_env or activate your conda environment first."
}

& $PythonExe -m pip install numpy polars pyarrow -i https://pypi.tuna.tsinghua.edu.cn/simple
& $PythonExe -m pip install --no-build-isolation --no-deps -e "$RepoRoot\engine"

Write-Host "=== [3/5] Checking .NET 8 SDK ===" -ForegroundColor Cyan
$hasNet8 = $false
if (Get-Command dotnet -ErrorAction SilentlyContinue) {
    $sdks = & dotnet --list-sdks 2>$null
    if ($sdks -match "^8\.") { $hasNet8 = $true }
}
if (-not $hasNet8) {
    Write-Host "Installing Microsoft .NET 8 SDK via winget..."
    winget install --id Microsoft.DotNet.SDK.8 -e --accept-package-agreements --accept-source-agreements
    $env:Path = "C:\Program Files\dotnet;" + $env:Path
}
dotnet --version

Write-Host "=== [4/5] Fetching Official Thermo RawFileReader (.NET 8) NuGet Packages & Building raw2csr ===" -ForegroundColor Cyan
$NupkgDir = Join-Path $RepoRoot "decoder\local_nupkgs"
New-Item -ItemType Directory -Force -Path $NupkgDir | Out-Null
if (-not (Get-ChildItem -Path $NupkgDir -Filter "*.nupkg" -ErrorAction SilentlyContinue)) {
    $TmpDir = Join-Path $env:TEMP ("thermo_raw_" + [guid]::NewGuid().ToString("N"))
    git clone --depth 1 https://github.com/thermofisherlsms/RawFileReader.git $TmpDir
    $net8Pkgs = Get-ChildItem -Path $TmpDir -Recurse -Filter "*.nupkg" | Where-Object { $_.FullName -match "Net8" }
    if (-not $net8Pkgs) {
        $net8Pkgs = Get-ChildItem -Path $TmpDir -Recurse -Filter "*.nupkg" | Where-Object { $_.FullName -notmatch "Net47" }
    }
    foreach ($pkg in $net8Pkgs) {
        Copy-Item $pkg.FullName -Destination $NupkgDir -Force
    }
    Remove-Item -Recurse -Force $TmpDir
}
dotnet build "$RepoRoot\decoder\Raw2Csr.csproj" -c Release --nologo

Write-Host "=== [5/5] Running Protocol & Narrow-Peak Golden Reference Self-Tests ===" -ForegroundColor Cyan
$env:PYTHONPATH = "$RepoRoot\engine;$RepoRoot"
& $PythonExe -m unittest discover -s "$RepoRoot\tests" -v

Write-Host "=== Windows Bootstrap Complete! ===" -ForegroundColor Green
