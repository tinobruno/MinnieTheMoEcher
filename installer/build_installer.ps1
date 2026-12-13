# -----------------------------------------------------------------------------
#  build_installer.ps1 - Build Lightweight Moecher Windows Online Installer
# -----------------------------------------------------------------------------

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Building Lightweight Moecher Windows Installer" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

# 1. Locate Inno Setup Compiler (ISCC.exe)
$IsccPaths = @(
    "$PSScriptRoot\inno6\ISCC.exe",
    "F:\dev\innosetup\app\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
)

$IsccExe = $IsccPaths | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $IsccExe) {
    Write-Error "ISCC.exe not found! Please ensure Inno Setup is installed."
}

Write-Host "Found Inno Setup Compiler: $IsccExe" -ForegroundColor Green

# Stage latest MinnieTheMoEcher.exe & moecher.exe into build\Release\ (prefers fresh build\ binaries even if root moecher.exe is locked)
New-Item -ItemType Directory -Path "build\Release" -Force | Out-Null
if (Test-Path "build\MinnieTheMoEcher.exe") {
    Copy-Item "build\MinnieTheMoEcher.exe" "build\Release\MinnieTheMoEcher.exe" -Force
    try { Copy-Item "build\MinnieTheMoEcher.exe" "MinnieTheMoEcher.exe" -Force -ErrorAction Stop } catch {}
} elseif (Test-Path "MinnieTheMoEcher.exe") {
    Copy-Item "MinnieTheMoEcher.exe" "build\Release\MinnieTheMoEcher.exe" -Force
}
if (Test-Path "build\moecher.exe") {
    Copy-Item "build\moecher.exe" "build\Release\moecher.exe" -Force
    try { Copy-Item "build\moecher.exe" "moecher.exe" -Force -ErrorAction Stop } catch {
        Write-Host "Note: root moecher.exe is currently in use; packaging fresh build\moecher.exe via build\Release\moecher.exe" -ForegroundColor Yellow
    }
} elseif (Test-Path "moecher.exe") {
    Copy-Item "moecher.exe" "build\Release\moecher.exe" -Force
}

# Stage CUDA cuBLAS redistributable DLLs dynamically across CUDA 12.x (bin\) and CUDA 13.x (bin\x64\)
$CudaRedistDir = "build\cuda_redist"
New-Item -ItemType Directory -Path $CudaRedistDir -Force | Out-Null
Remove-Item "$CudaRedistDir\*.dll" -Force -ErrorAction SilentlyContinue
$CudaSearchDirs = @()
if ($env:CUDA_PATH) {
    $CudaSearchDirs += "$env:CUDA_PATH\bin\x64"
    $CudaSearchDirs += "$env:CUDA_PATH\bin"
}
$InstalledToolkits = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -Filter "v*" -ErrorAction SilentlyContinue | Sort-Object Name -Descending
foreach ($tk in $InstalledToolkits) {
    $CudaSearchDirs += "$($tk.FullName)\bin\x64"
    $CudaSearchDirs += "$($tk.FullName)\bin"
}
foreach ($cdir in $CudaSearchDirs) {
    if (Test-Path $cdir) {
        $dlls = Get-ChildItem -Path $cdir -Filter "cublas*64_*.dll" -ErrorAction SilentlyContinue
        if ($dlls -and $dlls.Count -ge 2) {
            foreach ($d in $dlls) {
                Copy-Item $d.FullName "$CudaRedistDir\$($d.Name)" -Force
            }
            Write-Host "Staged cuBLAS DLLs from: $cdir ($($dlls.Name -join ', '))" -ForegroundColor Green
            break
        }
    }
}

# 2. Verify all prerequisite files
$RequiredFiles = @(
    "build\Release\MinnieTheMoEcher.exe",
    "build\Release\moecher.exe",
    "installer\Moecher_Setup.iss",
    "installer\start_qwen4_16g_server.bat",
    "installer\start_qwen4_q4_server.bat",
    "installer\start_qwen_13g_server.bat",
    "installer\start_qwen_server.bat",
    "installer\start_nemotron_server.bat",
    "installer\start_deepseek_server.bat",
    "installer\test_qwen.bat",
    "installer\download_model.ps1",
    "graphics\moecher.ico",
    "graphics\installer_wizard.bmp",
    "graphics\installer_small.bmp",
    "web\index.html"
)

foreach ($file in $RequiredFiles) {
    if (-not (Test-Path $file)) {
        Write-Error "Missing required source file: $file"
    }
}

# 3. Clean and prepare dist output directory
$RepoRoot = Resolve-Path "$PSScriptRoot\.."
$DistDir = "$RepoRoot\dist"
if (Test-Path $DistDir) {
    Remove-Item -Path "$DistDir\*" -Recurse -Force -ErrorAction SilentlyContinue
} else {
    New-Item -ItemType Directory -Path $DistDir | Out-Null
}

# 4. Compile Inno Setup package
Write-Host "Compiling Inno Setup package..." -ForegroundColor Cyan
$IssScript = "$PSScriptRoot\Moecher_Setup.iss"

& $IsccExe $IssScript

if ($LASTEXITCODE -ne 0) {
    Write-Error "Installer compilation failed with exit code $LASTEXITCODE"
}

$setupExe = "$DistDir\Moecher-Setup.exe"
if (Test-Path $setupExe) {
    $setupItem = Get-Item $setupExe
    $setupMB = [math]::Round($setupItem.Length / 1MB, 2)
    Copy-Item $setupExe "F:\moecher\Moecher-Setup.exe" -Force -ErrorAction SilentlyContinue
    if (Test-Path "Y:\Moecher") {
        Copy-Item $setupExe "Y:\Moecher\Moecher-Setup.exe" -Force -ErrorAction SilentlyContinue
    }
    Write-Host "================================================================" -ForegroundColor Green
    Write-Host "  Moecher Installer Created Successfully!" -ForegroundColor Green
    Write-Host "  Installer Path: $setupExe ($setupMB MB)" -ForegroundColor Green
    Write-Host "  Mirrored to: F:\moecher\Moecher-Setup.exe and Y:\Moecher\Moecher-Setup.exe" -ForegroundColor Green
    Write-Host "================================================================" -ForegroundColor Green
}
