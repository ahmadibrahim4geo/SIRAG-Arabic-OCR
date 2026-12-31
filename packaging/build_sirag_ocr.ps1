# Build script for SIRAG Arabic OCR v3.0.0 Installable Windows Setup (PyInstaller --onedir + Inno Setup 6)
param(
    [switch]$SignLocal
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Version = (Get-Content (Join-Path $Root "VERSION") -Raw).Trim()
$Py = Join-Path $Root ".venv-build\Scripts\python.exe"

if (-not (Test-Path $Py)) {
    Write-Host "Creating Python 3.12 build environment..." -ForegroundColor Cyan
    uv venv --python 3.12 (Join-Path $Root ".venv-build")
    uv pip install --python $Py -e "$Root[test]" PySide6-Essentials pyinstaller
}

function Find-ISCC {
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    throw "Inno Setup 6 (ISCC.exe) not found. Install via: winget install --id JRSoftware.InnoSetup --scope user"
}

Write-Host "1/4 Generating SIRAG Arabic OCR v$Version icon, Arabic splash screen, and Inno Setup wizard banners..." -ForegroundColor Cyan
& $Py (Join-Path $Root "packaging\generate_assets.py")

Write-Host "2/4 Building SIRAG Arabic OCR v$Version application bundle (--onedir, all 8 ONNX models embedded)..." -ForegroundColor Cyan
& $Py -m PyInstaller --noconfirm --clean `
    --distpath (Join-Path $Root "dist") `
    --workpath (Join-Path $Root ".pyinstaller_work") `
    (Join-Path $Root "packaging\sirag_ocr.spec")

$AppExe = Join-Path $Root "dist\SIRAG-Arabic-OCR\SIRAG-Arabic-OCR.exe"
if (-not (Test-Path $AppExe)) {
    throw "PyInstaller build failed: $AppExe not found."
}

if ($SignLocal) {
    Write-Host "Signing application EXE with local Authenticode certificate (CN=Ahmad Ibrahim)..." -ForegroundColor Yellow
    $cert = Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert | Where-Object { $_.Subject -eq "CN=Ahmad Ibrahim" } | Select-Object -First 1
    if (-not $cert) {
        $cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject "CN=Ahmad Ibrahim" -FriendlyName "Ahmad Ibrahim (SIRAG Local Signing)" -CertStoreLocation Cert:\CurrentUser\My -NotAfter (Get-Date).AddYears(5)
    }
    Set-AuthenticodeSignature -FilePath $AppExe -Certificate $cert -HashAlgorithm SHA256 | Out-Null
}

Write-Host "3/4 Compiling installable & auto-upgrading Windows Setup via Inno Setup 6..." -ForegroundColor Cyan
$ISCC = Find-ISCC
& $ISCC (Join-Path $Root "packaging\sirag_ocr_installer.iss")

$SetupExe = Join-Path $Root "SIRAG_Arabic_OCR_Installer\SIRAG-Arabic-OCR-Setup-$Version.exe"
if (-not (Test-Path $SetupExe)) {
    throw "Inno Setup compilation failed: $SetupExe not found."
}

if ($SignLocal) {
    Write-Host "Signing Setup EXE with local Authenticode certificate (CN=Ahmad Ibrahim)..." -ForegroundColor Yellow
    $cert = Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert | Where-Object { $_.Subject -eq "CN=Ahmad Ibrahim" } | Select-Object -First 1
    if ($cert) {
        Set-AuthenticodeSignature -FilePath $SetupExe -Certificate $cert -HashAlgorithm SHA256 | Out-Null
    }
}

$Hash = (Get-FileHash $SetupExe -Algorithm SHA256).Hash.ToLowerInvariant()
$ShaFile = Join-Path $Root "SIRAG_Arabic_OCR_Installer\SHA256SUMS.txt"
"$Hash  $(Split-Path -Leaf $SetupExe)" | Set-Content -Path $ShaFile -Encoding ascii

Write-Host "4/4 Cleaning temporary PyInstaller work files..." -ForegroundColor Cyan
Remove-Item -Recurse -Force (Join-Path $Root ".pyinstaller_work") -ErrorAction SilentlyContinue

Write-Host "DONE! Installable Windows Setup ready at: $SetupExe" -ForegroundColor Green
Write-Host "SHA256: $Hash" -ForegroundColor Green
Get-Item $SetupExe | Select-Object FullName, @{N='SizeMB';E={[math]::Round($_.Length/1MB,2)}}, LastWriteTime
