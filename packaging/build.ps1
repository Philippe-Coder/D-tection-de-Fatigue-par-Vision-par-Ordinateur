<#
.SYNOPSIS
    Construit l'installateur Windows de Fatigue Guard.

.DESCRIPTION
    1. Images (icône, assistant) dessinées à partir du logo de l'application
    2. Version autonome avec PyInstaller          -> dist\FatigueGuard\
    3. Autotest de la version construite (sans caméra)
    4. Installateur avec Inno Setup               -> dist\FatigueGuard-Setup-<version>.exe

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\build.ps1
    powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SkipPyInstaller
#>
[CmdletBinding()]
param(
    [string]$Python = "",
    [switch]$SkipPyInstaller
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Fail($text) { Write-Host "ERREUR : $text" -ForegroundColor Red; exit 1 }
function Check($what) { if ($LASTEXITCODE -ne 0) { Fail "$what (code $LASTEXITCODE)" } }

if (-not $Python) {
    $Python = Join-Path $Root ".venv\Scripts\python.exe"
}
if (-not (Test-Path $Python)) { Fail "Python introuvable : $Python (créez le venv, voir README)" }

$Version = (Select-String -Path "fatigue_guard\__init__.py" -Pattern '__version__\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
Write-Host "Fatigue Guard $Version" -ForegroundColor White

$Iscc = @(
    (Join-Path $Root ".tools\InnoSetup\ISCC.exe"),
    "${env:ProgramFiles}\Inno Setup 7\ISCC.exe",
    "${env:LOCALAPPDATA}\Programs\Inno Setup 7\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:LOCALAPPDATA}\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) {
    Fail "Inno Setup introuvable. Installez-le (https://jrsoftware.org/isinfo.php) ou en portable dans .tools\InnoSetup"
}

Step "Images de l'installateur"
& $Python packaging\make_assets.py
Check "génération des images"

if (-not $SkipPyInstaller) {
    Step "Version autonome (PyInstaller)"
    & $Python -m PyInstaller packaging\fatigue_guard.spec --noconfirm --clean `
        --distpath dist --workpath build\pyinstaller
    Check "PyInstaller"
}

Step "Autotest de la version construite"
& "dist\FatigueGuard\fatigue-guard.exe" selftest
Check "autotest"

Step "Installateur (Inno Setup)"
& $Iscc "/DAppVersion=$Version" /Qp packaging\installer.iss
Check "Inno Setup"

$Setup = Get-Item "dist\FatigueGuard-Setup-$Version.exe"
$Hash = (Get-FileHash $Setup.FullName -Algorithm SHA256).Hash
Set-Content -Path "$($Setup.FullName).sha256" -Value "$Hash  $($Setup.Name)" -Encoding ascii
Write-Host ("`nInstallateur prêt : {0} ({1:N0} Mo)" -f $Setup.FullName, ($Setup.Length / 1MB)) -ForegroundColor Green
Write-Host "SHA-256 : $Hash"
