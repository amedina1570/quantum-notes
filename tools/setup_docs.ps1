# Install the PDF toolchain on Windows: TinyTeX (user-level, %APPDATA%\TinyTeX, no admin) + LaTeX packages.
# Pandoc comes from the pypandoc_binary package in requirements.txt.
$ErrorActionPreference = "Stop"
$tt = Join-Path $env:APPDATA "TinyTeX\bin\windows"
if (-not (Test-Path (Join-Path $tt "lualatex.exe"))) {
    Write-Host "Installing TinyTeX (official installer from https://yihui.org/tinytex/)..." -ForegroundColor Cyan
    $ps1 = Join-Path $env:TEMP "install-bin-windows.ps1"
    Invoke-WebRequest "https://tinytex.yihui.org/install-bin-windows.ps1" -OutFile $ps1
    powershell -ExecutionPolicy Bypass -File $ps1
    Remove-Item $ps1 -ErrorAction SilentlyContinue
} else { Write-Host "TinyTeX already installed in $tt" -ForegroundColor Cyan }
$pkgs = (Get-Content (Join-Path $PSScriptRoot "latex\texlive-packages.txt") | Where-Object { $_ -notmatch '^\s*#' }) -join " " -split '\s+' | Where-Object { $_ }
& (Join-Path $tt "tlmgr.bat") install @pkgs
Write-Host "PDF toolchain ready (open a new terminal so PATH includes TinyTeX)." -ForegroundColor Green
