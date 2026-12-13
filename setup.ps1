# One-time setup: creates this project's .venv (if missing), installs packages, registers the
# "Python (quantum-notes)" Jupyter kernel, and saves IBM credentials to ~/.qiskit/.
# Run from PowerShell:  cd quantum-notes ; .\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3.12 -m venv .venv } else { python -m venv .venv }
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
& $py -m ipykernel install --user --name quantum-notes --display-name "Python (quantum-notes)"

Write-Host "`nPackages installed. Now saving your IBM Quantum credentials..." -ForegroundColor Cyan
& $py connect_ibm.py
Write-Host "`nDone. Start Jupyter with:  .\run_jupyter.ps1" -ForegroundColor Green
