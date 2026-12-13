# One-time setup on Windows (PowerShell). Safe to re-run.
#   .\setup.ps1                 # .venv + packages + Jupyter kernel + IBM credentials (asked once)
#   .\setup.ps1 -Docs           # also install the PDF toolchain (TinyTeX + LaTeX packages)
#   .\setup.ps1 -SkipIBM        # don't ask for IBM credentials (simulator-only use, or CI)
#   .\setup.ps1 -Exact          # install the exact Windows snapshot (requirements-lock.txt)
#   .\setup.ps1 -KernelName x   # register the Jupyter kernel under another name (default quantum-notes)
param([switch]$Docs, [switch]$SkipIBM, [switch]$Exact, [string]$KernelName = "quantum-notes")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Python 3.12 virtual environment (3.10-3.13 work; 3.12 is what the project was tested with)
if (-not (Test-Path .venv)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { Write-Warning "Python 3.12 not found via 'py'; using the default py version."; py -3 -m venv .venv }
    } else { python -m venv .venv }
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $py -c "import sys; v=sys.version_info; print(f'Python {v.major}.{v.minor}.{v.micro}'); sys.exit(0 if (3,10)<=v[:2]<=(3,13) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10-3.13 is required (3.12 recommended). Delete .venv and install Python 3.12." }

# 2. Packages
& $py -m pip install --upgrade pip
$req = if ($Exact) { "requirements-lock.txt" } else { "requirements.txt" }
& $py -m pip install -r $req
if ($LASTEXITCODE -ne 0) { throw "pip install failed." }

# 3. Jupyter kernel used by every notebook (kernelspec name: quantum-notes)
& $py -m ipykernel install --user --name $KernelName --display-name "Python ($KernelName)"

# 4. IBM Quantum credentials (only needed for the hardware cells; stored in ~/.qiskit, never in this repo)
$cred = Join-Path $HOME ".qiskit\qiskit-ibm.json"
if ($SkipIBM) {
    Write-Host "Skipping IBM credentials (-SkipIBM). Simulator cells work; hardware cells need: .venv\Scripts\python connect_ibm.py" -ForegroundColor Yellow
} elseif (Test-Path $cred) {
    Write-Host "IBM credentials already saved in $cred (re-run connect_ibm.py to change them)." -ForegroundColor Cyan
} else {
    Write-Host "`nSaving your IBM Quantum credentials..." -ForegroundColor Cyan
    & $py connect_ibm.py
}

# 5. Optional: PDF toolchain
if ($Docs) { & (Join-Path $PSScriptRoot "tools\setup_docs.ps1") }

# 6. Check
& $py tools\check_setup.py --kernel $KernelName
Write-Host "`nDone. Start Jupyter with:  .\run_jupyter.ps1   (or open the folder in VS Code and pick the 'Python ($KernelName)' kernel)" -ForegroundColor Green
