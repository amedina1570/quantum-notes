# quantum-notes

My self-paced notebooks for learning quantum computing with [Qiskit](https://github.com/Qiskit/qiskit).
I build intuition on simulators first, then check one key result per notebook on real IBM Quantum hardware
using the free Open plan.

See [ROADMAP.md](ROADMAP.md) for progress and the plan for each notebook.

## Setup (Windows / PowerShell)

```powershell
.\setup.ps1        # creates .venv, installs requirements, registers the "Python (quantum-notes)" kernel,
                   # and saves your IBM Quantum API key to ~/.qiskit/ (never to this folder)
.\run_jupyter.ps1  # opens JupyterLab
```

## Layout

| File | Purpose |
|------|---------|
| `00_…` to `12_…` notebooks (plus `09A_…`) | The lessons, in order |
| `docs/` | Readable versions of every notebook: Markdown for GitHub (`docs/markdown/`) and LaTeX PDFs (`docs/pdf/`). See [docs/README.md](docs/README.md) |
| `reports/` | [Capstone report](reports/capstone_report.md) (Markdown, LaTeX source, PDF) |
| `tools/build_docs.py` | Rebuilds `docs/` and the report |
| `qnotes.py` | Shared helpers: QPU budget check, cached hardware submissions |
| `hardware_jobs.json` | Log of hardware job IDs, so re-running a cell reloads results instead of using QPU time |
| `connect_ibm.py` | One-time IBM Quantum credential setup |
