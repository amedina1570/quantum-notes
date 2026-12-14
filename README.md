# quantum-notes

My self-paced notebooks for learning quantum computing with [Qiskit](https://github.com/Qiskit/qiskit).
I build intuition on simulators first, then check one key result per notebook on real IBM Quantum hardware
using the free Open plan.

See [ROADMAP.md](ROADMAP.md) for progress and the plan for each notebook.

## Setup

Tested with Python 3.12 on Windows 11 (3.10–3.13 should work). All package versions are pinned in
`requirements.txt`. Setup is safe to re-run, and it ends with a check that prints OK / WARN / FAIL per item.

**Windows (PowerShell)**

```powershell
git clone https://github.com/amedina1570/quantum-notes.git ; cd quantum-notes
.\setup.ps1            # .venv, pinned packages, "Python (quantum-notes)" Jupyter kernel, IBM credentials
.\setup.ps1 -Docs      # optional: also the PDF toolchain (TinyTeX + LaTeX packages, user-level, no admin)
.\run_jupyter.ps1      # JupyterLab (or open the folder in VS Code and pick the kernel)
```

Options: `-SkipIBM` skips the credentials prompt (simulator-only use). `-Exact` installs the full Windows
snapshot `requirements-lock.txt` instead of the pinned top-level packages.

**macOS / Linux**

```bash
./setup.sh             # same steps; add --docs for the PDF toolchain, --skip-ibm to skip credentials
.venv/bin/python -m jupyterlab
```

**Check an existing setup at any time:** `.venv\Scripts\python tools\check_setup.py` (or `.venv/bin/python` on macOS/Linux).

### IBM Quantum account

- **Simulator cells** (everything before each notebook's "Hardware" section) need no account.
- **Hardware cells** need a free IBM Quantum account. `connect_ibm.py` asks for the API key and stores it in `~/.qiskit/`, never in this repo.
- **Saved jobs:** `hardware_jobs.json` lists the hardware jobs already run, so re-running a cell reloads the result for free. Those jobs belong to the account that ran them.
- **Using your own account:** start with an empty job log (`echo {} > hardware_jobs.json`) and set a cell's `RUN_ON_HARDWARE` switch to `True` to submit your own run. Each job costs a few seconds of the 600 s / 28-day Open-plan budget.
- **Results of the original runs** are recorded in each notebook's session log and in the ROADMAP ledger.

### Readable exports and PDFs

`docs/` holds Markdown (GitHub) and PDF versions of every notebook; `reports/` holds the capstone report.
Rebuild them with `python tools/build_docs.py` (see [docs/README.md](docs/README.md)). The PDFs need the
`-Docs` / `--docs` toolchain. They use Cambria/Consolas on Windows, and DejaVu fonts elsewhere.

## Layout

| File | Purpose |
|------|---------|
| `00_…` to `13_…` notebooks (plus `09A_…`, `10A_…`) | The lessons, in order |
| `docs/` | Readable versions of every notebook: Markdown for GitHub (`docs/markdown/`) and LaTeX PDFs (`docs/pdf/`). See [docs/README.md](docs/README.md) |
| `reports/` | [Capstone report](reports/capstone_report.md) (Markdown, LaTeX source, PDF) |
| `tools/build_docs.py` | Rebuilds `docs/` and the report |
| `tools/check_setup.py` | Checks Python, pinned packages, kernel, simulator, credentials, PDF toolchain |
| `setup.ps1`, `setup.sh`, `tools/setup_docs.*` | One-time setup (Windows; macOS/Linux; PDF toolchain) |
| `requirements.txt`, `requirements-lock.txt` | Pinned packages; full Windows snapshot |
| `qnotes.py` | Shared helpers: QPU budget check, cached hardware submissions |
| `hardware_jobs.json` | Log of hardware job IDs, so re-running a cell reloads results instead of using QPU time |
| `connect_ibm.py` | One-time IBM Quantum credential setup |
| `LICENSE` | MIT license |

## License

MIT; see [LICENSE](LICENSE). The hardware job IDs in `hardware_jobs.json` only load with the IBM account that ran them; to reproduce a hardware result with your own account, follow the note printed by the hardware cell.
