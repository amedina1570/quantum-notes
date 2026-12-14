# Readable versions of the notebooks

Each notebook is available as Markdown (renders on GitHub, with figures) and as a LaTeX-typeset PDF. The PDF links open GitHub's viewer; use "Download raw file" for the full-quality PDF.

## Capstone report

**[Quantum Computing Through a Radar Lens](../reports/capstone_report.md)**: results of notebooks 09A–12, written for radar/DSP engineers. [PDF](../reports/capstone_report.pdf) · [LaTeX source](../reports/capstone_report.tex)

## Notebooks

| Notebook | GitHub | PDF | Source |
|---|---|---|---|
| Quantum computing notes | [Markdown](markdown/00_getting_started.md) | [PDF](pdf/00_getting_started.pdf) | [notebook](../00_getting_started.ipynb) |
| 01 · The single qubit | [Markdown](markdown/01_single_qubit.md) | [PDF](pdf/01_single_qubit.pdf) | [notebook](../01_single_qubit.ipynb) |
| 02 · Transpilation: why the chip changes your circuit | [Markdown](markdown/02_transpilation.md) | [PDF](pdf/02_transpilation.pdf) | [notebook](../02_transpilation.ipynb) |
| 03 · Entanglement: Bell states, the Estimator, and the CHSH test | [Markdown](markdown/03_entanglement.md) | [PDF](pdf/03_entanglement.pdf) | [notebook](../03_entanglement.ipynb) |
| 04 · Dynamic circuits: measure mid-circuit, react, teleport | [Markdown](markdown/04_dynamic_circuits.md) | [PDF](pdf/04_dynamic_circuits.pdf) | [notebook](../04_dynamic_circuits.ipynb) |
| 05 · Error correction: the repetition code | [Markdown](markdown/05_error_correction.md) | [PDF](pdf/05_error_correction.pdf) | [notebook](../05_error_correction.ipynb) |
| 06 · Oracle algorithms: Deutsch–Jozsa, Bernstein–Vazirani, Grover | [Markdown](markdown/06_oracle_algorithms.md) | [PDF](pdf/06_oracle_algorithms.pdf) | [notebook](../06_oracle_algorithms.ipynb) |
| 07 · The quantum Fourier transform and phase estimation | [Markdown](markdown/07_qft_phase_estimation.md) | [PDF](pdf/07_qft_phase_estimation.pdf) | [notebook](../07_qft_phase_estimation.ipynb) |
| 08 · Noise and error mitigation | [Markdown](markdown/08_noise_mitigation.md) | [PDF](pdf/08_noise_mitigation.pdf) | [notebook](../08_noise_mitigation.ipynb) |
| 09 · Variational algorithms: VQE and QAOA | [Markdown](markdown/09_variational.md) | [PDF](pdf/09_variational.pdf) | [notebook](../09_variational.ipynb) |
| 09A · Follow-up: why was the hardware VQE energy so far off? | [Markdown](markdown/09A_vqe_followup.md) | [PDF](pdf/09A_vqe_followup.pdf) | [notebook](../09A_vqe_followup.ipynb) |
| 10 · Capstone A: Quantum signal processing, filter design on one qubit | [Markdown](markdown/10_quantum_signal_processing.md) | [PDF](pdf/10_quantum_signal_processing.pdf) | [notebook](../10_quantum_signal_processing.ipynb) |
| 10A · QSP in the real world: where it beats classical DSP, and where it doesn't | [Markdown](markdown/10A_qsp_applications.md) | [PDF](pdf/10A_qsp_applications.pdf) | [notebook](../10A_qsp_applications.ipynb) |
| 11 · Capstone B: Quantum illumination, a qubit model of "quantum radar" | [Markdown](markdown/11_quantum_illumination.md) | [PDF](pdf/11_quantum_illumination.pdf) | [notebook](../11_quantum_illumination.ipynb) |
| 12 · Capstone C: Heisenberg-limited phase estimation, Doppler estimation beyond 1/√N | [Markdown](markdown/12_heisenberg_phase_estimation.md) | [PDF](pdf/12_heisenberg_phase_estimation.pdf) | [notebook](../12_heisenberg_phase_estimation.ipynb) |
| 13 · Buying back dynamic range: error mitigation on the QSP filters | [Markdown](markdown/13_error_mitigation_dynamic_range.md) | [PDF](pdf/13_error_mitigation_dynamic_range.pdf) | [notebook](../13_error_mitigation_dynamic_range.ipynb) |

## Rebuilding

These files are generated: edit the notebooks (or `reports/capstone_report.md`), not the exports.

```powershell
.venv\Scripts\python tools\build_docs.py            # all notebooks: Markdown + PDF (~15 min)
.venv\Scripts\python tools\build_docs.py 10 11      # only notebooks starting with 10 or 11
.venv\Scripts\python tools\build_docs.py --md-only  # Markdown only (fast, no LaTeX needed)
.venv\Scripts\python tools\build_docs.py --report   # capstone report: .tex + .pdf
```

**Requirements:** `setup.ps1 -Docs` (Windows) or `./setup.sh --docs` (macOS/Linux). This installs:
- TinyTeX (user-level) and the LaTeX packages listed in `tools/latex/texlive-packages.txt`;
- pandoc, via `pypandoc_binary` in `requirements.txt`.

The fonts are Cambria/Consolas on Windows and DejaVu elsewhere. `tools/check_setup.py` reports whether the toolchain is found.
