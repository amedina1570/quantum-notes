# quantum-notes roadmap

A self-paced path through quantum computing with Qiskit: build intuition on simulators, then confirm one key
result per notebook on real IBM hardware with the free **Open plan** (600 s of QPU time per 28-day period).

## Status

| #  | Notebook | Topic | Status | Hardware job (label) | Est. QPU |
|----|----------|-------|--------|----------------------|----------|
| 00 | `00_getting_started.ipynb` | Setup, Bell state, first hardware run | ✅ done | `bell-1024` ✅ ran (ibm_fez) | ~2 s |
| 01 | `01_single_qubit.ipynb` | States, gates, Bloch sphere, measurement, shots, parameter sweeps | ✅ written | `01-ry-sweep` | ~5–10 s |
| 02 | `02_transpilation.ipynb` | Native gates, layout and routing, optimization levels, designing for the chip | ✅ written | `02-ghz-transpile` | ~5 s |
| 03 | `03_entanglement.ipynb` | Bell states, GHZ, **Estimator** and observables, CHSH inequality | ⬜ next | `03-chsh` | ~5–10 s |
| 04 | `04_dynamic_circuits.ipynb` | Mid-circuit measurement, `if_else`, teleportation, superdense coding | ⬜ | `04-teleport` | ~5 s |
| 05 | `05_oracle_algorithms.ipynb` | Deutsch–Jozsa, Bernstein–Vazirani, Grover search | ⬜ | `05-grover` | ~5 s |
| 06 | `06_qft_phase_estimation.ipynb` | Quantum Fourier transform, phase estimation (Shor's building block) | ⬜ | `06-qpe` | ~5 s |
| 07 | `07_noise_mitigation.ipynb` | Readout error, T1/T2, twirling, ZNE, `resilience_level` costs | ⬜ | `07-mitigation` | ~20–60 s ⚠️ |
| 08 | `08_variational.ipynb` | VQE (H₂), QAOA (MaxCut): optimize on the simulator, check on hardware | ⬜ | `08-vqe-final` | ~10–20 s |
| 09 | `09_capstone.ipynb` | Your choice: a larger-scale experiment (e.g. 20–50-qubit GHZ, Ising dynamics) | ⬜ | `09-…` | budget left |

Update this table when you finish a notebook or run a hardware job.

## Plan for each notebook

**03 · Entanglement.** The four Bell states and how to tell them apart. GHZ states on a chain of qubits
(from 02). Introduce the **Estimator** primitive: measuring expectation values ⟨ZZ⟩, ⟨XX⟩ with `SparsePauliOp`.
The CHSH game: sweep the measurement angle and show S > 2 (no classical explanation can do that), first on
FakeFez, then in one Estimator job on hardware.

**04 · Dynamic circuits.** ibm_fez supports `if_else`, mid-circuit `measure` and `reset` (see 02's native operation list).
Quantum teleportation with real classical feed-forward, and superdense coding. How a mid-circuit measurement
affects timing and errors.

**05 · Oracle algorithms.** What a phase oracle is. Deutsch–Jozsa and Bernstein–Vazirani: one query instead of many.
Grover search on 2–3 qubits, the optimal number of iterations, and why depth limits it on today's hardware.

**06 · QFT and phase estimation.** The QFT as a circuit, and its cost after transpiling (it uses the 02 tools).
Estimating the phase of a `P(θ)` gate, and precision versus number of counting qubits. Connect it to Shor's algorithm conceptually.

**07 · Noise and error mitigation.** Read T1, T2 and gate errors from `backend.target`. Readout-error mitigation.
Pauli twirling, zero-noise extrapolation (ZNE), and Estimator `resilience_level` 0/1/2.
⚠️ Mitigation multiplies the number of circuits that run: check costs with `job.usage()`, start with tiny shot counts,
and plan this notebook early in a fresh 28-day period.

**08 · Variational algorithms.** Parameterized ansatz circuits, classical optimizers, VQE for the H₂ ground-state
energy, QAOA for MaxCut on a small graph. **Rule:** run the optimization loop entirely on the simulator. Hardware only
evaluates the final parameters (an optimizer loop on hardware would use up the budget).

**09 · Capstone.** Pick one: a large GHZ state with mitigation, 1-D Ising model time evolution, or reproduce a small
result from a paper. Use whatever budget is left in that period.

## How to resume

```powershell
cd quantum-notes                  # wherever you cloned this repo
.\setup.ps1                       # first time on a machine: venv, packages, kernel, IBM credentials
.\run_jupyter.ps1                 # opens JupyterLab; pick the "Python (quantum-notes)" kernel
```

Each notebook follows the same pattern: **ideal simulator → FakeFez (noisy, free) → one hardware job**.

## QPU budget rules (Open plan: 600 s / 28 days)

- Check the balance first: `show_usage(service)` from `qnotes.py` (free).
- Submit only through `run_sampler_cached(...)` from `qnotes.py`. It checks the budget, caps each job
  (`max_seconds`), and saves the job ID in `hardware_jobs.json`, so re-running a cell reloads the result for free.
- Job labels start with the notebook number (`03-chsh`); a new experiment needs a new label.
- Put many circuits or parameter values in **one** job; 1k–4k shots; `resilience_level` 0–1 unless you're in notebook 07.
- Only QPU execution time counts. Queue time, transpiling, simulators and FakeFez are free.
- The period resets every 28 days (current period ends 2026-12-09 UTC; check `show_usage` for the next date).

## Project files

| File | Purpose |
|------|---------|
| `qnotes.py` | Shared helpers: `show_usage`, `run_sampler_cached` (budget check, cap, saved jobs) |
| `hardware_jobs.json` | Saved hardware jobs by label (created on first run; no secrets) |
| `connect_ibm.py` | Saves IBM credentials to `~/.qiskit/qiskit-ibm.json` (never stored in this folder) |
| `setup.ps1`, `run_jupyter.ps1`, `requirements.txt` | Environment setup and launch |

**To-do:** `qnotes.py` only wraps the Sampler. Add a matching `run_estimator_cached` when building 03.

## Further reading

- IBM Quantum Learning (quantum.cloud.ibm.com/learning): *Basics of Quantum Information* and
  *Fundamentals of Quantum Algorithms* (John Watrous). These match notebooks 01–06.
- Qiskit documentation (docs.quantum.ibm.com): transpiler, primitives, and the error-mitigation guides.
- Nielsen & Chuang, *Quantum Computation and Quantum Information*: the standard textbook, for going deeper.
