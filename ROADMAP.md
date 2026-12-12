# quantum-notes roadmap

A self-paced path through quantum computing with Qiskit: build intuition on simulators, then confirm one key
result per notebook on real IBM hardware with the free **Open plan** (600 s of QPU time per 28-day period).

## Status

| #  | Notebook | Topic | Status | Hardware job (label) | Est. QPU |
|----|----------|-------|--------|----------------------|----------|
| 00 | `00_getting_started.ipynb` | Setup, Bell state, first hardware run | ✅ done | `bell-1024` ✅ ran (ibm_fez) | ~2 s |
| 01 | `01_single_qubit.ipynb` | States, gates, Bloch sphere, measurement, shots, parameter sweeps | ✅ done | `01-ry-sweep` ✅ ran (ibm_fez) | ~5–10 s |
| 02 | `02_transpilation.ipynb` | Native gates, layout and routing, optimization levels, designing for the chip | ✅ done | `02-ghz-transpile` ✅ ran (ibm_fez) | ~5 s |
| 03 | `03_entanglement.ipynb` | Bell states, GHZ, **Estimator** and observables, CHSH inequality | ⬜ next | `03-chsh` | ~10 s (see plan) |
| 04 | `04_dynamic_circuits.ipynb` | Mid-circuit measurement, `if_else`, teleportation, superdense coding | ⬜ | `04-teleport` | ~5 s |
| 05 | `05_error_correction.ipynb` | Bit-flip repetition code, syndrome measurement, correction with `if_else`, correction vs. mitigation | ⬜ | `05-repetition` | ~5 s |
| 06 | `06_oracle_algorithms.ipynb` | Deutsch–Jozsa, Bernstein–Vazirani, Grover search | ⬜ | `06-grover` | ~5 s |
| 07 | `07_qft_phase_estimation.ipynb` | Quantum Fourier transform, phase estimation (Shor's building block) | ⬜ | `07-qpe` | ~5 s |
| 08 | `08_noise_mitigation.ipynb` | Readout error, T1/T2, twirling, ZNE, `resilience_level` costs | ⬜ | `08-mitigation` | ~20–60 s ⚠️ |
| 09 | `09_variational.ipynb` | VQE (H₂), QAOA (MaxCut): optimize on the simulator, check on hardware | ⬜ | `09-vqe-final` | ~10–20 s |
| 10 | `10_capstone.ipynb` | Your choice: a larger-scale experiment (e.g. 20–50-qubit GHZ, Ising dynamics) | ⬜ | `10-…` | budget left |

Update this table when you finish a notebook or run a hardware job.

## Plan for each notebook

**03 · Entanglement.** The four Bell states and how to tell them apart. GHZ states on a chain of qubits
(from 02). Introduce the **Estimator** primitive: measuring expectation values ⟨ZZ⟩, ⟨XX⟩ with `SparsePauliOp`.
The CHSH game: sweep the measurement angle and show S > 2 (no classical explanation can do that), first on
FakeFez, then in one Estimator job on hardware.
⚠️ Cost: the Estimator runs one circuit per measurement basis per angle (4 bases × 16 angles = 64 circuits), which
could take 30–60 s at the default precision. Set `default_precision` ≈ 0.04: S ≈ 2.6 stays clearly above 2 for ~10 s.
Known issue to solve: on FakeFez, the runtime Estimator tried to simulate all 156 qubits and ran out of memory.
Either compute ⟨ZZ⟩ etc. from Sampler counts, or simulate only the qubits the circuit uses.

**04 · Dynamic circuits.** ibm_fez supports `if_else`, mid-circuit `measure` and `reset` (see 02's native operation list).
Quantum teleportation with real classical feed-forward, and superdense coding. How a mid-circuit measurement
affects timing and errors.

**05 · Error correction.** Why you can't simply copy a qubit (no-cloning), and how redundancy works anyway:
the 3-qubit bit-flip repetition code. Encode, inject an `X` error, measure the parity syndrome with ancilla qubits
(mid-circuit, from 04), and correct it with `if_else`. Compare logical and physical error rates on FakeFez, then run
once on hardware. Why the phase-flip code needs a change of basis, and a look ahead to the surface code.
Contrast with 08: correction *removes* errors during the computation, mitigation *estimates them away* afterwards.

**06 · Oracle algorithms.** What a phase oracle is. Deutsch–Jozsa and Bernstein–Vazirani: one query instead of many.
Grover search on 2–3 qubits, the optimal number of iterations, and why depth limits it on today's hardware.

**07 · QFT and phase estimation.** The QFT as a circuit, and its cost after transpiling (it uses the 02 tools).
Estimating the phase of a `P(θ)` gate, and precision versus number of counting qubits. Connect it to Shor's algorithm conceptually.

**08 · Noise and error mitigation.** Read T1, T2 and gate errors from `backend.target`. Readout-error mitigation.
Pauli twirling, zero-noise extrapolation (ZNE), and Estimator `resilience_level` 0/1/2.
⚠️ Mitigation multiplies the number of circuits that run: check costs with `job.usage()`, start with tiny shot counts,
and plan this notebook early in a fresh 28-day period.

**09 · Variational algorithms.** Parameterized ansatz circuits, classical optimizers, VQE for the H₂ ground-state
energy, QAOA for MaxCut on a small graph. **Rule:** run the optimization loop entirely on the simulator. Hardware only
evaluates the final parameters (an optimizer loop on hardware would use up the budget).

**10 · Capstone.** Pick one: a large GHZ state with mitigation, 1-D Ising model time evolution, or reproduce a small
result from a paper. Use whatever budget is left in that period.

## Pacing: driven by the QPU budget, not the calendar

Work at whatever pace fits. The only fixed rule is what fits in each 28-day QPU period:

- **Simulator and FakeFez work is free at any time.** Write and test a notebook whenever you like; leave its
  hardware cell switched off until there's budget for it.
- **Before each hardware run**, check `show_usage(service)`. If the job's cap (`max_seconds`) won't fit, wait for the reset.
- **Waiting a few days for a reset is fine.** Notebook 08 (mitigation) should start a fresh period:
  if a reset is close, finish other notebooks on the simulator and run 08 right after the reset.
- Rough plan: 03–07 (~30–40 s in total) fit easily in one period; 08 gets a fresh period; 09 and the capstone use what's left.

| Period | Dates (UTC) | Planned hardware runs | Used |
|--------|-------------|-----------------------|------|
| 1 | → 2026-12-09 ~03:00 | 00 (2 s), 01 (~8 s), 02 (? s) | 10 s + the 02 job |
| 2 | 2026-12-09 → ~2027-01-06 | 03–07 | — |
| 3 | ~2027-01-06 → ~2027-02-03 | 08, then 09–10 | — |

Confirm each period's exact end date with `show_usage` and correct this table. Per-job costs come from
`show_usage` before and after each job: `job.usage()` printed 0 s right after the 00–02 jobs.

## Documentation: log everything

The goal is a complete record of what was learned, measured and spent.

- **Each notebook ends with `## Session log`**, with one `### YYYY-MM-DD` section per working session. Record:
  - what was done, and the key numbers (simulator, FakeFez and hardware side by side);
  - for each hardware job: label, job ID, backend, budget before/after (from `show_usage`);
  - surprises, gotchas, open questions (later notebooks answer them, as 02 did for 00), ideas to try.
- **Project log (below)**: one line per session for changes to the project itself (new notebooks, helpers,
  roadmap or plan changes, setup problems and fixes).
- Commit at the end of each session so the GitHub history matches the logs.

## Project log

| Date | What changed |
|------|--------------|
| 2026-12-08 | Environment, IBM credentials, `qnotes.py` (budget check, cached Sampler jobs). Notebooks 00–02 written and run on ibm_fez. |
| 2026-12-12 | Repo pushed to GitHub (private: `amedina1570/quantum-notes`). Added notebook 05 (error correction), renumbered 05–09 → 06–10, budget-driven pacing, this logging convention. Filled the 00–02 session logs from saved outputs. Found the FakeFez Estimator memory issue while prototyping 03. |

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
- Put many circuits or parameter values in **one** job; 1k–4k shots; `resilience_level` 0–1 unless you're in notebook 08.
- Only QPU execution time counts. Queue time, transpiling, simulators and FakeFez are free.
- The period resets every 28 days (see the pacing table above; `show_usage` gives the exact date).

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
  *Fundamentals of Quantum Algorithms* (John Watrous). These match notebooks 01–07.
- Qiskit documentation (docs.quantum.ibm.com): transpiler, primitives, and the error-mitigation guides.
- Nielsen & Chuang, *Quantum Computation and Quantum Information*: the standard textbook, for going deeper.
