# quantum-notes roadmap

A self-paced path through quantum computing with Qiskit: build intuition on simulators, then confirm one key
result per notebook on real IBM hardware with the free **Open plan** (600 s of QPU time per 28-day period).

## Status

| #  | Notebook | Topic | Status | Hardware job (label) | Est. QPU |
|----|----------|-------|--------|----------------------|----------|
| 00 | `00_getting_started.ipynb` | Setup, Bell state, first hardware run | ✅ done | `bell-1024` ✅ ran (ibm_fez) | **2 s** (actual) |
| 01 | `01_single_qubit.ipynb` | States, gates, Bloch sphere, measurement, shots, parameter sweeps | ✅ done | `01-ry-sweep` ✅ ran (ibm_fez) | **8 s** (actual) |
| 02 | `02_transpilation.ipynb` | Native gates, layout and routing, optimization levels, designing for the chip | ✅ done | `02-ghz-transpile` ✅ ran (ibm_fez) | **4 s** (actual) |
| 03 | `03_entanglement.ipynb` | Bell states, GHZ, **Estimator** and observables, CHSH inequality | ✅ done | `03-chsh` ✅ ran (ibm_marrakesh): S = 2.75 ± 0.06 | **13 s** (actual) |
| 04 | `04_dynamic_circuits.ipynb` | Mid-circuit measurement, `if_else`, teleportation, superdense coding | ✅ done | `04-teleport` ✅ ran (ibm_fez): feed-forward beat deferred, 0.96–0.98 vs 0.94–0.96 | **7 s** (actual) |
| 05 | `05_error_correction.ipynb` | Bit-flip repetition code, syndrome measurement, correction with `if_else`, correction vs. mitigation | ✅ done | `05-repetition` ✅ ran (ibm_marrakesh): correction works (0.81 vs 0.47), below break-even (0.83 vs bare 0.99) | **7 s** (actual) |
| 06 | `06_oracle_algorithms.ipynb` | Deutsch–Jozsa, Bernstein–Vazirani, Grover search | ✅ done | `06-grover` ✅ ran (ibm_fez): DJ 99 %, BV 90 %, Grover n=3 k=2 77 % (random 12.5 %) | **5 s** (actual) |
| 07 | `07_qft_phase_estimation.ipynb` | Quantum Fourier transform, phase estimation (Shor's building block) | ✅ done | `07-qpe` ✅ ran (ibm_marrakesh): QPE 82 % (φ=¼), **factored 15** (r = 4 in 47.5 % of shots) | **4 s** (actual) |
| 08 | `08_noise_mitigation.ipynb` | Readout error, T1/T2, twirling, ZNE, `resilience_level` costs | ✅ done | `08-readout`, `08-res0/1/2` ✅ ran (ibm_fez): TREX free and effective, ZNE 2.2× cost and overshoots | **25 s** (actual) |
| 09 | `09_variational.ipynb` | VQE (H₂), QAOA (MaxCut): optimize on the simulator, check on hardware | ✅ done | `09-vqe-raw/final`, `09-qaoa` ✅ ran (ibm_fez): VQE +91 → +48 mHa, QAOA p=2 ratio 0.88 | **16 s** (actual) |
| 09A | `09A_vqe_followup.ipynb` | Diagnose 09's VQE error: error budget, layout calibration, live-noise prediction, term-by-term hardware test at levels 0/1/2 | ✅ done | `09A-level0/1/2` ✅ ran (ibm_fez): auto layout +92.0 mHa (reproduced), best pair + level 2 **+2.6 mHa** | **33 s** (actual) |
| 10 | `10_quantum_signal_processing.ipynb` | Capstone A, a paper reproduction: QSP (Low & Chuang 2017; Martyn et al. 2021) as FIR filter design on one qubit; measure low-pass responses at d = 5/13/25 | ✅ done | `10-qsp` ✅ ran (ibm_fez q147): designed shape reproduced; noise floor ≈ −15 dB (d = 25 no better than 13) | **18 s** (actual) |
| 10A | `10A_qsp_applications.ipynb` | QSP in the real world vs classical DSP: composite pulses (BB1), threshold detection (1/Δ vs 1/Δ²), spectral filtering in superposition (QSVT idea), honest scorecard | ✅ done | `10A-apps` ✅ ran (ibm_kingston): BB1 P(1) ≥ 0.984 over ±30 % pulse error (naive 0.79); 8-bin spectral filter 6.3 dB (designed 7.7) | **12 s** (actual) |
| 11 | `11_quantum_illumination.ipynb` | Capstone B, radar: quantum illumination (Lloyd, Science 2008), qubit toy model (partial-SWAP target, thermal bath); entangled vs best unentangled probe, Chernoff gain, ROC | ✅ done | `11-qi` + `11-qi-eta01` ✅ ran (ibm_fez q143–146): entangled advantage 1.48× / 1.44× / 1.66× at η = 0.1 / 0.2 / 0.4 (ideal 1.5×); η = 0.1 at 3.0σ after the follow-up | **30 s** (actual) |
| 12 | `12_heisenberg_phase_estimation.ipynb` | Capstone C, radar: Heisenberg-limited phase estimation (Higgins et al., Nature 2007) ≈ Doppler estimation; 1/N vs 1/√N, ambiguity resolution like staggered PRFs; non-adaptive protocol (Higgins et al., NJP 2009), m = 1..64 | ✅ done | `12-hl` ✅ ran (ibm_fez q147): slope −0.84 (ideal −0.92, SQL −0.5); Δφ 0.008 rad at N = 1242, 3.9× below SQL | **16 s** (actual) |
| 13 | `13_error_mitigation_dynamic_range.ipynb` | Buying back dynamic range: DD as a noise filter function, twirling as dithering, ZNE by gate folding (and its coherent-error blind spot); hand-built mitigation ladder raw → readout → DD → twirl → ZNE on filters A (notebook 10, d = 13/25) and B (10A's spectral filter), one job | ✅ done | `13-mitigation` ✅ ran (ibm_marrakesh): 4-qubit filter floor 0.082 → 0.005, suppression 5.7 → 8.6 dB (designed 7.7; DD biggest step); 1-qubit filter only −13.6 → −15.0 dB (coherent pulse error) | **28 s** (actual) |

Update this table when you finish a notebook or run a hardware job.

## Plan for each notebook

**03 · Entanglement.** The four Bell states and how to tell them apart. GHZ states on a chain of qubits
(from 02). Introduce the **Estimator** primitive: measuring expectation values ⟨ZZ⟩, ⟨XX⟩ with `SparsePauliOp`.
The CHSH game: sweep the measurement angle and show S > 2 (no classical explanation can do that), first on
FakeFez, then in one Estimator job on hardware.
⚠️ Cost: the Estimator runs one circuit per measurement basis per angle (4 bases × 16 angles = 64 circuits), which
could take 30–60 s at the default precision. Set `default_precision` ≈ 0.04 (~625 shots per circuit, ~40k shots in all):
S ≈ 2.6 stays clearly above 2, for ~15 s by the cost model below.
Solved: on FakeFez, use `BackendEstimatorV2(backend=AerSimulator.from_backend(fake))`. The runtime Estimator's local mode
tried to simulate all 156 qubits and ran out of memory. FakeFez result: S = 2.70 ± 0.06.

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
Open question from 04: superdense messages that need a 1 read on qubit 0 decoded worse (0.95 vs 0.98). Is that readout asymmetry (1→0)?
⚠️ Mitigation multiplies the number of circuits that run: check costs with `print_job_cost(job)`, start with tiny
shot counts, and run it when plenty of the rolling budget is free.

**09 · Variational algorithms.** Parameterized ansatz circuits, classical optimizers, VQE for the H₂ ground-state
energy, QAOA for MaxCut on a small graph. **Rule:** run the optimization loop entirely on the simulator. Hardware only
evaluates the final parameters (an optimizer loop on hardware would use up the budget).

**10 · Capstone.** Pick one: a large GHZ state with mitigation, 1-D Ising model time evolution, or reproduce a small
result from a paper. Use whatever budget is free at the time.

## Pacing: driven by the QPU budget, not the calendar

**How the budget works (verified 2026-12-13):** the 600 s is a **rolling 28-day window**, not a fixed period
that resets. `service.usage()` reports a window from 28 days ago to now, and each job's seconds stop counting
exactly 28 days after it ran. There is no single reset date: budget frees up job by job.

- **Simulator and FakeFez work is free at any time.** Write and test a notebook whenever you like; leave its
  hardware cell switched off until there's budget for it.
- **Before each hardware run**, check `show_usage(service)`. If the job's cap (`max_seconds`) won't fit,
  wait until enough older jobs roll off (the ledger below shows when).
- **Waiting a few days is fine.** Notebook 08 (mitigation) is the only big spender; run it when most of the
  600 s is free.
- **Cost model** (from the 00–02 jobs, confirmed through 09): about **2 s per job + ~0.3 s per 1,000 shots**. Estimate before submitting.
  Estimator resilience: **level 1 (TREX) costs about the same as level 0; level 2 (ZNE) about 2.2×** (measured in 08).
- Rough plan: 03–07 (~35–45 s in total) fit easily alongside what's used; 08, 09 and the capstone use the rest.

**Hardware ledger** (actual cost from `print_job_cost(job)`; frees up = ran + 28 days):

| Label | Ran (UTC) | Shots | Cost | Frees up (UTC) |
|-------|-----------|-------|------|----------------|
| `bell-1024` | 2026-12-09 03:10 | 1 × 1,024 | 2 s | 2027-01-06 03:10 |
| `01-ry-sweep` | 2026-12-09 03:30 | 21 × 1,000 | 8 s | 2027-01-06 03:30 |
| `02-ghz-transpile` | 2026-12-09 03:38 | 3 × 2,000 | 4 s | 2027-01-06 03:38 |
| `03-chsh` | 2026-12-13 16:01 | 64 × 625 (Estimator) | 13 s | 2027-01-10 16:01 |
| `04-teleport` | 2026-12-13 16:11 | 10 × 2,000 (dynamic) | 7 s | 2027-01-10 16:11 |
| `05-repetition` | 2026-12-13 16:22 | 9 × 2,000 (dynamic) | 7 s | 2027-01-10 16:22 |
| `06-grover` | 2026-12-13 16:45 | 6 × 2,000 | 5 s | 2027-01-10 16:45 |
| `07-qpe` | 2026-12-13 16:53 | 4 × 2,000 | 4 s | 2027-01-10 16:53 |
| `08-readout` | 2026-12-13 17:06 | 2 × 4,000 | 4 s | 2027-01-10 17:06 |
| `08-res0` | 2026-12-13 17:16 | 4 PUBs, level 0 | 5 s | 2027-01-10 17:16 |
| `08-res1` | 2026-12-13 17:16 | 4 PUBs, level 1 | 5 s | 2027-01-10 17:16 |
| `08-res2` | 2026-12-13 17:17 | 4 PUBs, level 2 | 11 s | 2027-01-10 17:17 |
| `09-vqe-raw` | 2026-12-13 17:19 | 1 PUB, level 0 | 5 s | 2027-01-10 17:19 |
| `09-vqe-final` | 2026-12-13 17:19 | 1 PUB, level 1 | 6 s | 2027-01-10 17:19 |
| `09-qaoa` | 2026-12-13 17:20 | 3 × 4,000 | 5 s | 2027-01-10 17:20 |
| `09A-level0` | 2026-12-13 17:58 | 2 PUBs × 5 obs, level 0 | 7 s | 2027-01-10 17:58 |
| `09A-level1` | 2026-12-13 17:59 | 2 PUBs × 5 obs, level 1 | 8 s | 2027-01-10 17:59 |
| `09A-level2` | 2026-12-13 17:59 | 2 PUBs × 5 obs, level 2 | 18 s | 2027-01-10 17:59 |
| `10-qsp` | 2026-12-13 18:02 | 99 × 600 | 18 s | 2027-01-10 18:02 |
| `11-qi` | 2026-12-13 18:11 | 8 × 4,000 | 11 s | 2027-01-10 18:11 |
| `12-hl` | 2026-12-13 18:53 | 336 × 150 | 16 s | 2027-01-10 18:53 |
| `11-qi-eta01` | 2026-12-13 20:30 | 4 × 16,000 | 19 s | 2027-01-10 20:30 |
| `10A-apps` | 2026-12-13 21:08 | 36 × 1,000 | 12 s | 2027-01-10 21:08 |
| `13-mitigation` | 2026-12-14 01:16 | 94 × 1,000 | 28 s | 2027-01-11 01:16 |
| **In use now** | | | **228 s of 600 s** | |

## Documentation: log everything

The goal is a complete record of what was learned, measured and spent.

- **Each notebook ends with `## Session log`**, with one `### YYYY-MM-DD` section per working session. Record:
  - what was done, and the key numbers (simulator, FakeFez and hardware side by side);
  - for each hardware job: label, job ID, backend, cost and run time, and a new row in the hardware ledger.
    `print_job_cost(job)` (the last line of every hardware cell) prints a ready-made **session-log line** and saves
    `qpu_seconds` and `ran_utc` into `hardware_jobs.json`, so every job that ran is recorded there automatically.
    When a job runs, **replace** the "prepared / not run yet" line rather than adding below it, so the log never contradicts itself;
  - surprises, gotchas, open questions (later notebooks answer them, as 02 did for 00), ideas to try.
- **Project log (below)**: one line per session for changes to the project itself (new notebooks, helpers,
  roadmap or plan changes, setup problems and fixes).
- Commit at the end of each session so the GitHub history matches the logs.

## Project log

| Date | What changed |
|------|--------------|
| 2026-12-08 | Environment, IBM credentials, `qnotes.py` (budget check, cached Sampler jobs). Notebooks 00–02 written and run on ibm_fez. |
| 2026-12-12 | Repo pushed to GitHub (private: `amedina1570/quantum-notes`). Added notebook 05 (error correction), renumbered 05–09 → 06–10, budget-driven pacing, this logging convention. Filled the 00–02 session logs from saved outputs. Found the FakeFez Estimator memory issue while prototyping 03. |
| 2026-12-13 | Code review of 00–02 (all run cleanly). Found the budget is a rolling 28-day window, not a fixed period; `job.usage()` shows 0 until IBM finalizes it, so added `job_cost`/`print_job_cost`. Real costs: 2 / 8 / 4 s. Hardware flags default to `False`. Fixed 02 text that contradicted its output; fixed `setup.ps1` comment. Re-executed 00–02 (free). Added a theory + "This cell" explanation before every code cell in 00–02 (27 cells; not re-run). Wrote notebook 03 (entanglement, Estimator, CHSH): simulator and FakeFez sections run, FakeFez S = 2.70 ± 0.06. Ran `03-chsh` on ibm_marrakesh: **S = 2.749 ± 0.058** (raw, 12.9σ above 2), cost 13 s. Added `run_estimator_cached` and `estimate_cost` to `qnotes.py`. |
| 2026-12-13 | Wrote notebook 04 (dynamic circuits): active reset, teleportation dynamic vs deferred vs none, superdense coding, measurement timing (1.56 µs vs 84 ns CZ), FakeFez rehearsal. Ran `04-teleport` on ibm_fez (7 s): feed-forward teleportation beat the deferred version for all 3 states (e.g. 0.975 vs 0.941). Superdense 95–98 %. |
| 2026-12-13 | Wrote notebook 05 (error correction): classical and bit-flip repetition codes, syndrome + `if_test` correction, p_L = 3p² − 2p³, phase-flip code, Shor and surface codes. FakeFez: correction works (0.945 vs 0.475 with an X error on d0), but the code is below break-even (0.967 vs bare 0.997; 20 CZs after routing). Ran `05-repetition` on ibm_marrakesh (7 s): correction undid an injected X (0.814 vs 0.465); syndromes 89–91 % right; encoded qubit 0.83 vs bare 0.99 (below break-even, about 12 points under FakeFez: idle during measurement). |
| 2026-12-13 | Wrote notebook 06 (oracle algorithms): phase kickback, Deutsch–Jozsa, Bernstein–Vazirani, Grover (overshoot), depth scaling (n = 5 Grover: 517 CZ, est. 0.19). FakeFez: DJ/BV 97–99 %, Grover n = 3 k = 2: 0.83. Hardware job `06-grover` prepared (~6 s), not run yet. |
| 2026-12-13 | Audited all session logs: fixed a stale "not run yet" in 03, clarified 04/05, corrected 02's "period ended" note. `print_job_cost` now records cost + run time in `hardware_jobs.json` and prints a session-log line (backfilled for all 6 jobs). |
| 2026-12-13 | Ran `06-grover` on ibm_fez (5 s; recorded automatically by `print_job_cost`): DJ constant 0.998, balanced 0.994, BV 0.904, Grover n=2 0.960, n=3 k=1 0.722, k=2 0.773. Notebook 06 session log updated once the file was closed. |
| 2026-12-13 | Wrote notebook 07 (QFT and QPE): QFT checked against QFTGate and the DFT, period finding, approximate QFT (−32 % CZ at n = 8), QPE precision, **factoring 15** by order finding (a = 7, r = 4). FakeFez: order finding 0.48 vs random 0.25 at 84 CZ. Hardware job `07-qpe` prepared (~4 s), not run yet. |
| 2026-12-13 | Ran `07-qpe` on ibm_marrakesh (4 s): QPE φ=¼ 0.822, φ=⅓ t=3 0.581, t=5 0.486; **order finding factored 15** (010/110 in 47.5 % of shots vs ideal 50 %, random 25 %). Notebook 07 session log updated once the file was closed. |
| 2026-12-13 | Wrote notebook 08 (noise and mitigation): noise statistics, T1 decay, readout confusion matrix (1→0 larger on 151/156 qubits), Pauli twirling, ZNE by hand (GHZ-6 ⟨X⊗6⟩: raw 0.860 → readout + ZNE 0.993), resilience levels. Hardware: 4 jobs prepared (`08-readout`, `08-res0/1/2`), not run yet. |
| 2026-12-13 | Ran `08-readout` on ibm_fez (4 s): median P(0\|1) = 0.61 % vs P(1\|0) = 0.15 %, 1→0 larger on **10/10** qubits, which confirms the notebook 04 hypothesis. `08-res0/1/2` not submitted yet. Notebook 08 session log to update once the file is closed. |
| 2026-12-13 | Wrote notebook 09 (variational): VQE for H₂ exact to 0.000 mHa on the simulator; chemical accuracy would need ~137k shots per circuit per step; QAOA MaxCut (5 nodes) p = 1 / p = 2 ratio 0.822 / 0.925; FakeFez VQE +7 mHa, QAOA p = 2 0.890. Hardware: 3 jobs prepared (`09-vqe-raw`, `09-vqe-final`, `09-qaoa`), not run yet. |
| 2026-12-13 | Ran `08-res0/1/2` (5 / 5 / 11 s): TREX lifts GHZ ⟨X^n⟩ by 0.12–0.21 at no extra cost; ZNE costs 2.2× and overshoots above 1. Ran `09-vqe-raw/final` (+91.5 → +48.5 mHa; far worse than FakeFez) and `09-qaoa` (p = 2 ratio 0.881, P(optimal) 0.614, matching FakeFez). Logs for 08 and 09 written. Total used: 91 s of 600 s. |
| 2026-12-13 | Wrote notebook 09A (VQE follow-up). Free diagnosis: an error of +91.5 mHa needs ~11 % depolarizing noise or ~5.5 % readout error per qubit. Today's auto layout on ibm_fez is q132–q131, and **q131 has 9.5 % readout error (P(0\|1) 12.4 %)**, 9× the chip median. The live-calibration noise model predicts **+84 mHa** for that layout (75 mHa of it in the ZI term), vs +10.9 mHa for the best-scored pair q143–q144. Hardware test prepared (`09A-level0/1/2`, ~30 s), not run yet. Capstone 10 changed to reproducing a paper result. |
| 2026-12-13 | Capstone chosen to match the user's radar/DSP background: three paper reproductions (10 QSP, 11 quantum illumination, 12 Heisenberg phase estimation), ~90 s together. Wrote notebook 10 (QSP): \|P(θ)\|² verified as a zero-phase FIR with 2d+1 taps (FFT) and P(a) as a degree-d polynomial with parity d mod 2. Low-pass designs (pass ≤ π/3, stop ≥ π/2) by symmetric-phase BFGS (20 restarts needed): stopband max −4.7 / −11.7 / −21.4 dB at d = 5/13/25, exponential convergence. FakeFez on the best single qubit: d = 25 is limited to about −19 dB (noise floor), vs −30 dB designed. Hardware job `10-qsp` prepared (~20 s), not run yet. |
| 2026-12-13 | User submitted `09A-level0/1/2` and `10-qsp` (ibm_fez, 18 s). 09A first look: auto layout raw **+92.0 mHa** (reproduces 09); best pair raw +37.2, level 1 +29.5, level 2 **+2.6 mHa**. Wrote notebook 11 (quantum illumination): single-shot advantage 1.12–1.50× over the best unentangled probe, still there when the received state has zero negativity; Chernoff gain +2.0 dB (b = 0.02) to +4.4 dB (b = ½, η = 0.1) → 4.8 dB limit; ≈2.8× fewer probes for Pd 0.9 @ Pfa 1e-3. FakeFez (best chain, 6 vs 4 CZ): ratio ≈2.0–2.3. Hardware job `11-qi` prepared (~12 s), not run yet. Used: 142 s of 600 s. |
| 2026-12-13 | Ran `11-qi` (11 s). The notebook files had been closed without saved outputs, so 09A, 10 and 11 were re-executed from the saved jobs (no QPU time), and conclusions and session logs were written. **09A:** readout on q131 explained ZI (TREX fixed it); a second, uncalibrated error on q132 (IZ +30 mHa) survived TREX and ZNE; the best pair reached +2.6 mHa with level 2. **10:** QSP filters work, but the hardware floor is ≈ −15 dB, so d = 25 is no better than 13 (FakeFez said −19 dB). **11:** quantum-illumination advantage reproduced at η = 0.2 / 0.4 (1.44× / 1.66× vs ideal 1.5×); η = 0.1 inconclusive with 4,000 shots. Used: 153 s of 600 s. |
| 2026-12-13 | Wrote notebook 12 (Heisenberg-limited phase estimation as Doppler estimation): RX(φ) passes with barriers (each pass costs 2 sx), I/Q readout, ambiguity comb per CPI length vs combined unambiguous peak, schedule M_k = 3 + 2(K−1−k) gives NΔφ ≈ 6–7 flat up to N = 1242 (Heisenberg) vs √NΔφ ≈ 1.1 (SQL); (2, 1) schedule shows wrong-lobe gross errors. Pool-resampling hardware design (24 phases × 14 channels × 150 shots). FakeFez: contrast 0.97 at m = 64, scaling holds. Hardware job `12-hl` prepared (~17 s), not run yet. |
| 2026-12-13 | Ran `12-hl` on ibm_fez q147 (16 s; the user saved the outputs this time). **Heisenberg-type scaling observed on hardware:** slope −0.84 vs −0.92 ideal and −0.5 SQL; Δφ = 0.0080 rad at N = 1242 (3.9× below SQL, 1.4× above ideal). Contrast 0.98 → 0.87 (m = 1 → 64), against 0.97 from FakeFez. Gross-error bump at N = 134–290. All planned capstones (09A, 10, 11, 12) done. Used: 169 s of 600 s. |
| 2026-12-13 | Documentation build: installed TinyTeX (user-level) and `pypandoc_binary`. Added `tools/build_docs.py`, which exports every notebook to Markdown (`docs/markdown/`, renders on GitHub) and to LaTeX PDF (`docs/pdf/`, lualatex). The script fixes doubled section numbers and inline lists. Wrote the capstone report `reports/capstone_report.md` (Markdown, standalone `.tex` and PDF) for radar/DSP engineers, with an index in `docs/README.md`. |
| 2026-12-13 | **Reproducibility.** Pinned exact versions in `requirements.txt` (Python 3.12) and added a full Windows snapshot `requirements-lock.txt`. `setup.ps1` gained `-Docs`, `-SkipIBM`, `-Exact` and `-KernelName`, and no longer re-asks for existing credentials; `setup.sh` added for macOS/Linux, plus `tools/setup_docs.*` for TinyTeX and its package list. `tools/check_setup.py` checks Python, packages, kernel, an Aer Bell test, credentials and the PDF toolchain. PDF fonts fall back to DejaVu outside Windows (tested by forcing that branch). `qnotes` now prints an explanation when a saved job can't be loaded by the current account. `.gitattributes` added. **Verified** from a fresh clone: setup → all checks OK; notebooks 03 and 10 executed and the 00 PDF built in the new environment. Known gap fixed the same day: notebook 00 was the only one still loading jobs inline (01 and 02 already used the helpers); its hardware cell now uses `run_sampler_cached` and was re-executed, reloading `bell-1024` for free. |
| 2026-12-13 | Notebooks 10–12 draw circuits as Matplotlib diagrams (were ASCII); re-executed from saved jobs. Added a **"Why this matters for the capstone"** block after Goal/Plan in 00–09A (00 also got Goal/Plan), linking each notebook to concrete capstone results, and a **"Builds on"** line in 10–12. Text-only change; docs rebuilt. |
| 2026-12-13 | Notebook 11, section 8: follow-up at η = 0.1 (first run's gap +0.010 ± 0.015, i.e. 0.7σ). Re-measures 4 circuits with 16,000 shots each, pinned to the first run's backend and chain (ibm_fez q143–146) so the runs can be pooled. Expected error on the gap ≈ 0.0075, so the ideal gap would show at 3.3σ. Job `11-qi-eta01` prepared (~21 s), not run yet. |
| 2026-12-13 | Ran `11-qi-eta01` (19 s). At η = 0.1: entangled 0.068 ± 0.005, unentangled 0.046 ± 0.006, ratio **1.48**, gap +0.022 ± 0.008 (**3.0σ**); pooled 2.9σ. The first run's 0.7σ was a shot-noise fluctuation (its unentangled value was 0.009 high). Probes for Pd 0.9 @ Pfa 1e-3: 2.70× fewer (ideal 2.78). Notebook 11 conclusions, the capstone report and the docs were updated. Used: 188 s of 600 s. |
| 2026-12-13 | Wrote notebook 10A (QSP applications vs classical DSP). Key distinction: QSP wins only when the signal is already quantum. **A:** BB1 composite pulse as a maximally flat filter in the pulse error (infidelity slope 2 → 6; F at ε = 0.2: 0.905 vs 0.9994). **B:** threshold detection on a quantum phase, QSP 15/25/31/49 calls vs averaging 21/43/87/167 (∝1/Δ vs 1/Δ²). **C:** one ancilla + d controlled-U calls filters all 2ⁿ eigenvalues (checked on 32 bins); frequency-sampling d = 3 design on 8 bins for hardware (FakeFez 6.7 dB vs 7.7 dB designed). Scorecard included. Hardware job `10A-apps` prepared (~13 s), not run yet. |
| 2026-12-13 | Ran `10A-apps` on ibm_kingston (12 s; cost recorded afterwards because it wasn't final when the cell ran). BB1 composite pulse: P(1) 0.984–0.996 over ε ∈ [−0.3, 0.3] vs naive 0.79–0.998 (flat passband reproduced). Spectral filter on 8 eigenvalues with 3 calls: shape follows the design, 6.3 dB suppression (designed 7.7, FakeFez 6.7), stopband floor 0.079. 10A conclusions written; capstone report gained section 3b. Used: 200 s of 600 s. |
| 2026-12-13 | Wrote notebook 13 (error mitigation as dynamic range): DD filter functions + OU-noise demo (echo restores slow-noise coherence 0.01 → 0.93, no help for white noise), twirling demo (error N² → N), ZNE-by-folding demo showing a coherent sx over-rotation is invisible to folding. Hand-built fold / twirl / DD transforms (Operator-checked) and a 46-PUB single job with readout calibration. FakeFez ladder: A d = 13 stopband −14.8 → −15.9 dB (design −17.1); B suppression 6.6 → 7.4 dB, bin-7 floor 0.052 → 0.002; DD and twirling neutral in simulation, as expected. `run_sampler_cached` gained an `options` argument. Hardware job `13-mitigation` prepared (~31 s), not run yet. |
| 2026-12-14 | Ran `13-mitigation` on ibm_marrakesh (28 s, 94,000 shots). Filter A (q5): stopband −13.6 → −14.1 (readout) → −15.0 dB (ZNE) for both d = 13 and 25; only about a third of the excess scales with folding, so the floor is mostly coherent pulse error. Filter B (q6/17/8/7): suppression 5.7 → 6.1 → 7.9 (DD) → 7.5 (twirl) → 8.6 dB (ZNE), designed 7.7; bin-7 floor 0.082 → 0.005 ± 0.012; DD helped on hardware (crosstalk), unlike FakeFez, but distorted the passband; twirling gave the best shape. Conclusions written; capstone report gained section 5b and lesson 6. Used: 228 s of 600 s. |

## How to resume

```powershell
cd quantum-notes                  # wherever you cloned this repo
.\setup.ps1                       # first time on a machine: venv, packages, kernel, IBM credentials
.\run_jupyter.ps1                 # opens JupyterLab; pick the "Python (quantum-notes)" kernel
```

Each notebook follows the same pattern: **ideal simulator → FakeFez (noisy, free) → one hardware job**.

## QPU budget rules (Open plan: 600 s per rolling 28 days)

- Check the balance first: `show_usage(service)` from `qnotes.py` (free).
- Submit only through `run_sampler_cached(...)` or `run_estimator_cached(...)` from `qnotes.py`. It checks the budget, caps each job
  (`max_seconds`), and saves the job ID in `hardware_jobs.json`, so re-running a cell reloads the result for free.
- Job labels start with the notebook number (`03-chsh`); a new experiment needs a new label.
- Put many circuits or parameter values in **one** job; 1k–4k shots; `resilience_level` 0–1 unless you're in notebook 08.
- Only QPU execution time counts. Queue time, transpiling, simulators and FakeFez are free.
- No fixed reset: each job stops counting 28 days after it ran (see the hardware ledger above).
- After a job, record its cost with `print_job_cost(job)`. `job.usage()` shows 0 until IBM finalizes the cost.

## Project files

| File | Purpose |
|------|---------|
| `qnotes.py` | Shared helpers: `show_usage`, `run_sampler_cached` / `run_estimator_cached` (budget check, cap, saved jobs), `estimate_cost`, `job_cost` / `print_job_cost` |
| `hardware_jobs.json` | Saved hardware jobs by label (created on first run; no secrets) |
| `connect_ibm.py` | Saves IBM credentials to `~/.qiskit/qiskit-ibm.json` (never stored in this folder) |
| `setup.ps1`, `run_jupyter.ps1`, `requirements.txt` | Environment setup and launch |


## Further reading

- IBM Quantum Learning (quantum.cloud.ibm.com/learning): *Basics of Quantum Information* and
  *Fundamentals of Quantum Algorithms* (John Watrous). These match notebooks 01–07.
- Qiskit documentation (docs.quantum.ibm.com): transpiler, primitives, and the error-mitigation guides.
- Nielsen & Chuang, *Quantum Computation and Quantum Information*: the standard textbook, for going deeper.
