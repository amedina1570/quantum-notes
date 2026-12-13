# 09A · Follow-up: why was the hardware VQE energy so far off?
**The mystery (from notebook 09):** the optimized H₂ circuit has only **one CX**, yet on ibm_fez its energy came out **+91.5 mHa** above the exact value (raw), and +48.5 mHa with readout mitigation.
FakeFez, a snapshot of the same chip, predicted only +7 to +16 mHa.

This notebook is a **diagnosis**, run like an experiment:
1. **Error budget:** how big an error of each kind would explain +91 mHa?
2. **Suspects:** which physical qubits did the transpiler pick, and how good is their calibration?
3. **Prediction:** what does *today's* ibm_fez noise model predict, for the automatic layout and for the best-calibrated pair?
4. **Test on hardware:** measure each Hamiltonian term separately, on both layouts, at resilience levels 0, 1 and 2, to see which term carries the error.

Everything is free except section 5, which is switched off by default (3 jobs, about 30 s).

**Why this matters for the capstone (notebooks 10–12):**
- **This notebook set the hardware method for every capstone.**
  - Score qubits from *today's* calibration, and pin the best ones with `initial_layout`: one qubit in 10 and 12, a 4-qubit chain in 11.
  - Never trust the automatic layout blindly.
- **Measuring components separately** to localize an error is the same approach used to read 10's passband/stopband and 12's per-level contrast.
- It showed that **calibration-based noise models are optimistic**. The capstones confirmed this (FakeFez said −19 dB, hardware −15 dB; contrast 0.97 predicted, 0.87 measured), so hardware results are expected to be several dB worse than simulation.

## 1. Recap: the circuit and its energy, term by term

**Theory: the energy is a weighted sum.**
$E = \sum_i c_i \langle P_i\rangle$ over the Pauli terms of $H$, where $II$ contributes the constant $c_{II}$. An error $\delta$ in one term's expectation value shifts the energy by $c_i\,\delta$.
So the terms with big coefficients matter most: **IZ and ZI** ($\pm 0.398$) are about 2× more sensitive than XX (0.181), and 35× more than ZZ (0.011).
Measuring each term separately (one Estimator PUB with a list of observables) shows *where* an energy error comes from. Notebook 09 measured only the total.

**This cell:** rebuilds the H₂ Hamiltonian, the ansatz and the optimized parameters exactly as in notebook 09 (the optimization is deterministic), and prints each term's ideal expectation value and its contribution to the energy.


```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

H2 = SparsePauliOp.from_list([
    ("II", -1.052373245772859), ("IZ", 0.39793742484318045), ("ZI", -0.39793742484318045),
    ("ZZ", -0.01128010425623538), ("XX", 0.18093119978423156)])
E0 = np.linalg.eigvalsh(H2.to_matrix())[0]

theta = ParameterVector("θ", 4)
ansatz = QuantumCircuit(2)
ansatz.ry(theta[0], 0); ansatz.ry(theta[1], 1)
ansatz.cx(0, 1)
ansatz.ry(theta[2], 0); ansatz.ry(theta[3], 1)

exact_est = StatevectorEstimator()
energy = lambda x: exact_est.run([(ansatz, H2, x)]).result()[0].data.evs.item()
opt = minimize(energy, np.random.default_rng(7).uniform(-np.pi, np.pi, 4), method="COBYLA",
               options={"maxiter": 300, "rhobeg": 0.5})
vqe_final = ansatz.assign_parameters(opt.x)

TERMS = ["IZ", "ZI", "ZZ", "XX"]
COEF = {p: c.real for p, c in zip(H2.paulis.to_labels(), H2.coeffs)}
OBS = [H2] + [SparsePauliOp(t) for t in TERMS]            # what the hardware jobs will measure
ideal = exact_est.run([(vqe_final, OBS)]).result()[0].data.evs
print(f"VQE energy {ideal[0]:.6f} Ha (exact {E0:.6f})\n")
print(f"{'term':>4} | coefficient | ideal <P> | contribution c<P>")
for t, v in zip(TERMS, ideal[1:]):
    print(f"{t:>4} | {COEF[t]:>+11.4f} | {v:>+9.4f} | {COEF[t] * v:>+12.4f} Ha")
print(f"  II | {COEF['II']:>+11.4f} |   (const) | {COEF['II']:>+12.4f} Ha")
```

    VQE energy -1.857275 Ha (exact -1.857275)
    
    term | coefficient | ideal <P> | contribution c<P>
      IZ |     +0.3979 |   -0.9751 |      -0.3880 Ha
      ZI |     -0.3979 |   +0.9751 |      -0.3880 Ha
      ZZ |     -0.0113 |   -1.0000 |      +0.0113 Ha
      XX |     +0.1809 |   -0.2217 |      -0.0401 Ha
      II |     -1.0524 |   (const) |      -1.0524 Ha
    

## 2. Error budget: what would it take to lose 91 mHa?

**Theory: two simple noise models.**
- **Depolarizing noise** with strength $p$ replaces the state by the maximally mixed state with probability $p$: $\rho \to (1-p)\rho + p\, I/4$.
  Every Pauli term shrinks by $(1-p)$, so $E(p) = (1-p)\,E_{\text{VQE}} + p\, c_{II}$. This is a rough stand-in for gate errors and decoherence.
- **Readout error** $\varepsilon$ on one qubit (symmetric, as after TREX) multiplies every term that measures that qubit by $(1 - 2\varepsilon)$.

Each model's energy error grows linearly with its strength. Inverting it gives the error strength needed to explain +91.5 mHa (raw) and +48.5 mHa (after TREX, which removes readout error).

**This cell:** plots the energy error against error strength for both models, marks the two hardware results, and prints the error rates they imply. Compare those with typical calibration values (CZ about 0.3 %, readout about 0.5–1 %, notebook 08).


```python
E_vqe = ideal[0]
z_part = COEF["IZ"] * ideal[1] + COEF["ZI"] * ideal[2]    # terms touching one qubit each
zz_xx = COEF["ZZ"] * ideal[3] + COEF["XX"] * ideal[4]      # terms touching both qubits

ps = np.linspace(0, 0.2, 100)
dE_dep = ((1 - ps) * E_vqe + ps * COEF["II"]) - E_vqe
# symmetric readout error eps on BOTH qubits: single-qubit terms x(1-2eps), two-qubit terms x(1-2eps)^2
dE_ro = (z_part * (1 - 2 * ps) + zz_xx * (1 - 2 * ps) ** 2) - (z_part + zz_xx)

for name, dE in (("depolarizing p", dE_dep), ("readout error ε on both qubits", dE_ro)):
    plt.plot(100 * ps, 1000 * dE, label=name)
for err, lab in ((91.5, "hardware raw (+91.5)"), (48.5, "hardware TREX (+48.5)")):
    plt.axhline(err, color="k", ls=":", lw=1); plt.text(0.3, err + 2, lab, fontsize=8)
plt.xlabel("error strength (%)"); plt.ylabel("energy error (mHa)"); plt.legend(); plt.grid(alpha=.3)
plt.title("How much noise does +91 mHa take?"); plt.show()

slope_dep = (COEF["II"] - E_vqe)
print(f"depolarizing: +91.5 mHa needs p ≈ {0.0915 / slope_dep:.1%};  +48.5 mHa needs p ≈ {0.0485 / slope_dep:.1%}")
print(f"readout only: +91.5 mHa needs ε ≈ {100 * ps[np.argmin(abs(dE_ro - 0.0915))]:.1f} % per qubit")
```


    
![png](09A_vqe_followup_files/09A_vqe_followup_6_0.png)
    


    depolarizing: +91.5 mHa needs p ≈ 11.4%;  +48.5 mHa needs p ≈ 6.0%
    readout only: +91.5 mHa needs ε ≈ 5.5 % per qubit
    

## 3. The suspects: which qubits, and how good are they?

**Theory: the layout decides the error rates.**
The transpiler (optimization level 3) chooses physical qubits using the backend's reported error rates *at transpile time*. But calibrations are snapshots:
- a qubit can drift between calibrations;
- a **TLS** (two-level-system defect) can suddenly couple to it and ruin its T1 for hours;
- some errors (coherent over-rotations, crosstalk, leakage) don't appear in the reported numbers at all.

A useful check: pick the **best-calibrated pair yourself**. Score every connected pair by its CZ error plus both readout errors plus both `sx` errors, and force the layout with `initial_layout`.

**This cell:** connects to IBM (free) and loads **ibm_fez** specifically, to reproduce notebook 09. It transpiles the circuit as notebook 09 did (seed 7, automatic layout) and with the best-scoring pair, then prints each layout's calibration against the chip's medians.
⚠️ This is *today's* calibration. The 09 job ran on 2026-12-13, so the automatic layout may differ now.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService

service = QiskitRuntimeService()
hw = service.backend("ibm_fez")
tgt, props = hw.target, hw.properties()

def qerr(op, q):
    p = tgt[op].get((q,))
    return p.error if p is not None and p.error is not None else np.nan

def pair_score(a, b):
    return tgt["cz"][(a, b)].error + props.readout_error(a) + props.readout_error(b) + qerr("sx", a) + qerr("sx", b)

pairs = [k for k, v in tgt["cz"].items() if v is not None and v.error is not None and v.error < 1]
best_pair = min(pairs, key=lambda k: pair_score(*k))

layouts = {
    "auto (as in 09)": generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7).run(vqe_final),
    "best-calibrated pair": generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7,
                                                         initial_layout=list(best_pair)).run(vqe_final),
}
med = lambda f, qs: np.nanmedian([f(q) for q in qs])
allq = range(hw.num_qubits)
print(f"chip medians: readout {med(props.readout_error, allq):.4f} | sx {med(lambda q: qerr('sx', q), allq):.5f} | "
      f"cz {np.median([tgt['cz'][k].error for k in pairs]):.4f} | T1 {med(lambda q: tgt.qubit_properties[q].t1, allq) * 1e6:.0f} µs\n")
for name, isa in layouts.items():
    qs = isa.layout.final_index_layout()
    cz = tgt["cz"].get(tuple(qs)) or tgt["cz"].get(tuple(qs[::-1]))
    print(f"{name}: physical qubits {qs}, CZ error {cz.error:.4f}")
    for q in qs:
        print(f"   q{q}: readout {props.readout_error(q):.4f} (P(0|1) {props.qubit_property(q)['prob_meas0_prep1'][0]:.4f}), "
              f"sx {qerr('sx', q):.5f}, T1 {tgt.qubit_properties[q].t1 * 1e6:.0f} µs, T2 {tgt.qubit_properties[q].t2 * 1e6:.0f} µs")
```

    chip medians: readout 0.0103 | sx 0.00030 | cz 0.0025 | T1 150 µs
    
    auto (as in 09): physical qubits [132, 131], CZ error 0.0018
       q132: readout 0.0042 (P(0|1) 0.0066), sx 0.00017, T1 154 µs, T2 235 µs
       q131: readout 0.0948 (P(0|1) 0.1238), sx 0.00010, T1 217 µs, T2 190 µs
    best-calibrated pair: physical qubits [143, 144], CZ error 0.0022
       q143: readout 0.0057 (P(0|1) 0.0100), sx 0.00024, T1 137 µs, T2 128 µs
       q144: readout 0.0028 (P(0|1) 0.0046), sx 0.00031, T1 139 µs, T2 188 µs
    

## 4. Prediction from today's noise model (free)

**Theory: a live noise model.**
`AerSimulator.from_backend(hw)` builds a noise model from the **live** backend's current calibration (not the FakeFez snapshot): depolarizing gate errors, thermal relaxation and readout errors on the exact qubits used.
- If it predicts something close to the hardware result, the calibration explains the error.
- If it predicts far less, the culprit is noise the calibration doesn't report: coherent errors, crosstalk, drift or TLS defects.

**This cell:** for both layouts, estimates the energy and each term with the live noise model (`BackendEstimatorV2`, precision 0.01) and prints the energy error in mHa.


```python
from qiskit.primitives import BackendEstimatorV2
from qiskit_aer import AerSimulator

live_sim = AerSimulator.from_backend(hw)
pred_est = BackendEstimatorV2(backend=live_sim, options={"default_precision": 0.01, "seed_simulator": 1})

def term_table(evs, label):
    print(f"{label:<34} E error {1000 * (evs[0] - E0):>+7.1f} mHa | " +
          " | ".join(f"{t} {v:+.3f} ({1000 * COEF[t] * (v - iv):+.1f})" for t, v, iv in zip(TERMS, evs[1:], ideal[1:])))

term_table(ideal, "ideal")
predicted = {}
for name, isa in layouts.items():
    evs = pred_est.run([(isa, [o.apply_layout(isa.layout) for o in OBS])]).result()[0].data.evs
    predicted[name] = evs
    term_table(evs, f"predicted, {name}")
print("\n(each term shows <P>, and in brackets its contribution to the energy error in mHa)")
```

    ideal                              E error    +0.0 mHa | IZ -0.975 (+0.0) | ZI +0.975 (-0.0) | ZZ -1.000 (-0.0) | XX -0.222 (+0.0)
    

    predicted, auto (as in 09)         E error   +84.0 mHa | IZ -0.964 (+4.6) | ZI +0.786 (+75.1) | ZZ -0.794 (-2.3) | XX -0.185 (+6.6)
    

    predicted, best-calibrated pair    E error   +10.9 mHa | IZ -0.955 (+8.1) | ZI +0.964 (+4.3) | ZZ -0.975 (-0.3) | XX -0.228 (-1.1)
    
    (each term shows <P>, and in brackets its contribution to the energy error in mHa)
    

## 5. Test on hardware (three small jobs on ibm_fez)

**The experiment.** One Estimator job per resilience level (0, 1, 2), each with two PUBs: the automatic layout and the best-calibrated pair. Each PUB measures the energy plus the 4 terms separately.
The terms share measurement bases with the energy (IZ, ZI and ZZ in the Z basis; XX in the X basis), so measuring them separately costs no extra circuits.
- Level 0 re-runs notebook 09's raw measurement: **does +91 mHa reproduce?** If not, the 09 result was a bad moment (drift).
- Comparing the two layouts tests **"bad qubits"**.
- Comparing the levels tests **"readout"** (level 1) and **"gate noise"** (level 2).
- The term breakdown shows **where** the error sits.

**Cost.** Per job: 2 PUBs × 2 bases × about 4,400 shots (precision 0.015), roughly 7 s at levels 0 and 1, and about 15 s at level 2 (2.2×, measured in notebook 08). About **30 s** in total.

**This cell:** shows the budget and the level-0 estimate.


```python
from qnotes import show_usage, estimate_cost, run_estimator_cached, print_job_cost

PRECISION = 0.015
show_usage(service)
estimate_cost(n_circuits=2 * 2, shots_per_circuit=int(np.ceil(1 / PRECISION**2)));
```

    QPU time used in the last 28 days: 153 s of 600 s (447 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    4 circuits x 4445 shots = 17,780 shots -> roughly 7 s of QPU time
    

**This cell:** reloads or submits the three jobs (set the switches) on **ibm_fez**, then prints a term-by-term table for every level and layout, next to the live-model predictions and notebook 09's original numbers, and records each job's cost.

**How to read it:**
- If the automatic layout is much worse than the best pair, it's the qubits.
- If level 1 closes most of the gap, it's readout.
- If only level 2 helps, it's gate noise.
- If the IZ/ZI terms carry the error, something's wrong with single-qubit populations (T1, readout). If XX does, it's coherence (T2, phase errors).


```python
RUN_LEVELS = {0: False, 1: False, 2: False}   # set True per level to submit once (saved labels reload either way)
CAPS = {0: 45, 1: 45, 2: 90}
pubs = [(isa, [o.apply_layout(isa.layout) for o in OBS]) for isa in layouts.values()]

hw_results = {}
for level, run in RUN_LEVELS.items():
    job, backend_name = run_estimator_cached(service, f"09A-level{level}", pubs, run=run, precision=PRECISION,
                                             resilience_level=level, max_seconds=CAPS[level],
                                             backend=hw, transpile=False)
    if job is not None:
        hw_results[level] = [r.data.evs for r in job.result()]
        print_job_cost(job)

print("\nnotebook 09 (ibm_fez, total energy only): level 0 +91.5 mHa, level 1 +48.5 mHa\n")
term_table(ideal, "ideal")
for name in layouts:
    term_table(predicted[name], f"predicted, {name}")
for level, res in hw_results.items():
    for name, evs in zip(layouts, res):
        term_table(evs, f"hw level {level}, {name}")
```

    Reusing saved job '09A-level0' (dcfdphd97ukc738tomhg): no QPU time spent.
    

    QPU time charged for this job: 7 s
    Session-log line: hardware `09A-level0` on ibm_fez (job `dcfdphd97ukc738tomhg`, ran 2026-12-13 17:58 UTC), cost 7 s.
    Reusing saved job '09A-level1' (dcfdpqt97ukc738tomsg): no QPU time spent.
    

    QPU time charged for this job: 8 s
    Session-log line: hardware `09A-level1` on ibm_fez (job `dcfdpqt97ukc738tomsg`, ran 2026-12-13 17:59 UTC), cost 8 s.
    Reusing saved job '09A-level2' (dcfdpudorb1c738v3i00): no QPU time spent.
    

    C:\Users\arnal\source\repos\quantum-notes\.venv\Lib\site-packages\qiskit_mitigation\zne\extrapolation.py:215: UserWarning: No positive, finite standard errors were found; falling back to an unweighted fit for extrapolation.
      fit_stds = _clamp_degenerate_stds(y_std)
    C:\Users\arnal\source\repos\quantum-notes\.venv\Lib\site-packages\qiskit_mitigation\zne\extrapolation.py:215: UserWarning: No positive, finite standard errors were found; falling back to an unweighted fit for extrapolation.
      fit_stds = _clamp_degenerate_stds(y_std)
    

    QPU time charged for this job: 18 s
    Session-log line: hardware `09A-level2` on ibm_fez (job `dcfdpudorb1c738v3i00`, ran 2026-12-13 17:59 UTC), cost 18 s.
    
    notebook 09 (ibm_fez, total energy only): level 0 +91.5 mHa, level 1 +48.5 mHa
    
    ideal                              E error    +0.0 mHa | IZ -0.975 (+0.0) | ZI +0.975 (-0.0) | ZZ -1.000 (-0.0) | XX -0.222 (+0.0)
    predicted, auto (as in 09)         E error   +84.0 mHa | IZ -0.964 (+4.6) | ZI +0.786 (+75.1) | ZZ -0.794 (-2.3) | XX -0.185 (+6.6)
    predicted, best-calibrated pair    E error   +10.9 mHa | IZ -0.955 (+8.1) | ZI +0.964 (+4.3) | ZZ -0.975 (-0.3) | XX -0.228 (-1.1)
    hw level 0, auto (as in 09)        E error   +92.0 mHa | IZ -0.889 (+34.3) | ZI +0.843 (+52.8) | ZZ -0.906 (-1.1) | XX -0.189 (+6.0)
    hw level 0, best-calibrated pair   E error   +37.2 mHa | IZ -0.939 (+14.4) | ZI +0.934 (+16.2) | ZZ -0.950 (-0.6) | XX -0.182 (+7.1)
    hw level 1, auto (as in 09)        E error   +34.6 mHa | IZ -0.899 (+30.3) | ZI +0.961 (+5.7) | ZZ -1.047 (+0.5) | XX -0.233 (-2.0)
    hw level 1, best-calibrated pair   E error   +29.4 mHa | IZ -0.937 (+15.2) | ZI +0.935 (+15.8) | ZZ -0.965 (-0.4) | XX -0.228 (-1.1)
    hw level 2, auto (as in 09)        E error   +32.1 mHa | IZ -0.914 (+24.5) | ZI +0.949 (+10.2) | ZZ -1.046 (+0.5) | XX -0.239 (-3.1)
    hw level 2, best-calibrated pair   E error    +2.6 mHa | IZ -0.955 (+7.9) | ZI +0.981 (-2.3) | ZZ -0.987 (-0.1) | XX -0.238 (-2.9)
    

## Conclusions (hardware, 2026-12-13)
**Mystery solved (mostly): the automatic layout was the problem, not the algorithm.** The exact energy is $-1.857275$ Ha; errors are in mHa.

| ibm_fez, 2026-12-13 | auto layout (q132, q131) | best-calibrated pair (q143, q144) |
|---|---|---|
| live-noise prediction | +84.0 | +10.9 |
| level 0 (raw) | **+92.0** | +37.2 |
| level 1 (TREX) | +34.6 | +29.4 |
| level 2 (TREX + ZNE) | +32.1 | **+2.6** |

1. **It reproduces.** The automatic layout's raw error (+92.0 mHa) matches notebook 09's +91.5 mHa, so 09 was not a bad moment.
2. **Readout on q131 was the largest single cause.** Its 9.5 % readout error put +52.8 mHa into the ZI term. TREX removed it (ZI +52.8 → +5.7 mHa), as the error budget predicted (~5 % readout error ≈ +90 mHa).
3. **The auto layout had a second, non-readout problem.** The IZ term (q132) stayed off by +30 mHa after TREX and still +24.5 mHa after ZNE. q132's reported numbers were fine, so this is noise the calibration doesn't show (drift, a TLS defect, or a coherent error that ZNE's noise amplification doesn't scale). The live model's +84 mHa matched the total, but it put the error in the wrong place: mostly on ZI, with almost nothing on IZ.
4. **On the best pair, the error is gate noise.** TREX helped little (+37.2 → +29.4), and ZNE closed nearly all of it, to **+2.6 mHa**, close to chemical accuracy (1.6 mHa). The live model under-predicted the raw error (+10.9 vs +37.2), so calibration data underestimates real noise even on good qubits.
5. **Lessons:**
   - Check the physical qubits before trusting a result.
   - Pin layouts by calibration score.
   - Measure the terms separately to localize errors.
   - Mitigation works best on qubits that aren't broken.

## Exercises (free)
1. Score pairs differently (for example, weight readout error more heavily) and see whether the "best pair" changes.
2. Run the live-noise prediction for the 10 best and the 10 worst pairs. How large is the spread in predicted energy error across the chip?
3. Add a `delay` before the measurements in the ansatz and predict how the energy error grows with idle time. Which term is most sensitive?

## Session log
### 2026-12-13
- Notebook created as a follow-up to 09's VQE result (+91.5 mHa raw, +48.5 mHa with TREX, on ibm_fez). Hardware jobs `09A-level0/1/2` prepared; ran later the same day (see below).
- **Hardware (ibm_fez):**
  - `09A-level0` (job `dcfdphd97ukc738tomhg`, ran 17:58 UTC), 7 s.
  - `09A-level1` (`dcfdpqt97ukc738tomsg`, 17:59 UTC), 8 s.
  - `09A-level2` (`dcfdpudorb1c738v3i00`, 17:59 UTC), 18 s.
  - Results in the conclusions above: the automatic layout reproduced +92.0 mHa; the best pair with level 2 reached +2.6 mHa.
- The notebook file was closed without the hardware outputs saved. It was re-executed from the saved jobs (no QPU time) to restore them.
