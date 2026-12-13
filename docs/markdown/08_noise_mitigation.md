# 08 · Noise and error mitigation
**Goal:** understand where errors on a real chip come from, and the main techniques for *mitigating* them: getting closer to the noise-free answer without error-correcting qubits.
Then measure, on hardware, **how much each level of mitigation helps and what it costs** in QPU time.

Plan: the chip's noise numbers → watching T1 decay → readout error and how to undo it → Pauli twirling → zero-noise extrapolation by hand → the Estimator's resilience levels → hardware: a readout calibration, and the same GHZ observables at resilience levels 0, 1 and 2.
Everything is free except section 7, which is switched off by default. ⚠️ This is the most expensive notebook: roughly 30–40 s in total, run as 4 separate jobs, so the cost of each level can be read off.

**Why this matters for the capstone (notebooks 10–12):**
- **It explains every capstone hardware result.**
  - **Readout error:** the bad qubit q131 in 09A, and the readout correction in 10.
  - **T1/T2 decay:** the contrast loss from 0.98 to 0.87 in 12.
  - **Gate-error accumulation:** QSP's −15 dB floor in 10.
- **TREX and ZNE** (resilience levels 1 and 2) are the tools that brought 09A from +37 mHa to +2.6 mHa.
- The finding that FakeFez is a *snapshot* (and, it turned out, an optimistic one) explains why every capstone pairs a FakeFez rehearsal with a real hardware run.

## 1. The noise sources, in numbers

**Theory: what goes wrong on a superconducting qubit.**
- **Relaxation (T1):** $|1\rangle$ decays to $|0\rangle$ by leaking energy into the environment. The probability of still being in $|1\rangle$ after time $t$ is $e^{-t/T_1}$.
- **Dephasing (T2):** the phase between $|0\rangle$ and $|1\rangle$ randomizes, even without energy loss, because of fluctuating fields. $T_2 \le 2T_1$.
- **Gate errors:** imperfect pulses (wrong angle or phase, *coherent* errors), decoherence during the gate, and **leakage** to a third energy level. Two-qubit gates are the worst.
- **Readout errors:** the measurement signal is misread, more often $1 \to 0$, because the qubit can relax *during* the 1.5 µs measurement.
- **Crosstalk and drift:** gates disturb neighbouring qubits, and all these numbers change from day to day. That's why IBM recalibrates daily.

**This cell:** plots, across all 156 qubits of FakeFez, the spread of T1, T2, single-qubit (`sx`) error, two-qubit (`cz`) error and readout error, with each median.


```python
import numpy as np
import matplotlib.pyplot as plt
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
target, props = fake.target, fake.properties()
nq = fake.num_qubits

def errs(op):
    return np.array([p.error for p in target[op].values() if p is not None and p.error is not None])

data = {
    "T1 (µs)": np.array([target.qubit_properties[q].t1 * 1e6 for q in range(nq)]),
    "T2 (µs)": np.array([target.qubit_properties[q].t2 * 1e6 for q in range(nq)]),
    "sx error": errs("sx"),
    "cz error": errs("cz"),
    "readout error": np.array([props.readout_error(q) for q in range(nq)]),
}
fig, axes = plt.subplots(1, 5, figsize=(16, 3))
for ax, (name, v) in zip(axes, data.items()):
    log = "error" in name
    ax.hist(np.log10(v) if log else v, bins=30, color="C0")
    ax.axvline(np.log10(np.median(v)) if log else np.median(v), color="k", ls=":")
    ax.set_title(f"{name}\nmedian {np.median(v):.3g}"); ax.set_xlabel("log10" if log else "µs")
plt.tight_layout(); plt.show()
```


    
![png](08_noise_mitigation_files/08_noise_mitigation_3_0.png)
    


## 2. Watching T1 decay (FakeFez)

**Theory: a T1 experiment.** Prepare $|1\rangle$, wait a time $t$ (a `delay` instruction), and measure. P(1) should fall as $e^{-t/T_1}$.
Fitting the decay is how T1 is actually measured on hardware. IBM runs experiments like this as part of calibration.
Every idle moment in a circuit costs this kind of decay, which is why depth matters so much, and why waiting through mid-circuit measurements hurt in notebooks 04 and 05.

**This cell:** runs the experiment on FakeFez (whose noise model includes relaxation during delays) for delays from 0 to 400 µs, fits the exponential, and compares the fitted T1 with the value listed for that qubit.


```python
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator

pm_fake = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=7)
sim = AerSimulator.from_backend(fake)
SHOTS = 2000

delays = np.array([0, 25, 50, 100, 150, 200, 300, 400])        # µs
circs = []
for t in delays:
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.delay(int(t), 0, unit="us")
    qc.measure(0, 0)
    circs.append(pm_fake.run(qc))
phys = circs[0].layout.final_index_layout()[0]
res = sim.run(circs, shots=SHOTS, seed_simulator=1).result()
p1 = np.array([res.get_counts(i).get("1", 0) / SHOTS for i in range(len(delays))])

slope, intercept = np.polyfit(delays, np.log(p1), 1)           # log P1 = -t/T1 + const
T1_fit, T1_listed = -1 / slope, target.qubit_properties[phys].t1 * 1e6
fine = np.linspace(0, 400, 200)
plt.plot(delays, p1, "o", label=f"FakeFez, physical qubit {phys}")
plt.plot(fine, np.exp(intercept) * np.exp(-fine / T1_fit), "-", label=f"fit: T1 = {T1_fit:.0f} µs")
plt.xlabel("delay (µs)"); plt.ylabel("P(1)"); plt.legend(); plt.grid(alpha=.3)
plt.title(f"T1 decay (listed T1 = {T1_listed:.0f} µs)"); plt.show()
```


    
![png](08_noise_mitigation_files/08_noise_mitigation_6_0.png)
    


## 3. Readout error, and undoing it

**Theory: the confusion matrix.**
For one qubit, readout error is described by two numbers: $P(0|1)$, the chance of reading 0 when the qubit was 1, and $P(1|0)$, the reverse. Measured probabilities are the true ones multiplied by a **confusion matrix**:

$$\begin{pmatrix} p_0^{\text{meas}} \\ p_1^{\text{meas}} \end{pmatrix} = \begin{pmatrix} 1 - P(1|0) & P(0|1) \\ P(1|0) & 1 - P(0|1) \end{pmatrix} \begin{pmatrix} p_0 \\ p_1 \end{pmatrix}$$

- **Asymmetry:** $P(0|1)$ is usually larger, because a qubit in $|1\rangle$ can relax during the measurement. That's the open question from notebook 04: superdense messages that needed a `1` read on qubit 0 decoded worse.
- **Mitigation:** measure the matrix (prepare $|0\rangle$ and $|1\rangle$ and read them), then multiply the measured probabilities by its **inverse**. For $n$ qubits, the matrix is the tensor product of the single-qubit ones, if errors are independent.
- The inverse can produce slightly negative "probabilities"; that's statistical noise, and it's normal.

**This cell:** prints $P(0|1)$ and $P(1|0)$ from FakeFez's calibration data (chip-wide medians, and how many qubits read 1 → 0 more often), then mitigates a Bell state's measured probabilities by hand with the inverse confusion matrix.


```python
from qiskit_ibm_runtime import SamplerV2 as Sampler

p01 = np.array([props.qubit_property(q)["prob_meas0_prep1"][0] for q in range(nq)])   # read 0 | was 1
p10 = np.array([props.qubit_property(q)["prob_meas1_prep0"][0] for q in range(nq)])   # read 1 | was 0
print(f"median P(read 0 | was 1) = {np.median(p01):.4f}   median P(read 1 | was 0) = {np.median(p10):.4f}")
print(f"qubits where 1 -> 0 is the more likely error: {np.sum(p01 > p10)} of {nq}\n")

bell = QuantumCircuit(2); bell.h(0); bell.cx(0, 1); bell.measure_all()
isa_bell = pm_fake.run(bell)
q0, q1 = isa_bell.layout.final_index_layout()
counts = Sampler(mode=fake).run([isa_bell], shots=8000).result()[0].data.meas.get_counts()
p_meas = np.array([counts.get(b, 0) for b in ("00", "01", "10", "11")]) / 8000   # index = 2*bit1 + bit0

def confusion(q):
    return np.array([[1 - p10[q], p01[q]], [p10[q], 1 - p01[q]]])

A = np.kron(confusion(q1), confusion(q0))         # qubit 1 is the left (more significant) bit
p_mit = np.linalg.solve(A, p_meas)
for label, p in (("measured ", p_meas), ("mitigated", p_mit), ("ideal    ", [0.5, 0, 0, 0.5])):
    print(label, "  ".join(f"{b}: {v:+.4f}" for b, v in zip(("00", "01", "10", "11"), p)))
```

    median P(read 0 | was 1) = 0.0115   median P(read 1 | was 0) = 0.0039
    qubits where 1 -> 0 is the more likely error: 151 of 156
    
    

    measured  00: +0.5014  01: +0.0043  10: +0.0044  11: +0.4900
    mitigated 00: +0.5023  01: +0.0018  10: +0.0015  11: +0.4943
    ideal     00: +0.5000  01: +0.0000  10: +0.0000  11: +0.5000
    

After readout mitigation, the leftover weight on `01` and `10` comes from **gate** errors (the CZ and single-qubit pulses), which readout mitigation can't touch.

## 4. Pauli twirling: making noise simple
**Theory: from coherent errors to random Pauli errors.**
- **Coherent errors**, such as a slightly wrong rotation angle, add up *in amplitude*. After many gates they can build up quadratically and are hard to model.
- **Twirling:** surround each CZ with randomly chosen Pauli gates: $P$ before, and a matching $Q = \text{CZ}\,P\,\text{CZ}^\dagger$ after, so the ideal circuit is unchanged. Average over many random choices.
  The noise then *averages* into a **Pauli channel**: random X, Y, Z errors with fixed probabilities, which add up linearly and are easy to model and extrapolate.
- This works because CZ is a **Clifford** gate: it maps every Pauli to another Pauli. That's what makes a matching $Q$ exist.
- **TREX** (twirled readout error extinction) does the same for measurement: flip qubits with X at random before measuring, then un-flip the bits. Readout error then becomes symmetric, so it simply scales every expectation value by a factor that one calibration measures.
- Twirling is what makes ZNE (next) and other mitigation methods work reliably.

**This cell:** checks that conjugating each of the 16 two-qubit Paulis through a CZ gives another Pauli (up to a sign), and prints the table.


```python
from itertools import product
from qiskit.quantum_info import Pauli

cz = QuantumCircuit(2); cz.cz(0, 1)
rows = []
for a, b in product("IXYZ", repeat=2):
    P = Pauli(a + b)
    Q = P.evolve(cz, frame="s")                     # CZ P CZ^dagger (Schrödinger frame)
    rows.append(f"{a + b} -> {Q.to_label():>4}")
print("CZ maps every two-qubit Pauli to a Pauli (a leading '-' is a sign):")
for i in range(0, 16, 4):
    print("   ".join(rows[i:i + 4]))
```

    CZ maps every two-qubit Pauli to a Pauli (a leading '-' is a sign):
    II ->   II   IX ->   ZX   IY ->   ZY   IZ ->   IZ
    XI ->   XZ   XX ->   YY   XY ->  -YX   XZ ->   XI
    YI ->   YZ   YX ->  -XY   YY ->   XX   YZ ->   YI
    ZI ->   ZI   ZX ->   IX   ZY ->   IY   ZZ ->   ZZ
    

## 5. Zero-noise extrapolation (ZNE), by hand

**Theory: make it worse on purpose, then extrapolate back to zero.**
1. Run the circuit at several **noise levels** $\lambda = 1, 3, 5$. One way is **gate folding**: replace each CZ by CZ·CZ†·CZ ($\lambda = 3$) or CZ·(CZ†·CZ)² ($\lambda = 5$).
   The ideal circuit is unchanged, because CZ† = CZ, but the CZ noise is roughly 3× or 5× bigger.
2. Measure the expectation value at each $\lambda$.
3. **Fit** a curve, linear or exponential, and evaluate it at $\lambda = 0$.

**Limits:**
- ZNE only removes the noise you actually scaled. Folding CZs doesn't scale readout error, so readout must be fixed separately; that's why the Estimator combines ZNE with TREX.
- The answer depends on the fit model.
- Extrapolation **amplifies statistical noise**, so it needs more shots.

**This cell:** on FakeFez, prepares a 6-qubit GHZ state, measures $\langle X^{\otimes 6}\rangle$ and $\langle Z_0 Z_5\rangle$ (both ideally 1) at $\lambda = 1, 3, 5$, and applies three fixes:
1. ZNE alone;
2. readout correction alone (dividing by $\prod_i (1 - P(0|1)_i - P(1|0)_i)$ over the measured qubits, the TREX-style scale factor);
3. both.


```python
from qiskit.primitives import BackendEstimatorV2
from qiskit.quantum_info import SparsePauliOp

def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc

def ghz_observables(n):
    return [SparsePauliOp("X" * n), SparsePauliOp("Z" + "I" * (n - 2) + "Z")]   # both ideally +1

def fold(isa, k):
    """Gate folding: each CZ becomes CZ (CZ CZ)^k, so the noise scale is lambda = 2k + 1."""
    out = isa.copy_empty_like()
    for inst in isa.data:
        out.append(inst)
        if inst.operation.name == "cz":
            for _ in range(2 * k):
                out.append(inst)
    return out

def readout_factor(phys_qubits):
    return np.prod([1 - p01[q] - p10[q] for q in phys_qubits])

n = 6
isa6 = pm_fake.run(ghz(n))
layout = isa6.layout.final_index_layout()
obs6 = [o.apply_layout(isa6.layout) for o in ghz_observables(n)]
factors = [readout_factor(layout), readout_factor([layout[0], layout[-1]])]   # X^6 uses all 6 qubits, Z0Z5 two

lams = np.array([1, 3, 5])
est = BackendEstimatorV2(backend=sim, options={"default_precision": 0.01, "seed_simulator": 1})
evs = np.array([r.data.evs for r in est.run([(fold(isa6, k), obs6) for k in (0, 1, 2)]).result()])   # (lambda, observable)

def zne(values):
    return np.polyval(np.polyfit(lams, values, 1), 0)          # linear fit, evaluated at lambda = 0

print(f"{'observable':<8} | raw (λ=1) | ZNE only | readout only | readout + ZNE | ideal")
for j, name in enumerate(("X^6", "Z0 Z5")):
    v = evs[:, j]
    print(f"{name:<8} | {v[0]:>9.3f} | {zne(v):>8.3f} | {v[0] / factors[j]:>12.3f} | {zne(v / factors[j]):>13.3f} | 1.000")

plt.plot(lams, evs[:, 0] / factors[0], "o", label="⟨X⊗6⟩, readout-corrected")
fine = np.linspace(0, 5, 50)
plt.plot(fine, np.polyval(np.polyfit(lams, evs[:, 0] / factors[0], 1), fine), "--", label="linear fit → λ = 0")
plt.axhline(1, color="k", ls=":", label="ideal")
plt.xlabel("noise scale λ"); plt.ylabel("expectation value"); plt.xlim(-0.2, 5.2); plt.legend(); plt.grid(alpha=.3)
plt.title("Zero-noise extrapolation on FakeFez"); plt.show()
```

    observable | raw (λ=1) | ZNE only | readout only | readout + ZNE | ideal
    X^6      |     0.860 |    0.878 |        0.972 |         0.993 | 1.000
    Z0 Z5    |     0.917 |    0.936 |        0.976 |         0.996 | 1.000
    


    
![png](08_noise_mitigation_files/08_noise_mitigation_14_1.png)
    


## 6. The Estimator's resilience levels, and what they cost

**Theory: mitigation built into the Estimator.** IBM's Estimator bundles these techniques into `resilience_level`:

| level | what it does | cost |
|---|---|---|
| 0 | nothing: raw expectation values | baseline |
| 1 | **TREX**: twirled readout plus a readout calibration | extra calibration circuits; shots spread over twirls |
| 2 | TREX + **ZNE** (noise factors 1, 3, 5) + **gate twirling** | about 3× the circuits, deeper circuits (folding), more shots for the extrapolation's variance |

(There's also PEC, *probabilistic error cancellation*, which is unbiased but has exponential sampling overhead. It isn't in the default levels.)

**The trade-off.** Mitigation reduces the **bias** (the systematic error), but increases the **variance** (the statistical error) and the **QPU time**. Higher levels aren't always better.
Notebook 03's CHSH run used level 0 on purpose: raw numbers, no post-processing.

**The hardware plan:**
- **Job 1, `08-readout`:** a Sampler job that prepares 10 qubits all in 0, then all in 1, and reads them. It measures $P(0|1)$ and $P(1|0)$ per qubit on today's chip, and checks the 1 → 0 asymmetry from notebook 04.
- **Jobs 2–4, `08-res0`, `08-res1`, `08-res2`:** the GHZ observables $\langle X^{\otimes n}\rangle$ and $\langle Z_0 Z_{n-1}\rangle$ for $n = 2, 4, 6, 8$ (all ideally 1), at resilience levels 0, 1 and 2.
  Identical circuits, so the only difference is the mitigation. Separate jobs, so `print_job_cost` reports **each level's actual QPU cost**.

**This cell:** the free rehearsal. It computes the level-0 (raw) values on FakeFez for all four GHZ sizes. FakeFez can't run the runtime's resilience levels locally, so those are hardware-only.


```python
NS = [2, 4, 6, 8]
PRECISION = 0.03                                       # ~1,100 shots per circuit at level 0

def ghz_pubs(pm):
    pubs = []
    for n in NS:
        isa = pm.run(ghz(n))
        pubs.append((isa, [o.apply_layout(isa.layout) for o in ghz_observables(n)]))
    return pubs

fake_pubs = ghz_pubs(pm_fake)
print("CZ counts:", {n: p[0].count_ops().get("cz", 0) for n, p in zip(NS, fake_pubs)})
fake_raw = [r.data.evs for r in BackendEstimatorV2(backend=sim, options={"default_precision": PRECISION}).run(fake_pubs).result()]
print(f"{'n':>2} | FakeFez <X^n> | FakeFez <Z0 Z(n-1)>")
for n, ev in zip(NS, fake_raw):
    print(f"{n:>2} | {ev[0]:>13.3f} | {ev[1]:>18.3f}")
```

    CZ counts: {2: 1, 4: 3, 6: 5, 8: 7}
    

     n | FakeFez <X^n> | FakeFez <Z0 Z(n-1)>
     2 |         0.969 |              0.980
     4 |         0.908 |              0.950
     6 |         0.851 |              0.905
     8 |         0.827 |              0.874
    

## 7. On real hardware (four small jobs)

**Cost.**
- `08-readout`: 2 circuits × 4000 shots, about **4 s**.
- `08-res0`: 4 PUBs × 2 measurement bases × about 1,100 shots, about **5 s**.
- `08-res1` and `08-res2` cost more. *How much more* is exactly what this notebook measures, so each job has a generous cap (60 s and 120 s). Expect roughly 30–40 s in total.

Everything goes through the `run_*_cached` helpers, so a saved label always reloads for free.

**This cell:** connects (free), shows the budget, and prints the estimates for the readout job and for level 0.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, run_estimator_cached, print_job_cost

service = QiskitRuntimeService()
show_usage(service)
print("08-readout:"); estimate_cost(2, 4000)
print("08-res0 (level 0):"); estimate_cost(2 * len(NS), int(np.ceil(1 / PRECISION**2)));
```

    QPU time used in the last 28 days: 91 s of 600 s (509 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    08-readout:
    2 circuits x 4000 shots = 8,000 shots -> roughly 4 s of QPU time
    08-res0 (level 0):
    8 circuits x 1112 shots = 8,896 shots -> roughly 5 s of QPU time
    

**Theory: reading a calibration job.**
The first circuit prepares all 10 qubits in $|0\rangle$; any `1` that's read out is a $P(1|0)$ error. The second prepares $|1\rangle$; any `0` is a $P(0|1)$ error. Counting bit by bit gives both numbers for each of the 10 physical qubits.

**This cell:** runs or reloads `08-readout` and prints the per-qubit error rates and the asymmetry.


```python
RUN_READOUT = False      # set True to submit once (the saved label reloads either way)
NQ_READOUT = 10

hw = service.least_busy(operational=True, simulator=False)       # free: picks a chip, sends nothing
pm_hw = generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7)
prep0 = QuantumCircuit(NQ_READOUT); prep0.measure_all()
prep1 = QuantumCircuit(NQ_READOUT); prep1.x(range(NQ_READOUT)); prep1.measure_all()
ro_circuits = [pm_hw.run(prep0), pm_hw.run(prep1)]

job, backend_name = run_sampler_cached(service, "08-readout", ro_circuits, run=RUN_READOUT, shots=4000,
                                       max_seconds=30, backend=hw, transpile=False)
if job is not None:
    r0, r1 = job.result()
    def bit_rates(counts, value):
        shots = sum(counts.values())
        return np.array([sum(c for b, c in counts.items() if b[-1 - i] == value) / shots for i in range(NQ_READOUT)])
    e10 = bit_rates(r0.data.meas.get_counts(), "1")     # read 1 | prepared 0
    e01 = bit_rates(r1.data.meas.get_counts(), "0")     # read 0 | prepared 1
    print(f"{'circuit qubit':>13} | P(read 1 | was 0) | P(read 0 | was 1)")
    for i in range(NQ_READOUT):
        print(f"{i:>13} | {e10[i]:>17.4f} | {e01[i]:>17.4f}")
    print(f"\nmedians: P(1|0) = {np.median(e10):.4f}, P(0|1) = {np.median(e01):.4f};  "
          f"1 -> 0 is the larger error on {np.sum(e01 > e10)} of {NQ_READOUT} qubits")
    print_job_cost(job)
```

    Reusing saved job '08-readout' (dcfd16597ukc738tnohg): no QPU time spent.
    

    circuit qubit | P(read 1 | was 0) | P(read 0 | was 1)
                0 |            0.0015 |            0.0057
                1 |            0.0018 |            0.0050
                2 |            0.0025 |            0.0040
                3 |            0.0030 |            0.0103
                4 |            0.0015 |            0.0063
                5 |            0.0008 |            0.0060
                6 |            0.0020 |            0.0070
                7 |            0.0015 |            0.0055
                8 |            0.0015 |            0.0063
                9 |            0.0005 |            0.0100
    
    medians: P(1|0) = 0.0015, P(0|1) = 0.0061;  1 -> 0 is the larger error on 10 of 10 qubits
    QPU time charged for this job: 4 s
    Session-log line: hardware `08-readout` on ibm_fez (job `dcfd16597ukc738tnohg`, ran 2026-12-13 17:06 UTC), cost 4 s.
    

**This cell:** runs or reloads the three resilience-level jobs. Each one is transpiled against the live chip with the same seed, so the circuits are identical.
It then plots $\langle X^{\otimes n}\rangle$ and $\langle Z_0 Z_{n-1}\rangle$ against $n$ for every level that has run (with error bars, and FakeFez's raw values for comparison), and prints each job's actual cost.

**What to look for:**
- How far below 1 are the raw (level 0) values, and how fast do they fall with $n$?
- How much do levels 1 and 2 restore?
- Do the error bars grow with the level?
- What did each level cost in QPU seconds?


```python
RUN_LEVELS = {0: False, 1: False, 2: False}   # set True per level to submit once (saved labels reload either way)
CAPS = {0: 45, 1: 60, 2: 120}

hw_pubs = ghz_pubs(pm_hw)
level_results = {}
for level, run in RUN_LEVELS.items():
    job, backend_name = run_estimator_cached(service, f"08-res{level}", hw_pubs, run=run, precision=PRECISION,
                                             resilience_level=level, max_seconds=CAPS[level],
                                             backend=hw, transpile=False)
    if job is not None:
        res = job.result()
        level_results[level] = (np.array([r.data.evs for r in res]), np.array([r.data.stds for r in res]))
        print_job_cost(job)

if level_results:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for j, (ax, name) in enumerate(zip(axes, ("⟨X⊗n⟩", "⟨Z0 Z(n-1)⟩"))):
        ax.plot(NS, [ev[j] for ev in fake_raw], "k^--", mfc="none", label="FakeFez, raw")
        for level, (evs, stds) in level_results.items():
            ax.errorbar(NS, evs[:, j], yerr=stds[:, j], fmt="o-", capsize=3, label=f"{backend_name}, level {level}")
        ax.axhline(1, color="k", ls=":")
        ax.set_title(name); ax.set_xlabel("GHZ size n"); ax.grid(alpha=.3)
    axes[0].set_ylabel("expectation value (ideal 1)"); axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    for level, (evs, stds) in level_results.items():
        print(f"level {level}: <X^n> = {np.round(evs[:, 0], 3)}  ± {np.round(stds[:, 0], 3)}")
```

    Reusing saved job '08-res0' (dcfd5lfamn1s73asorhg): no QPU time spent.

    
    

    QPU time charged for this job: 5 s
    Session-log line: hardware `08-res0` on ibm_fez (job `dcfd5lfamn1s73asorhg`, ran 2026-12-13 17:16 UTC), cost 5 s.
    Reusing saved job '08-res1' (dcfd60dorb1c738v2oug): no QPU time spent.
    

    QPU time charged for this job: 5 s
    Session-log line: hardware `08-res1` on ibm_fez (job `dcfd60dorb1c738v2oug`, ran 2026-12-13 17:16 UTC), cost 5 s.
    Reusing saved job '08-res2' (dcfd63597ukc738tnuig): no QPU time spent.
    

    QPU time charged for this job: 11 s
    Session-log line: hardware `08-res2` on ibm_fez (job `dcfd63597ukc738tnuig`, ran 2026-12-13 17:17 UTC), cost 11 s.
    


    
![png](08_noise_mitigation_files/08_noise_mitigation_24_5.png)
    


    level 0: <X^n> = [0.919 0.827 0.833 0.737]  ± [0.012 0.017 0.017 0.02 ]
    level 1: <X^n> = [1.038 1.041 0.961 0.944]  ± [0.01  0.017 0.022 0.015]
    level 2: <X^n> = [1.058 1.116 1.013 1.045]  ± [0.002 0.    0.009 0.039]
    

## Exercises (free)
1. Run the T1 experiment on three different qubits (change the `initial_layout` in the pass manager). Do the fitted T1s match the listed ones?
2. Repeat the by-hand ZNE with an **exponential** fit (fit $\log$ of the values). Is it closer to 1 than the linear fit? When could an exponential fit be dangerous?
3. Apply full confusion-matrix readout mitigation to the 4 Bell measurements of notebook 03. How much do the probabilities change?
4. Using the hardware costs you measured, what would `08-res2` cost for GHZ sizes up to 20? Is it worth it?

## Session log
### 2026-12-13
- Notebook written: noise statistics, T1 decay, readout confusion matrix and mitigation, Pauli twirling, ZNE by hand, resilience levels, FakeFez rehearsal.
- FakeFez readout calibration: median P(0|1) = 1.15 %, P(1|0) = 0.39 %; **1 → 0 is the larger error on 151 of 156 qubits**. That supports the notebook 04 hypothesis (superdense messages needing a `1` read decoded worse).
- Bell state readout mitigation (confusion-matrix inverse): wrong outcomes 01/10 dropped from 0.45 % / 0.40 % to 0.21 % / 0.11 %. What's left is gate error.
- Pauli twirling: verified that CZ maps all 16 two-qubit Paulis to Paulis (Clifford property).
- ZNE by hand, GHZ-6 on FakeFez (λ = 1, 3, 5 by CZ folding):

  | observable | raw | ZNE only | readout only | readout + ZNE | ideal |
  |---|---|---|---|---|---|
  | ⟨X⊗6⟩ | 0.860 | 0.878 | 0.972 | **0.993** | 1 |
  | ⟨Z0 Z5⟩ | 0.917 | 0.936 | 0.976 | **0.996** | 1 |

  ZNE alone barely helps, because folding CZs doesn't scale readout error. Combined with readout correction it almost reaches the ideal. That's why the Estimator pairs ZNE with TREX.
- Gotcha: `Pauli.evolve` takes a circuit or Clifford, not an `Operator` (`QiskitError: Invalid input data for Pauli`).
- FakeFez raw GHZ values for n = 2/4/6/8: ⟨X^n⟩ 0.966 / 0.908 / 0.867 / 0.745; ⟨Z0 Z(n-1)⟩ 0.977 / 0.960 / 0.915 / 0.901.
- Hardware jobs prepared: `08-readout` (~4 s), `08-res0` (~5 s), `08-res1`, `08-res2` (costs to be measured; caps 60 / 120 s); **all four ran the same day, see below**.
- **Hardware, `08-readout`** on **ibm_fez** (job `dcfd16597ukc738tnohg`, ran 17:06 UTC), cost **4 s**. Median P(1|0) = 0.15 %, **P(0|1) = 0.61 %**. 1 → 0 is the larger error on **10 of 10 qubits** (up to 1.0 %). **This confirms the notebook 04 hypothesis on real hardware.**
- **Hardware, resilience levels** on **ibm_fez** (all ran 17:16–17:17 UTC), GHZ n = 2 / 4 / 6 / 8, all ideally 1:

  | level | job | cost | ⟨X^n⟩ | ⟨Z0 Z(n-1)⟩ |
  |---|---|---|---|---|
  | 0 (raw) | `dcfd5lfamn1s73asorhg` | **5 s** | 0.919 / 0.827 / 0.833 / 0.737 | 0.858 / 0.795 / 0.842 / 0.772 |
  | 1 (TREX) | `dcfd60dorb1c738v2oug` | **5 s** | 1.038 / 1.041 / 0.961 / 0.944 | 0.964 / 0.815 / 0.922 / 0.778 |
  | 2 (TREX + ZNE + twirling) | `dcfd63597ukc738tnuig` | **11 s** | 1.058 / 1.116 / 1.013 / 1.045 | 0.966 / 0.847 / 0.956 / 0.832 |
  | FakeFez raw | | | 0.966 / 0.908 / 0.867 / 0.745 | 0.977 / 0.960 / 0.915 / 0.901 |

  - **Level 1 (TREX) was free:** the same 5 s as level 0, and it lifted ⟨X^n⟩ by 0.12–0.21. It's the best value for money.
  - **Level 2 cost 2.2×** (11 s) and pushed ⟨X^n⟩ *above* 1, up to 1.116, which is physically impossible. So **mitigation can overshoot**: extrapolation trades bias for variance. Its reported standard errors (0.000–0.009 for n ≤ 6) are clearly too small; don't trust error bars on extrapolated values.
  - ⟨Z0 Z(n-1)⟩ for n = 4 and 8 stayed around 0.8 at *every* level. Open question: something not fixed by readout mitigation or CZ folding, perhaps a poor qubit at the chain's ends, or errors in the single-qubit gates (not folded)?
  - Total for the 4 jobs: 25 s.
- Re-executed the notebook afterwards to save the hardware output (jobs reloaded, no QPU time).
