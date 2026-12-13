# 05 · Error correction: the repetition code
**Goal:** protect a qubit from errors by spreading it over several qubits, then find and fix errors *without ever looking at the protected state*.
This is the idea behind every fault-tolerant quantum computer.

Plan: why quantum error correction looks impossible → the classical repetition code → the 3-qubit bit-flip code (encoding, syndrome measurement, correction with `if_test`) → the logical error rate → phase errors and the phase-flip code → where this leads (the Shor code, the surface code) → FakeFez → one hardware job: *does correction undo injected errors on a real chip?*
Everything is free except the last section, which is switched off by default.

**Why this matters for the capstone (notebooks 10–12):**
- The capstones run on **unprotected physical qubits**. This notebook shows why: the encoded qubit was still *below break-even* on today's hardware. Every capstone error (QSP's noise floor, 12's contrast loss, 11's lost $P_d$) is raw physical error, handled by qubit selection and mitigation, not by correction.
- **Majority voting** over repeated noisy copies is the same idea as **integrating many probes** in quantum illumination (11): count detections over $N$ probes against a threshold, i.e. binary integration in radar terms.
- Syndrome measurement and `if_test` correction reuse the dynamic-circuit tools needed for the adaptive phase estimation of 12.

## 1. Why quantum error correction looks impossible
Classical computers fight noise by **copying**: store a bit three times and take a majority vote. Quantum information seems to rule that out, for three reasons:
1. **No cloning** (notebook 04): you can't copy an unknown state $\alpha|0\rangle + \beta|1\rangle$.
2. **Measurement destroys superpositions.** Checking a qubit to see whether it's still correct collapses it.
3. **Errors are continuous.** A qubit can drift by any small angle, not just flip.

The way out, found in 1995–96 (Shor, Steane):
1. **Spread** the information over several qubits with entanglement, instead of copying it.
2. **Measure only parities**, such as "do qubits 0 and 1 agree?". A parity says *where* an error is, but nothing about $\alpha$ or $\beta$.
3. Measuring the parity also forces any small drift to become either "no error" or "a full flip", which can then be fixed. In effect, **measuring the syndrome discretizes the errors.**

## 2. The classical repetition code

**Theory: majority voting.**
Send each bit three times: 0 → 000, 1 → 111. If each copy flips independently with probability $p$, the majority vote fails only when 2 or 3 copies flip:

$$p_L = 3p^2(1-p) + p^3 = 3p^2 - 2p^3 .$$

- For small $p$, $p_L \approx 3p^2$, which is far smaller than $p$. For example, $p = 0.01$ gives $p_L \approx 0.0003$.
- The code helps only while $p < \tfrac12$, the **break-even point**. Above that, voting makes things worse.

The quantum codes in this notebook have exactly the same formula, for one type of error at a time.

**This cell:** simulates the majority vote with random numbers (100,000 trials per value of $p$) and compares it with the formula.


```python
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
ps = np.linspace(0, 0.6, 13)
trials = 100_000
mc = [(rng.random((trials, 3)) < p).sum(axis=1).__ge__(2).mean() for p in ps]   # 2+ flips -> vote fails

fine = np.linspace(0, 0.6, 200)
plt.plot(fine, fine, "k--", lw=1, label="no code: $p$")
plt.plot(fine, 3 * fine**2 - 2 * fine**3, "C0-", label="3-bit code: $3p^2 - 2p^3$")
plt.plot(ps, mc, "C0o", label="majority vote, simulated")
plt.axvline(0.5, color="0.6", ls=":", label="break-even $p = 1/2$")
plt.xlabel("error probability per bit $p$"); plt.ylabel("logical error $p_L$"); plt.legend(); plt.grid(alpha=.3)
plt.show()
```


    
![png](05_error_correction_files/05_error_correction_4_0.png)
    


## 3. The 3-qubit bit-flip code: encoding

**Theory: entangle, don't copy.**
Encode one *logical* qubit into three *physical* (data) qubits with two CX gates:

$$\alpha|0\rangle + \beta|1\rangle \;\longrightarrow\; \alpha|000\rangle + \beta|111\rangle \;=\; \alpha|0_L\rangle + \beta|1_L\rangle .$$

This is **not** three copies. Three copies would be $(\alpha|0\rangle + \beta|1\rangle)^{\otimes 3}$, which also contains terms like $|001\rangle$ and $|011\rangle$.
The encoded state is a GHZ-like superposition (notebook 03): the information sits in the *correlations*, and no single qubit holds it.

**This cell:** encodes a "random" state and compares its amplitudes with those of three copies, to show they're different.


```python
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import Statevector

def prepare(qc, q, theta, phi):
    qc.ry(theta, q)
    qc.rz(phi, q)

def unprepare(qc, q, theta, phi):          # the inverse: undo the gates in reverse order
    qc.rz(-phi, q)
    qc.ry(-theta, q)

PSI = (1.1, 0.7)                            # the same "random" state as in notebook 04

enc = QuantumCircuit(3)
prepare(enc, 0, *PSI)
enc.cx(0, 1); enc.cx(0, 2)
one = QuantumCircuit(1); prepare(one, 0, *PSI)
copies = Statevector(one).tensor(Statevector(one)).tensor(Statevector(one))

print("encoded    :", Statevector(enc).draw("text"))
print("3 copies   :", copies.draw("text"))
print("same state?", Statevector(enc).equiv(copies))
```

    encoded    : [0.80083827-0.29232879j,0.        +0.j        ,0.        +0.j        ,
     0.        +0.j        ,0.        +0.j        ,0.        +0.j        ,
     0.        +0.j        ,0.49099812+0.1792283j ]
    3 copies   : [0.30830157-0.53746685j,0.35685648-0.13026278j,0.35685648-0.13026278j,
     0.21879057+0.07986479j,0.35685648-0.13026278j,0.21879057+0.07986479j,
     0.21879057+0.07986479j,0.07105273+0.12386731j]
    same state? False
    

## 4. Finding errors without looking: the syndrome

**Theory: parity checks.**
Suppose one data qubit gets an X (bit-flip) error. Then $|000\rangle$ becomes, for example, $|010\rangle$, and $|111\rangle$ becomes $|101\rangle$. Two parities locate it:
- $s_0$: do $d_0$ and $d_1$ disagree? (the observable $Z_0 Z_1$)
- $s_1$: do $d_1$ and $d_2$ disagree? ($Z_1 Z_2$)

Each parity is copied onto an extra **ancilla** qubit with two CX gates, and only the ancillas are measured, *mid-circuit* (notebook 04).
Both branches, $|000\rangle$ and $|111\rangle$, give the **same** parities, so the measurement reveals the error but nothing about $\alpha, \beta$. The superposition survives.

| error | $s_0$ | $s_1$ | `syn` bitstring ($s_1 s_0$) | fix |
|---|---|---|---|---|
| none | 0 | 0 | `00` | nothing |
| X on $d_0$ | 1 | 0 | `01` | X on $d_0$ |
| X on $d_1$ | 1 | 1 | `11` | X on $d_1$ |
| X on $d_2$ | 0 | 1 | `10` | X on $d_2$ |

**Correction** uses feed-forward: `if_test((syn, value))` compares the whole 2-bit register with an integer ($s_0 + 2 s_1$) and applies the matching X.
Then we **decode** (the encoding CXs in reverse) and check the logical qubit the same way as in notebook 04: undo the preparation, so P(`out` = 0) is the fidelity.

**This cell:** defines `repetition_code()`. It can inject any errors, switch correction on or off, and use the Z basis (bit-flip code) or the X basis (phase-flip code, section 7). It draws the circuit with an X error on $d_1$.


```python
def repetition_code(theta, phi, errors=(), correct=True, basis="Z"):
    """Encode R_Z(phi) R_Y(theta)|0> in 3 data qubits, inject `errors` (e.g. [("x", 1)]),
    measure the syndrome on 2 ancillas, optionally correct, decode, and measure the fidelity bit 'out'."""
    d, a = QuantumRegister(3, "d"), QuantumRegister(2, "a")
    syn, out = ClassicalRegister(2, "syn"), ClassicalRegister(1, "out")
    qc = QuantumCircuit(d, a, syn, out)
    prepare(qc, d[0], theta, phi)
    qc.cx(d[0], d[1]); qc.cx(d[0], d[2])            # encode: a|000> + b|111>
    if basis == "X":
        qc.h(d)                                     # phase-flip code: a|+++> + b|--->
    qc.barrier()
    for gate, q in errors:                          # inject errors on purpose
        getattr(qc, gate)(d[q])
    qc.barrier()
    if basis == "X":
        qc.h(d)                                     # back to the Z frame: a Z error is now an X error
    qc.cx(d[0], a[0]); qc.cx(d[1], a[0])            # a0 = parity of d0, d1  (s0)
    qc.cx(d[1], a[1]); qc.cx(d[2], a[1])            # a1 = parity of d1, d2  (s1)
    qc.measure(a, syn)                              # mid-circuit: only the ancillas
    if correct:
        for value, q in ((1, d[0]), (3, d[1]), (2, d[2])):
            with qc.if_test((syn, value)):
                qc.x(q)
    qc.barrier()
    qc.cx(d[0], d[2]); qc.cx(d[0], d[1])            # decode
    unprepare(qc, d[0], theta, phi)                 # back to |0> if the logical qubit survived
    qc.measure(d[0], out[0])
    return qc

repetition_code(*PSI, errors=[("x", 1)]).draw("mpl", fold=-1)
```




    
![png](05_error_correction_files/05_error_correction_10_0.png)
    



**Theory: what to expect, ideally.**
- **With correction:** any *single* X error is found (the syndrome matches the table) and fixed, so the fidelity is 1.
- **Without correction:** the error survives decoding. Here the decoder happens to move an error on $d_0$ onto the logical qubit, while errors on $d_1$ or $d_2$ end up on the other two qubits and leave $d_0$ alone.
  So "no correction" fails only for an error on $d_0$. The fidelity then becomes $|\langle\psi|X|\psi\rangle|^2$, which isn't 0 for a superposition.

**This cell:** runs every single-error case, with and without correction, on Aer's ideal Sampler. It prints each case's syndrome counts and fidelity.


```python
from qiskit_aer.primitives import SamplerV2 as AerSampler

SHOTS = 2000
ERRORS = {"none": [], "X on d0": [("x", 0)], "X on d1": [("x", 1)], "X on d2": [("x", 2)]}

def fidelity(pub_result):
    return pub_result.data.out.get_counts().get("0", 0) / SHOTS

def syndromes(pub_result):
    return dict(sorted(pub_result.data.syn.get_counts().items()))

keys = [(e, c) for c in (True, False) for e in ERRORS]
res = AerSampler(seed=1).run([repetition_code(*PSI, ERRORS[e], correct=c) for e, c in keys], shots=SHOTS).result()
print(f"{'error':>8} | {'correct?':>8} | {'syndrome counts':<16} | fidelity")
for (e, c), r in zip(keys, res):
    print(f"{e:>8} | {str(c):>8} | {str(syndromes(r)):<16} | {fidelity(r):.3f}")
```

       error | correct? | syndrome counts  | fidelity
        none |     True | {'00': 2000}     | 1.000
     X on d0 |     True | {'01': 2000}     | 1.000
     X on d1 |     True | {'11': 2000}     | 1.000
     X on d2 |     True | {'10': 2000}     | 1.000
        none |    False | {'00': 2000}     | 1.000
     X on d0 |    False | {'01': 2000}     | 0.458
     X on d1 |    False | {'11': 2000}     | 1.000
     X on d2 |    False | {'10': 2000}     | 1.000
    

## 5. The logical error rate

**Theory: from single errors to a logical error rate.**
Let each data qubit suffer an X error independently with probability $p$. There are $2^3 = 8$ error patterns; a pattern with $k$ errors occurs with probability $p^k(1-p)^{3-k}$.
- Patterns with 0 or 1 errors are corrected.
- Patterns with 2 or 3 errors fool the decoder. With two errors, the syndrome points at the *third* qubit, and "fixing" it completes a logical flip, $|0_L\rangle \leftrightarrow |1_L\rangle$.

So $p_L = 3p^2 - 2p^3$, exactly the classical formula.
To make failure unambiguous, this section encodes $|0\rangle$: a logical error then always reads out as `out` = 1.

**This cell:** simulates all 8 patterns exactly, then weights each pattern's failure rate by its probability to get $p_L(p)$, and compares it with the formula and with an unprotected qubit.


```python
from itertools import product

ZERO = (0.0, 0.0)
patterns = list(product([0, 1], repeat=3))           # (error on d0?, d1?, d2?)
res = AerSampler(seed=1).run(
    [repetition_code(*ZERO, [("x", q) for q in range(3) if pat[q]]) for pat in patterns], shots=SHOTS).result()
fails = {pat: 1 - fidelity(r) for pat, r in zip(patterns, res)}
for pat, f in fails.items():
    print(f"errors on {[q for q in range(3) if pat[q]]!s:<10} -> logical failure rate {f:.2f}")

def logical_error(p):
    return sum(f * p ** sum(pat) * (1 - p) ** (3 - sum(pat)) for pat, f in fails.items())

fine = np.linspace(0, 0.6, 200)
plt.plot(fine, fine, "k--", lw=1, label="unprotected qubit: $p$")
plt.plot(fine, [logical_error(p) for p in fine], "C1-", lw=3, alpha=.5, label="bit-flip code (from the 8 simulated patterns)")
plt.plot(fine, 3 * fine**2 - 2 * fine**3, "C0:", label="$3p^2 - 2p^3$")
plt.xlabel("X-error probability per data qubit $p$"); plt.ylabel("logical error $p_L$"); plt.legend(); plt.grid(alpha=.3)
plt.show()
```

    errors on []         -> logical failure rate 0.00

    
    errors on [2]        -> logical failure rate 0.00
    errors on [1]        -> logical failure rate 0.00
    errors on [1, 2]     -> logical failure rate 1.00
    errors on [0]        -> logical failure rate 0.00
    errors on [0, 2]     -> logical failure rate 1.00
    errors on [0, 1]     -> logical failure rate 1.00
    errors on [0, 1, 2]  -> logical failure rate 1.00
    


    
![png](05_error_correction_files/05_error_correction_15_2.png)
    


## 6. Phase errors, and the phase-flip code

**Theory: the bit-flip code is blind to phase errors.**
A Z error on any data qubit maps $\alpha|000\rangle + \beta|111\rangle$ to $\alpha|000\rangle - \beta|111\rangle$. All parities are unchanged, so the syndrome is `00` and nothing gets fixed.
Worse, that one physical Z became a **logical Z**. Any data qubit's Z does the same, so the code even *triples* the phase-error rate.

**The phase-flip code** is the same code in the Hadamard basis. Encode into $\alpha|{+}{+}{+}\rangle + \beta|{-}{-}{-}\rangle$ by applying H to every data qubit after encoding.
Since $HZH = X$, a Z error there looks like an X error once you rotate back, and the same parity checks catch it. The price is that it's now blind to X errors.

**This cell:** builds a table of code (bit-flip or phase-flip) against error (none, X on $d_1$, Z on $d_1$), with correction on. Each code fixes one error type and fails on the other.


```python
codes = {"bit-flip (Z basis)": "Z", "phase-flip (X basis)": "X"}
errs = {"none": [], "X on d1": [("x", 1)], "Z on d1": [("z", 1)]}
keys = [(cname, e) for cname in codes for e in errs]
res = AerSampler(seed=1).run([repetition_code(*PSI, errs[e], basis=codes[c]) for c, e in keys], shots=SHOTS).result()
F = {k: fidelity(r) for k, r in zip(keys, res)}
print(f"{'code':<22}| " + " | ".join(f"{e:>8}" for e in errs))
for c in codes:
    print(f"{c:<22}| " + " | ".join(f"{F[(c, e)]:>8.3f}" for e in errs))
```

    code                  |     none |  X on d1 |  Z on d1
    bit-flip (Z basis)    |    1.000 |    1.000 |    0.207
    phase-flip (X basis)  |    1.000 |    0.216 |    1.000
    

## 7. Where this leads: the Shor code and the surface code
- **Shor's 9-qubit code (1995)** nests the two codes: a phase-flip code whose three qubits are each protected by a bit-flip code. It corrects *any* single-qubit error: X, Z, Y = iXZ, and, because the syndrome measurement discretizes errors, any small rotation too.
- **The surface code** places data and ancilla qubits on a 2-D grid and measures 4-qubit parity checks of both types. It needs only nearest-neighbour gates, which suits fixed-wiring chips like heavy-hex.
  Its key property is a **threshold**: if every physical operation's error rate is below about 1 %, making the grid bigger makes the logical qubit *exponentially* better.
  In 2024 Google reported a surface-code memory whose logical error rate fell as the code grew. That was an experimental demonstration of being below threshold.
- **IBM's direction** (qLDPC "bivariate bicycle" codes) aims to protect many logical qubits with fewer physical ones. That needs longer-range couplers.

**Correction vs. mitigation (notebook 08).**
- **Error correction** removes errors *during* the computation, at the cost of many extra qubits and fast feed-forward. It can, in principle, run arbitrarily long computations.
- **Error mitigation** runs the noisy circuit many times, in clever variations, and *estimates* what the noise-free answer would have been. It needs no extra qubits, but its cost grows exponentially with circuit size.
Today's chips use mitigation; fault-tolerant machines will use correction.

## 8. Rehearse on FakeFez (free)

**Theory: what the real chip adds.**
On hardware the code itself is noisy: 4 syndrome CXs, 4 encoding and decoding CXs (plus SWAPs, since the qubits can't all be neighbours), 2 mid-circuit measurements and feed-forward.
Errors in the syndrome extraction can cause wrong corrections. So there are two separate questions:
1. **Does correction work?** Inject an X error: does the corrected fidelity beat the uncorrected one?
2. **Is the code worth it?** With *no* injected error, is the encoded qubit better than a **bare qubit** that's just prepared and checked? A 3-qubit code on today's hardware is expected to be *below break-even* here: the code adds more errors than it removes. Larger codes and lower error rates are what change that.

The bare qubit has a barrier between its preparation and its check, so the transpiler can't cancel the two.

**This cell:** builds the 9 planned hardware circuits (4 error cases × correction on/off, plus the bare qubit), transpiles them for FakeFez, prints the CZ count, and runs them in one Sampler call. This takes about a minute.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeFez

def bare_qubit(theta, phi):
    q, out = QuantumRegister(1, "q"), ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, out)
    prepare(qc, 0, theta, phi)
    qc.barrier()                                 # stops the transpiler cancelling prepare/unprepare
    unprepare(qc, 0, theta, phi)
    qc.measure(0, out[0])
    return qc

hw_keys = [(e, c) for c in (True, False) for e in ERRORS]
def planned_circuits():
    return [repetition_code(*PSI, ERRORS[e], correct=c) for e, c in hw_keys] + [bare_qubit(*PSI)]

def summarize(results, label):
    F = {k: fidelity(r) for k, r in zip(hw_keys, results)}
    print(f"--- {label}: fidelity P(out = 0) ---")
    print(f"{'error':>8} | corrected | not corrected")
    for e in ERRORS:
        print(f"{e:>8} | {F[(e, True)]:>9.3f} | {F[(e, False)]:>13.3f}")
    bare = fidelity(results[-1])
    print(f"bare qubit (no code, no error): {bare:.3f}")
    return F, bare

fake = FakeFez()
pm_fake = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=7)
isa_fake = [pm_fake.run(c) for c in planned_circuits()]
print("CZ count per code circuit on the chip:", isa_fake[0].count_ops().get("cz", 0),
      "| physical qubits:", isa_fake[0].layout.final_index_layout())
fake_results = Sampler(mode=fake).run(isa_fake, shots=SHOTS).result()
fake_F, fake_bare = summarize(fake_results, "FakeFez")
```

    CZ count per code circuit on the chip: 20 | physical qubits: [143, 136, 144, 142, 145]
    

    --- FakeFez: fidelity P(out = 0) ---
       error | corrected | not corrected
        none |     0.955 |         0.958
     X on d0 |     0.955 |         0.474
     X on d1 |     0.951 |         0.963
     X on d2 |     0.966 |         0.959
    bare qubit (no code, no error): 0.999
    

## 9. On real hardware (one small job)

**Cost.** 9 circuits × 2000 shots = 18,000 shots, roughly **7 s** by the cost model (the 04 dynamic job came in on estimate). The cap is 45 s.

**This cell:** connects (free), shows the budget and prints the estimate.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
show_usage(service)
estimate_cost(n_circuits=len(planned_circuits()), shots_per_circuit=SHOTS);
```

    QPU time used in the last 28 days: 41 s of 600 s (559 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    9 circuits x 2000 shots = 18,000 shots -> roughly 7 s of QPU time
    

**This cell:** transpiles the 9 circuits against the **live** chip, then reloads the saved job, or submits it if `RUN_ON_HARDWARE` is True and the label is new.
It prints the hardware table next to FakeFez's, and the QPU time charged.

**What to look for:**
1. With an X error on $d_0$, does *corrected* clearly beat *not corrected*? That's correction working.
2. In the "none" row, how does the encoded qubit compare with the bare qubit? That's the break-even question.


```python
RUN_ON_HARDWARE = False  # set True to submit once (the saved label reloads either way)
LABEL = "05-repetition"

hw = service.least_busy(operational=True, simulator=False)       # free: picks a chip, sends nothing
pm_hw = generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7)
hw_circuits = [pm_hw.run(c) for c in planned_circuits()]

job, backend_name = run_sampler_cached(service, LABEL, hw_circuits, run=RUN_ON_HARDWARE, shots=SHOTS,
                                       max_seconds=45, backend=hw, transpile=False)
if job is not None:
    print("Status:", job.status(), "(waiting in the queue is free)")
    hw_F, hw_bare = summarize(job.result(), backend_name)
    print()
    summarize(fake_results, "FakeFez (for comparison)")
    print_job_cost(job)
```

    Reusing saved job '05-repetition' (dcfcc9t97ukc738tmv70): no QPU time spent.
    Status: DONE (waiting in the queue is free)
    

    --- ibm_marrakesh: fidelity P(out = 0) ---
       error | corrected | not corrected
        none |     0.832 |         0.854
     X on d0 |     0.814 |         0.465
     X on d1 |     0.847 |         0.863
     X on d2 |     0.828 |         0.856
    bare qubit (no code, no error): 0.992
    
    --- FakeFez (for comparison): fidelity P(out = 0) ---
       error | corrected | not corrected
        none |     0.955 |         0.958
     X on d0 |     0.955 |         0.474
     X on d1 |     0.951 |         0.963
     X on d2 |     0.966 |         0.959
    bare qubit (no code, no error): 0.999
    QPU time charged for this job: 7 s
    

## Exercises (free)
1. Inject *two* X errors (on $d_0$ and $d_1$) with correction on. Which qubit does the decoder "fix", and what happens to the logical state?
2. Inject a small rotation instead of a full flip: copy `repetition_code` and put `qc.rx(0.3, d[1])` in the error slot. Look at the syndrome counts: how often is an error detected? Is the corrected fidelity still 1? (This is the "measurement discretizes errors" idea from section 1.)
3. Combine the two codes into Shor's 9-qubit code (Z-basis triples inside an X-basis code), and check that it corrects X, Z and Y on any single qubit.
4. The bit-flip code turns a Z error on *any* data qubit into a logical Z. If each qubit gets a Z error with probability $q$, what's the logical phase-error rate, compared with $q$ for a bare qubit?

## Session log
### 2026-12-13
- Notebook written: classical repetition code, bit-flip code (encoding, syndrome, correction with `if_test`), logical error rate, phase-flip code, Shor and surface codes, correction vs. mitigation, FakeFez rehearsal.
- Ideal: each single X error gives its own syndrome (`01`, `11`, `10`), and correction restores fidelity 1.000. Without correction, only an error on d0 reaches the logical qubit (0.458 = |⟨ψ|X|ψ⟩|²).
- All 8 error patterns: 0–1 errors are corrected, 2–3 always fail, so p_L = 3p² − 2p³ exactly, the same as the classical repetition code.
- Bit-flip code: X fixed, Z gives fidelity 0.207 (a logical Z). Phase-flip code: Z fixed, X gives 0.216. Each code covers one error type.
- FakeFez (qubits 143/136/144 data, 142/145 ancillas): the code circuit becomes **20 CZs** after routing (8 logical CXs).
  - X on d0: corrected **0.945** vs not corrected **0.475**, so correction works under noise.
  - With no error, the encoded qubit scores 0.967 vs **0.997** for a bare qubit: **below break-even**, as expected for a 3-qubit code on today's error rates.
  - With an X error on d1 or d2, "not corrected" is slightly *better* (0.961 / 0.970 vs 0.950 / 0.959). Noisy syndromes sometimes trigger wrong corrections, and the decoder already keeps those errors off d0.
- Hardware job `05-repetition` prepared (9 circuits × 2000 shots, ~7 s estimated); **it ran the same day, see below**.
- **Hardware:** `05-repetition` on **ibm_marrakesh** (job `dcfcc9t97ukc738tmv70`, run 2026-12-13 16:22 UTC), submitted by me from the notebook. Cost **7 s** (estimated 7 s).

  | error | corrected (hw) | not corrected (hw) | corrected (FakeFez) | not corrected (FakeFez) |
  |---|---|---|---|---|
  | none | 0.832 | 0.854 | 0.955 | 0.958 |
  | X on d0 | **0.814** | **0.465** | 0.955 | 0.474 |
  | X on d1 | 0.847 | 0.863 | 0.951 | 0.963 |
  | X on d2 | 0.828 | 0.856 | 0.966 | 0.959 |
  | bare qubit | 0.992 | | 0.999 | |

  - **Correction works on real hardware:** the injected X on d0 was caught and undone (0.814 vs 0.465).
  - **Correct syndrome 89–91 % of the time** (e.g. no error: `00` in 1821/2000 shots). The 9–11 % wrong syndromes trigger wrong corrections, so "not corrected" scores about 0.02 higher whenever the error stays off d0.
  - **Far below break-even:** the encoded qubit scored about 0.83 vs **0.992** for a bare qubit. Hardware is about 12 points below FakeFez, likely because the three data qubits idle during the 1.5 µs ancilla measurements and FakeFez doesn't model that (same pattern as notebook 04).
  - Lesson: a small code on today's error rates removes fewer errors than it adds. That's why the surface code needs error rates well below threshold and larger code sizes.
- Re-executed the notebook afterwards to save the hardware output (job reloaded, no QPU time).
