# 04 · Dynamic circuits: measure mid-circuit, react, teleport
**Goal:** use measurements *during* a circuit, with classical results steering later gates. This is called **feed-forward**.
Then use it for the two classic protocols that combine entanglement with classical bits: **teleportation** and **superdense coding**.

Plan: mid-circuit measurement and `if_test` → teleportation (with feed-forward, without it, and with no correction at all) → superdense coding → what a mid-circuit measurement costs on the chip → FakeFez → one hardware job that asks: *is feed-forward worth its waiting time?*
Everything is free except the last section, which is switched off by default.

**Why this matters for the capstone (notebooks 10–12):**
- The original Heisenberg phase-estimation experiment (Higgins et al. 2007, the paper reproduced in 12) is **adaptive**: each measurement result changes the basis of the next one. On IBM hardware that's a dynamic circuit, with **mid-circuit measurement plus `if_test` feed-forward**, as here. 12 uses the non-adaptive variant; exercise 4 there sketches the adaptive one.
- Teleportation's **Bell measurement** is the same receiver used in quantum illumination (11).
- The measured cost of a mid-circuit measurement (about 1.5 µs, far longer than a gate) explains why adaptive protocols trade precision against decoherence. That's the same CPI-versus-coherence trade-off that sets the useful $m$ in 12.

## 1. Mid-circuit measurement and feed-forward

**Theory: measuring in the middle.**
So far every measurement came at the end. A **mid-circuit measurement** collapses a qubit partway through. The qubit stays in the circuit, now in $|0\rangle$ or $|1\rangle$ matching the result, and the bit goes into a classical register.
**Feed-forward** means later gates depend on that bit: `with qc.if_test((clbit, 1)):` runs its block only if the bit is 1.
On the chip, the control electronics read the result and decide what to do while the circuit is still running. IBM's Heron chips support this; it's the `if_else` in notebook 02's list of native operations.

**A first example: active reset.** Put a qubit in $|+\rangle$ and measure it: 50 % 0, 50 % 1. If the result was 1, apply X. Either way the qubit is now in $|0\rangle$, ready to reuse.
`qc.reset(q)` does the same thing in one instruction.

**This cell:** builds that circuit with two classical registers: `mid` for the mid-circuit result and `final` for the end. It runs on Aer's ideal Sampler. Each register's bits are read separately: `data.mid`, `data.final`.


```python
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer.primitives import SamplerV2 as AerSampler

mid, final = ClassicalRegister(1, "mid"), ClassicalRegister(1, "final")
active_reset = QuantumCircuit(QuantumRegister(1, "q"), mid, final)
active_reset.h(0)
active_reset.measure(0, mid[0])            # mid-circuit: random 0 or 1
with active_reset.if_test((mid[0], 1)):    # feed-forward: only if we saw 1 ...
    active_reset.x(0)                      # ... flip it back to 0
active_reset.measure(0, final[0])

r = AerSampler(seed=1).run([active_reset], shots=1000).result()[0]
print("mid-circuit result:", r.data.mid.get_counts())
print("final result:      ", r.data.final.get_counts(), " <- always 0")
active_reset.draw("mpl")
```

    mid-circuit result: {'0': 499, '1': 501}
    final result:       {'0': 1000}  <- always 0
    




    
![png](04_dynamic_circuits_files/04_dynamic_circuits_3_1.png)
    



## 2. Quantum teleportation

**Theory: moving a state you can't copy.**
The **no-cloning theorem** says no device can copy an unknown quantum state. Measuring it directly doesn't help either: one measurement gives one bit and destroys the rest.
**Teleportation** still moves a state from Alice's qubit to Bob's, using one shared Bell pair plus **two classical bits**:
1. Alice holds the message qubit $|\psi\rangle$ (qubit 0) and half of a Bell pair (qubit 1). Bob holds the other half (qubit 2).
2. Alice does a Bell measurement on her two qubits (CX, then H, then measure; notebook 03, section 2). This gives two bits $m_0, m_1$.
3. A little algebra shows that Bob's qubit is now $X^{m_1} Z^{m_0}|\psi\rangle$: the message state, with a known Pauli error on it.
4. Alice sends $m_0, m_1$ to Bob. He applies X if $m_1 = 1$, then Z if $m_0 = 1$, and his qubit becomes exactly $|\psi\rangle$.

Nothing travels faster than light: until the two bits arrive, Bob's qubit is completely random to him. Alice's copy is destroyed by her measurement, so no-cloning still holds.

**Checking it worked.** We prepare $|\psi\rangle = R_Z(\varphi)R_Y(\theta)|0\rangle$. At the end, Bob applies the *inverse* preparation, which turns $|\psi\rangle$ back into $|0\rangle$.
So **P(Bob measures 0) is the teleportation fidelity**: 1 for perfect teleportation, and about ½ for a random qubit.

**Three versions:**
- `"dynamic"`: real mid-circuit measurements and feed-forward (`if_test`).
- `"deferred"`: the *deferred-measurement principle* says "measure, then apply X if 1" equals "apply a controlled-X, measure later". So the corrections become CX and CZ gates from Alice's qubits to Bob's, with no mid-circuit measurement.
- `"none"`: no correction, to show the two bits really matter.

**This cell:** defines `teleport()` and draws the dynamic version.


```python
def prepare(qc, q, theta, phi):
    qc.ry(theta, q)
    qc.rz(phi, q)

def unprepare(qc, q, theta, phi):         # the inverse: undo the gates in reverse order
    qc.rz(-phi, q)
    qc.ry(-theta, q)

def teleport(theta, phi, mode="dynamic"):
    """Teleport R_Z(phi) R_Y(theta)|0> from qubit 0 to qubit 2, then undo it on qubit 2 and measure ('out')."""
    q = QuantumRegister(3, "q")
    bell, out = ClassicalRegister(2, "bell"), ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, bell, out)
    prepare(qc, 0, theta, phi)            # the message, on Alice's qubit 0
    qc.h(1); qc.cx(1, 2)                  # Bell pair: qubit 1 (Alice), qubit 2 (Bob)
    qc.barrier()
    qc.cx(0, 1); qc.h(0)                  # Alice: rotate into the Bell basis
    if mode == "dynamic":
        qc.measure(0, bell[0])            # m0
        qc.measure(1, bell[1])            # m1
        with qc.if_test((bell[1], 1)):
            qc.x(2)
        with qc.if_test((bell[0], 1)):
            qc.z(2)
    elif mode == "deferred":
        qc.cx(1, 2)                       # quantum-controlled versions of the same corrections
        qc.cz(0, 2)
    qc.barrier()
    unprepare(qc, 2, theta, phi)          # if teleportation worked, qubit 2 is back to |0>
    qc.measure(2, out[0])
    return qc

STATES = {"|0>": (0.0, 0.0), "|+>": (np.pi / 2, 0.0), "random": (1.1, 0.7)}
MODES = ["dynamic", "deferred", "none"]
teleport(*STATES["random"], "dynamic").draw("mpl", fold=-1)
```




    
![png](04_dynamic_circuits_files/04_dynamic_circuits_6_0.png)
    



**Theory: what to expect, ideally.**
- With the corrections (dynamic or deferred), Bob always gets $|\psi\rangle$ back, so P(0) = 1 for every state.
- Without them, Bob's qubit is $X^{m_1}Z^{m_0}|\psi\rangle$ with random $m_0, m_1$. On average that's a maximally mixed qubit, so P(0) ≈ ½ for every state.

**This cell:** runs all 9 combinations (3 states × 3 modes) on Aer's ideal Sampler in one call and prints the fidelity table.


```python
SHOTS = 2000

def fidelity(pub_result):
    """P(out = 0): the teleportation fidelity."""
    return pub_result.data.out.get_counts().get("0", 0) / SHOTS

keys = [(m, s) for m in MODES for s in STATES]
res = AerSampler(seed=1).run([teleport(*STATES[s], m) for m, s in keys], shots=SHOTS).result()
ideal_F = {k: fidelity(r) for k, r in zip(keys, res)}

def print_table(F, modes=MODES):
    print(f"{'state':>8} | " + " | ".join(f"{m:>9}" for m in modes))
    for s in STATES:
        print(f"{s:>8} | " + " | ".join(f"{F[(m, s)]:>9.3f}" for m in modes))

print_table(ideal_F)
```

       state |   dynamic |  deferred |      none
         |0> |     1.000 |     1.000 |     0.501
         |+> |     1.000 |     1.000 |     0.483
      random |     1.000 |     1.000 |     0.516
    

## 3. Superdense coding

**Theory: two bits through one qubit.**
Superdense coding is teleportation in reverse: one shared Bell pair plus **one transmitted qubit** carries **two classical bits**.
1. Alice and Bob share $|\Phi^+\rangle$. Alice holds qubit 0, Bob holds qubit 1.
2. To send the bits $b_1 b_0$, Alice applies X to her qubit if $b_1 = 1$, then Z if $b_0 = 1$. This turns $|\Phi^+\rangle$ into one of the four Bell states:

| message | Alice applies | state |
|---|---|---|
| `00` | nothing | $\Phi^+$ |
| `01` | Z | $\Phi^-$ |
| `10` | X | $\Psi^+$ |
| `11` | X, then Z | $\Psi^-$ (up to a global phase) |

3. She sends her qubit to Bob, who does a Bell measurement on both qubits (notebook 03). Its result *is* the message.

Without the shared entanglement, one qubit can carry at most one classical bit (*Holevo's bound*). The Bell pair, set up in advance, supplies the second bit.

**This cell:** builds the four message circuits and decodes them on Aer's ideal Sampler. No feed-forward needed.


```python
def superdense(message):
    """Send the two bits 'b1b0' using one qubit of a shared Bell pair."""
    qc = QuantumCircuit(2, name=f"send {message}")
    qc.h(0); qc.cx(0, 1)          # shared |Phi+>: qubit 0 is Alice's, qubit 1 is Bob's
    qc.barrier()
    if message[0] == "1":         # b1
        qc.x(0)
    if message[1] == "1":         # b0
        qc.z(0)
    qc.barrier()
    qc.cx(0, 1); qc.h(0)          # Bob's Bell measurement
    qc.measure_all()
    return qc

MESSAGES = ["00", "01", "10", "11"]

res = AerSampler(seed=1).run([superdense(m) for m in MESSAGES], shots=SHOTS).result()
for m, r in zip(MESSAGES, res):
    print(f"sent {m} -> Bob read {r.data.meas.get_counts()}")
superdense("11").draw("mpl")
```

    sent 00 -> Bob read {'00': 2000}
    sent 01 -> Bob read {'01': 2000}
    sent 10 -> Bob read {'10': 2000}
    sent 11 -> Bob read {'11': 2000}
    




    
![png](04_dynamic_circuits_files/04_dynamic_circuits_11_1.png)
    



## 4. What a mid-circuit measurement costs

**Theory: timing and decoherence.**
Gates take tens of nanoseconds; a measurement takes much longer (on Heron, about 1.5 µs). Feed-forward adds more waiting, while the electronics read the result and pick the next gate.
Meanwhile every other qubit sits **idle and decoheres**:
- **T1** (relaxation): $|1\rangle$ decays to $|0\rangle$.
- **T2** (dephasing): the phase between $|0\rangle$ and $|1\rangle$ randomizes.

For an idle time $t$, the chance of a phase error is roughly $\tfrac12\left(1 - e^{-t/T_2}\right)$. In teleportation, **Bob's qubit waits through Alice's measurements**.

**The trade-off for teleportation:**
- **Dynamic**: few gates (2 CZs), but Bob's qubit idles during the measurements and the feed-forward.
- **Deferred**: no waiting, but the CZ from qubit 0 to qubit 2 needs SWAPs, because those two qubits aren't neighbours on the chip. More CZs means more gate errors.

**This cell:** transpiles both versions for FakeFez, then prints the physical qubits' T1 and T2, the operation durations, the idle-error estimate, and each version's gate counts.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
target = fake.target
pm_fake = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=7)
isa_dyn = pm_fake.run(teleport(*STATES["random"], "dynamic"))
isa_def = pm_fake.run(teleport(*STATES["random"], "deferred"))

phys = isa_dyn.layout.final_index_layout()
for role, q in zip(("message (Alice)", "Alice's Bell half", "Bob"), phys):
    p = target.qubit_properties[q]
    print(f"{role:<18} -> physical qubit {q:>3}:  T1 = {p.t1 * 1e6:4.0f} µs,  T2 = {p.t2 * 1e6:4.0f} µs")

med = lambda op: np.median([v.duration for v in target[op].values() if v is not None and v.duration]) * 1e9
t_meas = med("measure")
print(f"\nmedian durations: sx {med('sx'):.0f} ns | cz {med('cz'):.0f} ns | measure {t_meas:.0f} ns")
T2_bob = target.qubit_properties[phys[2]].t2
print(f"Bob idles at least one measurement ({t_meas:.0f} ns): phase-error chance ≈ "
      f"{0.5 * (1 - np.exp(-t_meas * 1e-9 / T2_bob)):.2%}, before any feed-forward delay\n")

for name, c in (("dynamic", isa_dyn), ("deferred", isa_def)):
    ops = c.count_ops()
    print(f"{name:>8}: {ops.get('cz', 0)} CZ, {ops.get('measure', 0)} measurements, "
          f"{ops.get('if_else', 0)} if_else, depth {c.depth()}")
```

    message (Alice)    -> physical qubit 102:  T1 =  196 µs,  T2 =  115 µs
    Alice's Bell half  -> physical qubit 103:  T1 =  147 µs,  T2 =  119 µs
    Bob                -> physical qubit  96:  T1 =  140 µs,  T2 =   89 µs
    
    median durations: sx 24 ns | cz 84 ns | measure 1560 ns
    Bob idles at least one measurement (1560 ns): phase-error chance ≈ 0.87%, before any feed-forward delay
    
     dynamic: 2 CZ, 3 measurements, 2 if_else, depth 20
    deferred: 7 CZ, 1 measurements, 0 if_else, depth 25
    

## 5. Rehearse on FakeFez (free)

**Theory: what FakeFez can and can't tell us.**
FakeFez's noise model includes gate errors, readout errors and decoherence *during gates*.
It doesn't add the idle time of a mid-circuit measurement or of feed-forward, so it will tend to **flatter the dynamic version**. Only real hardware can settle the trade-off from section 4.

**This cell:** transpiles everything that's planned for hardware (dynamic and deferred teleportation of 3 states, plus the 4 superdense messages, 10 circuits in all) and runs them in one FakeFez Sampler call.
Each PUB keeps its own classical registers, so mixing circuits of different shapes in one job is fine. This takes about half a minute.


```python
from qiskit_ibm_runtime import SamplerV2 as Sampler

HW_MODES = ["dynamic", "deferred"]
tele_keys = [(m, s) for m in HW_MODES for s in STATES]

def planned_circuits():
    return [teleport(*STATES[s], m) for m, s in tele_keys] + [superdense(msg) for msg in MESSAGES]

def summarize(results, label):
    F = {k: fidelity(r) for k, r in zip(tele_keys, results[:len(tele_keys)])}
    print(f"--- {label}: teleportation fidelity P(0) ---")
    print_table(F, HW_MODES)
    ok = [r.data.meas.get_counts().get(msg, 0) / SHOTS for msg, r in zip(MESSAGES, results[len(tele_keys):])]
    print(f"--- {label}: superdense coding, fraction decoded correctly ---")
    print("  ".join(f"{msg}: {p:.3f}" for msg, p in zip(MESSAGES, ok)))
    return F, ok

fake_results = Sampler(mode=fake).run([pm_fake.run(c) for c in planned_circuits()], shots=SHOTS).result()
fake_F, fake_sd = summarize(fake_results, "FakeFez")
```

    --- FakeFez: teleportation fidelity P(0) ---
       state |   dynamic |  deferred
         |0> |     0.990 |     0.988
         |+> |     0.985 |     0.979
      random |     0.987 |     0.978
    --- FakeFez: superdense coding, fraction decoded correctly ---
    00: 0.984  01: 0.986  10: 0.982  11: 0.979
    

## 6. On real hardware (one small job)

**The question for the chip:** dynamic teleportation (2 CZs, but idle time during measurement and feed-forward) against deferred (no waiting, but extra CZs for routing). Which gives the higher fidelity?
Superdense coding comes along in the same job for almost nothing.

**Cost.** 10 circuits × 2000 shots = 20,000 shots, roughly **8 s** by the cost model. Dynamic circuits run longer per shot, so the true cost may be a little higher. The cap is 45 s.

**This cell:** connects (free), shows the budget and prints the estimate.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
show_usage(service)
estimate_cost(n_circuits=len(planned_circuits()), shots_per_circuit=SHOTS);
```

    QPU time used in the last 28 days: 34 s of 600 s (566 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    10 circuits x 2000 shots = 20,000 shots -> roughly 8 s of QPU time
    

**This cell:** transpiles the 10 circuits against the **live** chip (today's calibration), then reloads the saved job, or submits it if `RUN_ON_HARDWARE` is True and the label is new.
It then prints the hardware tables next to FakeFez's, and the QPU time charged.
**What to look for:** compare the dynamic and deferred columns, and the gap between FakeFez and hardware for the dynamic version (FakeFez ignores idle time).


```python
RUN_ON_HARDWARE = False  # set True to submit once (the saved label reloads either way)
LABEL = "04-teleport"

hw = service.least_busy(operational=True, simulator=False)       # free: picks a chip, sends nothing
pm_hw = generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7)
hw_circuits = [pm_hw.run(c) for c in planned_circuits()]

job, backend_name = run_sampler_cached(service, LABEL, hw_circuits, run=RUN_ON_HARDWARE, shots=SHOTS,
                                       max_seconds=45, backend=hw, transpile=False)
if job is not None:
    print("Status:", job.status(), "(waiting in the queue is free)")
    hw_F, hw_sd = summarize(job.result(), backend_name)
    print()
    summarize(fake_results, "FakeFez (for comparison)")
    print_job_cost(job)
```

    Reusing saved job '04-teleport' (dcfc7btorb1c738v1id0): no QPU time spent.
    Status: DONE (waiting in the queue is free)
    

    --- ibm_fez: teleportation fidelity P(0) ---
       state |   dynamic |  deferred
         |0> |     0.973 |     0.958
         |+> |     0.961 |     0.945
      random |     0.975 |     0.941
    --- ibm_fez: superdense coding, fraction decoded correctly ---
    00: 0.980  01: 0.954  10: 0.974  11: 0.951
    
    --- FakeFez (for comparison): teleportation fidelity P(0) ---
       state |   dynamic |  deferred
         |0> |     0.990 |     0.988
         |+> |     0.985 |     0.979
      random |     0.987 |     0.978
    --- FakeFez (for comparison): superdense coding, fraction decoded correctly ---
    00: 0.984  01: 0.986  10: 0.982  11: 0.979
    QPU time charged for this job: 7 s
    

## Exercises (free)
1. In `teleport()`, swap the order of the two corrections (Z first, then X). Does it still work? Why? (Hint: XZ = −ZX.)
2. Teleport twice in a row (qubit 0 → 2, then 2 → 4) with feed-forward. How does the ideal fidelity change? What about on FakeFez?
3. Replace the active-reset circuit with `qc.reset(0)` and check that `final` is always 0. Look at what `reset` becomes after transpiling for FakeFez.
4. Superdense coding with $|\Psi^-\rangle$ as the shared state: which operations must Alice apply now for each message?

## Session log
### 2026-12-13
- Notebook written: mid-circuit measurement and active reset, teleportation (dynamic / deferred / no correction), superdense coding, measurement timing and idle error, FakeFez rehearsal.
- Simulator: active reset always ends in 0; teleportation fidelity 1.000 for all 3 states with dynamic or deferred corrections, about 0.50 with none; superdense coding decodes all 4 messages perfectly.
- Timing on FakeFez (Alice = qubits 102/103, Bob = 96): sx 24 ns, cz 84 ns, **measure 1560 ns**. Bob's idle phase-error chance per measurement ≈ 0.9 % (T2 = 89 µs).
- Transpiled: dynamic = 2 CZ + 3 measurements + 2 if_else (depth 20); deferred = **7 CZ** (routing between qubits 0 and 2), depth 25.
- FakeFez fidelity: dynamic 0.988 / 0.988 / 0.981, deferred 0.993 / 0.984 / 0.986. Too close to call, and FakeFez ignores measurement idle time. Superdense: 0.985–0.989 correct.
- Hardware job `04-teleport` prepared (10 circuits × 2000 shots, ~8 s estimated); **it ran the same day, see below**.
- **Hardware:** `04-teleport` on **ibm_fez** (job `dcfc7btorb1c738v1id0`, run 2026-12-13 16:11 UTC), submitted by me from the notebook. Cost **7 s** (estimated 8 s).

  | state | dynamic (hw) | deferred (hw) | dynamic (FakeFez) | deferred (FakeFez) |
  |---|---|---|---|---|
  | \|0⟩ | **0.973** | 0.958 | 0.990 | 0.988 |
  | \|+⟩ | **0.961** | 0.945 | 0.985 | 0.979 |
  | random | **0.975** | 0.941 | 0.987 | 0.978 |

  - **Feed-forward won on real hardware for every state**, by 0.015–0.034. Shot noise is about ±0.004 per value, so the gaps are significant. The idle time during measurement cost less than 5 extra CZs.
  - The hardware sits 1.5–2.5 points below FakeFez for dynamic and 3–4 points below for deferred. FakeFez is an older snapshot, and it ignores measurement idle time.
  - Superdense coding on hardware: 00: 0.980, 01: 0.954, 10: 0.974, 11: 0.951. The two messages that need Bob to read a **1 on qubit 0** are lowest. Hypothesis: readout bias, since |1⟩ can decay to |0⟩ during the 1.5 µs measurement. Test it in notebook 08.
- Re-executed the notebook afterwards to save the hardware output (job reloaded, no QPU time).
