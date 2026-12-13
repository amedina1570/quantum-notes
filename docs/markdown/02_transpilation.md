# 02 · Transpilation: why the chip changes your circuit
**Goal:** answer the two questions from the 00 session log:
*why does the transpiler change the circuit?* and *what is the native gate set?*

Short answer: a real chip has (1) only a few **native gates** and (2) **limited wiring**: a two-qubit gate only works between physically connected qubits.
The transpiler rewrites your circuit to fit both, then optimizes it, because every extra gate adds noise.
Everything in this notebook is free except the optional last section.

**Why this matters for the capstone (notebooks 10–12):**
- **Native gates explain the cost model of every capstone.** `RZ` is *virtual* (a free frame change), while each `RX` becomes two `sx` pulses. So in QSP (10) the processing phases cost nothing, and every signal call costs 2 pulses. Accumulated pulse error is what limited the hardware to a −15 dB stopband.
- **The transpiler optimizes away repetition.** Without the `barrier`s in 12, it would merge $m$ passes of $R_X(\phi)$ into one rotation and make the "Heisenberg" passes free and meaningless. Knowing what the transpiler does is what keeps the resource count honest.
- **Layout matters.** The `initial_layout` option shown here is how 10–12 pin the best-calibrated qubits (and how 09A fixed the VQE). Connectivity is why 11's circuit was designed as a 4-qubit **chain**.

## 1. What the chip can actually do

**Theory: the backend's `Target`.**
Every backend describes itself with a `Target`: which operations it supports, on which qubits or qubit pairs, and each one's measured error rate and duration.
The transpiler reads the Target to decide how to rewrite your circuit. FakeFez stores a snapshot of ibm_fez's Target, so you can explore all of it offline for free.

**This cell:** loads FakeFez and lists its native operations.


```python
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez

backend = FakeFez()          # snapshot of ibm_fez: same gates, wiring and error rates
target = backend.target
print(backend.name, "-", backend.num_qubits, "qubits")
print("native operations:", sorted(target.operation_names))
```

    fake_fez - 156 qubits
    native operations: ['cz', 'delay', 'for_loop', 'id', 'if_else', 'measure', 'reset', 'rz', 'switch_case', 'sx', 'x']
    

- **`rz(θ)`**: rotation about z. It's free and error-free: the chip doesn't apply a pulse, it shifts the reference frame of later pulses ("virtual Z").
- **`sx`**: √X, a quarter-turn about x. It's a real microwave pulse.
- **`x`**: the bit flip.
- **`cz`**: the only two-qubit gate. It flips the phase of |11⟩.
- **`measure`, `reset`, `delay`** and the control-flow operations (`if_else`, `for_loop`, `switch_case`).

`rz` and `sx` together can make **any** one-qubit gate, and adding `cz` makes the set universal. So H, CX, RY… all have to be rewritten using these gates.

**Theory: error per operation.**
`target[op][qubits]` holds an `InstructionProperties` with an `error` (the chance that the operation goes wrong, from IBM's calibration benchmarks) and a `duration`.
Errors compound: a circuit succeeds with probability of roughly $\prod_i (1 - \varepsilon_i)$ over all its operations. Section 4 uses that product as a score.

**This cell:** prints the median error of each operation across all qubits (or qubit pairs) on the chip.


```python
# How noisy is each operation?  (median over the chip)
def median_error(op):
    errs = [p.error for p in target[op].values() if p is not None and p.error is not None]
    return np.median(errs)

for op in ("sx", "x", "cz", "measure"):
    print(f"{op:>8}: median error {median_error(op):.2e}")
print("\n-> a two-qubit gate or a measurement is ~10-100x noisier than a 1-qubit pulse.")
```

          sx: median error 2.29e-04
           x: median error 2.29e-04
          cz: median error 3.90e-03
     measure: median error 7.57e-03
    
    -> a two-qubit gate or a measurement is ~10-100x noisier than a 1-qubit pulse.
    

## 2. Translation: rewriting gates in the native set

**Theory: decomposing gates.**
Any single-qubit unitary can be written as $R_Z(\alpha)\,\sqrt{X}\,R_Z(\beta)\,\sqrt{X}\,R_Z(\gamma)$, up to a global phase. So `rz` and `sx` together cover every one-qubit gate.
Two-qubit gates are rewritten with identities such as CX = (H on the target) · CZ · (H on the target).
Two unitaries that differ only by a global phase $e^{i\phi}$ are physically identical.

**This cell:** translates a Bell circuit into {`rz`, `sx`, `x`, `cz`} at level 0 (no optimization and no chip layout). It then checks with `Operator(...).equiv(...)` that both circuits are the same unitary, up to a global phase.


```python
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

pm_basis = generate_preset_pass_manager(optimization_level=0, basis_gates=["rz", "sx", "x", "cz"])
native = pm_basis.run(qc)
print("same unitary (up to global phase):", Operator(qc).equiv(Operator(native)))
display(qc.draw("mpl"))
native.draw("mpl")
```

    same unitary (up to global phase): True
    


    
![png](02_transpilation_files/02_transpilation_9_1.png)
    





    
![png](02_transpilation_files/02_transpilation_9_2.png)
    



H became `rz(π/2) · sx · rz(π/2)`, and CX became `H · CZ · H` on the target qubit.
The circuit looks different, but `Operator.equiv` confirms it's the same operation.

## 3. Layout and routing: the wiring problem
Each qubit is wired to only 1–3 neighbours (qubit 0, in a corner, has just one). When a CZ is needed between two qubits that aren't wired together, the transpiler inserts **SWAPs** (3 CZs each) to move the qubit states next to each other.

**Theory: the coupling map and the heavy-hex lattice.**
The `coupling_map` is a graph: its nodes are physical qubits, and an edge joins two qubits that share a coupler, so a `cz` can act on them.
IBM Heron chips use a **heavy-hex** lattice: hexagons with an extra qubit in the middle of each side, so no qubit has more than 3 neighbours.
That reduces crosstalk and frequency collisions, at the cost of more SWAPs. `distance(a, b)` is the number of edges on the shortest path between two qubits.

**This cell:** prints a few connectivity facts, then draws every qubit within 10 hops of qubit 0 using rustworkx (the graph library Qiskit uses internally).


```python
import rustworkx as rx
from rustworkx.visualization import mpl_draw

cmap = backend.coupling_map
print("connections:", len(cmap.get_edges()) // 2, "| neighbours of qubit 0:", list(cmap.neighbors(0)),
      "| distance 0 -> 4:", cmap.distance(0, 4))

# Draw one corner of the chip: every qubit within 10 hops of qubit 0
near = sorted(q for q in range(backend.num_qubits) if cmap.distance(0, q) <= 10)
g = rx.PyGraph()
idx = {q: g.add_node(q) for q in near}
for a, b in cmap.get_edges():
    if a < b and a in idx and b in idx:
        g.add_edge(idx[a], idx[b], None)
plt.figure(figsize=(9, 6))
mpl_draw(g, pos=rx.spring_layout(g, seed=3), with_labels=True, labels=str,
         node_color="#9ecae1", node_size=300, font_size=7)
plt.title("ibm_fez: qubits within 10 hops of qubit 0 (heavy-hex: rings of 12)")
plt.show()
```

    connections: 176 | neighbours of qubit 0: [1] | distance 0 -> 4: 4
    


    
![png](02_transpilation_files/02_transpilation_13_1.png)
    


### A 5-qubit GHZ state, written the "obvious" way
`H` on qubit 0, then CX from qubit 0 to each of the others. That's a star shape: qubit 0 has to talk to 4 qubits, but no physical qubit has 4 neighbours.

**Theory: GHZ states.**
The *n*-qubit **GHZ** (Greenberger–Horne–Zeilinger) state is $\frac{1}{\sqrt2}(|0\cdots0\rangle + |1\cdots1\rangle)$: all qubits are 0 or all are 1, never a mix. It extends the Bell state to *n* qubits.
A single error anywhere spoils it, which makes it a good hardware benchmark. Ideal measurements give only `00000` and `11111`, 50 % each.

**This cell:** builds the "star" version, where qubit 0 is the control of every CX.


```python
ghz_star = QuantumCircuit(5)
ghz_star.h(0)
for q in range(1, 5):
    ghz_star.cx(0, q)
ghz_star.measure_all()
ghz_star.draw("mpl")
```




    
![png](02_transpilation_files/02_transpilation_16_0.png)
    



## 4. Optimization levels 0–3
- **0**: translate and route only, with qubits placed 0→0, 1→1… (no layout search, no cleanup).
- **1–3**: search for a better placement and remove or merge gates. Higher levels try harder and take longer to transpile.

The **estimated success** is the product of (1 − error) over every operation, using the chip's reported error rates. It's a rough but useful score.

**This cell, step by step.**
- `estimated_success` goes through every instruction in a transpiled circuit, looks up its error on the exact physical qubits it uses, and multiplies all the (1 − error) factors.
- `summarize` reports:
  - **depth**: the longest chain of operations that must run one after another;
  - **cz**: the number of CZ gates;
  - **one_q**: the number of single-qubit pulses (`sx` + `x`; `rz` is virtual and free);
  - **est_success**: the estimate above;
  - **physical_qubits**: `final_index_layout()`, the physical qubit holding each circuit qubit at the end.
- Finally it transpiles the star at levels 0–3 with a fixed `seed_transpiler`, so the numbers are repeatable.


```python
def estimated_success(circ):
    p = 1.0
    for inst in circ.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        qargs = tuple(circ.find_bit(q).index for q in inst.qubits)
        props = target[name].get(qargs)
        if props is not None and props.error is not None:
            p *= 1 - props.error
    return p

def summarize(circ):
    ops = circ.count_ops()
    return dict(depth=circ.depth(), cz=ops.get("cz", 0), one_q=ops.get("sx", 0) + ops.get("x", 0),
                est_success=round(estimated_success(circ), 3),
                physical_qubits=circ.layout.final_index_layout())

isa = {}
for lvl in range(4):
    isa[lvl] = generate_preset_pass_manager(optimization_level=lvl, backend=backend, seed_transpiler=7).run(ghz_star)
    print(f"level {lvl}:", summarize(isa[lvl]))
```

    level 0: {'depth': 41, 'cz': 13, 'one_q': 27, 'est_success': 0.879, 'physical_qubits': [2, 0, 1, 4, 3]}
    level 1: {'depth': 27, 'cz': 10, 'one_q': 19, 'est_success': 0.942, 'physical_qubits': [142, 123, 136, 143, 141]}
    level 2: {'depth': 16, 'cz': 7, 'one_q': 14, 'est_success': 0.946, 'physical_qubits': [142, 143, 136, 144, 141]}
    level 3: {'depth': 18, 'cz': 7, 'one_q': 15, 'est_success': 0.948, 'physical_qubits': [123, 143, 124, 136, 122]}
    

What to notice:
- **Level 0** starts on qubits 0–4. They form a line on the chip, so the star needs SWAPs: many more CZs, and the estimated success drops. (`physical_qubits` shows where each qubit *ends up* after the SWAPs, hence `[2, 0, 1, 4, 3]`.)
- **Levels 1–3** move the circuit to a better spot (`physical_qubits`) and remove SWAPs, often cutting the CZ count roughly in half.
- Higher isn't automatically better: level 2 gives a *shallower* circuit than level 3 (depth 16 vs 18) with the same CZ count, while level 3 edges ahead on estimated success (0.948 vs 0.946) by picking better qubits. Level 3 tries more options, but it's still a search.
- The transpiler involves randomness. Change `seed_transpiler` and the numbers shift a little. Fixing the seed makes runs repeatable.

**This cell:** draws the level-0 and level-3 circuits. `idle_wires=False` hides the 151 unused qubits, and `fold=40` wraps long circuits onto several rows.
In level 0, look for the extra blocks of three CZs: those are the SWAPs.


```python
display(isa[0].draw("mpl", idle_wires=False, fold=40))
isa[3].draw("mpl", idle_wires=False, fold=40)
```


    
![png](02_transpilation_files/02_transpilation_22_0.png)
    





    
![png](02_transpilation_files/02_transpilation_22_1.png)
    



## 5. The stages inside a pass manager
`generate_preset_pass_manager` builds a pipeline of stages. Each stage is a list of *passes* that rewrite the circuit:

**Theory: passes and pass managers.**
A **pass** is one transformation or analysis, such as `SabreLayout` (choose qubits), `SabreSwap` (insert SWAPs) or `BasisTranslator` (rewrite gates).
A `StagedPassManager` groups passes into named stages and runs them in order, passing the circuit from one to the next. Replacing a stage is how advanced users customize transpilation.

**This cell:** lists which stages the level-3 pass manager uses.


```python
pm3 = generate_preset_pass_manager(optimization_level=3, backend=backend)
for stage in pm3.stages:
    print(f"{stage:>12}: {'yes' if getattr(pm3, stage) is not None else '-'}")
```

            init: yes
          layout: yes
         routing: yes
     translation: yes
    optimization: yes
      scheduling: yes
    

- **init**: break gates of 3 or more qubits into 1- and 2-qubit gates.
- **layout**: choose which physical qubits to use.
- **routing**: insert SWAPs where a 2-qubit gate spans qubits that aren't wired together.
- **translation**: rewrite everything into `rz`, `sx`, `x`, `cz`.
- **optimization**: merge or cancel gates, and resynthesize blocks.
- **scheduling**: add timing (delays). Used for things like dynamical decoupling.

## 6. You beat the transpiler by designing for the hardware
A GHZ state doesn't need a star. A **chain** (0→1, 1→2, 2→3, 3→4) makes the same state and fits a line of qubits with no SWAPs.

**Theory: why the chain is cheaper.**
In the chain, every CX acts on neighbouring circuit qubits *i* and *i*+1. The chip has lines of 5 connected qubits, so the layout pass can map the chain onto one with no SWAPs.
That gives 4 CZs, the minimum for a 5-qubit GHZ state.
Another option, not used here: start from the middle qubit and spread outwards in both directions. It uses the same number of CZs, with less depth.

**This cell:** transpiles the chain at level 3 and compares it with the star.


```python
ghz_chain = QuantumCircuit(5)
ghz_chain.h(0)
for q in range(4):
    ghz_chain.cx(q, q + 1)
ghz_chain.measure_all()

isa_chain = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=7).run(ghz_chain)
print("star  @ level 3:", summarize(isa[3]))
print("chain @ level 3:", summarize(isa_chain))
```

    star  @ level 3: {'depth': 18, 'cz': 7, 'one_q': 15, 'est_success': 0.948, 'physical_qubits': [123, 143, 124, 136, 122]}
    chain @ level 3: {'depth': 16, 'cz': 4, 'one_q': 9, 'est_success': 0.96, 'physical_qubits': [123, 136, 143, 142, 141]}
    

## 7. Does it matter? Simulate with FakeFez's noise (free)
The ideal result is 50 % `00000` and 50 % `11111`. Anything else comes from noise. All three versions go into one Sampler call.

**Theory: a simple fidelity check.**
For a GHZ state, P(`00000` or `11111`) is easy to measure, and it's an *upper bound* on how close the result is to the ideal state.
A full fidelity measurement also has to check the *phase* between the two halves, using X-basis measurements; notebook 03's Estimator does that kind of measurement.

**This cell:** runs all three versions in one FakeFez Sampler call (several PUBs in one job), then compares each measured probability with its estimated success.


```python
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit.visualization import plot_histogram

SHOTS = 2000
versions = {"star, level 0": isa[0], "star, level 3": isa[3], "chain, level 3": isa_chain}

def ghz_fidelity(pub_result):
    c = pub_result.data.meas.get_counts()
    return (c.get("00000", 0) + c.get("11111", 0)) / SHOTS

res = Sampler(mode=backend).run(list(versions.values()), shots=SHOTS).result()
for (name, circ), r in zip(versions.items(), res):
    print(f"{name:<15} est {estimated_success(circ):.3f}   simulated P(00000 or 11111) = {ghz_fidelity(r):.3f}")
```

    star, level 0   est 0.879   simulated P(00000 or 11111) = 0.888
    star, level 3   est 0.948   simulated P(00000 or 11111) = 0.948
    chain, level 3  est 0.960   simulated P(00000 or 11111) = 0.967
    

## 8. Optional: the same comparison on real hardware (one small job)
Transpiling against the **live** backend uses today's calibration (FakeFez is an older snapshot). All three circuits go out in one job, capped at 30 s. Expect a few seconds.
The circuits are already transpiled for that backend, so the job uses `transpile=False`.

**This cell:** connects to IBM Quantum and checks the budget. Both steps are free.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
show_usage(service);
```

    QPU time used in the last 28 days: 14 s of 600 s (586 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    

**Theory: why transpile against the live backend.**
Calibrations change every day: each qubit's and coupler's error rates drift, and now and then a qubit is marked faulty.
Transpiling against `hw`, today's Target, lets the layout pass choose today's best qubits. That's why this cell transpiles the circuits itself and passes `transpile=False` to `run_sampler_cached`.

**This cell:** transpiles the three versions for the live chip, then reloads the saved job (or submits a new one, if `RUN_ON_HARDWARE` is True and the label is new) and prints P(`00000` or `11111`) for each version.


```python
RUN_ON_HARDWARE = False  # set True to submit once (the saved label reloads either way)
LABEL = "02-ghz-transpile"

hw = service.least_busy(operational=True, simulator=False)     # free: picks a chip, sends nothing
hw_isa = {
    "star, level 0": generate_preset_pass_manager(optimization_level=0, backend=hw).run(ghz_star),
    "star, level 3": generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7).run(ghz_star),
    "chain, level 3": generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7).run(ghz_chain),
}

job, backend_name = run_sampler_cached(service, LABEL, list(hw_isa.values()), run=RUN_ON_HARDWARE,
                                       shots=SHOTS, max_seconds=30, backend=hw, transpile=False)
if job is not None:
    print("Status:", job.status(), "(waiting in the queue is free)")
    result = job.result()
    for name, r in zip(hw_isa, result):
        print(f"{name:<15} P(00000 or 11111) on {backend_name} = {ghz_fidelity(r):.3f}")
    print_job_cost(job)
```

    Reusing saved job '02-ghz-transpile' (dcccqhftgevs73f0kgo0): no QPU time spent.
    Status: DONE (waiting in the queue is free)
    

    star, level 0   P(00000 or 11111) on ibm_fez = 0.838
    star, level 3   P(00000 or 11111) on ibm_fez = 0.925
    chain, level 3  P(00000 or 11111) on ibm_fez = 0.934
    QPU time charged for this job: 4 s
    

## Answers to the 00 session-log questions
- **Why does the transpiler change the circuit?** The chip only runs `rz`, `sx`, `x`, `cz`, and only on wired pairs of qubits. The transpiler translates gates, chooses physical qubits, inserts SWAPs, then optimizes. Fewer two-qubit gates means less noise.
- **Native gate set of ibm_fez (Heron):** `rz`, `sx`, `x`, `cz` (plus `measure`, `reset`, `delay`, `id` and control flow).

## Exercises (free)
1. Transpile `ghz_star` with `seed_transpiler` = 1…10 at level 1 and level 3. How much do depth and CZ count vary?
2. Force a bad placement: `generate_preset_pass_manager(optimization_level=3, backend=backend, initial_layout=[0, 4, 8, 12, 16])`. What happens to the CZ count?
3. Transpile a `QuantumCircuit` with one `ccx` (Toffoli). How many CZs does it cost on the chip?
4. Use `summarize()` on notebook 01's `RY` sweep circuit. Why is its estimated success so high?

## Session log
### 2026-12-08
- Answered both questions from the 00 log (see the section above).
- GHZ-5, P(00000 or 11111):

  | version | estimated | FakeFez | ibm_fez |
  |---|---|---|---|
  | star, level 0 | 0.879 | 0.885 | 0.838 |
  | star, level 3 | 0.948 | 0.953 | 0.925 |
  | chain, level 3 | 0.960 | 0.960 | 0.934 |

- Takeaway: the ranking held on real hardware. Designing for the chip (chain) beats letting the optimizer fix a star, and both beat no optimization. The real chip came out 2–5 points below FakeFez.
- Hardware: `02-ghz-transpile` on **ibm_fez** (job `dcccqhftgevs73f0kgo0`, submitted 21:38 local). Budget before: 10 s of 600 s used.
- ~~QPU period 1 ended 2026-12-09 ~03:00 UTC~~ *Corrected 2026-12-13:* there are no fixed periods. The budget is a rolling 28-day window (see the 00 log), and this job cost 4 s.

### 2026-12-13 (code review)
- Confirmed cost of `02-ghz-transpile`: **4 s** for 3 circuits × 2000 shots.
- Fixed text that contradicted the output: level 3 (not level 2) has the higher estimated success (0.948 vs 0.946), though level 2 is shallower; qubit 0 has only one neighbour; explained level 0's `physical_qubits` = `[2, 0, 1, 4, 3]` (positions after the SWAPs).
- **Cost model from 00–02:** about **2 s per job + ~0.3 s per 1,000 shots** (bell: 1k shots → 2 s; sweep: 21k → 8 s; GHZ: 6k → 4 s). Use it to estimate jobs from 03 on.
- Added a theory and "This cell" explanation before each of the 12 code cells. Not re-executed: code and outputs unchanged.
