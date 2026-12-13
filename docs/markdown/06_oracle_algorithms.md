# 06 · Oracle algorithms: Deutsch–Jozsa, Bernstein–Vazirani, Grover
**Goal:** see how a quantum computer can answer a question about a function with *fewer calls* to it than any classical method.
The function is hidden in a black box, the **oracle**, and we count how many times the box is used (the **query complexity**).

Plan: oracles and phase kickback → Deutsch–Jozsa (1 query instead of up to $2^{n-1}+1$) → Bernstein–Vazirani (1 query instead of $n$) → Grover search ($\sim\sqrt{N}$ queries instead of $\sim N$) → why circuit depth limits Grover on today's chips → FakeFez → one hardware job.
Everything is free except the last section, which is switched off by default.

**Why this matters for the capstone (notebooks 10–12):**
- **Grover search is a special case of QSP.** Martyn et al. (the paper reproduced in 10) show that Grover's success amplitude $\sin((2k+1)\theta)$ is a QSP polynomial of degree $2k+1$. The **overshoot** you see here when $k$ is too large is a polynomial oscillating past its target, the same behaviour as filter ripple in 10.
- **Phase kickback** is how a phase becomes something you can measure. It's the mechanism behind every phase rotation in QSP and every pass in 12.
- **Query complexity** (counting calls to a black box) is the resource count used in both 10 (number of signal calls $d$) and 12 (number of passes $N$, with $1/\sqrt N$ versus $1/N$ error).
- The depth limit found for Grover on today's chips is the first sight of the **noise floor** that later limits QSP's filter order.

## 1. Oracles and phase kickback

**Theory: a function as a reversible gate.**
Take a Boolean function $f:\{0,1\}^n \to \{0,1\}$. Quantum gates must be reversible, so $f$ becomes the **bit oracle**

$$U_f\,|x\rangle|y\rangle = |x\rangle\,|y \oplus f(x)\rangle ,$$

which XORs $f(x)$ into an extra *ancilla* qubit $y$. Built from X, CX and Toffoli (CCX) gates, it computes $f$ for every $x$ in a superposition at once.
But one measurement reads only one $x$, so the parallelism alone gains nothing. The trick is to turn the answer into a **phase**.

**Phase kickback.** Put the ancilla in $|-\rangle = \tfrac{1}{\sqrt2}(|0\rangle - |1\rangle)$. XOR-ing a 1 into $|-\rangle$ just multiplies it by −1, so

$$U_f\,|x\rangle|-\rangle = (-1)^{f(x)}\,|x\rangle|-\rangle .$$

The ancilla is unchanged, and the answer has been "kicked back" as a sign on $|x\rangle$. A **phase oracle** writes $(-1)^{f(x)}$ directly. Interference (H gates) can then turn those signs into measurable bits.

**This cell:** uses $f(x_1, x_0) = x_1 \text{ AND } x_0$ (a CCX onto the ancilla), with the inputs in superposition and the ancilla in $|-\rangle$. It prints the input qubits' state: only $|11\rangle$ picks up a minus sign.


```python
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import Statevector, partial_trace

qc = QuantumCircuit(3)            # qubits 0, 1: inputs x0, x1; qubit 2: ancilla
qc.h([0, 1])                      # all four inputs at once
qc.x(2); qc.h(2)                  # ancilla in |->
qc.ccx(0, 1, 2)                   # bit oracle for f = x1 AND x0
qc.h(2); qc.x(2)                  # return the ancilla to |0> so we can read the inputs alone

state = Statevector(qc)
print("full state (ancilla back in |0>):")
display(state.draw("latex"))
```

    full state (ancilla back in |0>):
    


$$\frac{1}{2} |000\rangle+\frac{1}{2} |001\rangle+\frac{1}{2} |010\rangle- \frac{1}{2} |011\rangle$$


## 2. Deutsch–Jozsa: constant or balanced?

**Theory: the promise problem.**
You're promised that $f$ is either **constant** (the same output for every input) or **balanced** (0 for exactly half the inputs, 1 for the other half). Which is it?
- **Classically**, in the worst case you must check $2^{n-1} + 1$ inputs, one more than half of them, before you can be sure.
- **Quantum**: one query. Apply H to every input qubit, the oracle (with the ancilla in $|-\rangle$), then H again, and measure.
  The amplitude of $|0\cdots0\rangle$ at the end is $\frac{1}{2^n}\sum_x (-1)^{f(x)}$. That's ±1 if $f$ is constant, and exactly 0 if it's balanced.
  So: **all zeros ⇔ constant**.

Deutsch–Jozsa (1992) was one of the first proofs that a quantum algorithm can beat any *deterministic* classical one. A randomized classical guesser is right with high probability after a few tries, so the gap is about certainty.

**This cell:** builds four 3-bit oracles, two constant and two balanced. The second balanced one, $x_0 \oplus (x_1 x_2)$, isn't a simple parity. It runs Deutsch–Jozsa on each with Aer's ideal Sampler.


```python
from qiskit_aer.primitives import SamplerV2 as AerSampler

N_DJ = 3

def dj_oracle(kind, n=N_DJ):
    """Bit oracle on n inputs + 1 ancilla (qubit n)."""
    o = QuantumCircuit(n + 1, name=kind)
    if kind == "constant 1":
        o.x(n)
    elif kind == "balanced: parity":
        for q in range(n):
            o.cx(q, n)                    # f = x0 xor x1 xor x2
    elif kind == "balanced: x0 xor x1x2":
        o.cx(0, n)
        o.ccx(1, 2, n)                    # f = x0 xor (x1 and x2)
    return o                              # "constant 0": do nothing

def query_circuit(oracle, n):
    """H on the inputs, oracle with the ancilla in |->, H on the inputs, measure the inputs into 'out'."""
    q, out = QuantumRegister(n + 1, "q"), ClassicalRegister(n, "out")
    qc = QuantumCircuit(q, out)
    qc.x(n); qc.h(n)                      # ancilla in |->
    qc.h(range(n))
    qc.compose(oracle, range(n + 1), inplace=True)
    qc.h(range(n))
    qc.measure(range(n), out)
    return qc

SHOTS = 2000
DJ_KINDS = ["constant 0", "constant 1", "balanced: parity", "balanced: x0 xor x1x2"]
res = AerSampler(seed=1).run([query_circuit(dj_oracle(k), N_DJ) for k in DJ_KINDS], shots=SHOTS).result()
for k, r in zip(DJ_KINDS, res):
    c = r.data.out.get_counts()
    verdict = "constant" if c.get("0" * N_DJ, 0) == SHOTS else "balanced"
    print(f"{k:<24} -> {dict(sorted(c.items()))}  => {verdict}")
query_circuit(dj_oracle("balanced: x0 xor x1x2"), N_DJ).draw("mpl")
```

    constant 0               -> {'000': 2000}  => constant
    constant 1               -> {'000': 2000}  => constant
    balanced: parity         -> {'111': 2000}  => balanced
    balanced: x0 xor x1x2    -> {'001': 482, '011': 488, '101': 518, '111': 512}  => balanced
    




    
![png](06_oracle_algorithms_files/06_oracle_algorithms_6_1.png)
    



## 3. Bernstein–Vazirani: read a hidden string in one query

**Theory: a hidden bit string.**
Now $f(x) = s \cdot x \bmod 2$ (the parity of the bits of $x$ selected by a hidden string $s$). Find $s$.
- **Classically**, each query reveals one bit of $s$ (ask with $x = 0\cdots010\cdots0$), so you need $n$ queries.
- **Quantum**: the same circuit as Deutsch–Jozsa, run once. The phases $(-1)^{s\cdot x}$ are exactly what a layer of H gates turns into $|s\rangle$, so the measurement **reads $s$ directly**, with certainty.

The oracle is just a CX from every input qubit $i$ with $s_i = 1$ onto the ancilla.
Bernstein and Vazirani (1993) used a recursive version of this to give the first *superpolynomial* separation between quantum and classical query complexity. Simon's algorithm and then Shor's built on that idea.

**This cell:** hides $s$ = `1011` (4 bits, qubit 0 on the right) and recovers it in one query.


```python
SECRET = "1011"

def bv_oracle(s):
    n = len(s)
    o = QuantumCircuit(n + 1, name=f"s={s}")
    for i, bit in enumerate(reversed(s)):       # reversed: qubit 0 is the rightmost character
        if bit == "1":
            o.cx(i, n)
    return o

bv = query_circuit(bv_oracle(SECRET), len(SECRET))
c = AerSampler(seed=1).run([bv], shots=SHOTS).result()[0].data.out.get_counts()
print("measured:", c, "  secret:", SECRET)
bv.draw("mpl")
```

    measured: {'1011': 2000}   secret: 1011
    




    
![png](06_oracle_algorithms_files/06_oracle_algorithms_9_1.png)
    



## 4. Grover search

**Theory: amplitude amplification.**
Search $N = 2^n$ items for the $M$ "marked" ones, where the only tool is a phase oracle that flips the sign of marked items: $|x\rangle \to -|x\rangle$.
Classically this takes about $N/2$ guesses on average. **Grover's algorithm (1996)** takes about $\frac{\pi}{4}\sqrt{N/M}$. That's a quadratic speedup, and it's provably the best possible.

One **Grover iteration** has two steps:
1. **Oracle:** flip the sign of the marked state.
2. **Diffuser:** reflect every amplitude about the average, $2|s\rangle\langle s| - I$, where $|s\rangle$ is the uniform superposition. Built as H, X, multi-controlled Z, X, H on all qubits.

Geometrically, each iteration **rotates** the state by an angle $2\theta$ towards the marked state, where $\sin\theta = \sqrt{M/N}$. After $k$ iterations:

$$P(\text{success}) = \sin^2\big((2k+1)\theta\big) .$$

So there's an **optimal** $k \approx \frac{\pi}{4\theta} - \frac12$. Going further rotates *past* the target and the success probability falls again. More isn't better.
- For $N = 4$ ($n = 2$): one iteration gives exactly 100 %.
- For $N = 8$ ($n = 3$): two iterations give 94.5 %.

**This cell:** builds the oracle, the diffuser and the full Grover circuit by hand.
`mcz` is a multi-controlled Z: Z on the last qubit, conditioned on all the others, built as H · multi-controlled X · H.


```python
def mcz(qc, qubits):
    """Multi-controlled Z on `qubits` (symmetric: it flips the sign of |1...1>)."""
    *controls, t = qubits
    qc.h(t)
    qc.mcx(controls, t)
    qc.h(t)

def grover_oracle(n, marked):
    o = QuantumCircuit(n, name=f"oracle {marked}")
    zeros = [i for i, b in enumerate(reversed(marked)) if b == "0"]
    if zeros: o.x(zeros)                # map |marked> to |1...1>
    mcz(o, list(range(n)))              # flip its sign
    if zeros: o.x(zeros)                # and map back
    return o

def diffuser(n):
    d = QuantumCircuit(n, name="diffuser")
    d.h(range(n)); d.x(range(n))
    mcz(d, list(range(n)))              # sign flip on |0...0>, i.e. reflect about |s> (up to a global phase)
    d.x(range(n)); d.h(range(n))
    return d

def grover(n, marked, k, measure=True):
    qc = QuantumCircuit(n, name=f"grover n={n} k={k}")
    qc.h(range(n))
    for _ in range(k):
        qc.compose(grover_oracle(n, marked), inplace=True)
        qc.compose(diffuser(n), inplace=True)
    if measure:
        qc.measure_all()
    return qc

def optimal_k(n, m=1):
    theta = np.arcsin(np.sqrt(m / 2**n))
    return int(round(np.pi / (4 * theta) - 0.5)), theta

grover(3, "101", 1).decompose().draw("mpl", fold=-1)
```




    
![png](06_oracle_algorithms_files/06_oracle_algorithms_12_0.png)
    



**Theory: watch the rotation.**
Success oscillates with the number of iterations. For a fixed $N$ it's periodic in $k$, and the first peak is the useful one.

**This cell:** computes P(marked) exactly with `Statevector` for $k = 0 \dots 8$ and $n = 3$ and $4$, and compares with $\sin^2((2k+1)\theta)$.


```python
ks = np.arange(0, 9)
for n, marked, color in ((3, "101", "C0"), (4, "1011", "C1")):
    p = [Statevector(grover(n, marked, k, measure=False)).probabilities_dict().get(marked, 0) for k in ks]
    k_opt, theta = optimal_k(n)
    fine = np.linspace(0, 8, 200)
    plt.plot(fine, np.sin((2 * fine + 1) * theta) ** 2, color=color, lw=1)
    plt.plot(ks, p, "o", color=color, label=f"n = {n} (N = {2**n}): optimal k = {k_opt}, P = {p[k_opt]:.3f}")
plt.xlabel("Grover iterations k"); plt.ylabel("P(marked)"); plt.legend(); plt.grid(alpha=.3)
plt.title("Grover success oscillates: too many iterations overshoot")
plt.show()
```


    
![png](06_oracle_algorithms_files/06_oracle_algorithms_14_0.png)
    


## 5. Why depth limits Grover on today's hardware

**Theory: the cost of a multi-controlled Z.**
The oracle and the diffuser each need a gate that touches *all* $n$ qubits.
- On the chip that's built from CZs: a CCZ (3 qubits) costs about 6–8 CZs, and the count grows quickly with more controls.
- Routing adds SWAPs, because no qubit has more than 3 neighbours (notebook 02).
- The number of iterations also grows, like $\sqrt{N}$.

So the total CZ count explodes with $n$, while the estimated success (the product of (1 − error), as in notebook 02) collapses.
Grover's speedup is real, but it needs error-corrected qubits to matter for big searches.

**This cell:** for $n = 2 \dots 5$ at the optimal $k$, transpiles for FakeFez and prints the CZ count, the depth, the estimated success and the ideal success.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
target = fake.target
pm_fake = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=7)

def estimated_success(circ):
    """Product of (1 - error) over every operation, as in notebook 02."""
    p = 1.0
    for inst in circ.data:
        if inst.operation.name == "barrier":
            continue
        props = target[inst.operation.name].get(tuple(circ.find_bit(q).index for q in inst.qubits))
        if props is not None and props.error is not None:
            p *= 1 - props.error
    return p

print(f"{'n':>2} {'N':>3} {'k':>2} | {'CZ':>4} {'depth':>5} | est. success | ideal P(marked)")
for n in range(2, 6):
    marked = "1" * n
    k, theta = optimal_k(n)
    isa = pm_fake.run(grover(n, marked, k))
    print(f"{n:>2} {2**n:>3} {k:>2} | {isa.count_ops().get('cz', 0):>4} {isa.depth():>5} | "
          f"{estimated_success(isa):>12.3f} | {np.sin((2 * k + 1) * theta) ** 2:.3f}")
```

     n   N  k |   CZ depth | est. success | ideal P(marked)
     2   4  1 |    2     9 |        0.985 | 1.000
     3   8  2 |   39   140 |        0.876 | 0.945
     4  16  3 |  111   435 |        0.693 | 0.961
     5  32  4 |  517  1431 |        0.188 | 0.999
    

## 6. Rehearse on FakeFez (free)

**Theory: what "success" means with noise.**
Noise pushes every output towards uniformly random. For Grover that's $1/N$ per item (12.5 % for $N = 8$), so a result is only meaningful well above that line.
Deutsch–Jozsa and Bernstein–Vazirani are short circuits; Grover with $n = 3, k = 2$ is much deeper.

**This cell:** runs the six planned hardware circuits in one FakeFez Sampler call:
- Deutsch–Jozsa with "constant 1" and with "balanced: x0 xor x1x2";
- Bernstein–Vazirani with $s$ = `1011`;
- Grover with $n = 2, k = 1$;
- Grover with $n = 3$ at $k = 1$ and at the optimal $k = 2$.

It prints the probability of the "right" answer for each, next to random guessing.


```python
from qiskit_ibm_runtime import SamplerV2 as Sampler

def planned():
    """(name, circuit, register, right answer, chance of guessing it at random)."""
    return [
        ("DJ constant 1", query_circuit(dj_oracle("constant 1"), 3), "out", "000", 1 / 8),
        ("DJ balanced (x0^x1x2)", query_circuit(dj_oracle("balanced: x0 xor x1x2"), 3), "out", "not 000", 7 / 8),
        ("BV s=1011", bv, "out", SECRET, 1 / 16),
        ("Grover n=2 k=1", grover(2, "11", 1), "meas", "11", 1 / 4),
        ("Grover n=3 k=1", grover(3, "101", 1), "meas", "101", 1 / 8),
        ("Grover n=3 k=2", grover(3, "101", 2), "meas", "101", 1 / 8),
    ]

def score(results, label):
    print(f"--- {label} ---")
    print(f"{'circuit':<23} | P(right answer) | random guess")
    out = {}
    for (name, _, reg, right, chance), r in zip(planned(), results):
        c = getattr(r.data, reg).get_counts()
        p = 1 - c.get("000", 0) / SHOTS if right == "not 000" else c.get(right, 0) / SHOTS
        out[name] = p
        print(f"{name:<23} | {p:>15.3f} | {chance:>12.3f}")
    return out

isa_fake = [pm_fake.run(c) for _, c, *_ in planned()]
print("CZ counts on the chip:", [c.count_ops().get("cz", 0) for c in isa_fake])
fake_scores = score(Sampler(mode=fake).run(isa_fake, shots=SHOTS).result(), "FakeFez")
```

    CZ counts on the chip:

     [0, 8, 3, 2, 19, 39]
    

    --- FakeFez ---
    circuit                 | P(right answer) | random guess
    DJ constant 1           |           0.995 |        0.125
    DJ balanced (x0^x1x2)   |           0.996 |        0.875
    BV s=1011               |           0.978 |        0.062
    Grover n=2 k=1          |           0.987 |        0.250
    Grover n=3 k=1          |           0.708 |        0.125
    Grover n=3 k=2          |           0.814 |        0.125
    

## 7. On real hardware (one small job)

**Cost.** 6 circuits × 2000 shots = 12,000 shots, roughly **6 s** by the cost model. The cap is 45 s.

**This cell:** connects (free), shows the budget and prints the estimate.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
show_usage(service)
estimate_cost(n_circuits=len(planned()), shots_per_circuit=SHOTS);
```

    QPU time used in the last 28 days: 50 s of 600 s (550 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    6 circuits x 2000 shots = 12,000 shots -> roughly 6 s of QPU time
    

**This cell:** transpiles the six circuits against the **live** chip, then reloads the saved job, or submits it if `RUN_ON_HARDWARE` is True and the label is new.
It prints the hardware scores next to FakeFez's, and the QPU time charged.

**What to look for:**
- Do the short circuits (Deutsch–Jozsa, Bernstein–Vazirani) stay near 100 %?
- How far does the deep circuit (Grover $n = 3$, $k = 2$) fall towards the 12.5 % of random guessing?
- Does $k = 2$ still beat $k = 1$ on hardware, as it does ideally (94.5 % vs 78.1 %)?


```python
RUN_ON_HARDWARE = False  # set True to submit once (the saved label reloads either way)
LABEL = "06-grover"

hw = service.least_busy(operational=True, simulator=False)       # free: picks a chip, sends nothing
pm_hw = generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7)
hw_circuits = [pm_hw.run(c) for _, c, *_ in planned()]

job, backend_name = run_sampler_cached(service, LABEL, hw_circuits, run=RUN_ON_HARDWARE, shots=SHOTS,
                                       max_seconds=45, backend=hw, transpile=False)
if job is not None:
    print("Status:", job.status(), "(waiting in the queue is free)")
    hw_scores = score(job.result(), backend_name)
    print()
    print("FakeFez for comparison:", {k: round(v, 3) for k, v in fake_scores.items()})
    print_job_cost(job)
```

    Reusing saved job '06-grover' (dcfcn70m0k8s738nldm0): no QPU time spent.
    Status: DONE (waiting in the queue is free)
    

    --- ibm_fez ---
    circuit                 | P(right answer) | random guess
    DJ constant 1           |           0.998 |        0.125
    DJ balanced (x0^x1x2)   |           0.994 |        0.875
    BV s=1011               |           0.904 |        0.062
    Grover n=2 k=1          |           0.960 |        0.250
    Grover n=3 k=1          |           0.722 |        0.125
    Grover n=3 k=2          |           0.773 |        0.125
    
    FakeFez for comparison: {'DJ constant 1': 0.995, 'DJ balanced (x0^x1x2)': 0.996, 'BV s=1011': 0.978, 'Grover n=2 k=1': 0.987, 'Grover n=3 k=1': 0.708, 'Grover n=3 k=2': 0.814}
    QPU time charged for this job: 5 s
    Session-log line: hardware `06-grover` on ibm_fez (job `dcfcn70m0k8s738nldm0`, ran 2026-12-13 16:45 UTC), cost 5 s.
    

## Exercises (free)
1. Write a Deutsch–Jozsa oracle for a 4-bit balanced function of your own. Check that the algorithm never outputs `0000` for it.
2. Run Bernstein–Vazirani with an oracle that *isn't* linear, such as $x_0 x_1$ (one CCX). What does the output distribution look like? Why can't it be read as a single string?
3. Mark **two** items in the 3-qubit Grover search (an oracle that flips both signs). What's the optimal $k$ now, and what's P(either marked)?
4. Replace the hand-built `diffuser` with `qiskit.circuit.library.grover_operator` and compare the transpiled CZ counts.

## Session log
### 2026-12-13
- Notebook written: phase kickback, Deutsch–Jozsa, Bernstein–Vazirani, Grover (iterations and overshoot), depth scaling on FakeFez, FakeFez rehearsal.
- Phase kickback: with f = x1 AND x0, only |11⟩ (shown as |011⟩ with the ancilla back in |0⟩) gets the minus sign.
- Deutsch–Jozsa (n = 3): both constant oracles → `000` every time; parity → `111`; x0 ⊕ x1x2 → four outputs, never `000`. One query each.
- Bernstein–Vazirani: secret `1011` read in one query, 2000/2000.
- Grover ideal: n = 3 optimal k = 2 → P = 0.945; n = 4 optimal k = 3 → 0.961. Overshoot is visible past the optimum.
- Depth on FakeFez at the optimal k: n = 2: 2 CZ (est. 0.985); n = 3: 39 CZ (0.876); n = 4: 111 CZ (0.693); n = 5: **517 CZ (0.188)**. Grover needs error correction to scale.
- FakeFez scores: DJ constant 0.992, DJ balanced 0.996, BV 0.973, Grover n=2 0.988, Grover n=3 k=1 0.716, **k=2 0.828** (k = 2 still wins).
- Hardware job `06-grover` prepared (6 circuits × 2000 shots, ~6 s estimated); **it ran the same day, see below**.
- **Hardware:** `06-grover` on **ibm_fez** (job `dcfcn70m0k8s738nldm0`, ran 2026-12-13 16:45 UTC), submitted by me from the notebook. Cost **5 s** (estimated 6 s; recorded automatically by `print_job_cost`).

  | circuit | ibm_fez | FakeFez | random guess |
  |---|---|---|---|
  | DJ constant 1 | 0.998 | 0.995 | 0.125 |
  | DJ balanced (x0 ⊕ x1x2) | 0.994 | 0.996 | 0.875 |
  | BV s = 1011 | 0.904 | 0.978 | 0.062 |
  | Grover n = 2, k = 1 | 0.960 | 0.987 | 0.25 |
  | Grover n = 3, k = 1 | 0.722 | 0.708 | 0.125 |
  | Grover n = 3, k = 2 | **0.773** | 0.814 | 0.125 |

  - Short circuits stayed near perfect: one-query Deutsch–Jozsa at 99 %+.
  - Bernstein–Vazirani dropped to 0.904. The most common wrong answer was `0000` (95 shots), the all-zero string, which a lost phase kickback would produce (for example an error on the ancilla's |−⟩).
  - **Grover n = 3 with 39 CZs: 77 % on real hardware, about 6× better than guessing, and k = 2 still beat k = 1.**
- Re-executed the notebook afterwards (once it was closed in VS Code) to save the hardware output (job reloaded, no QPU time).
