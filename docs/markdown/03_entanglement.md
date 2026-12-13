# 03 · Entanglement: Bell states, the Estimator, and the CHSH test
**Goal:** understand entanglement well enough to *prove* it on real hardware.
A quantum computer can produce correlations that no classical explanation can reproduce, and the CHSH test turns that into a single number.

Plan: the four Bell states (exact) → telling them apart → why each qubit alone looks random → the **Estimator** and observables → GHZ coherence → the CHSH test, ideal, then on FakeFez → one Estimator job on real hardware.
Everything is free except the last section, which is switched off by default.

**Why this matters for the capstone (notebooks 10–12):**
- **Quantum illumination (11) is built from this notebook's parts.** The entangled probe is a Bell pair $|\Phi^+\rangle$. The receiver is the **Bell measurement**, "telling the Bell states apart" (CX, then H, then measure). The target's detection is "did the return come back as $\Phi^+$?"
- **"Each qubit alone looks random"** (the partial trace) is why the reflected signal looks exactly like thermal noise to anyone without the idler. Only the joint measurement sees the correlation.
- **Entanglement versus correlation:** 11 shows the advantage *survives after entanglement is gone*. 12 shows Heisenberg scaling *without any entanglement*. Both need a precise idea of what entanglement is and isn't, which is what this notebook and CHSH give.
- The **Estimator** and Pauli observables introduced here are what 09A uses to break the VQE energy into terms.

## 1. The four Bell states

**Theory: the Bell basis.**
Two qubits have four *maximally entangled* states, called the Bell states:

$$|\Phi^\pm\rangle = \tfrac{1}{\sqrt2}\left(|00\rangle \pm |11\rangle\right), \qquad |\Psi^\pm\rangle = \tfrac{1}{\sqrt2}\left(|01\rangle \pm |10\rangle\right)$$

- **Φ** ("phi") states: the two qubits always *agree* in the Z basis.
- **Ψ** ("psi") states: they always *disagree*.
- The **±** sign is a phase. A Z-basis measurement can't see it, but an X-basis measurement can (section 2).

The four states are orthogonal, so they form a basis, like $|00\rangle, |01\rangle, |10\rangle, |11\rangle$ do.
Each one comes from the same H + CX circuit as notebook 00, with an X gate first:
- X on qubit 0 makes $H|1\rangle = |-\rangle$, which gives the − sign.
- X on qubit 1 flips the target, which turns "agree" into "disagree".

**This cell:** defines `bell(name)` and shows each state's amplitudes. Qubit 0 is the rightmost bit.


```python
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

def bell(name):
    """Prepare one of the four Bell states from |00>."""
    qc = QuantumCircuit(2, name=name)
    if name in ("Phi-", "Psi-"):
        qc.x(0)          # H|1> = |->: gives the minus sign
    if name in ("Psi+", "Psi-"):
        qc.x(1)          # flips the target: "agree" becomes "disagree"
    qc.h(0)
    qc.cx(0, 1)
    return qc

BELL = ["Phi+", "Phi-", "Psi+", "Psi-"]
LATEX = {"Phi+": r"|\Phi^+\rangle = ", "Phi-": r"|\Phi^-\rangle = ", "Psi+": r"|\Psi^+\rangle = ", "Psi-": r"|\Psi^-\rangle \;\hat=\; "}
for name in BELL:
    display(Statevector(bell(name)).draw("latex", prefix=LATEX[name]))
bell("Psi-").draw("mpl")
```


$$|\Phi^+\rangle = \frac{\sqrt{2}}{2} |00\rangle+\frac{\sqrt{2}}{2} |11\rangle$$



$$|\Phi^-\rangle = \frac{\sqrt{2}}{2} |00\rangle- \frac{\sqrt{2}}{2} |11\rangle$$



$$|\Psi^+\rangle = \frac{\sqrt{2}}{2} |01\rangle+\frac{\sqrt{2}}{2} |10\rangle$$



$$|\Psi^-\rangle \;\hat=\; - \frac{\sqrt{2}}{2} |01\rangle+\frac{\sqrt{2}}{2} |10\rangle$$





    
![png](03_entanglement_files/03_entanglement_3_4.png)
    



The circuit for $|\Psi^-\rangle$ actually produces $\frac{1}{\sqrt2}(|10\rangle - |01\rangle) = -|\Psi^-\rangle$.
The overall −1 is a *global phase*: no measurement can detect it, so it's the same physical state (hence the $\hat=$).

## 2. Telling the Bell states apart

**Theory: the Bell measurement.**
- A **Z-basis** measurement tells Φ from Ψ (agree or disagree), but not + from −. Both Φ states give 50 % `00` and 50 % `11`.
- To read everything, *undo* the preparation: apply CX, then H, then measure. Every gate is reversible, so each Bell state goes back to the basis state it came from:

| state | after CX, H | bitstring (q1 q0) |
|---|---|---|
| $\Phi^+$ | $\lvert 00\rangle$ | `00` |
| $\Phi^-$ | $\lvert 01\rangle$ | `01` |
| $\Psi^+$ | $\lvert 10\rangle$ | `10` |
| $\Psi^-$ | $\lvert 11\rangle$ | `11` |

This **Bell measurement** is the key ingredient of teleportation and superdense coding, which come in notebook 04.

**This cell:** measures each Bell state both ways with Aer's ideal Sampler (8 circuits in one call) and prints the counts.


```python
from qiskit_aer.primitives import SamplerV2 as AerSampler

def z_measurement(qc):
    m = qc.copy()
    m.measure_all()
    return m

def bell_measurement(qc):
    """Undo the Bell preparation (CX, then H) and measure: each Bell state gives one bitstring."""
    m = qc.copy()
    m.cx(0, 1)
    m.h(0)
    m.measure_all()
    return m

SHOTS = 1000
circs = [z_measurement(bell(n)) for n in BELL] + [bell_measurement(bell(n)) for n in BELL]
res = AerSampler(seed=1).run(circs, shots=SHOTS).result()
print(f"{'state':>6} | {'Z-basis counts':<26} | Bell-measurement counts")
for i, n in enumerate(BELL):
    z = dict(sorted(res[i].data.meas.get_counts().items()))
    b = dict(sorted(res[4 + i].data.meas.get_counts().items()))
    print(f"{n:>6} | {str(z):<26} | {b}")
```

     state | Z-basis counts             | Bell-measurement counts
      Phi+ | {'00': 491, '11': 509}     | {'00': 1000}
      Phi- | {'00': 532, '11': 468}     | {'01': 1000}
      Psi+ | {'01': 525, '10': 475}     | {'10': 1000}
      Psi- | {'01': 499, '10': 501}     | {'11': 1000}
    

## 3. Each qubit alone is random

**Theory: reduced states and purity.**
To describe *one* qubit of an entangled pair, average over everything that could happen to the other one. This is the **partial trace**, and the result is a **density matrix** $\rho$, a 2×2 matrix that can describe uncertain (mixed) states as well as pure ones.
- **Purity** $\mathrm{Tr}(\rho^2)$ is 1 for a pure state and ½ for a completely random qubit (the *maximally mixed* state $\rho = I/2$).
- For a Bell state, each qubit alone is maximally mixed: it holds **no information on its own**. All the information is in the *correlations* between the two qubits.
- A **product state** such as $|+\rangle|+\rangle$ is different: each qubit is pure by itself. Its two qubits are independent, so there's nothing to correlate.

This is a good working definition: a pure two-qubit state is entangled exactly when its single-qubit parts are mixed.

**This cell:** computes qubit 0's reduced density matrix for a Bell state and for $|+\rangle|+\rangle$, and prints its purity.


```python
from qiskit.quantum_info import partial_trace

def one_qubit_view(state, keep):
    """Reduced state of one qubit: trace out all the others."""
    return partial_trace(state, [q for q in range(state.num_qubits) if q != keep])

product = QuantumCircuit(2)
product.h([0, 1])                     # |+>|+>: not entangled
for label, circ in [("Bell Phi+", bell("Phi+")), ("product |+>|+>", product)]:
    rho0 = one_qubit_view(Statevector(circ), keep=0)
    print(f"{label:<15} qubit 0 alone: purity {rho0.purity().real:.2f}, density matrix:")
    print(np.round(rho0.data.real, 3), "\n")
```

    Bell Phi+       qubit 0 alone: purity 0.50, density matrix:
    [[0.5 0. ]
     [0.  0.5]] 
    
    product |+>|+>  qubit 0 alone: purity 1.00, density matrix:
    [[0.5 0.5]
     [0.5 0.5]] 
    
    

## 4. The Estimator: measuring expectation values

**Theory: observables, Pauli strings and expectation values.**
An **observable** is a quantity you can measure, written as a Hermitian matrix. The simplest are **Pauli strings** such as $Z \otimes Z$ or $X \otimes X$: tensor products of $I, X, Y, Z$, whose measurement outcomes are always +1 or −1.
- The **expectation value** $\langle P\rangle = \langle\psi|P|\psi\rangle$ is the average outcome: $P(+1) - P(-1)$, between −1 and +1.
- $\langle ZZ\rangle = P(\text{bits equal}) - P(\text{bits differ})$. It measures how strongly the qubits are correlated in the Z basis.
- $\langle XX\rangle$ is the same thing in the X basis: rotate both qubits with H first (notebook 01, section 4), then compare bits.

The **Estimator** primitive does this for you. You give it circuits and observables; it adds the basis rotations, measures, groups observables that can share circuits, and returns `evs` (the expectation values) and `stds` (their standard errors).

⚠️ **Label order:** `SparsePauliOp("ZX")` means **X on qubit 0** and **Z on qubit 1**. The rightmost letter is qubit 0, the same as in bitstrings.

**Each Bell state has a signature:**

| | ⟨ZZ⟩ | ⟨XX⟩ | ⟨YY⟩ |
|---|---|---|---|
| $\Phi^+$ | +1 | +1 | −1 |
| $\Phi^-$ | +1 | −1 | +1 |
| $\Psi^+$ | −1 | +1 | +1 |
| $\Psi^-$ | −1 | −1 | −1 |

**This cell:** checks the table with `StatevectorEstimator`, the exact reference Estimator. Each PUB is (circuit, list of observables).


```python
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

observables = [SparsePauliOp(p) for p in ("ZZ", "XX", "YY")]
pubs = [(bell(n), observables) for n in BELL]          # one PUB per state, three observables each
res = StatevectorEstimator().run(pubs).result()
print(f"{'state':>6}   <ZZ>   <XX>   <YY>")
for n, r in zip(BELL, res):
    print(f"{n:>6}  " + "  ".join(f"{v:+.2f}" for v in r.data.evs))
```

     state   <ZZ>   <XX>   <YY>
      Phi+  +1.00  +1.00  -1.00
      Phi-  +1.00  -1.00  +1.00
      Psi+  -1.00  +1.00  +1.00
      Psi-  -1.00  -1.00  -1.00
    

**Theory: what the Estimator does inside.**
An expectation value comes from ordinary measurements. For a string of Z's, each shot contributes $(-1)^{\text{number of 1s}}$: +1 if the parity is even, −1 if it's odd. Average that over all shots.
For other Paulis, first rotate each qubit so the Pauli becomes Z, using H for X, or S† then H for Y.
Each observable is averaged over a finite number of shots, so it carries shot noise: a standard error of at most $1/\sqrt{\text{shots}}$.

**This cell:** measures ⟨ZZ⟩ and ⟨XX⟩ of $|\Phi^-\rangle$ by hand from Sampler counts, which is what the Estimator does internally.


```python
def parity_expval(counts):
    """<Z...Z> from counts: each shot gives +1 for an even number of 1s, -1 for odd."""
    shots = sum(counts.values())
    return sum((-1) ** bits.count("1") * c for bits, c in counts.items()) / shots

phi_minus = bell("Phi-")
zz_circ = phi_minus.copy(); zz_circ.measure_all()
xx_circ = phi_minus.copy(); xx_circ.h([0, 1]); xx_circ.measure_all()    # rotate X -> Z on both qubits
res = AerSampler(seed=1).run([zz_circ, xx_circ], shots=4000).result()
print("Phi-  <ZZ> from counts:", round(parity_expval(res[0].data.meas.get_counts()), 3), "  (exact +1)")
print("Phi-  <XX> from counts:", round(parity_expval(res[1].data.meas.get_counts()), 3), "  (exact -1)")
```

    Phi-  <ZZ> from counts: 1.0   (exact +1)
    Phi-  <XX> from counts: -1.0   (exact -1)
    

## 5. GHZ revisited: is it really entangled?

**Theory: coherence, and what a Z-basis measurement misses.**
In notebook 02 the GHZ score was P(`00000` or `11111`). A **classical mixture**, "flip a coin, then set every qubit to 0 or every qubit to 1", gets exactly the same score.
The difference between the two is **coherence**: the GHZ state is a *superposition* of all-0 and all-1, not a coin flip.
- Any Z-type observable, such as $\langle Z_0 Z_1\rangle$ (written `ZZIII`; I means "do nothing to this qubit"), gives the same answer for both.
- $\langle X^{\otimes 5}\rangle$ (`XXXXX`) separates them: +1 for GHZ and 0 for the mixture. The X-basis measurement detects the phase between $|00000\rangle$ and $|11111\rangle$.

On hardware you'd measure both, and together they give the GHZ fidelity $F = \tfrac12\left[P(0\cdots0) + P(1\cdots1)\right] + \tfrac12\left|\text{coherence}\right|$ (for any number of qubits, coherence = ⟨X⋯X⟩ when the relative phase is 0).

**This cell:** builds the 5-qubit GHZ chain from notebook 02 and the classical mixture as density matrices, then compares them exactly.


```python
from qiskit.quantum_info import DensityMatrix

n = 5
ghz = QuantumCircuit(n)
ghz.h(0)
for q in range(n - 1):
    ghz.cx(q, q + 1)                                   # the chain from notebook 02
ghz_state = DensityMatrix(ghz)
mixture = 0.5 * DensityMatrix.from_label("0" * n) + 0.5 * DensityMatrix.from_label("1" * n)   # classical coin

for name, rho in [("GHZ", ghz_state), ("classical mixture", mixture)]:
    p = rho.probabilities_dict()
    print(f"{name:<18} P(00000 or 11111) = {p.get('0' * n, 0) + p.get('1' * n, 0):.2f}   "
          f"<ZZIII> = {rho.expectation_value(SparsePauliOp('ZZIII')).real:+.2f}   "
          f"<XXXXX> = {rho.expectation_value(SparsePauliOp('X' * n)).real:+.2f}")
```

    GHZ                P(00000 or 11111) = 1.00   <ZZIII> = +1.00   <XXXXX> = +1.00
    classical mixture  P(00000 or 11111) = 1.00   <ZZIII> = +1.00   <XXXXX> = +0.00
    

## 6. The CHSH test

**Theory: Bell's theorem as a game.**
Alice and Bob each hold one qubit of a Bell pair, far apart. Each picks one of two measurements at random and records ±1:
- Alice measures $A_0$ or $A_1$;
- Bob measures $B_0$ or $B_1$.

They then combine their correlations into

$$S = \langle A_0 B_0\rangle - \langle A_0 B_1\rangle + \langle A_1 B_0\rangle + \langle A_1 B_1\rangle .$$

**The classical limit.** Suppose every outcome were decided in advance by some hidden values $a_0, a_1, b_0, b_1 = \pm1$ (a *local hidden-variable* theory). Then each shot gives
$a_0(b_0 - b_1) + a_1(b_0 + b_1)$. One of the brackets is 0 and the other is ±2, so every shot gives ±2, and the average obeys **|S| ≤ 2**.

**The quantum limit.** Entangled qubits can reach $|S| = 2\sqrt2 \approx 2.83$ (*Tsirelson's bound*). Measuring |S| > 2 rules out *every* local hidden-variable explanation.
This is Bell's theorem; the experiments that confirmed it earned Aspect, Clauser and Zeilinger the 2022 Nobel Prize in Physics.

**Our setup.** Start from $|\Phi^+\rangle$.
- **Alice** is qubit 1. She measures $A_0 = Z$ or $A_1 = X$.
- **Bob** is qubit 0. He first rotates his qubit with $R_Y(\theta)$, then measures $B_0 = Z$ or $B_1 = X$. In effect, his two measurement axes are turned by θ in the x–z plane.
- Labels read "Alice Bob" (qubit 1, qubit 0), so the four observables are `ZZ`, `ZX`, `XZ`, `XX`.

Two sign patterns are worth plotting:
- $S_1 = ZZ - ZX + XZ + XX$, which peaks at θ = 7π/4;
- $S_2 = ZZ + ZX - XZ + XX$, which peaks at θ = π/4.

**This cell:** builds the parameterized circuit and sweeps 16 angles in **one** Estimator call. The observables have shape (4, 1) and the angles (16, 1); they *broadcast* to a (4, 16) grid of expectation values.


```python
from qiskit.circuit import Parameter

theta = Parameter("θ")
chsh = bell("Phi+")
chsh.ry(theta, 0)           # turn Bob's measurement axes by θ (qubit 0 = Bob, qubit 1 = Alice)

LABELS = ["ZZ", "ZX", "XZ", "XX"]                       # "Alice Bob": A0 = Z, A1 = X;  B0 = Z, B1 = X
chsh_obs = [[SparsePauliOp(l)] for l in LABELS]         # shape (4, 1)
angles = np.linspace(0, 2 * np.pi, 17)[:-1]             # 16 angles in steps of π/8
angle_values = angles.reshape(-1, 1)                    # shape (16, 1): one row per angle

def chsh_S(evs):
    zz, zx, xz, xx = evs
    return zz - zx + xz + xx, zz + zx - xz + xx         # S1, S2

ideal = StatevectorEstimator().run([(chsh, chsh_obs, angle_values)]).result()[0]
print("evs shape:", ideal.data.evs.shape, "(4 observables x 16 angles)")
S1_ideal, S2_ideal = chsh_S(ideal.data.evs)
print(f"max |S| = {max(abs(S1_ideal).max(), abs(S2_ideal).max()):.3f}   (2√2 = {2 * np.sqrt(2):.3f})")
chsh.draw("mpl")
```

    evs shape:

     (4, 16) (4 observables x 16 angles)
    max |S| = 2.828   (2√2 = 2.828)
    




    
![png](03_entanglement_files/03_entanglement_21_2.png)
    



**Theory: the curves.** For $|\Phi^+\rangle$ the correlations are cosines of the angle between the two measurement axes. Adding them up gives
$S_1(\theta) = 2\sqrt2\cos(\theta + \pi/4)$ and $S_2(\theta) = 2\sqrt2\cos(\theta - \pi/4)$.
Wherever a curve leaves the grey band (|S| ≤ 2), no classical model can explain the data.

**This cell:** `plot_chsh` draws the theory curves, the classical band and the ±2√2 limits, plus any measured series, passed as `name=(S1, S2)`.


```python
def plot_chsh(**series):
    """S1 and S2 versus θ: theory curves plus any measured series, each given as name=(S1, S2)."""
    fine = np.linspace(0, 2 * np.pi, 300)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axhspan(-2, 2, color="0.92", label="classical limit |S| ≤ 2")
    for y in (2 * np.sqrt(2), -2 * np.sqrt(2)):
        ax.axhline(y, color="k", ls=":", lw=1)
    ax.plot(fine, 2 * np.sqrt(2) * np.cos(fine + np.pi / 4), "C0-", lw=1, label="theory S1")
    ax.plot(fine, 2 * np.sqrt(2) * np.cos(fine - np.pi / 4), "C1-", lw=1, label="theory S2")
    for (name, (s1, s2)), m in zip(series.items(), "os^"):
        ax.plot(angles, s1, "C0" + m, label=f"{name} S1")
        ax.plot(angles, s2, "C1" + m, mfc="none", label=f"{name} S2")
    ax.set_xlabel("θ (rad)"); ax.set_ylabel("S")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8); ax.grid(alpha=.3)
    plt.tight_layout(); plt.show()

plot_chsh(ideal=(S1_ideal, S2_ideal))
```


    
![png](03_entanglement_files/03_entanglement_23_0.png)
    


## 7. Rehearse on FakeFez (free)

**Theory: how noise shrinks S.**
Noise (gate errors, decoherence, readout errors) weakens every correlation. Roughly, each $\langle A B\rangle$ is multiplied by a *visibility* $V < 1$, so $S_{\max} \approx 2\sqrt2\, V$.
The violation survives as long as $V > 1/\sqrt2 \approx 0.71$. A two-qubit circuit with one CZ should be well above that.

**Why `BackendEstimatorV2`?** A transpiled (ISA) circuit is as wide as the chip: 156 qubits.
The runtime Estimator's local mode tried to simulate all of them and ran out of memory. `BackendEstimatorV2` works the way the real Estimator does:
it rotates, measures and counts on `AerSimulator.from_backend(fake)`, and that simulator skips the idle qubits. Because it really measures, readout errors are included too.

**Mapping observables.** After transpiling, Alice and Bob sit on two physical qubits somewhere on the chip, so each observable must move with them: `apply_layout` turns the 2-qubit `"ZX"` into a 156-qubit Pauli string.

**This cell:** transpiles for FakeFez, maps the observables, and runs the sweep with `PRECISION = 0.04` (625 shots per circuit), the same setting planned for hardware.
`report` prints the best S values, their standard errors, and how many standard errors they sit above the classical limit.


```python
from qiskit.primitives import BackendEstimatorV2
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
isa_chsh = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=7).run(chsh)
isa_obs = [[o.apply_layout(isa_chsh.layout) for o in row] for row in chsh_obs]
bob, alice = isa_chsh.layout.final_index_layout()
print(f"On the chip: Alice = physical qubit {alice}, Bob = physical qubit {bob}; "
      f"each observable is now a {isa_obs[0][0].num_qubits}-qubit Pauli string")

def report(name, evs, stds):
    """Print the CHSH peaks with their standard errors; return (S1, S2)."""
    S1, S2 = chsh_S(evs)
    for label, S, i in (("S2 at θ = π/4 ", S2, 2), ("S1 at θ = 7π/4", S1, 14)):
        err = np.sqrt((stds[:, i] ** 2).sum())          # 4 independent estimates add in quadrature
        print(f"{name}: {label} = {S[i]:.3f} ± {err:.3f}  ->  {(S[i] - 2) / err:.1f} standard errors above 2")
    return S1, S2

PRECISION = 0.04             # target standard error per expectation value (~625 shots per circuit)
fake_est = BackendEstimatorV2(backend=AerSimulator.from_backend(fake), options={"default_precision": PRECISION})
fake_res = fake_est.run([(isa_chsh, isa_obs, angle_values)]).result()[0]
S1_fake, S2_fake = report("FakeFez", fake_res.data.evs, fake_res.data.stds)
plot_chsh(ideal=(S1_ideal, S2_ideal), FakeFez=(S1_fake, S2_fake))
```

    On the chip: Alice = physical qubit 22, Bob = physical qubit 23; each observable is now a 156-qubit Pauli string
    

    FakeFez: S2 at θ = π/4  = 2.710 ± 0.059  ->  12.1 standard errors above 2
    FakeFez: S1 at θ = 7π/4 = 2.742 ± 0.058  ->  12.8 standard errors above 2
    


    
![png](03_entanglement_files/03_entanglement_26_2.png)
    


## 8. The CHSH test on real hardware (one Estimator job)

**Cost.** The Estimator needs one circuit per measurement basis per angle: 4 bases × 16 angles = **64 circuits**.
A precision of 0.04 means about $1/0.04^2 = 625$ shots each, 40,000 shots in all. By the cost model in the roadmap, that's roughly **14 s** of QPU time.
- The job is capped at 45 s, and `run_estimator_cached` refuses to submit if less budget than that is left.
- `resilience_level = 0` means **raw** results, with no error mitigation (that's notebook 08). So if S comes out above 2, no post-processing trick produced it.
- The standard error of S is at most $\sqrt{4}\times 0.04 = 0.08$. In practice it's smaller (FakeFez: 0.06), because a strongly correlated observable varies less from shot to shot.
  Even at 0.08, an S around 2.5 would sit about 6 standard errors above the classical limit.

**This cell:** connects (free), shows the budget, and prints the cost estimate.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_estimator_cached, print_job_cost

service = QiskitRuntimeService()
show_usage(service)
estimate_cost(n_circuits=len(LABELS) * len(angles), shots_per_circuit=int(np.ceil(1 / PRECISION**2)));
```

    QPU time used in the last 28 days: 27 s of 600 s (573 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    64 circuits x 625 shots = 40,000 shots -> roughly 14 s of QPU time
    

**How `run_estimator_cached` works.** It's the Estimator version of `run_sampler_cached`:
- if the label `03-chsh` is already saved, it reloads that job for free;
- otherwise, and only if `RUN_ON_HARDWARE` is True, it checks the budget, submits with the cap, precision and resilience level above, and saves the job ID.

As in notebook 02, the circuit is transpiled here against the **live** chip, so it uses today's calibration. The observables are mapped to the chosen qubits, and the job is sent with `transpile=False`.

**This cell:** reloads or submits the job, then prints the S values with their standard errors, plots ideal, FakeFez and hardware together, and prints the QPU time charged.


```python
RUN_ON_HARDWARE = False  # set True to submit once (the saved label reloads either way)
LABEL = "03-chsh"

hw = service.least_busy(operational=True, simulator=False)       # free: picks a chip, sends nothing
hw_isa = generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7).run(chsh)
hw_obs = [[o.apply_layout(hw_isa.layout) for o in row] for row in chsh_obs]

job, backend_name = run_estimator_cached(service, LABEL, [(hw_isa, hw_obs, angle_values)], run=RUN_ON_HARDWARE,
                                         precision=PRECISION, resilience_level=0, max_seconds=45,
                                         backend=hw, transpile=False)
if job is not None:
    print("Status:", job.status(), "(waiting in the queue is free)")
    hw_res = job.result()[0]
    S1_hw, S2_hw = report(backend_name, hw_res.data.evs, hw_res.data.stds)
    plot_chsh(ideal=(S1_ideal, S2_ideal), FakeFez=(S1_fake, S2_fake), **{backend_name: (S1_hw, S2_hw)})
    print_job_cost(job)
```

    Reusing saved job '03-chsh' (dcfc2l7amn1s73asng6g): no QPU time spent.
    Status: DONE (waiting in the queue is free)
    

    ibm_marrakesh: S2 at θ = π/4  = 2.749 ± 0.058  ->  12.9 standard errors above 2
    ibm_marrakesh: S1 at θ = 7π/4 = 2.694 ± 0.059  ->  11.8 standard errors above 2
    


    
![png](03_entanglement_files/03_entanglement_31_2.png)
    


    QPU time charged for this job: 13 s
    

## Exercises (free)
1. Use $|\Psi^-\rangle$ instead of $|\Phi^+\rangle$ in the CHSH circuit. At which angles is |S| largest now, and with which sign?
2. Replace the Bell pair with the product state $|0\rangle|+\rangle$ and redo the ideal sweep. Can |S| ever exceed 2? Why not?
3. For the 3-qubit GHZ state, compute $\langle Z_0 Z_2\rangle$ and $\langle X_0 X_1\rangle$. Why is the second one 0, even though $\langle XXX\rangle = 1$?
4. If S were 2.5 on hardware, what precision per expectation value would you need to show S > 2 by 5 standard errors? How many shots, and how many QPU seconds, would that cost?

## Session log
### 2026-12-13
- Notebook written: Bell states and the Bell measurement, partial trace and purity, Estimator and Pauli observables, GHZ coherence, CHSH ideal and FakeFez.
- Simulator results: the Bell measurement identifies all four states perfectly (1000/1000 each). Qubit 0 of a Bell pair has purity 0.50 (maximally mixed), against 1.00 for |+⟩|+⟩. Bell signatures ⟨ZZ⟩/⟨XX⟩/⟨YY⟩ confirmed.
- GHZ-5 against a classical mixture: both give P(00000 or 11111) = 1.00 and ⟨ZZIII⟩ = +1, but ⟨XXXXX⟩ = +1 against 0. Notebook 02's score couldn't tell them apart.
- CHSH ideal: max |S| = 2.828 = 2√2 (S2 peaks at θ = π/4, S1 at θ = 7π/4).
- CHSH on FakeFez (precision 0.04, Alice = qubit 22, Bob = qubit 23): **S2 = 2.704 ± 0.059** (11.9 standard errors above 2), S1 = 2.685 ± 0.059.
- Gotcha: the runtime Estimator in local mode (`EstimatorV2(mode=FakeFez())`) ran out of memory simulating all 156 qubits of the ISA circuit. Fix: `BackendEstimatorV2(backend=AerSimulator.from_backend(fake))`, which measures, so readout error is included and idle qubits are skipped.
- Added `run_estimator_cached` and `estimate_cost` to `qnotes.py`. Hardware job `03-chsh` prepared, estimated at ~14 s (64 circuits × 625 shots); **it ran the same day, see below**.
- **Hardware:** `03-chsh` on **ibm_marrakesh** (job `dcfc2l7amn1s73asng6g`, run 2026-12-13 16:01 UTC), submitted by me from the notebook. Raw results (`resilience_level = 0`), 64 circuits × 625 shots.
  - **S2 at θ = π/4 = 2.749 ± 0.058**, 12.9 standard errors above the classical limit of 2. S1 at θ = 7π/4 = 2.694 ± 0.059.
  - Largest |S| in the sweep: 2.81 (S2 at θ = 5π/4), close to 2√2 = 2.83, though a single point is partly luck.
  - Hardware matched FakeFez closely (re-run: 2.71 / 2.74). **Entanglement confirmed on real hardware: no local hidden-variable model can explain these correlations.**
  - Cost: **13 s** (estimated 14 s), so the cost model holds. Budget: 27 s of 600 s used.
- Re-executed the notebook afterwards to save the hardware output (job reloaded, no QPU time). FakeFez numbers shifted slightly because shots are random.
