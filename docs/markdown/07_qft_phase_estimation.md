# 07 · The quantum Fourier transform and phase estimation
**Goal:** understand the two subroutines at the heart of Shor's factoring algorithm. The **quantum Fourier transform (QFT)** turns periodicity into peaks. **Quantum phase estimation (QPE)** reads an eigenvalue of a gate as a binary number.
Then put them together in a small, honest version of **Shor's algorithm that factors 15**.

Plan: the QFT and its circuit → the QFT finds periods → its cost on the chip, and the *approximate* QFT → phase estimation, and precision vs. number of qubits → order finding and factoring 15 → FakeFez → one hardware job.
Everything is free except the last section, which is switched off by default.

**Why this matters for the capstone (notebooks 10–12):**
- **Quantum phase estimation is the direct ancestor of 12.** QPE reads a phase bit by bit with controlled-$U^{2^k}$ gates. Heisenberg-limited phase estimation keeps the same $m = 2^k$ idea but uses **one qubit and repeated passes**, and replaces the inverse QFT with classical likelihood processing. The $2^k$ ladder, and the precision-versus-bits trade-off, are the same.
- **The QFT is the DFT on amplitudes.** The radar/DSP picture of 10 (a QSP response as an FIR filter with $2d+1$ taps) and of 12 (I/Q samples, ambiguity resolved by several CPI lengths) builds on this.
- The **approximate QFT**, which drops small rotations, is an early example of the accuracy-versus-noise trade-off: like truncating a filter, and like choosing the QSP degree in 10.
- The $\varphi = 1/3$ case here (no $t$-bit number represents it exactly, so results spread over neighbours) is the **resolution limit** of a fixed number of bits. 12 pushes that limit down as $1/N$ by adding more levels of the $2^k$ ladder.

## 1. The quantum Fourier transform

**Theory: the discrete Fourier transform, on amplitudes.**
The discrete Fourier transform (DFT) turns a list of $N$ numbers into its frequency content. The QFT applies the same transform to the $N = 2^n$ **amplitudes** of an $n$-qubit state:

$$\text{QFT}\,|j\rangle = \frac{1}{\sqrt N}\sum_{k=0}^{N-1} e^{2\pi i\, jk/N}\,|k\rangle .$$

**The product formula.** Writing $j$ in binary makes the QFT output a **product state**: output qubit $\ell$ is $\tfrac{1}{\sqrt2}\left(|0\rangle + e^{2\pi i\, j/2^{\ell+1}}|1\rangle\right)$.
Each output qubit carries one "binary fraction" of $j$ as a phase. That gives a short circuit:
- on each qubit, an **H**;
- then **controlled-phase** gates $CP(\pi/2^m)$ from each lower qubit, with angles halving at each step;
- finally **SWAPs** to reverse the qubit order.

That's $n$ H gates and $n(n-1)/2$ controlled phases: $O(n^2)$ gates. The classical fast Fourier transform needs $O(n\,2^n)$ operations, exponentially more.
⚠️ The QFT can't simply be used to compute a classical FFT faster: the output is in the amplitudes, and measuring reveals only one sample. It's useful *inside* algorithms that make the answer show up as a peak.

**This cell:** builds the QFT by hand and checks it three ways: against Qiskit's `QFTGate`, against the DFT matrix computed with numpy, and that it's unitary. `max_distance` is used in section 3.


```python
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator, Statevector

def qft(n, max_distance=None):
    """QFT on n qubits. max_distance=d keeps only controlled phases between qubits at most d apart
    (the 'approximate QFT'); None keeps them all."""
    qc = QuantumCircuit(n, name="QFT" if max_distance is None else f"AQFT(d={max_distance})")
    for j in reversed(range(n)):
        qc.h(j)
        for k in reversed(range(j)):
            if max_distance is None or j - k <= max_distance:
                qc.cp(np.pi / 2 ** (j - k), k, j)       # angle halves with distance
    for i in range(n // 2):
        qc.swap(i, n - 1 - i)                           # reverse the order of the qubits
    return qc

n = 3
N = 2**n
dft = np.array([[np.exp(2j * np.pi * j * k / N) for j in range(N)] for k in range(N)]) / np.sqrt(N)
U = Operator(qft(n))
print("equals Qiskit's QFTGate:", U.equiv(Operator(QFTGate(n))))
print("equals the DFT matrix:  ", np.allclose(U.data, dft))
print("unitary:                ", U.is_unitary())
qft(4).draw("mpl")
```

    equals Qiskit's QFTGate: True
    equals the DFT matrix:   True
    unitary:                 True
    




    
![png](07_qft_phase_estimation_files/07_qft_phase_estimation_3_1.png)
    



## 2. The QFT turns periodicity into peaks

**Theory: why period finding works.**
Take a state that's periodic with period $r$, an equal superposition of $|x_0\rangle, |x_0 + r\rangle, |x_0 + 2r\rangle, \dots$ The Fourier transform of a periodic signal is concentrated at multiples of the base frequency $N/r$.
So after the QFT, a measurement gives one of $0, N/r, 2N/r, \dots$, whatever the offset $x_0$. The offset only changes phases, not probabilities.
From a few such samples you can work out $r$. This is the quantum core of Shor's algorithm.

**This cell:** prepares periodic states on 4 qubits ($N = 16$) with periods 4 and 8, and offsets 0 and 3, applies the QFT, and plots the output probabilities. Look for peaks at multiples of $16/r$.


```python
def periodic_state(n, r, offset):
    """Equal superposition of |offset>, |offset + r>, ... on n qubits."""
    amps = np.zeros(2**n)
    amps[offset::r] = 1
    return Statevector(amps / np.linalg.norm(amps))

n = 4
fig, axes = plt.subplots(1, 4, figsize=(14, 3), sharey=True)
for ax, (r, off) in zip(axes, [(4, 0), (4, 3), (8, 0), (8, 3)]):
    out = periodic_state(n, r, off).evolve(qft(n))
    ax.bar(range(2**n), out.probabilities(), color="C0")
    ax.set_title(f"period r={r}, offset {off}: peaks every {2**n // r}")
    ax.set_xlabel("measured k"); ax.set_xticks(range(0, 2**n, 2))
axes[0].set_ylabel("probability")
plt.tight_layout(); plt.show()
```


    
![png](07_qft_phase_estimation_files/07_qft_phase_estimation_6_0.png)
    


## 3. The QFT on the chip, and the approximate QFT

**Theory: cost and the approximate QFT.**
Each controlled phase costs 2 CZs, and each SWAP costs 3. On heavy-hex wiring, the all-to-all pattern of the QFT also needs many routing SWAPs, so the CZ count grows roughly like $n^2$.
But most of the controlled phases are **tiny**: between qubits $m$ apart the angle is $\pi/2^m$. Dropping every rotation with $m > d$ gives the **approximate QFT (AQFT)**.
Its error shrinks exponentially with $d$, while the gate count drops to about $n\cdot d$. With noisy gates the AQFT is often *more* accurate than the exact QFT: the removed gates contribute more noise than signal.
A cutoff of $d \approx \log_2 n$ (plus a couple) is enough in practice (Coppersmith, 1994).

**This cell:** for $n = 3 \dots 8$ it transpiles the exact QFT and an AQFT with $d = 3$ for FakeFez. It prints their CZ counts, and how close the AQFT is to the exact QFT, as the *average gate fidelity* (1 = identical).


```python
from qiskit.quantum_info import average_gate_fidelity
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
pm_fake = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=7)
print(f"{'n':>2} | exact QFT: CZ | AQFT d=3: CZ | AQFT vs exact (avg gate fidelity)")
for n in range(3, 9):
    exact, approx = qft(n), qft(n, max_distance=3)
    f = average_gate_fidelity(Operator(approx), Operator(exact))
    print(f"{n:>2} | {pm_fake.run(exact).count_ops().get('cz', 0):>13} | "
          f"{pm_fake.run(approx).count_ops().get('cz', 0):>12} | {f:.5f}")
```

     n | exact QFT: CZ | AQFT d=3: CZ | AQFT vs exact (avg gate fidelity)
     3 |             9 |            9 | 1.00000
     4 |            17 |           17 | 1.00000
     5 |            30 |           30 | 0.99301
     6 |            50 |           42 | 0.97946
     7 |            78 |           53 | 0.96208
    

     8 |            92 |           63 | 0.94287
    

## 4. Quantum phase estimation

**Theory: reading an eigenvalue.**
Every unitary $U$ has eigenvectors $|\psi\rangle$ with $U|\psi\rangle = e^{2\pi i\varphi}|\psi\rangle$, where the phase $\varphi$ is between 0 and 1. QPE estimates $\varphi$ to $t$ bits:
1. Put $t$ **counting qubits** in superposition (H), and the target in $|\psi\rangle$.
2. Counting qubit $k$ controls $U^{2^k}$. By phase kickback (notebook 06), it picks up the phase $e^{2\pi i\, 2^k\varphi}$.
   The counting register is now exactly the QFT of the number $2^t\varphi$ (section 1's product formula).
3. Apply the **inverse QFT** and measure. You get the integer $m$ closest to $2^t\varphi$, so $\varphi \approx m/2^t$.

**Precision.**
- If $\varphi$ is exactly a $t$-bit fraction (like ¼ = 0.01 in binary), QPE returns it with certainty.
- Otherwise the result is spread around the true value, and the closest $t$-bit estimate comes up with probability at least $4/\pi^2 \approx 40.5\,\%$.
- Each extra counting qubit doubles the precision. In general, $U^{2^k}$ costs $2^k$ applications of $U$, unless there's a shortcut.

Here $U$ is the phase gate $P(2\pi\varphi)$, whose eigenvector is $|1\rangle$. $U^{2^k}$ is just $P(2\pi\varphi \cdot 2^k)$, so there's a shortcut.

**This cell:** builds `qpe(phi, t)` and runs it on Aer's ideal Sampler for $\varphi = 1/4$ (exact in 3 bits) and $\varphi = 1/3$ (never exact in binary).


```python
from qiskit_aer.primitives import SamplerV2 as AerSampler

def qpe(phi, t):
    """Estimate the phase of P(2*pi*phi) acting on |1>, with t counting qubits (measured into 'out')."""
    count, target = QuantumRegister(t, "c"), QuantumRegister(1, "psi")
    out = ClassicalRegister(t, "out")
    qc = QuantumCircuit(count, target, out)
    qc.x(target)                                    # the eigenvector |1>
    qc.h(count)
    for k in range(t):
        qc.cp(2 * np.pi * phi * 2**k, count[k], target[0])   # controlled U^(2^k)
    qc.compose(qft(t).inverse(), count, inplace=True)
    qc.measure(count, out)
    return qc

def estimates(counts, t):
    """Turn bitstrings into phase estimates m / 2^t, with their probabilities."""
    shots = sum(counts.values())
    return sorted(((int(b, 2) / 2**t, c / shots) for b, c in counts.items()), key=lambda x: -x[1])

SHOTS = 2000
for phi, t in ((1 / 4, 3), (1 / 3, 3), (1 / 3, 6)):
    c = AerSampler(seed=1).run([qpe(phi, t)], shots=SHOTS).result()[0].data.out.get_counts()
    top = ", ".join(f"{e:.4f} ({p:.0%})" for e, p in estimates(c, t)[:3])
    print(f"phi = {phi:.4f}, t = {t}: top estimates {top}")
qpe(1 / 3, 3).draw("mpl")
```

    phi = 0.2500, t = 3: top estimates 0.2500 (100%)
    phi = 0.3333, t = 3: top estimates 0.3750 (70%), 0.2500 (16%), 0.5000 (4%)
    phi = 0.3333, t = 6: top estimates 0.3281 (68%), 0.3438 (17%), 0.3125 (4%)
    




    
![png](07_qft_phase_estimation_files/07_qft_phase_estimation_12_1.png)
    



**Theory: precision vs. number of counting qubits.**
With $t$ qubits the best possible estimate is within $1/2^{t+1}$ of $\varphi$, and the chance of hitting it stays above $4/\pi^2$ however large $t$ gets.
To push the success probability up as well, add a few extra qubits and accept any answer within $1/2^{t'}$ for a smaller $t'$.

**This cell:** for $\varphi = 1/3$ and $t = 2 \dots 8$, computes exactly (with `Statevector`) the probability of the single closest estimate, and of landing within $\pm 1/2^t$ of the true value. It plots both against the $4/\pi^2$ guarantee.


```python
phi = 1 / 3
ts = range(2, 9)
p_best, p_near = [], []
for t in ts:
    qc = qpe(phi, t).remove_final_measurements(inplace=False)
    probs = Statevector(qc).probabilities(qargs=list(range(t)))      # counting register only
    est = np.arange(2**t) / 2**t
    dist = np.minimum(abs(est - phi), 1 - abs(est - phi))            # phases wrap around at 1
    p_best.append(probs[np.argmin(dist)])
    p_near.append(probs[dist <= 1 / 2**t].sum())

plt.plot(list(ts), p_best, "o-", label="P(closest estimate)")
plt.plot(list(ts), p_near, "s-", label="P(within ±1/2^t)")
plt.axhline(4 / np.pi**2, color="k", ls=":", label="guarantee 4/π² ≈ 0.405")
plt.xlabel("counting qubits t"); plt.ylabel("probability"); plt.ylim(0, 1.05)
plt.title("QPE of φ = 1/3: precision doubles with each qubit"); plt.legend(); plt.grid(alpha=.3)
plt.show()
```


    
![png](07_qft_phase_estimation_files/07_qft_phase_estimation_14_0.png)
    


## 5. Shor's algorithm in miniature: factoring 15

**Theory: factoring is period finding.**
To factor $N$, pick a random $a$ with no common factor with $N$. The sequence $a^0, a^1, a^2, \dots \bmod N$ repeats with some **period** $r$, the *order* of $a$.
If $r$ is even, $a^{r/2} \pm 1$ shares a factor with $N$, and Euclid's algorithm finds it with $\gcd(a^{r/2} \pm 1, N)$. Everything except finding $r$ is fast classically.

**The quantum part.** Let $U$ multiply by $a$ modulo $N$: $U|y\rangle = |ay \bmod N\rangle$.
Its eigenvalues are $e^{2\pi i\, s/r}$ for $s = 0, \dots, r-1$, and the easy starting state $|1\rangle$ is an equal mix of the corresponding eigenvectors.
So QPE on $U$, starting from $|1\rangle$, returns $s/r$ for a random $s$. A **continued-fraction** expansion recovers $r$ as the denominator.
The controlled $U^{2^k}$ is multiplication by $a^{2^k} \bmod N$, computed classically in advance.

**For $N = 15$, $a = 7$:** $7^1 = 7$, $7^2 = 49 \equiv 4$, $7^3 \equiv 13$, $7^4 \equiv 1$, so $r = 4$.
Then $\gcd(7^2 - 1, 15) = 3$ and $\gcd(7^2 + 1, 15) = 5$: $15 = 3 \times 5$.

⚠️ **This is a toy.** Multiplication by 7, 4 or 1 mod 15 happens to be a simple *permutation* of the 4-bit states, built from SWAPs and X gates. That's only possible because we already know the answer.
Real Shor needs general modular arithmetic circuits. Breaking 2048-bit RSA is estimated to need on the order of a million physical qubits with error correction, running for days. Nothing like that exists yet.

**This cell:** builds controlled multiplication by $b \in \{1, 2, 4, 7, 8, 11, 13\}$ mod 15 as a permutation circuit. It checks that repeated multiplication by 7 cycles $1 \to 7 \to 4 \to 13 \to 1$ (period 4), then builds the order-finding circuit with $t = 3$ counting qubits. In the controlled version each SWAP becomes a controlled SWAP (a *Fredkin* gate) and each X a CX.


```python
def mult_mod15(b):
    """Multiply a 4-bit register by b mod 15 (for b coprime to 15), as a SWAP/X permutation circuit."""
    U = QuantumCircuit(4, name=f"×{b} mod 15")
    if b in (2, 13):
        U.swap(2, 3); U.swap(1, 2); U.swap(0, 1)
    if b in (7, 8):
        U.swap(0, 1); U.swap(1, 2); U.swap(2, 3)
    if b in (4, 11):
        U.swap(1, 3); U.swap(0, 2)
    if b in (7, 11, 13):
        U.x(range(4))
    return U                                         # b = 1: the identity

# check: starting from |1>, multiplying by 7 repeatedly should cycle with period 4
y, seq = 1, [1]
for _ in range(4):
    y = int(np.argmax(np.abs(Statevector.from_int(y, 16).evolve(mult_mod15(7)).data)))
    seq.append(y)
print("1 -> ×7 mod 15 ->", " -> ".join(map(str, seq[1:])), "  (classically:", [pow(7, k, 15) for k in range(1, 5)], ")")

def controlled_mult_mod15(qc, ctrl, work, b):
    """Controlled version of mult_mod15(b): each SWAP becomes a controlled SWAP (Fredkin), each X a CX."""
    for inst in mult_mod15(b).data:
        qs = [work[mult_mod15(b).find_bit(q).index] for q in inst.qubits]
        if inst.operation.name == "swap":
            qc.cswap(ctrl, *qs)
        else:
            qc.cx(ctrl, *qs)

def order_finding(a, t):
    """QPE on 'multiply by a mod 15', starting the work register in |1>."""
    count, work = QuantumRegister(t, "c"), QuantumRegister(4, "y")
    out = ClassicalRegister(t, "out")
    qc = QuantumCircuit(count, work, out)
    qc.x(work[0])                                    # |1>
    qc.h(count)
    for k in range(t):
        b = pow(a, 2**k, 15)                         # a^(2^k) mod 15, computed classically
        if b != 1:
            controlled_mult_mod15(qc, count[k], work, b)
    qc.compose(qft(t).inverse(), count, inplace=True)
    qc.measure(count, out)
    return qc

A, T = 7, 3
order_finding(A, T).draw("mpl", fold=-1)
```

    1 -> ×7 mod 15 -> 7 -> 4 -> 13 -> 1   (classically: [7, 4, 13, 1] )
    




    
![png](07_qft_phase_estimation_files/07_qft_phase_estimation_17_1.png)
    



**Theory: from a measurement to the factors.**
Each outcome $m$ gives a phase $m/2^t \approx s/r$.
- `Fraction(m / 2**t).limit_denominator(15)` finds the simplest fraction, and its denominator is a candidate for $r$.
- If $s$ and $r$ share a factor (for example $s/r = 2/4 = 1/2$), the denominator comes out too small. Such a run fails, and you simply try again.
- For $r = 4$ and $t = 3$, the ideal outcomes are $m = 0, 2, 4, 6$ (phases 0, ¼, ½, ¾), each 25 %. Only ¼ and ¾ reveal $r = 4$ directly, so **each run succeeds with probability 50 %**.

**This cell:** runs order finding on Aer's ideal Sampler, then does the classical post-processing for each outcome: candidate $r$, check $a^r \equiv 1$, and the gcds.


```python
from fractions import Fraction
from math import gcd

def factors_from(m, t, a=A, N=15):
    phase = Fraction(m, 2**t).limit_denominator(N)
    r = phase.denominator
    if pow(a, r, N) != 1 or r % 2:
        return phase, r, None
    f = sorted({gcd(pow(a, r // 2) - 1, N), gcd(pow(a, r // 2) + 1, N)} - {1, N})
    return phase, r, f or None

counts = AerSampler(seed=1).run([order_finding(A, T)], shots=SHOTS).result()[0].data.out.get_counts()
print(f"{'outcome':>7} | {'count':>5} | phase s/r | candidate r | factors of 15")
for bits, c in sorted(counts.items()):
    phase, r, f = factors_from(int(bits, 2), T)
    print(f"{bits:>7} | {c:>5} | {str(phase):>9} | {r:>11} | {f if f else '— (try again)'}")
```

    outcome | count | phase s/r | candidate r | factors of 15
        000 |   499 |         0 |           1 | — (try again)
        010 |   479 |       1/4 |           4 | [3, 5]
        100 |   473 |       1/2 |           2 | — (try again)
        110 |   549 |       3/4 |           4 | [3, 5]
    

## 6. Rehearse on FakeFez (free)

**Theory: what noise does to QPE.**
QPE needs the counting qubits to keep their phases through every controlled operation and the inverse QFT. Errors blur the peaks towards a uniform distribution, which is $1/2^t$ per outcome.
The order-finding circuit is far deeper than the plain QPE circuits, because each controlled multiplication is a set of controlled SWAPs (Fredkin gates, about 7–8 CZs each, plus routing).

**This cell:** runs the four planned hardware circuits in one FakeFez Sampler call:
- QPE with $\varphi = 1/4$, $t = 3$ (exact): right answer `010`;
- QPE with $\varphi = 1/3$, $t = 3$: closest estimate `011` = 0.375;
- QPE with $\varphi = 1/3$, $t = 5$: closest `01011` = 0.344;
- order finding with $a = 7$, $t = 3$: success means an outcome of `010` or `110`, which reveals $r = 4$.

It prints the CZ counts and each circuit's success, next to the ideal value and random guessing.


```python
from qiskit_ibm_runtime import SamplerV2 as Sampler

def closest_bits(phi, t):
    m = int(round(phi * 2**t)) % 2**t
    return format(m, f"0{t}b")

def planned():
    """(name, circuit, set of 'right' outcomes, chance of guessing one at random)."""
    return [
        ("QPE phi=1/4 t=3", qpe(1 / 4, 3), {closest_bits(1 / 4, 3)}, 1 / 8),
        ("QPE phi=1/3 t=3", qpe(1 / 3, 3), {closest_bits(1 / 3, 3)}, 1 / 8),
        ("QPE phi=1/3 t=5", qpe(1 / 3, 5), {closest_bits(1 / 3, 5)}, 1 / 32),
        ("order finding a=7", order_finding(A, T), {"010", "110"}, 2 / 8),
    ]

def score(results, label):
    print(f"--- {label} ---")
    print(f"{'circuit':<18} | P(right) | random guess")
    out = {}
    for (name, _, right, chance), r in zip(planned(), results):
        c = r.data.out.get_counts()
        out[name] = sum(c.get(b, 0) for b in right) / SHOTS
        print(f"{name:<18} | {out[name]:>8.3f} | {chance:>12.3f}")
    return out

ideal_scores = score(AerSampler(seed=1).run([c for _, c, *_ in planned()], shots=SHOTS).result(), "ideal")
isa_fake = [pm_fake.run(c) for _, c, *_ in planned()]
print("\nCZ counts on the chip:", {name: c.count_ops().get("cz", 0) for (name, *_), c in zip(planned(), isa_fake)}, "\n")
fake_scores = score(Sampler(mode=fake).run(isa_fake, shots=SHOTS).result(), "FakeFez")
```

    --- ideal ---
    circuit            | P(right) | random guess
    QPE phi=1/4 t=3    |    1.000 |        0.125
    QPE phi=1/3 t=3    |    0.681 |        0.125
    QPE phi=1/3 t=5    |    0.697 |        0.031
    order finding a=7  |    0.507 |        0.250
    
    CZ counts on the chip: {'QPE phi=1/4 t=3': 15, 'QPE phi=1/3 t=3': 14, 'QPE phi=1/3 t=5': 52, 'order finding a=7': 84} 
    
    

    --- FakeFez ---
    circuit            | P(right) | random guess
    QPE phi=1/4 t=3    |    0.941 |        0.125
    QPE phi=1/3 t=3    |    0.672 |        0.125
    QPE phi=1/3 t=5    |    0.583 |        0.031
    order finding a=7  |    0.470 |        0.250
    

## 7. On real hardware (one small job)

**Cost.** 4 circuits × 2000 shots = 8,000 shots, roughly **4–5 s** by the cost model. The cap is 45 s.

**This cell:** connects (free), shows the budget and prints the estimate.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
show_usage(service)
estimate_cost(n_circuits=len(planned()), shots_per_circuit=SHOTS);
```

    QPU time used in the last 28 days: 54 s of 600 s (546 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    4 circuits x 2000 shots = 8,000 shots -> roughly 4 s of QPU time
    

**This cell:** transpiles the four circuits against the **live** chip, then reloads the saved job, or submits it if `RUN_ON_HARDWARE` is True and the label is new.
It prints the hardware scores, then post-processes the hardware order-finding counts into factors of 15, exactly as in section 5. The last line is a ready-made session-log entry.

**What to look for:**
- How close does the exact QPE ($\varphi = 1/4$) stay to 100 %?
- Does $t = 5$ still beat random guessing by a wide margin?
- Can the deep order-finding circuit still factor 15? It needs outcomes `010` and `110` to stand out above the 25 % that random guessing would give.


```python
RUN_ON_HARDWARE = False  # set True to submit once (the saved label reloads either way)
LABEL = "07-qpe"

hw = service.least_busy(operational=True, simulator=False)       # free: picks a chip, sends nothing
pm_hw = generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7)
hw_circuits = [pm_hw.run(c) for _, c, *_ in planned()]

job, backend_name = run_sampler_cached(service, LABEL, hw_circuits, run=RUN_ON_HARDWARE, shots=SHOTS,
                                       max_seconds=45, backend=hw, transpile=False)
if job is not None:
    print("Status:", job.status(), "(waiting in the queue is free)")
    results = job.result()
    hw_scores = score(results, backend_name)
    print("\nFakeFez for comparison:", {k: round(v, 3) for k, v in fake_scores.items()})
    print(f"\nFactoring 15 from the {backend_name} order-finding counts:")
    for bits, c in sorted(results[3].data.out.get_counts().items(), key=lambda x: -x[1]):
        phase, r, f = factors_from(int(bits, 2), T)
        print(f"  {bits}: {c:>4} shots -> phase {str(phase):>4}, r = {r} -> {f if f else '—'}")
    print_job_cost(job)
```

    Reusing saved job '07-qpe' (dcfcr1namn1s73asodtg): no QPU time spent.
    Status: DONE (waiting in the queue is free)
    

    --- ibm_marrakesh ---
    circuit            | P(right) | random guess
    QPE phi=1/4 t=3    |    0.822 |        0.125
    QPE phi=1/3 t=3    |    0.581 |        0.125
    QPE phi=1/3 t=5    |    0.486 |        0.031
    order finding a=7  |    0.475 |        0.250
    
    FakeFez for comparison: {'QPE phi=1/4 t=3': 0.941, 'QPE phi=1/3 t=3': 0.672, 'QPE phi=1/3 t=5': 0.583, 'order finding a=7': 0.47}
    
    Factoring 15 from the ibm_marrakesh order-finding counts:
      000:  556 shots -> phase    0, r = 1 -> —
      010:  478 shots -> phase  1/4, r = 4 -> [3, 5]
      110:  472 shots -> phase  3/4, r = 4 -> [3, 5]
      100:  466 shots -> phase  1/2, r = 2 -> —
      101:   10 shots -> phase  5/8, r = 8 -> —
      001:    8 shots -> phase  1/8, r = 8 -> —
      111:    5 shots -> phase  7/8, r = 8 -> —
      011:    5 shots -> phase  3/8, r = 8 -> —
    QPU time charged for this job: 4 s
    Session-log line: hardware `07-qpe` on ibm_marrakesh (job `dcfcr1namn1s73asodtg`, ran 2026-12-13 16:53 UTC), cost 4 s.
    

## Exercises (free)
1. Apply the QFT to a periodic state with period 3 on 4 qubits ($N = 16$ isn't a multiple of 3). What do the peaks look like now, and why?
2. Run QPE for $\varphi = 1/3$ with $t = 8$ and an *approximate* inverse QFT (`qft(t, max_distance=2).inverse()`). How much does the success probability drop?
3. Factor 15 with $a = 2$, $a = 4$ and $a = 11$. Which ones fail, and why? (Hint: compute their orders.)
4. Why does starting the work register in $|1\rangle$ give a *random* $s$ in $s/r$? (Hint: write $|1\rangle$ as a sum of $U$'s eigenvectors.)

## Session log
### 2026-12-13
- Notebook written: QFT (checked against `QFTGate` and the DFT matrix), period finding, approximate QFT cost, QPE and precision, order finding and factoring 15, FakeFez rehearsal.
- QFT built by hand equals Qiskit's `QFTGate` and the numpy DFT matrix. Periodic states (N = 16, r = 4 and 8) give peaks exactly every N/r, whatever the offset.
- QFT cost on FakeFez (CZ): n = 3: 9, n = 5: 30, n = 8: 92. The AQFT with d = 3 at n = 8: **63 CZ** (−32 %), average gate fidelity to the exact QFT 0.943.
- QPE: φ = 1/4, t = 3 → 0.25 every time. φ = 1/3, t = 3 → 0.375 (70 %); t = 6 → 0.328 (68 %). The probability of the closest estimate stays above 4/π² for every t.
- **Factoring 15** (a = 7, t = 3), ideal: outcomes 000 / 010 / 100 / 110 about 25 % each. 010 and 110 → phase 1/4, 3/4 → r = 4 → gcd(7² ± 1, 15) = **3, 5**. Success per run about 50 %.
- Gotcha: Aer's ideal Sampler doesn't expand a custom controlled gate (`AerError: unknown instruction`). Fix: write the controlled multiplication directly with `cswap` (Fredkin) and `cx`.
- CZ counts on FakeFez: QPE t = 3: 14–15, QPE t = 5: 52, order finding: **84**.
- FakeFez scores: QPE φ=1/4 0.946, φ=1/3 t=3 0.668, t=5 0.579, order finding 0.478 (random 0.25).
- Hardware job `07-qpe` prepared (4 circuits × 2000 shots, ~4 s estimated); **it ran the same day, see below**.
- **Hardware:** `07-qpe` on **ibm_marrakesh** (job `dcfcr1namn1s73asodtg`, ran 2026-12-13 16:53 UTC), submitted by me from the notebook. Cost **4 s** (estimated 4 s).

  | circuit | ibm_marrakesh | FakeFez | ideal | random guess |
  |---|---|---|---|---|
  | QPE φ = 1/4, t = 3 | 0.822 | 0.941 | 1.000 | 0.125 |
  | QPE φ = 1/3, t = 3 | 0.581 | 0.672 | 0.681 | 0.125 |
  | QPE φ = 1/3, t = 5 | 0.486 | 0.583 | 0.697 | 0.031 |
  | order finding a = 7 | **0.475** | 0.470 | 0.507 | 0.250 |

  - **Factored 15 on real hardware.** Outcomes 010 (478 shots) and 110 (472) → phase 1/4, 3/4 → r = 4 → gcd(7² ± 1, 15) = 3, 5. The four "even" outcomes split almost evenly (466–556), and the odd outcomes all but vanished (5–10 shots each), despite 84 CZs.
  - QPE t = 5 (52 CZ) still picked the closest estimate 49 % of the time, about 16× random guessing.
  - The exact QPE (φ = 1/4) lost about 18 % to the neighbouring outcomes 000 and 100: errors in the counting register's most significant phases.
- Re-executed the notebook afterwards (once it was closed in VS Code) to save the hardware output (job reloaded, no QPU time).
