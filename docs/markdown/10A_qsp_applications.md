# 10A · QSP in the real world: where it beats classical DSP, and where it doesn't
**Goal:** connect the QSP filters of notebook 10 to real applications, and be precise about *when* a quantum filter beats a classical one.

Plan: the key distinction (what the "signal" is) → **A.** composite pulses, QSP in use today → **B.** threshold detection of a quantum phase, beating averaging → **C.** spectral filtering of a whole operator in superposition, the algorithmic advantage → FakeFez → one small hardware job (A and C) → an honest scorecard.

**Why this matters for the capstone:** notebook 10 showed that QSP *is* filter design. This notebook answers the obvious radar/DSP question: *so when would I use it instead of an FIR filter on an FPGA?*

**Builds on:** 01 (rotations, sweeps) · 06 (Grover = QSP) · 07 (phase estimation, controlled-$U$) · 08 (noise) · 10 (QSP filter design, the −15 dB floor) · 12 (1/N vs 1/√N scaling).

**References**
- S. Wimperis, *Broadband, narrowband, and passband composite pulses for use in advanced NMR experiments*, J. Magn. Reson. A **109**, 221 (1994) (BB1).
- G. H. Low, T. J. Yoder & I. L. Chuang, *Methodology of resonant equiangular composite quantum gates*, Phys. Rev. X **6**, 041067 (2016) (composite pulses as QSP).
- T. J. Yoder, G. H. Low & I. L. Chuang, *Fixed-point quantum search with an optimal number of queries*, PRL **113**, 210501 (2014).
- A. Gilyén, Y. Su, G. H. Low & N. Wiebe, *Quantum singular value transformation and beyond*, STOC 2019 (QSVT).
- L. Lin & Y. Tong, *Near-optimal ground state preparation*, Quantum **4**, 372 (2020) (eigenstate filtering).
- J. M. Martyn, Z. M. Rossi, A. K. Tan & I. L. Chuang, *Grand unification of quantum algorithms*, PRX Quantum **2**, 040203 (2021).
- E. Tang, *A quantum-inspired classical algorithm for recommendation systems*, STOC 2019 ("dequantization").
- S. Aaronson, *Read the fine print*, Nature Physics **11**, 291 (2015).

## 0. The key distinction: what is the signal?
**Theory: where the data lives decides who wins.**

| | Classical DSP | QSP |
|---|---|---|
| the signal | numbers in memory: samples $x[n]$ from an ADC | a **quantum** quantity: a rotation angle, a phase, the eigenvalues of an operator |
| access | read any sample, any time | only by *calling* the process (one call = one use of the signal) |
| the filter acts on | the samples | the signal **without reading it out**: on amplitudes, or on all eigenvalues at once |
| output | a full filtered signal | one measurement outcome per run (probabilities, after many shots) |
| cost measure | multiply-adds | number of calls $d$, plus gate errors |

**Consequences:**
- **For a sampled radar return, classical DSP wins outright.** Loading $N$ samples into a quantum state costs at least ~$N$ operations, and reading a filtered signal back out takes many shots per value. An FPGA FIR filter is far faster, cheaper and more precise: a 16-bit ADC gives about 96 dB of dynamic range, while notebook 10 measured a −15 dB floor on the quantum chip.
- **QSP can win when the signal is already quantum**, because then there's nothing to load and you only want a *decision* or a *property*, not the whole signal. The three demos below are the main cases:

| demo | the quantum "signal" | what QSP does better | status |
|---|---|---|---|
| A. composite pulses | a control-pulse error $\varepsilon$ | a gate that's insensitive to $\varepsilon$ (a flat passband) | **used today** (NMR, MRI, qubit control) |
| B. threshold detection | an unknown phase (e.g. a Doppler phase sensed by a quantum probe) | decides "above or below?" in $\propto 1/\Delta$ calls vs $\propto 1/\Delta^2$ | sensing; limited by hardware noise today |
| C. spectral filtering | eigenvalues of an operator $U$ on $n$ qubits ($2^n$ of them) | filters all $2^n$ eigenvalues in $d$ calls, independent of $2^n$ | algorithmic (QSVT); needs fault tolerance at scale |

**This cell:** loads the tools reused from notebook 10:
- the single-qubit response `qsp_response`;
- symmetric phases;
- least-squares phase design, for a continuous band or for a set of discrete points.


```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import binom
from IPython.display import display
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator, Statevector

def qsp_response(phis, thetas):
    """P(theta) = <0| e^{i phi0 Z} prod_k [ RX(theta) e^{i phik Z} ] |0>  (notebook 10's convention)."""
    thetas = np.atleast_1d(thetas)
    c, s = np.cos(thetas / 2), np.sin(thetas / 2)
    W = np.empty((len(thetas), 2, 2), complex)
    W[:, 0, 0] = W[:, 1, 1] = c
    W[:, 0, 1] = W[:, 1, 0] = -1j * s
    v = np.zeros((len(thetas), 2), complex)
    v[:, 0] = np.exp(1j * phis[0])
    for p in phis[1:]:
        v = np.einsum("ni,nij->nj", v, W) * np.array([np.exp(1j * p), np.exp(-1j * p)])
    return v[:, 0]

def symmetric(x, d):
    return np.r_[x, x[::-1]] if (d + 1) % 2 == 0 else np.r_[x, x[:-1][::-1]]

def design(d, grid, target, restarts=20, seed=0, x0=None):
    """Least-squares phases so that |P(grid)|^2 ~ target (NaN = don't care). Returns (phases, cost)."""
    m = ~np.isnan(target)
    cost = lambda x: np.mean((abs(qsp_response(symmetric(x, d), grid[m]))**2 - target[m])**2)
    n = (d + 2) // 2
    rr = np.random.default_rng(seed)
    starts = ([x0] if x0 is not None else []) + [np.r_[np.pi / 4, np.zeros(n - 1)]] + [rr.normal(0, .5, n) for _ in range(restarts)]
    best = min((minimize(cost, s, method="BFGS") for s in starts), key=lambda o: o.fun)
    return symmetric(best.x, d), best.fun
print("tools ready")
```

    tools ready
    

## A. Composite pulses: QSP that is already in use

**Theory: a pulse error is a "signal".**
- A real control pulse meant to rotate a spin or qubit by $\pi$ actually rotates it by $\pi(1+\varepsilon)$, because amplifier gain, coil inhomogeneity or calibration drift scale every pulse by the same factor $(1+\varepsilon)$.
- A **composite pulse** replaces one pulse by a sequence of pulses about different axes (different **phases**). The phases play exactly the role of QSP's processing phases, and $\varepsilon$ is the signal.
- Low, Yoder & Chuang (2016) showed that the classic NMR sequences are QSP polynomials in disguise.

**The DSP picture: a maximally flat filter.**
- **Naive π pulse:** infidelity grows as $\varepsilon^2$, like a filter with a rounded passband.
- **BB1** (Wimperis 1994) appends $\pi_{\phi_1}\,2\pi_{3\phi_1}\,\pi_{\phi_1}$ with $\phi_1 = \arccos(-\theta/4\pi)$. Its infidelity grows as $\varepsilon^6$, a passband that's flat to high order around $\varepsilon = 0$, like a **Butterworth** design.
- Three extra pulses buy robustness. That's the trade every NMR spectrometer and MRI scanner makes, and it's used in trapped-ion and superconducting qubit control.

**This cell:**
- Builds the naive and BB1 sequences with $\varepsilon$ as a circuit `Parameter`.
- Computes gate infidelity against $\varepsilon$ exactly, and plots it on log-log axes. The slopes 2 and 6 are the "flatness orders".


```python
eps = Parameter("ε")
PHI1 = np.arccos(-np.pi / (4 * np.pi))          # BB1 phase for a θ = π target

def pulse(qc, angle, phase):
    """Rotation by angle·(1+ε) about the axis at azimuth `phase` in the XY plane."""
    qc.rz(-phase, 0); qc.rx(angle * (1 + eps), 0); qc.rz(phase, 0)

def pi_pulse(kind, measure=True):
    qc = QuantumCircuit(1)
    pulse(qc, np.pi, 0)
    if kind == "BB1":
        pulse(qc, np.pi, PHI1); pulse(qc, 2 * np.pi, 3 * PHI1); pulse(qc, np.pi, PHI1)
    if measure:
        qc.measure_all()
    return qc

target = Operator(pi_pulse("naive", measure=False).assign_parameters({eps: 0})).data
def infidelity(kind, e):
    U = Operator(pi_pulse(kind, measure=False).assign_parameters({eps: e})).data
    return 1 - abs(np.trace(target.conj().T @ U) / 2)**2

es = np.logspace(-2.5, -0.4, 40)
inf = {k: np.array([infidelity(k, e) for e in es]) for k in ("naive", "BB1")}
for k, v in inf.items():
    slope = np.polyfit(np.log(es[:15]), np.log(np.maximum(v[:15], 1e-300)), 1)[0]
    plt.loglog(es, np.maximum(v, 1e-16), label=f"{k} (slope ≈ {slope:.1f})")
plt.xlabel("pulse amplitude error ε"); plt.ylabel("gate infidelity"); plt.grid(alpha=.3, which="both"); plt.legend()
plt.title("Composite pulse = maximally flat QSP filter in ε"); plt.show()
for e in (0.05, 0.1, 0.2, 0.3):
    print(f"ε = {e:.2f}: fidelity naive {1 - infidelity('naive', e):.5f}  BB1 {1 - infidelity('BB1', e):.5f}")
display(pi_pulse("BB1").draw("mpl"))
```


    
![png](10A_qsp_applications_files/10A_qsp_applications_5_0.png)
    


    ε = 0.05: fidelity naive 0.99384  BB1 1.00000
    ε = 0.10: fidelity naive 0.97553  BB1 0.99999
    ε = 0.20: fidelity naive 0.90451  BB1 0.99944
    ε = 0.30: fidelity naive 0.79389  BB1 0.99405
    


    
![png](10A_qsp_applications_files/10A_qsp_applications_5_2.png)
    


## B. Threshold detection: deciding without estimating

**Theory: radar detection on a quantum phase.**
- Suppose a quantum sensor's phase $\theta$ encodes something you care about, like a Doppler shift. Often you don't need $\theta$ itself, only a **decision**: is it above or below a threshold $\theta_{th}$? That's detection, not estimation, as in a radar's threshold test.
- **Classical strategy (averaging single passes):** one call per shot gives $P(0) = \cos^2(\theta/2)$. To separate $\theta_{th} \pm \Delta$ with 99 % reliability, the count must beat binomial noise, which takes $N \propto 1/\Delta^2$ calls (the standard limit of notebook 12).
- **QSP strategy:** design a step filter with its transition band $[\theta_{th}-\Delta, \theta_{th}+\Delta]$. Then **one shot** of a degree-$d$ sequence answers "below?" with error $e$ (repeat a few times and take a majority if $e$ is too large). Notebook 10 showed the error falls exponentially in $d\cdot\Delta$, so $d \propto \log(1/\varepsilon)/\Delta$.
- So **QSP needs $\propto 1/\Delta$ calls against $\propto 1/\Delta^2$**: the Heisenberg-versus-standard-limit gap of notebook 12, now for a *decision* instead of an estimate.

**This cell:**
- For margins $\Delta$ = 0.5, 0.35, 0.25 and 0.18 around $\theta_{th} = \pi/2$, finds the cheapest QSP strategy (degree × repetitions) with both error types ≤ 1 %, and the smallest $N$ for averaging.
- Plots calls against $1/\Delta$. It takes a minute or two, because it designs filters up to $d \approx 50$.


```python
TH, ERR = np.pi / 2, 0.01

def worst_error(phis, D):
    t = np.linspace(0, np.pi, 1500)
    r = abs(qsp_response(phis, t))**2
    return max(1 - r[t <= TH - D].min(), r[t >= TH + D].max())

def reps_needed(e):
    return next((r for r in range(1, 400, 2) if binom.sf(r // 2, r, e) <= ERR), np.inf)

def qsp_calls(D):
    grid = np.linspace(0, np.pi, 200)
    target = np.where(grid <= TH - D, 1.0, np.where(grid >= TH + D, 0.0, np.nan))
    best, x = (np.inf, None), None
    d = max(3, int(6 / D) // 2 * 2 - 5)                  # start below the expected degree
    while d < 101:
        phis, _ = design(d, grid, target, restarts=3, x0=x)
        x = np.r_[phis[: (d + 2) // 2], 0.0]           # warm start for d + 2
        e = worst_error(phis, D); r = reps_needed(e)
        if d * r < best[0]:
            best = (d * r, (d, r, e))
        if r == 1:
            return best
        d += 2
    return best

def averaging_calls(D):
    p_below, p_above = np.cos((TH - D) / 2)**2, np.cos((TH + D) / 2)**2
    N = 1
    while True:
        k = binom.isf(ERR, N, p_above) + 1             # threshold count with false-call rate <= ERR
        if binom.sf(k - 1, N, p_below) >= 1 - ERR:
            return N
        N += 1

margins = (0.5, 0.35, 0.25, 0.18)
rows = []
for D in margins:
    q, a = qsp_calls(D), averaging_calls(D)
    rows.append((D, q[0], a))
    print(f"Δ = {D:.2f}: QSP {q[0]:>3} calls (d = {q[1][0]}, {q[1][1]} shot(s), single-shot error {q[1][2]:.3f})"
          f" | averaging {a:>4} calls | ratio {a / q[0]:.1f}x")
D_, Q_, A_ = map(np.array, zip(*rows))
plt.loglog(1 / D_, Q_, "o-", label=f"QSP decision (slope {np.polyfit(np.log(1 / D_), np.log(Q_), 1)[0]:.2f})")
plt.loglog(1 / D_, A_, "s-", label=f"averaging single passes (slope {np.polyfit(np.log(1 / D_), np.log(A_), 1)[0]:.2f})")
plt.xlabel("1 / margin Δ"); plt.ylabel("signal calls for 99 % reliable decision"); plt.grid(alpha=.3, which="both")
plt.legend(); plt.title("Detection on a quantum phase: 1/Δ vs 1/Δ²"); plt.show()
```

    Δ = 0.50: QSP  15 calls (d = 15, 1 shot(s), single-shot error 0.005) | averaging   21 calls | ratio 1.4x
    Δ = 0.35: QSP  25 calls (d = 25, 1 shot(s), single-shot error 0.008) | averaging   43 calls | ratio 1.7x
    Δ = 0.25: QSP  31 calls (d = 31, 1 shot(s), single-shot error 0.008) | averaging   87 calls | ratio 2.8x
    Δ = 0.18: QSP  49 calls (d = 49, 1 shot(s), single-shot error 0.008) | averaging  167 calls | ratio 3.4x
    


    
![png](10A_qsp_applications_files/10A_qsp_applications_8_1.png)
    


**Reading it with notebook 10's hardware result.**
- The QSP decision needs a single-shot error of about 1 %, i.e. a stopband around −20 dB, at degrees of 15 to 50.
- Notebook 10 measured a **noise floor near −15 dB** (about 3 % error) once $d \gtrsim 13$ on today's hardware. On a real chip, the deep sequences would need extra repetitions, and past some depth the noise wins.
- The $1/\Delta$ advantage is real, but it's *available* only on hardware with much lower error per pulse. That's the general pattern for quantum advantages in sensing.

## C. Spectral filtering in superposition: the algorithmic advantage

**Theory: filtering eigenvalues with one ancilla.**
- Take a unitary $U$ on $n$ qubits with eigenstates $|\lambda\rangle$ and eigenphases $e^{i\lambda}$. There are $2^n$ of them, a "spectrum" with $2^n$ bins.
- Add one ancilla. A **controlled-$U$** acts on the ancilla, for each eigenstate, as $\mathrm{diag}(1, e^{i\lambda}) \propto R_Z(\lambda)$. So each controlled-$U$ call is a QSP **signal rotation** whose angle is that eigenstate's eigenvalue.
- Interleave $d$ calls with ancilla rotations (notebook 10's phases, in the $Z$/$X$-swapped convention), and measure the ancilla:
  $$\Pr(\text{ancilla} = 0,\ \text{eigenstate } \lambda) = \lvert c_\lambda\rvert^2\,\lvert P(\lambda)\rvert^2 .$$
- **Every eigencomponent is filtered by the same polynomial at once.** Keeping the runs with ancilla = 0 leaves a state whose spectrum has been multiplied by the filter.

**Why it can beat classical computation:**
- The cost is **$d$ calls to controlled-$U$**, whatever $2^n$ is.
- Classically, applying a degree-$d$ polynomial of a $2^n \times 2^n$ operator to a vector takes $d$ matrix-vector products, about $d\cdot 2^n$ work even for sparse $U$. Diagonalizing it takes about $8^n$.
- For $n = 50$ that's about $10^{15}$ amplitudes, beyond any classical memory, while the quantum register is 51 qubits.
- This is the engine of QSVT (Gilyén et al.), used for ground-state preparation by eigenstate filtering (Lin & Tong), Hamiltonian simulation and linear systems.

**The demo spectrum:** $U$ = controlled phases $e^{i\lambda_x}$ with $\lambda_x = x\cdot\delta$ on basis state $|x\rangle$, built from one `cp` per system qubit. Starting from the uniform superposition $H^{\otimes n}|0\rangle$, the input has a **flat spectrum**: all $2^n$ bins equally weighted. The filter is notebook 10's low-pass design.

**This cell:**
- Builds `spectral_filter(phis, n)`.
- Checks on 5 system qubits (32 eigenvalues) with a $d = 13$ low-pass that the filtered spectrum equals $\lvert P(\lambda)\rvert^2$ bin by bin, from an exact statevector.


```python
def spectral_filter(phis, n, measure=True):
    """Ancilla = qubit n. Spectrum lambda_x = x * pi / (2^n - 1) on the system's computational basis."""
    delta = np.pi / (2**n - 1)
    qc = QuantumCircuit(n + 1)
    qc.h(range(n))                                   # flat input spectrum
    qc.h(n)                                          # Z<->X swap: QSP in the "signal = RZ" convention
    qc.rx(-2 * phis[-1], n)
    for p in phis[-2::-1]:
        for j in range(n):                           # controlled-U = one controlled phase per system qubit
            qc.cp(delta * 2**j, n, j)
        qc.rx(-2 * p, n)
    qc.h(n)
    if measure:
        qc.measure_all()
    return qc

def filtered_spectrum(probs, n):
    """From P(ancilla, x): the per-bin filter gain |P(lambda_x)|^2 (ancilla = most significant bit)."""
    return np.array([probs.get("0" + format(x, f"0{n}b"), 0) * 2**n for x in range(2**n)])

N_BIG = 5
lam_big = np.arange(2**N_BIG) * np.pi / (2**N_BIG - 1)
grid = np.linspace(0, np.pi, 150)
lp_target = np.where(grid <= np.pi / 3, 1.0, np.where(grid >= np.pi / 2, 0.0, np.nan))
phis13, _ = design(13, grid, lp_target)
sim = filtered_spectrum(Statevector(spectral_filter(phis13, N_BIG, measure=False)).probabilities_dict(), N_BIG)
theory = abs(qsp_response(phis13, lam_big))**2
print(f"max |statevector - |P(λ)|²| over 32 bins: {np.max(abs(sim - theory)):.1e}")
print(f"probability of keeping the run (ancilla = 0): {sim.mean():.3f}")
plt.bar(lam_big, np.ones_like(lam_big), width=0.07, alpha=.25, label="input spectrum (flat)")
plt.bar(lam_big, sim, width=0.07, label="after QSP filter (d = 13 calls)")
plt.plot(grid, abs(qsp_response(phis13, grid))**2, "k-", lw=1, label="|P(λ)|²")
plt.xlabel("eigenphase λ"); plt.ylabel("relative weight"); plt.legend(fontsize=8)
plt.title("All 32 eigenvalues filtered at once by 13 calls to controlled-U"); plt.show()
```

    max |statevector - |P(λ)|²| over 32 bins: 1.7e-15
    probability of keeping the run (ancilla = 0): 0.422
    


    
![png](10A_qsp_applications_files/10A_qsp_applications_12_1.png)
    


**Theory: the cost comparison, with the fine print.**

For a degree-$d$ filter on an $n$-qubit operator:
- **Quantum:** $d$ calls to controlled-$U$. Here each call is $n$ controlled phases, so the cost is about $d\cdot n$ two-qubit gates.
- **Classical:** at least $d\cdot 2^n$ operations (matrix-vector products on the full state vector) for a *general* sparse $U$.

The *fine print* (Aaronson 2015) decides whether this is a real advantage:
1. **State preparation.** The input must be cheap to prepare: a uniform superposition here; physically meaningful states in chemistry.
2. **Readout.** You get samples, not the filtered vector. The advantage holds only if a few measured quantities are what you need (an energy, a probability, a yes/no).
3. **Easy cases.** Our demo $U$ is diagonal, so a classical computer also filters it trivially. The advantage needs a $U$ that's hard to simulate classically (an interacting Hamiltonian, say). For low-rank, sampleable data, "dequantized" classical algorithms (Tang 2019) match the quantum speedup.
4. **Noise.** Large $n$ and $d$ need error-corrected qubits. Notebook 10's −15 dB floor came from a single qubit at $d \approx 13$.

**This cell:** tabulates the operation counts above for growing $n$ at $d = 13$, to show where the classical cost explodes.


```python
d = 13
print(f"{'n':>3} | {'eigenvalues 2^n':>16} | {'quantum 2-qubit gates ~ d·n':>28} | {'classical ops ~ d·2^n':>22}")
for n in (3, 5, 10, 20, 30, 50):
    print(f"{n:>3} | {2**n:>16.3g} | {d * n:>28} | {d * 2.0**n:>22.3g}")
print("\n(the quantum count assumes U as cheap as here; the classical count is the matrix-free lower bound for a generic sparse U)")
```

      n |  eigenvalues 2^n |  quantum 2-qubit gates ~ d·n |  classical ops ~ d·2^n
      3 |                8 |                           39 |                    104
      5 |               32 |                           65 |                    416
     10 |         1.02e+03 |                          130 |               1.33e+04
     20 |         1.05e+06 |                          260 |               1.36e+07
     30 |         1.07e+09 |                          390 |                1.4e+10
     50 |         1.13e+15 |                          650 |               1.46e+16
    
    (the quantum count assumes U as cheap as here; the classical count is the matrix-free lower bound for a generic sparse U)
    

## Hardware plan: frequency-sampling design for a short circuit

**Theory: only design where the spectrum is.**
- On hardware, each call costs $n$ controlled phases, about $2n$ CZ. With 3 system qubits (8 eigenvalues), $d = 13$ would be about 80 CZ, far beyond the noise floor.
- But the spectrum has only **8 bins**, so the filter only needs the right gain *at those 8 points*. That's the QSP version of **frequency-sampling FIR design**.
- Target: gain 1 at $x = 0, 1, 2$; "don't care" at $x = 3$; gain 0 at $x = 4..7$. Odd degree forces a zero at $\lambda = \pi$ for free.
- When this notebook was built, $d = 3$ gave a smooth low-pass on the 8 bins with about 18 CZ, while $d = 2$ and $d = 4$ came back up at high $\lambda$.

**The hardware job (one Sampler job, label `10A-apps`):**
1. **A:** naive vs BB1 π pulse, swept over 13 values of $\varepsilon \in [-0.3, 0.3]$, 1,000 shots each. ⚠️ The error $\varepsilon$ is **injected in software** (the rotation angles are scaled). The chip's own pulses are well calibrated, so this tests that the composite sequence works on real qubits, not a miscalibrated amplifier.
2. **C:** the $n = 3$, $d = 3$ spectral filter (8,000 shots), plus an unfiltered reference showing the flat input spectrum (2,000 shots). The Sampler needs equal shots per PUB, so these circuits are repeated in 1,000-shot PUBs and the counts merged.

That's about 36,000 shots, roughly 13 s.

**This cell:** designs the $d = 3$ frequency-sampling filter, shows its 8 gains and the circuit, and defines the job's PUBs and the analysis.


```python
N_HW, D_HW = 3, 3
lam_hw = np.arange(2**N_HW) * np.pi / (2**N_HW - 1)
fs_target = np.array([1, 1, 1, np.nan, 0, 0, 0, 0], float)
phis_hw, _ = design(D_HW, lam_hw, fs_target, restarts=30)
gain_hw = abs(qsp_response(phis_hw, lam_hw))**2
print("designed gains on the 8 bins:", np.round(gain_hw, 3), "| phases:", np.round(phis_hw, 4))

def reference_circuit(n):
    qc = QuantumCircuit(n + 1); qc.h(range(n)); qc.measure_all(); return qc

EPS_HW = np.linspace(-0.3, 0.3, 13)
SHOTS = 1000                       # IBM's Sampler needs the same shot count in every PUB, so the
REP_C, REP_REF = 8, 2              # filter circuit is repeated 8x (8,000 shots) and the reference 2x (2,000)
circuits = {"naive": pi_pulse("naive"), "BB1": pi_pulse("BB1"),
            "filter": spectral_filter(phis_hw, N_HW), "reference": reference_circuit(N_HW)}
display(circuits["filter"].draw("mpl", fold=40))

def make_pubs(isa):
    return ([(isa["naive"], EPS_HW[:, None]), (isa["BB1"], EPS_HW[:, None])]
            + [(isa["filter"],)] * REP_C + [(isa["reference"],)] * REP_REF)

def merged_counts(results):
    total = {}
    for r in results:
        for k, v in r.data.meas.get_counts().items():
            total[k] = total.get(k, 0) + v
    return total

def analyse(result, label):
    p1 = {k: np.array([result[i].data.meas[j].get_counts().get("1", 0) / result[i].data.meas.num_shots
                       for j in range(len(EPS_HW))]) for i, k in enumerate(("naive", "BB1"))}
    spec = {}
    cnt = merged_counts(result[2:2 + REP_C]); tot = sum(cnt.values())
    spec["filter"] = np.array([cnt.get("0" + format(x, f"0{N_HW}b"), 0) / tot * 2**N_HW for x in range(2**N_HW)])
    spec["keep"] = sum(v for kk, v in cnt.items() if kk[0] == "0") / tot
    cnt = merged_counts(result[2 + REP_C:]); tot = sum(cnt.values())
    spec["reference"] = np.array([sum(v for kk, v in cnt.items() if int(kk[1:], 2) == x) / tot * 2**N_HW
                                  for x in range(2**N_HW)])
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    e_fine = np.linspace(-0.3, 0.3, 121)
    for k, c in (("naive", "C0"), ("BB1", "C1")):
        ax[0].plot(e_fine, [1 - infidelity(k, e) for e in e_fine], "-", c=c, lw=1)
        ax[0].plot(EPS_HW, p1[k], "o", c=c, label=f"{k}: measured P(1)")
    ax[0].set_xlabel("injected pulse error ε"); ax[0].set_ylabel("P(1) (target 1)"); ax[0].grid(alpha=.3)
    ax[0].legend(fontsize=8); ax[0].set_title("A. robustness (lines = ideal)")
    ax[1].bar(lam_hw - 0.06, spec["reference"], width=0.12, alpha=.4, label="input (reference)")
    ax[1].bar(lam_hw + 0.06, spec["filter"], width=0.12, label="filtered (ancilla = 0)")
    ax[1].plot(lam_hw, gain_hw, "k*", ms=10, label="designed gain")
    ax[1].set_xlabel("eigenphase λ"); ax[1].set_ylabel("relative weight"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    ax[1].set_title(f"C. 8-bin spectrum, d = {D_HW} calls")
    fig.suptitle(label); plt.tight_layout(); plt.show()
    near = abs(EPS_HW) <= 0.2
    ideal_mean = {k: np.mean([1 - infidelity(k, e) for e in EPS_HW[near]]) for k in ("naive", "BB1")}
    print(f"{label}: mean P(1) for |ε| ≤ 0.2: naive {p1['naive'][near].mean():.3f} (ideal {ideal_mean['naive']:.3f}), "
          f"BB1 {p1['BB1'][near].mean():.3f} (ideal {ideal_mean['BB1']:.3f})")
    print(f"   filtered spectrum: {np.round(spec['filter'], 3)}  (designed {np.round(gain_hw, 3)})")
    pb, sb = spec["filter"][:3].mean(), spec["filter"][4:].mean()
    print(f"   passband mean {pb:.3f}, stopband mean {sb:.3f} -> suppression {10 * np.log10(pb / max(sb, 1e-4)):.1f} dB "
          f"(designed {10 * np.log10(gain_hw[:3].mean() / max(gain_hw[4:].mean(), 1e-4)):.1f} dB); kept {spec['keep']:.3f} of runs")
    return p1, spec
```

    designed gains on the 8 bins: [1.    0.95  0.812 0.611 0.389 0.188 0.05  0.   ] | phases: [ 0.0629 -1.5708 -1.5708  0.0629]
    


    
![png](10A_qsp_applications_files/10A_qsp_applications_17_1.png)
    


**This cell:** rehearses the whole job on FakeFez: the robustness curves, the filtered 8-bin spectrum and the suppression in dB between passband and stopband bins.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
pm_fake = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=7)
isa_fake = {k: pm_fake.run(c) for k, c in circuits.items()}
print("two-qubit gates:", {k: c.count_ops().get("cz", 0) for k, c in isa_fake.items()},
      "| sx pulses:", {k: c.count_ops().get("sx", 0) for k, c in isa_fake.items()})
fake_res = Sampler(mode=fake).run(make_pubs(isa_fake), shots=SHOTS).result()
fake_out = analyse(fake_res, "FakeFez rehearsal")
```

    two-qubit gates: {'naive': 0, 'BB1': 0, 'filter': 18, 'reference': 0} | sx pulses: {'naive': 2, 'BB1': 8, 'filter': 35, 'reference': 3}
    


    
![png](10A_qsp_applications_files/10A_qsp_applications_19_1.png)
    


    FakeFez rehearsal: mean P(1) for |ε| ≤ 0.2: naive 0.956 (ideal 0.960), BB1 0.998 (ideal 1.000)
       filtered spectrum: [0.993 0.885 0.748 0.57  0.405 0.246 0.086 0.055]  (designed [1.    0.95  0.812 0.611 0.389 0.188 0.05  0.   ])
       passband mean 0.875, stopband mean 0.198 -> suppression 6.5 dB (designed 7.7 dB); kept 0.498 of runs
    

## Hardware run (one Sampler job)

**This cell:** connects (free), picks the least-busy backend, transpiles at level 3 (the transpiler places the ancilla next to the 3 system qubits), and shows the budget.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
hw = service.least_busy(operational=True, simulator=False)
pm_hw = generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7)
isa_hw = {k: pm_hw.run(c) for k, c in circuits.items()}
print(f"{hw.name}: CZ per circuit {({k: c.count_ops().get('cz', 0) for k, c in isa_hw.items()})}; "
      f"filter on qubits {isa_hw['filter'].layout.final_index_layout()}")
show_usage(service)
estimate_cost(n_circuits=2 * len(EPS_HW) + REP_C + REP_REF, shots_per_circuit=SHOTS);
```

    ibm_kingston: CZ per circuit {'naive': 0, 'BB1': 0, 'filter': 18, 'reference': 0}; filter on qubits [50, 48, 38, 49]
    QPU time used in the last 28 days: 188 s of 600 s (412 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    36 circuits x 1000 shots = 36,000 shots -> roughly 13 s of QPU time
    

**This cell:** reloads or submits job `10A-apps`. Set `RUN_ON_HARDWARE = True` once, then save the notebook. It then plots and prints the hardware results next to the ideal values, and records the cost.


```python
RUN_ON_HARDWARE = True   # set True to submit once (the saved label reloads either way)

job, backend_name = run_sampler_cached(service, "10A-apps", make_pubs(isa_hw), run=RUN_ON_HARDWARE,
                                       shots=SHOTS, max_seconds=45, backend=hw, transpile=False)
if job is not None:
    hw_out = analyse(job.result(), f"Hardware: {backend_name}")
    print_job_cost(job)
```

    QPU time used in the last 28 days: 188 s of 600 s (412 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    Using ibm_kingston
    Submitted dcfgijom0k8s738npjig; saved as '10A-apps', so re-running will not resubmit.
    


    
![png](10A_qsp_applications_files/10A_qsp_applications_24_1.png)
    


    Hardware: ibm_kingston: mean P(1) for |ε| ≤ 0.2: naive 0.955 (ideal 0.960), BB1 0.992 (ideal 1.000)
       filtered spectrum: [1.006 0.92  0.764 0.569 0.39  0.246 0.118 0.079]  (designed [1.    0.95  0.812 0.611 0.389 0.188 0.05  0.   ])
       passband mean 0.897, stopband mean 0.208 -> suppression 6.3 dB (designed 7.7 dB); kept 0.511 of runs
    QPU time for this job is not final yet: re-run later, or compare show_usage before/after.
    

## Scorecard: where QSP beats classical DSP, and where it doesn't

| situation | winner | why |
|---|---|---|
| filtering sampled radar/ADC data (FIR, matched filter, Doppler FFT) | **classical** | loading $N$ samples costs ≥ $N$; readout needs many shots; ~96 dB vs −15 dB dynamic range; FPGAs process gigasamples per second |
| making a control pulse robust to its own errors (NMR, MRI, qubits) | **QSP-type composite pulses** | the "signal" is the pulse error, so there's nothing classical to filter; in use for decades |
| deciding a threshold on a phase *sensed by a quantum probe* | **QSP, in principle** | $\propto 1/\Delta$ calls vs $\propto 1/\Delta^2$; needs much lower pulse error than today's floor |
| estimating that phase | **quantum** (notebook 12) | Heisenberg $1/N$ vs $1/\sqrt N$, demonstrated on hardware with slope −0.84 |
| filtering the spectrum of a large, classically hard operator (chemistry, materials, linear algebra) | **QSP/QSVT, at scale** | $d$ calls regardless of $2^n$; needs cheap state preparation, few-number readout, a classically hard $U$, and fault tolerance |
| low-rank, classically sampleable data (recommendation systems, many ML tasks) | often **classical** | "dequantized" algorithms (Tang 2019) match the speedup |

**Radar outlook.** The realistic near-term contact point isn't running radar DSP on a quantum computer. It's **quantum sensors**, devices whose raw output is already a quantum phase (atomic clocks, magnetometers, Rydberg-atom RF receivers). There, QSP-style sequences are the natural "front-end DSP": they shape the response to the field *before* any measurement, as composite pulses already do in NMR.

## Conclusions (hardware: ibm_kingston, 2026-12-13, job `10A-apps`, 12 s)
**A. Composite pulse, measured P(1) (target 1):**

| injected error ε | −0.30 | −0.20 | −0.10 | 0 | +0.10 | +0.20 | +0.30 |
|---|---|---|---|---|---|---|---|
| naive (ideal 0.794 … 1 … 0.794) | 0.788 | 0.902 | 0.968 | 0.998 | 0.962 | 0.893 | 0.789 |
| BB1 (ideal 0.994 … 1 … 0.994) | **0.984** | 0.991 | 0.994 | 0.996 | 0.995 | 0.992 | **0.989** |

1. **The flat passband reproduces on real qubits.**
   - The naive pulse follows its ideal $\cos^2(\pi\varepsilon/2)$ curve within about 0.01.
   - BB1 stays at 0.984–0.996 across the whole ±30 % range, where the naive pulse drops to 0.79. Over $\lvert\varepsilon\rvert \le 0.2$ the mean is 0.992 vs 0.955.
   - The cost: BB1's floor sits about 0.005 below the naive pulse at ε = 0, because it uses 8 `sx` pulses instead of 2. Robustness is bought with a little extra gate error, the same trade NMR makes.
   - Reminder: ε was injected in software, so this confirms the sequence on real hardware, not a real amplitude miscalibration.

**C. Spectral filter on 8 eigenvalues (d = 3 calls, 18 CZ, qubits 48–50 + 38), relative weight per bin:**

| bin x | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| designed | 1.000 | 0.950 | 0.812 | 0.611 | 0.389 | 0.188 | 0.050 | 0.000 |
| FakeFez | 0.960 | 0.943 | 0.786 | 0.555 | 0.388 | 0.232 | 0.106 | 0.049 |
| hardware | 1.006 | 0.920 | 0.764 | 0.569 | 0.390 | 0.246 | 0.118 | 0.079 |

2. **The filter acts on all 8 eigenvalues in one circuit**, and the measured shape follows the design bin by bin (within 0.06 in bins 0–5).
   - Passband/stopband suppression: **6.3 dB on hardware**, 6.7 dB on FakeFez, 7.7 dB designed.
   - The loss is at the stopband edge: bin 7 should be 0 but reads 0.079, a floor of about −11 dB relative to the passband. That's the 18-CZ circuit's noise, the multi-qubit version of notebook 10's floor.
   - 51 % of runs were kept (ancilla = 0), as designed.
3. **What this does and doesn't show.**
   - The *mechanism* of the algorithmic advantage works on hardware: controlled-$U$ calls drive a QSP filter on every eigencomponent at once.
   - The demo $U$ is diagonal, so it's classically easy, and 3 calls on 8 bins is tiny. The advantage needs a classically hard $U$ and many more qubits and calls, which today's noise floor doesn't allow.
4. **The honest bottom line** (see the scorecard above):
   - **Today:** QSP-type sequences are a practical tool for control (composite pulses, demonstrated here).
   - **In principle:** they beat classical approaches in sensing (B) and spectral algorithms (C), once error rates fall well below today's.
   - **Never:** they don't replace classical DSP for sampled radar data.

## Exercises (free)
1. **Narrowband instead of broadband.** Find phases (with `design`) for a composite pulse that rotates *only* when $\varepsilon \approx 0$ and does nothing for $\lvert\varepsilon\rvert > 0.3$: a narrowband filter, used for selective excitation in NMR.
2. **Fixed-point search** (Yoder, Low & Chuang 2014): Grover overshoots (notebook 06) because its polynomial oscillates. Design a QSP sequence whose success probability stays ≥ 0.9 for *any* marked fraction above a minimum, i.e. a flat passband instead of a resonance.
3. **Band-pass spectrum.** Change the 8-bin target in the hardware plan to pass only $x = 3, 4$. What degree does frequency sampling need?
4. **Estimate-then-threshold.** Using notebook 12's estimator, how many calls does "estimate θ, then compare with $\theta_{th}$" need at margin $\Delta$? Compare with section B's direct QSP decision.

## Session log
### 2026-12-13
- Notebook created as a follow-up to 10:
  - **A.** BB1 composite pulse as a maximally flat QSP filter: infidelity slope 2 → 6; fidelity at ε = 0.2 is 0.905 (naive) vs 0.9994 (BB1).
  - **B.** Threshold detection: QSP calls ∝ 1/Δ vs averaging ∝ 1/Δ².
  - **C.** Spectral filtering of 32 eigenvalues with 13 controlled-U calls, checked bin by bin against $\lvert P\rvert^2$; d = 3 frequency-sampling design on 8 bins for hardware.
  - FakeFez rehearsal.
- Hardware job `10A-apps` prepared (~13 s); ran the same day (see below).
- **Hardware:** `10A-apps` on ibm_kingston (job `dcfgijom0k8s738npjig`, ran 21:08 UTC), cost 12 s.
  - BB1 P(1) stays 0.984–0.996 over ε ∈ [−0.3, 0.3], vs 0.79–0.998 for the naive pulse.
  - Spectral filter: 6.3 dB suppression (designed 7.7), with a stopband floor of 0.079 in bin 7.
  - The cost wasn't final when the cell ran, so it was recorded afterwards with `print_job_cost`.
