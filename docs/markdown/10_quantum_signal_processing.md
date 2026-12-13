# 10 · Capstone A: Quantum signal processing, filter design on one qubit
**Papers reproduced**
- G. H. Low & I. L. Chuang, *Optimal Hamiltonian Simulation by Quantum Signal Processing*, PRL **118**, 010501 (2017)
- J. M. Martyn, Z. M. Rossi, A. K. Tan & I. L. Chuang, *Grand Unification of Quantum Algorithms*, PRX Quantum **2**, 040203 (2021)

**The claim.** A single qubit, driven by a "signal" rotation $W(\theta)$ interleaved with $d+1$ chosen phase rotations, responds with a **polynomial of degree $d$** in the signal. By choosing the phases, you can make that polynomial approximate almost any bounded function: a step, a sign function, a window. Martyn et al. show that Grover search, phase estimation and Hamiltonian simulation are all instances of this one idea.

**The radar/DSP view, which this notebook builds up:**

| QSP | DSP |
|---|---|
| signal angle $\theta$ | normalized frequency |
| phases $\phi_0 \dots \phi_d$ | filter coefficients (design parameters) |
| $\lvert P(\theta)\rvert^2$ = probability of measuring 0 | power response $\lvert H(e^{j\theta})\rvert^2$ |
| degree $d$ | filter order: $\lvert P\rvert^2$ is a zero-phase FIR response with $2d+1$ taps |
| passband / stopband / transition band | same |
| hardware noise floor | receiver dynamic range |

**What we reproduce**
1. The structure theorem: degree $d$, definite parity.
2. Filter design: low-pass responses that sharpen as $d$ grows, with error falling **exponentially** in $d$.
3. A measurement of the **frequency response** of designed filters on real hardware, one qubit at a time.

## 1. The QSP sequence

**Theory: the QSP sequence (the "Wx convention" of Martyn et al.).**
- **Signal operator:** $W(\theta) = R_X(\theta) = e^{-i\theta X/2} = \begin{pmatrix}\cos\frac\theta2 & -i\sin\frac\theta2\\ -i\sin\frac\theta2 & \cos\frac\theta2\end{pmatrix}$. In the papers, $a = \cos(\theta/2)$ is the "signal".
- **Processing operators:** $S(\phi) = e^{i\phi Z}$, which are $Z$ rotations by our chosen phases. In Qiskit, $e^{i\phi Z} = R_Z(-2\phi)$.
- **The sequence:** $U_{\vec\phi}(\theta) = S(\phi_0)\prod_{k=1}^{d} W(\theta)\,S(\phi_k)$, which uses $d$ signal calls and $d+1$ phases.
- **The response:** $P(a) = \langle 0|U_{\vec\phi}|0\rangle$. Measuring the qubit gives $\Pr(0) = \lvert P\rvert^2$.

**The theorem (Low & Chuang):**
- $P$ is a polynomial in $a$ of degree at most $d$, with parity $d \bmod 2$, and $\lvert P\rvert \le 1$.
- Conversely, essentially any polynomial that satisfies these constraints can be reached by *some* choice of phases.

**This cell:**
- Defines a fast NumPy evaluator `qsp_response(phis, thetas)`, which multiplies the 2×2 matrices for all θ at once, and a Qiskit builder `qsp_circuit(phis)` with θ as a circuit `Parameter`.
- Checks that the two agree, against `Statevector`, for random phases.


```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector

def qsp_response(phis, thetas):
    """P(theta) = <0| e^{i phi0 Z} prod_k [ RX(theta) e^{i phik Z} ] |0>, evaluated for every theta at once."""
    thetas = np.atleast_1d(thetas)
    c, s = np.cos(thetas / 2), np.sin(thetas / 2)
    W = np.empty((len(thetas), 2, 2), complex)
    W[:, 0, 0] = W[:, 1, 1] = c
    W[:, 0, 1] = W[:, 1, 0] = -1j * s
    v = np.zeros((len(thetas), 2), complex)
    v[:, 0] = np.exp(1j * phis[0])                       # row vector <0| S(phi0)
    for p in phis[1:]:
        v = np.einsum("ni,nij->nj", v, W) * np.array([np.exp(1j * p), np.exp(-1j * p)])
    return v[:, 0]

theta = Parameter("θ")

def qsp_circuit(phis, measure=True):
    """Same sequence as a circuit. Operators act right to left, so the circuit applies S(phi_d) first."""
    qc = QuantumCircuit(1)
    qc.rz(-2 * phis[-1], 0)
    for p in phis[-2::-1]:
        qc.rx(theta, 0)
        qc.rz(-2 * p, 0)
    if measure:
        qc.measure_all()
    return qc

rng = np.random.default_rng(1)
phis_rand = rng.uniform(-np.pi, np.pi, 6)                # d = 5
for th in (0.3, 1.7, -2.4):
    sv = Statevector(qsp_circuit(phis_rand, measure=False).assign_parameters({theta: th}))
    print(f"θ = {th:+.1f}: NumPy |P|² = {abs(qsp_response(phis_rand, th)[0])**2:.6f}   Qiskit P(0) = {sv.probabilities()[0]:.6f}")
print(qsp_circuit(phis_rand).draw(fold=-1))
```

    θ = +0.3: NumPy |P|² = 0.836561   Qiskit P(0) = 0.836561
    θ = +1.7: NumPy |P|² = 0.148533   Qiskit P(0) = 0.148533
    θ = -2.4: NumPy |P|² = 0.318930   Qiskit P(0) = 0.318930
            ┌─────────────┐┌───────┐┌────────────┐┌───────┐┌─────────────┐┌───────┐┌────────────┐┌───────┐┌─────────────┐┌───────┐┌──────────────┐ ░ ┌─┐
         q: ┤ Rz(0.96351) ├┤ Rx(θ) ├┤ Rz(2.3646) ├┤ Rx(θ) ├┤ Rz(-5.6379) ├┤ Rx(θ) ├┤ Rz(4.4716) ├┤ Rx(θ) ├┤ Rz(-5.6607) ├┤ Rx(θ) ├┤ Rz(-0.14855) ├─░─┤M├
            └─────────────┘└───────┘└────────────┘└───────┘└─────────────┘└───────┘└────────────┘└───────┘└─────────────┘└───────┘└──────────────┘ ░ └╥┘
    meas: 1/══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╩═
                                                                                                                                                      0 
    

## 2. The structure theorem, and the FIR picture

**Theory: two ways to see the same constraint.**
1. **As a polynomial in $a = \cos(\theta/2)$** (the papers' view): the full unitary has the form $U = \begin{pmatrix} P(a) & iQ(a)\sqrt{1-a^2}\\ iQ^*(a)\sqrt{1-a^2} & P^*(a)\end{pmatrix}$, where $P$ is a (complex) polynomial of degree $\le d$ with parity $d \bmod 2$, and $Q$ has degree $\le d-1$ with the opposite parity.
2. **As a function of $\theta$**, each $W(\theta)$ contributes $e^{\pm i\theta/2}$, so $P(\theta)$ is a trigonometric polynomial with harmonics $e^{ik\theta/2}$, $\lvert k\rvert\le d$. The **power response** $\lvert P(\theta)\rvert^2$ therefore contains only harmonics $e^{in\theta}$ with $\lvert n\rvert \le d$.

   **A power response with $2d+1$ Fourier coefficients is a zero-phase FIR filter with $2d+1$ taps.** It is also non-negative and at most 1. By the Fejér–Riesz theorem, any such response factors as $\lvert H\rvert^2$ of a length-$(d+1)$ FIR $H$. QSP can reach exactly this class of power responses.

**This cell:**
- Samples $\lvert P(\theta)\rvert^2$ for the random $d=5$ sequence over one period and takes its FFT, which should show non-zero bins only at $n = 0\dots5$ and their mirror images. (A random sequence can come out with a smaller highest harmonic; $d$ is an upper bound.)
- Fits the complex $P$ as a polynomial in $a$, which should give degree 5 and only odd powers.
- Repeats the FFT check for several $d$.


```python
N = 256
th_grid = np.linspace(-np.pi, np.pi, N, endpoint=False)
resp = abs(qsp_response(phis_rand, th_grid))**2
taps = np.fft.fft(resp) / N
nonzero = np.where(abs(taps) > 1e-10)[0]
print("d = 5: non-zero FFT bins of |P(θ)|²:", nonzero, "(bins 251-255 are n = -5..-1)")

# Re P as a polynomial in a = cos(θ/2): use θ in [0, 2π) so that a covers [-1, 1]
th_half = np.linspace(0, 2 * np.pi, 200)
a = np.cos(th_half / 2)
Pa = qsp_response(phis_rand, th_half)
coef = np.polynomial.polynomial.polyfit(a, Pa.real, 9) + 1j * np.polynomial.polynomial.polyfit(a, Pa.imag, 9)
print("|coefficient| of a^0..a^9 in P(a):", np.round(abs(coef), 4))
print("fit residual:", f"{np.max(abs(np.polynomial.polynomial.polyval(a, coef) - Pa)):.1e}")

for d in (1, 2, 7, 12):
    r = abs(qsp_response(rng.uniform(-np.pi, np.pi, d + 1), th_grid))**2
    highest = max(min(k, N - k) for k in np.where(abs(np.fft.fft(r) / N) > 1e-10)[0])
    print(f"d = {d:>2}: highest harmonic in |P|² = {highest}  -> FIR with {2 * highest + 1} taps")
```

    d = 5: non-zero FFT bins of |P(θ)|²: [  0   1   2   3   4   5 251 252 253 254 255] (bins 251-255 are n = -5..-1)
    |coefficient| of a^0..a^9 in P(a): [0.     2.112  0.     4.8084 0.     3.3765 0.     0.     0.     0.    ]
    fit residual: 3.5e-15
    d =  1: highest harmonic in |P|² = 1  -> FIR with 3 taps
    d =  2: highest harmonic in |P|² = 2  -> FIR with 5 taps
    d =  7: highest harmonic in |P|² = 7  -> FIR with 15 taps
    d = 12: highest harmonic in |P|² = 11  -> FIR with 23 taps
    

**Theory: the trivial sequence.**
With all phases zero, the $S$ operators disappear and $U = W(\theta)^d = R_X(d\theta)$, so $\lvert P\rvert^2 = \cos^2(d\theta/2)$. That's the response of the uncontrolled sequence: it just rotates $d$ times faster, a periodic comb with no "filtering".

The phases are what turn this comb into a filter. In radar terms, the plain pulse train has a periodic ambiguity, and coding (here, the phases) shapes the response.

**This cell:** plots $\cos^2(d\theta/2)$ for $d = 1, 3, 9$ next to random-phase responses, to show that the phases reshape the response completely while keeping it inside the degree-$d$ FIR class.


```python
th = np.linspace(-np.pi, np.pi, 801)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
for d in (1, 3, 9):
    axes[0].plot(th, abs(qsp_response(np.zeros(d + 1), th))**2, label=f"d = {d}, all φ = 0")
    axes[1].plot(th, abs(qsp_response(rng.uniform(-np.pi, np.pi, d + 1), th))**2, label=f"d = {d}, random φ")
for ax in axes:
    ax.set_xlabel("signal angle θ (normalized frequency)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
axes[0].set_ylabel("P(0) = |P(θ)|²")
axes[0].set_title("no processing: cos²(dθ/2)"); axes[1].set_title("random phases")
plt.tight_layout(); plt.show()
```


    
![png](10_quantum_signal_processing_files/10_quantum_signal_processing_8_0.png)
    


## 3. Filter design: choosing the phases

**Theory: finding the phases.**
Given a target response, the phases have no closed form in general. The papers use two routes:
- **Algebraic:** pick a polynomial (for example a Chebyshev approximation), then peel phases off one at a time.
- **Optimization:** Dong, Meng, Whaley & Lin, PRA **103**, 042419 (2021): minimize the response error directly, starting from $\phi = (\pi/4, 0, \dots, 0, \pi/4)$, with **symmetric** phases $\phi_k = \phi_{d-k}$.

We use optimization, like a least-squares FIR design:
- **Target:** a low-pass power response with passband $\lvert\theta\rvert\le\pi/3$ (want 1), stopband $\lvert\theta\rvert\ge\pi/2$ (want 0), and a "don't care" transition band in between.
- **Cost:** mean squared error over passband and stopband grid points.
- **Method:** BFGS with 20 random restarts, keeping the best. The landscape has bad local minima (a response stuck at 1 in part of the stopband), and a few restarts were not always enough when this notebook was built.

The response is even in θ (cell 2 showed it numerically), so the design grid only needs to cover $[0, \pi]$.

**This cell:** designs filters of degree $d = 5, 13, 25$ and prints the passband minimum and stopband maximum, plus the stopband in dB (10·log₁₀).


```python
PASS_EDGE, STOP_EDGE = np.pi / 3, np.pi / 2

def symmetric(x, d):
    return np.r_[x, x[::-1]] if (d + 1) % 2 == 0 else np.r_[x, x[:-1][::-1]]

def design_lowpass(d, restarts=20, seed=0):
    grid = np.linspace(0, np.pi, 150)
    pb, sb = grid <= PASS_EDGE, grid >= STOP_EDGE
    def cost(x):
        r = abs(qsp_response(symmetric(x, d), grid))**2
        return np.mean((r[pb] - 1)**2) + np.mean(r[sb]**2)
    n = (d + 2) // 2
    rr = np.random.default_rng(seed)
    best = None
    for k in range(restarts):
        x0 = np.r_[np.pi / 4, np.zeros(n - 1)] if k == 0 else rr.normal(0, 0.5, n)
        o = minimize(cost, x0, method="BFGS")
        if best is None or o.fun < best.fun:
            best = o
    return symmetric(best.x, d)

def band_metrics(phis):
    t = np.linspace(0, np.pi, 2001)
    r = abs(qsp_response(phis, t))**2
    return r[t <= PASS_EDGE].min(), r[t >= STOP_EDGE].max()

DEGREES = (5, 13, 25)
designs = {d: design_lowpass(d) for d in DEGREES}
for d, ph in designs.items():
    pmin, smax = band_metrics(ph)
    print(f"d = {d:>2}: passband min {pmin:.4f} | stopband max {smax:.4f} ({10 * np.log10(smax):6.1f} dB) | φ = {np.round(ph, 3)}")
```

    d =  5: passband min 0.6232 | stopband max 0.3413 (  -4.7 dB) | φ = [ 0.747 -1.675  2.049  2.049 -1.675  0.747]
    d = 13: passband min 0.9484 | stopband max 0.0682 ( -11.7 dB) | φ = [-0.64  -1.031  0.252 -0.684 -0.028 -0.973  0.532  0.532 -0.973 -0.028
     -0.684  0.252 -1.031 -0.64 ]
    d = 25: passband min 0.9915 | stopband max 0.0072 ( -21.4 dB) | φ = [-0.129  0.46  -0.207  0.903 -0.582  0.264  1.068 -0.288 -0.825  0.115
      2.215  0.316 -0.469 -0.469  0.316  2.215  0.115 -0.825 -0.288  1.068
      0.264 -0.582  0.903 -0.207  0.46  -0.129]
    

**Theory: reading the plot like a filter spec.**
- On the **linear** scale you see passband ripple and how sharp the transition is.
- On the **dB** scale you see stopband attenuation (sidelobes).
- As $d$ grows, the transition and the ripple stay inside the specified bands while the stopband drops. That's the familiar order vs attenuation trade-off of FIR design.

**This cell:** plots the three designs against the ideal brick-wall target, in linear and dB scale, with the transition band shaded.


```python
th = np.linspace(-np.pi, np.pi, 1201)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for d, ph in designs.items():
    r = abs(qsp_response(ph, th))**2
    axes[0].plot(th, r, label=f"d = {d}")
    axes[1].plot(th, 10 * np.log10(np.maximum(r, 1e-6)), label=f"d = {d}")
axes[0].plot(th, (abs(th) <= PASS_EDGE).astype(float), "k--", lw=1, label="ideal")
for ax in axes:
    for sgn in (-1, 1):
        ax.axvspan(sgn * PASS_EDGE, sgn * STOP_EDGE, color="grey", alpha=.15)
    ax.set_xlabel("θ"); ax.grid(alpha=.3); ax.legend(fontsize=8)
axes[0].set_ylabel("|P(θ)|²"); axes[1].set_ylabel("dB"); axes[1].set_ylim(-60, 3)
axes[0].set_title("QSP low-pass power response"); axes[1].set_title("same, in dB")
plt.tight_layout(); plt.show()
```


    
![png](10_quantum_signal_processing_files/10_quantum_signal_processing_13_0.png)
    


**Theory: exponential convergence (a core claim of both papers).**
For a target with a transition band of width $\Delta$, the best polynomial approximation error falls like $e^{-c\,d\,\Delta}$. That's why QSP-based algorithms reach precision $\varepsilon$ with only $d = O(\log(1/\varepsilon)/\Delta)$ signal calls. Classical FIR design has the same behaviour: for a fixed transition width, stopband attenuation in dB grows roughly linearly with filter length, as in Kaiser's formula.

**This cell:** designs every odd degree from 3 to 25 and plots the stopband maximum on a log scale. A roughly straight line means exponential convergence. Wider and narrower transition bands are not tried here; that's exercise 1.


```python
sweep_d = list(range(3, 26, 2))
sweep = {d: band_metrics(designs[d] if d in designs else design_lowpass(d, restarts=12)) for d in sweep_d}
smax = np.array([sweep[d][1] for d in sweep_d])
pdev = np.array([1 - sweep[d][0] for d in sweep_d])
slope = np.polyfit(sweep_d, 10 * np.log10(smax), 1)[0]
plt.semilogy(sweep_d, smax, "o-", label="stopband max")
plt.semilogy(sweep_d, pdev, "s-", label="1 - passband min")
plt.xlabel("degree d (signal calls)"); plt.ylabel("error"); plt.grid(alpha=.3, which="both"); plt.legend()
plt.title(f"Exponential convergence: about {slope:.1f} dB per extra degree"); plt.show()
```


    
![png](10_quantum_signal_processing_files/10_quantum_signal_processing_15_0.png)
    


## 4. Taking it to hardware

**Theory: what the hardware does to a filter.**
On a real qubit, each $R_X(\theta)$ becomes about 2 `sx` pulses plus virtual (free, error-free) `rz` frames. A $d=25$ filter is about 50 pulses, a few µs long. Three error sources change the measured response:
- **Readout error**, which adds a *floor* and a *ceiling*: $\Pr(0)$ can never quite reach 0 or 1. This sets the **dynamic range**.
- **Gate (pulse) error**, which grows with $d$: deeper filters collect more error, so sharpness and accuracy trade off.
- **Decoherence** ($T_1$, $T_2$), which pulls the response toward a constant.

So we expect a measured stopband floor at roughly the readout error (−20 to −25 dB), however good the design is. That's a radar receiver's dynamic-range limit, here set by the qubit's readout.

**Qubit choice (lesson from notebook 09A):** don't trust the automatic layout. Score every qubit by readout error plus `sx` error and **pin the best one** with `initial_layout`.

**Readout correction (receiver calibration):** with the qubit's reported $e_0 = P(1|0)$ and $e_1 = P(0|1)$, the measured $p_m = (1-e_0)\,p + e_1(1-p)$. Inverting gives $p = (p_m - e_1)/(1 - e_0 - e_1)$.

**This cell:**
- Defines a helper that picks the best qubit of a backend and a readout-correction function.
- Rehearses on FakeFez: one parameterized circuit per filter, swept over 33 θ values in $[0, \pi]$ (the response is even), 600 shots each.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeFez

THETAS = np.linspace(0, np.pi, 33)
SHOTS = 600

def best_qubit(backend):
    props, tgt = backend.properties(), backend.target
    def score(q):
        sx = tgt["sx"].get((q,))
        return props.readout_error(q) + (sx.error if sx is not None and sx.error is not None else 1)
    q = min(range(backend.num_qubits), key=score)
    e0 = props.qubit_property(q)["prob_meas1_prep0"][0]
    e1 = props.qubit_property(q)["prob_meas0_prep1"][0]
    return q, e0, e1

def readout_correct(p_meas, e0, e1):
    return np.clip((p_meas - e1) / (1 - e0 - e1), 0, 1)

def build_pubs(backend, q):
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, initial_layout=[q], seed_transpiler=7)
    isa = {d: pm.run(qsp_circuit(ph)) for d, ph in designs.items()}
    return isa, [(c, THETAS[:, None]) for c in isa.values()]

def p0_from(result):
    return np.array([bits.get_counts().get("0", 0) / bits.num_shots for bits in result.data.meas])

fake = FakeFez()
q_f, e0_f, e1_f = best_qubit(fake)
isa_fake, pubs_fake = build_pubs(fake, q_f)
print(f"FakeFez best qubit: q{q_f} (P(1|0) = {e0_f:.4f}, P(0|1) = {e1_f:.4f})")
for d, c in isa_fake.items():
    print(f"  d = {d:>2}: {c.count_ops().get('sx', 0)} sx pulses, ops {dict(c.count_ops())}")
fake_res = Sampler(mode=fake).run(pubs_fake, shots=SHOTS).result()
fake_p0 = {d: p0_from(r) for d, r in zip(designs, fake_res)}
```

    FakeFez best qubit: q4 (P(1|0) = 0.0000, P(0|1) = 0.0029)
      d =  5: 10 sx pulses, ops {'rz': 11, 'sx': 10, 'barrier': 1, 'measure': 1}
      d = 13: 26 sx pulses, ops {'rz': 27, 'sx': 26, 'barrier': 1, 'measure': 1}
      d = 25: 50 sx pulses, ops {'rz': 51, 'sx': 50, 'barrier': 1, 'measure': 1}
    

**Theory: how to judge the measured response.**
- Plot ideal, raw and readout-corrected responses together, in linear scale and in dB.
- Summarize each design with two numbers: the **mean passband level** (want 1) and the **mean stopband level** (want 0). In dB, the stopband level is the **effective attenuation** the hardware delivers.
- With 600 shots, one shot is 1/600, about −28 dB. Below that, a zero count shows up as −∞ (clipped in the plot). Shot noise alone limits how deep a stopband we can *see*.

**This cell:** defines a plotting/report function and applies it to the FakeFez rehearsal.


```python
def report(p0_meas, e0, e1, title):
    th_fine = np.linspace(0, np.pi, 600)
    fig, axes = plt.subplots(1, len(designs), figsize=(14, 3.4), sharey=True)
    print(f"{title}\n{'d':>3} | passband mean: ideal / raw / corrected | stopband mean (dB): ideal / raw / corrected")
    for ax, (d, ph) in zip(axes, designs.items()):
        ideal_f = abs(qsp_response(ph, th_fine))**2
        ideal_s = abs(qsp_response(ph, THETAS))**2
        raw, cor = p0_meas[d], readout_correct(p0_meas[d], e0, e1)
        db = lambda x: 10 * np.log10(np.maximum(x, 1e-3))
        ax.plot(th_fine, db(ideal_f), "k-", lw=1, label="design")
        ax.plot(THETAS, db(raw), "o", ms=4, label="raw")
        ax.plot(THETAS, db(cor), "x", ms=5, label="readout-corrected")
        ax.axvspan(PASS_EDGE, STOP_EDGE, color="grey", alpha=.15)
        ax.set_title(f"d = {d}"); ax.set_xlabel("θ"); ax.grid(alpha=.3); ax.set_ylim(-32, 2)
        pb, sb = THETAS <= PASS_EDGE, THETAS >= STOP_EDGE
        m = lambda x, s: x[s].mean()
        mdb = lambda x: f"{10 * np.log10(max(m(x, sb), 1e-4)):6.1f}"
        print(f"{d:>3} | {m(ideal_s, pb):.3f} / {m(raw, pb):.3f} / {m(cor, pb):.3f}"
              f"                   | {mdb(ideal_s)} / {mdb(raw)} / {mdb(cor)}")
    axes[0].set_ylabel("P(0) in dB"); axes[0].legend(fontsize=8)
    fig.suptitle(title); plt.tight_layout(); plt.show()

report(fake_p0, e0_f, e1_f, f"FakeFez rehearsal (q{q_f}, {SHOTS} shots per point)")
```

    FakeFez rehearsal (q4, 600 shots per point)
      d | passband mean: ideal / raw / corrected | stopband mean (dB): ideal / raw / corrected
      5 | 0.872 / 0.875 / 0.875                   |   -9.6 /   -9.4 /   -9.5
     13 | 0.995 / 0.988 / 0.988                   |  -19.6 /  -17.7 /  -18.4
     25 | 0.999 / 0.987 / 0.987                   |  -29.9 /  -19.1 /  -20.3
    


    
![png](10_quantum_signal_processing_files/10_quantum_signal_processing_20_1.png)
    


## 5. Hardware run (one Sampler job)

**The experiment.** One job with 3 PUBs, one per filter degree. Each PUB is a single parameterized circuit swept over 33 values of θ: 99 circuit executions × 600 shots, about 59,400 shots, roughly 20 s by the usual cost model.

**This cell:** connects to IBM, picks the least-busy backend and its best qubit, transpiles, and shows the budget and the estimate (all free).


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
hw = service.least_busy(operational=True, simulator=False)
q_h, e0_h, e1_h = best_qubit(hw)
isa_hw, pubs_hw = build_pubs(hw, q_h)
print(f"{hw.name}: best qubit q{q_h} (P(1|0) = {e0_h:.4f}, P(0|1) = {e1_h:.4f})")
show_usage(service)
estimate_cost(n_circuits=len(designs) * len(THETAS), shots_per_circuit=SHOTS);
```

    ibm_fez: best qubit q147 (P(1|0) = 0.0015, P(0|1) = 0.0042)
    

    QPU time used in the last 28 days: 153 s of 600 s (447 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    99 circuits x 600 shots = 59,400 shots -> roughly 20 s of QPU time
    

**This cell:** reloads or submits the job (label `10-qsp`). Set `RUN_ON_HARDWARE = True` once to submit it.

On a reload, the backend and qubit stored with the job are used for the readout correction. That's why the job's backend is fetched again, rather than the current least-busy one.


```python
RUN_ON_HARDWARE = False   # set True to submit once (the saved label reloads either way)

job, backend_name = run_sampler_cached(service, "10-qsp", pubs_hw, run=RUN_ON_HARDWARE, shots=SHOTS,
                                       max_seconds=45, backend=hw, transpile=False)
if job is not None:
    if backend_name != hw.name:                       # reloaded job ran on another backend: use its calibration
        hw = service.backend(backend_name)
        q_h, e0_h, e1_h = best_qubit(hw)
        print(f"note: job ran on {backend_name}; calibration of q{q_h} today is used for the correction")
    hw_p0 = {d: p0_from(r) for d, r in zip(designs, job.result())}
    report(hw_p0, e0_h, e1_h, f"Hardware: {backend_name} q{q_h}, {SHOTS} shots per point")
    print_job_cost(job)
```

    Reusing saved job '10-qsp' (dcfdrdtorb1c738v3jf0): no QPU time spent.
    

    Hardware: ibm_fez q147, 600 shots per point
      d | passband mean: ideal / raw / corrected | stopband mean (dB): ideal / raw / corrected
      5 | 0.872 / 0.888 / 0.889                   |   -9.6 /   -8.5 /   -8.6
     13 | 0.995 / 0.966 / 0.967                   |  -19.6 /  -15.2 /  -15.8
     25 | 0.999 / 0.966 / 0.967                   |  -29.9 /  -14.5 /  -15.0
    


    
![png](10_quantum_signal_processing_files/10_quantum_signal_processing_25_2.png)
    


    QPU time charged for this job: 18 s
    Session-log line: hardware `10-qsp` on ibm_fez (job `dcfdrdtorb1c738v3jf0`, ran 2026-12-13 18:02 UTC), cost 18 s.
    

## Conclusions (hardware, 2026-12-13)
**Hardware: ibm_fez q147, 600 shots per point** (job `10-qsp`, 18 s). The readout correction uses q147's calibration at reload time, the same day as the run.

| d | passband mean: design / raw / corrected | stopband mean (dB): design / raw / corrected |
|---|---|---|
| 5 | 0.872 / 0.888 / 0.889 | −9.6 / −8.5 / −8.6 |
| 13 | 0.995 / 0.966 / 0.967 | −19.6 / −15.2 / −15.8 |
| 25 | 0.999 / 0.966 / 0.967 | −29.9 / −14.5 / −15.0 |

1. **The QSP filter works on a real qubit.** The measured responses follow the designed low-pass shape, and d = 5 matches its design within about 1 dB.
2. **A dynamic-range floor of about −15 dB.** Going from d = 13 to d = 25 buys **nothing** on hardware (−15.2 → −14.5 dB raw), although the design improves by 10 dB. Past about 26 pulses, gate error and decoherence set the floor, as for a receiver whose noise floor hides deeper sidelobes. FakeFez predicted −19 dB, so it was about 4 dB optimistic.
3. **The floor isn't readout.** Readout correction gains only 0.5 dB, since q147's readout errors are tiny. The limit is pulse error accumulating with d. Mitigation that targets gates (twirling, ZNE) would be the next step.
4. **The passband sags by about 3 %** at d = 13 and 25, the same accumulated-error effect seen from the passband side.
5. **Design rule for this hardware:** choose the lowest d that meets the spec. The optimum order is set by the noise floor, not by the ideal theory.

## Exercises (free)
1. Change the transition band (for example $\pi/3 \to 0.4\pi$, or a narrow $0.45\pi \to 0.5\pi$) and repeat the convergence sweep. How does the dB-per-degree slope depend on the transition width? Compare with Kaiser's FIR order formula.
2. Design a **band-pass** response, passing $\pi/3 \le \lvert\theta\rvert \le 2\pi/3$. Does it need odd or even $d$?
3. Weight the stopband 10× in the cost function (a "minimax-like" design). Does the passband ripple grow, as in Parks–McClellan?
4. Find the phases that give $\lvert P\rvert^2 \approx$ a Hamming or Chebyshev window shape. Which windows are reachable, given that QSP power responses must stay between 0 and 1?
5. **Radar link:** with the signal as a Doppler phase per pulse, a QSP sequence is a coherent pulse train with designed inter-pulse phase codes. Compare with MTI canceller responses ($\lvert1-e^{j\theta}\rvert^2$ for a 2-pulse canceller). Can QSP reproduce a 2- or 3-pulse canceller exactly?

## Session log
### 2026-12-13
- Notebook created: QSP structure checks (FIR with $2d+1$ taps, parity), low-pass designs at $d = 5, 13, 25$, exponential convergence sweep, FakeFez rehearsal on the best qubit with readout correction. Hardware job `10-qsp` prepared; ran later the same day (see below).
- **Hardware:** `10-qsp` on ibm_fez q147 (job `dcfdrdtorb1c738v3jf0`, ran 18:02 UTC), cost 18 s.
  - Stopband: −8.5 / −15.2 / −14.5 dB raw at d = 5 / 13 / 25, against designs of −9.6 / −19.6 / −29.9 dB.
  - The noise floor is about −15 dB, and d = 25 gives no gain over d = 13.
- The notebook file was closed without the hardware outputs saved. It was re-executed from the saved job (no QPU time) to restore them.
