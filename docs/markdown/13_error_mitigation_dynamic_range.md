# 13 · Buying back dynamic range: error mitigation on the QSP filters
**Goal:** find out how much of the hardware noise floor that limited notebooks 10 and 10A can be removed by error mitigation, and *which* technique removes *which* part.

Plan: the noise sources and their remedies → **DD** as a filter on the noise spectrum → **twirling** as dithering → **ZNE** and its blind spot (coherent errors) → the experiment: two filters, a mitigation "ladder", one Sampler job → FakeFez → hardware → the dB gained at each step.

**Why this matters:** every capstone hit the same wall:
- notebook 10's single-qubit filter saturated at about **−15 dB**, so d = 25 was no better than d = 13;
- notebook 10A's 8-bin spectral filter reached 6.3 dB of suppression instead of 7.7 dB, with a floor of 0.079 where the design has 0;
- notebook 09A's VQE energy was 92 mHa off until layout and mitigation were tuned.

For a radar engineer, this is the receiver's **dynamic range**. This notebook measures how many dB of it mitigation buys back, and at what cost in shots.

**Builds on:** 08 (readout correction, twirling and ZNE on GHZ states, the Estimator's resilience levels) · 09A (qubit choice) · 10 (QSP low-pass filters, the −15 dB floor) · 10A (the 8-bin spectral filter).

**What's new compared with notebook 08:**
- Notebook 08 used the Estimator's built-in mitigation, a black box, on GHZ states.
- Here every technique is **built by hand** on the circuits themselves (folding, twirling, DD sequences) and applied to **filters**, so the result is a frequency response in dB.
- All variants run in **one** Sampler job, so every step of the ladder sees the same chip at the same moment.

**References**
- L. Viola, E. Knill & S. Lloyd, *Dynamical decoupling of open quantum systems*, PRL **82**, 2417 (1999).
- Ł. Cywiński, R. M. Lutchyn, C. P. Nave & S. Das Sarma, *How to enhance dephasing time in superconducting qubits*, PRB **77**, 174509 (2008) (DD filter functions).
- J. J. Wallman & J. Emerson, *Noise tailoring for scalable quantum computation via randomized compiling*, PRA **94**, 052325 (2016) (twirling).
- K. Temme, S. Bravyi & J. M. Gambetta, *Error mitigation for short-depth quantum circuits*, PRL **119**, 180509 (2017) (ZNE).
- T. Giurgica-Tiron, Y. Hindy, R. LaRose, A. Mari & W. J. Zeng, *Digital zero noise extrapolation for quantum error mitigation*, IEEE QCE 2020 (gate folding).

## 1. Noise sources and their remedies, in receiver terms
**Theory: each technique targets one kind of error.**

| error source | how it behaves | receiver analogue | remedy (this notebook) |
|---|---|---|---|
| **readout error** | a fixed confusion matrix at the end | gain/offset error of the ADC | **readout correction:** measure the confusion matrix, invert it (notebook 08) |
| **slow noise on idle qubits** (crosstalk, drifting frequency) | a phase that builds up while a qubit waits | 1/f noise, slow drift | **dynamical decoupling (DD):** X pulses that flip the sign of the drift, so it cancels |
| **coherent gate error** (systematic over-rotation, residual ZZ) | adds in *amplitude*: N gates give N× the angle, N² the error | a spur, deterministic and repeatable | **Pauli twirling:** randomize, so errors add in *power* (N, not N²) |
| **incoherent gate error** (decoherence, random kicks) | adds in power | thermal noise | **zero-noise extrapolation (ZNE):** measure at 1×, 3×, 5× the noise and extrapolate to 0× |

**The ladder.** The experiment applies these one at a time and measures the filter after each step:
- **raw → + readout → + DD → + twirling → + ZNE**, each step keeping the previous ones.
- The gain of each step, in dB, says how much of the floor came from that source.

**Two test filters, chosen for their different weak spots:**

| | circuit | weak spot | ladder steps that apply |
|---|---|---|---|
| **A** | notebook 10's **single-qubit** low-pass at d = 13 and d = 25 (26 and 50 `sx` pulses) | pulse error accumulating with d | readout, ZNE (one qubit has no idle time and no CZ, so DD and twirling don't apply) |
| **B** | notebook 10A's **4-qubit** spectral filter (8 bins, d = 3, about 18 CZ) | CZ error and idle qubits | all five |

**This cell:** rebuilds the two filters exactly as notebooks 10 and 10A designed them (same code, same random seeds), and prints their designed responses at the points we'll measure. Designing d = 25 takes about half a minute.


```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from IPython.display import display
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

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

PASS_EDGE, STOP_EDGE = np.pi / 3, np.pi / 2

def design_lowpass(d, restarts=20, seed=0):
    """Notebook 10's least-squares low-pass design (same seeds, so the same phases)."""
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

def design(d, grid, target, restarts=20, seed=0):
    """Notebook 10A's frequency-sampling design (NaN = don't care)."""
    m = ~np.isnan(target)
    cost = lambda x: np.mean((abs(qsp_response(symmetric(x, d), grid[m]))**2 - target[m])**2)
    n = (d + 2) // 2
    rr = np.random.default_rng(seed)
    starts = [np.r_[np.pi / 4, np.zeros(n - 1)]] + [rr.normal(0, .5, n) for _ in range(restarts)]
    return symmetric(min((minimize(cost, s, method="BFGS") for s in starts), key=lambda o: o.fun).x, d)

theta = Parameter("θ")

def qsp_circuit(phis):
    """Filter A: notebook 10's single-qubit QSP sequence, theta swept as a parameter."""
    qc = QuantumCircuit(1)
    qc.rz(-2 * phis[-1], 0)
    for p in phis[-2::-1]:
        qc.rx(theta, 0)
        qc.rz(-2 * p, 0)
    qc.measure_all()
    return qc

def spectral_filter(phis, n):
    """Filter B: notebook 10A's spectral filter; ancilla = qubit n, eigenphases x * pi / (2^n - 1)."""
    delta = np.pi / (2**n - 1)
    qc = QuantumCircuit(n + 1)
    qc.h(range(n))
    qc.h(n)
    qc.rx(-2 * phis[-1], n)
    for p in phis[-2::-1]:
        for j in range(n):
            qc.cp(delta * 2**j, n, j)
        qc.rx(-2 * p, n)
    qc.h(n)
    qc.measure_all()
    return qc

# Filter A: d = 13 and 25, measured at 9 angles (3 passband, 1 transition, 5 stopband)
DA = (13, 25)
designs = {d: design_lowpass(d) for d in DA}
THETAS = np.linspace(0, np.pi, 9)
PB, SB = THETAS <= PASS_EDGE, THETAS >= STOP_EDGE
ideal_A = {d: abs(qsp_response(ph, THETAS))**2 for d, ph in designs.items()}
for d in DA:
    print(f"A, d = {d}: designed passband mean {ideal_A[d][PB].mean():.4f}, "
          f"stopband mean {ideal_A[d][SB].mean():.4f} ({10 * np.log10(ideal_A[d][SB].mean()):.1f} dB)")

# Filter B: 3 system qubits (8 bins), d = 3
N_B = 3
lam_B = np.arange(2**N_B) * np.pi / (2**N_B - 1)
phis_B = design(3, lam_B, np.array([1, 1, 1, np.nan, 0, 0, 0, 0], float), restarts=30)
gain_B = abs(qsp_response(phis_B, lam_B))**2
supp_B = 10 * np.log10(gain_B[:3].mean() / gain_B[4:].mean())
print(f"B: designed gains {np.round(gain_B, 3)}; passband/stopband suppression {supp_B:.1f} dB")
```

    A, d = 13: designed passband mean 0.9967, stopband mean 0.0194 (-17.1 dB)
    A, d = 25: designed passband mean 0.9996, stopband mean 0.0016 (-27.9 dB)
    B: designed gains [1.    0.95  0.812 0.611 0.389 0.188 0.05  0.   ]; passband/stopband suppression 7.7 dB
    

## 2. Dynamical decoupling: a filter on the noise spectrum

**Theory: why flipping the qubit cancels slow noise.**
- An idle qubit in superposition picks up a phase $\phi = \int_0^T \delta(t)\,dt$ from frequency noise $\delta(t)$ (crosstalk, flux noise, drift).
- An X pulse at $T/2$ (a **spin echo**) flips the sign of the phase accumulated afterwards: $\phi = \int_0^{T/2}\delta\,dt - \int_{T/2}^{T}\delta\,dt$. If $\delta$ hasn't changed, the two halves cancel.
- In general $\phi = \int_0^T y(t)\,\delta(t)\,dt$ with a **switching function** $y(t) = \pm 1$. The variance of the phase is
  $$\langle\phi^2\rangle = \int S_\delta(\omega)\,\lvert Y(\omega)\rvert^2\,\frac{d\omega}{2\pi},$$
  where $S_\delta$ is the noise PSD and $Y$ is the Fourier transform of $y$: the **filter function** (Cywiński et al. 2008).

**The DSP reading:**
- Free evolution ($y = 1$): $\lvert Y\rvert^2$ is a **sinc² low-pass** centred at DC. It collects all the slow noise.
- Echo and CPMG ($y$ switching $n$ times): $Y$ has a **null at DC** and a passband near $n/(2T)$. It's a **band-pass**, exactly a **chopper-stabilized amplifier**, which modulates the signal to dodge 1/f noise.
- So DD removes noise *slower* than the switching rate, and does nothing against white noise, whose PSD is flat.

**This cell:**
- Plots $\lvert Y(f)\rvert^2$ for free evolution, one echo and CPMG-4.
- Simulates 4,000 noise realizations of an Ornstein–Uhlenbeck process (Lorentzian PSD) with a slow and a fast correlation time, and prints the remaining coherence $\langle\cos\phi\rangle$ for each sequence.


```python
T, NT = 1.0, 2000
t = (np.arange(NT) + 0.5) * T / NT

def switching(n_pulses):
    """y(t) = +-1, flipping at the CPMG times T (k - 1/2) / n."""
    if n_pulses == 0:
        return np.ones(NT)
    flips = T * (np.arange(1, n_pulses + 1) - 0.5) / n_pulses
    return (-1.0) ** np.searchsorted(flips, t)

SEQS = {"free (no DD)": 0, "echo (1 X)": 1, "CPMG-4": 4}
f = np.fft.rfftfreq(16 * NT, T / NT)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for name, n in SEQS.items():
    Y = np.fft.rfft(switching(n), 16 * NT) * T / NT
    ax[0].plot(f, 10 * np.log10(abs(Y)**2 + 1e-12), label=name)
ax[0].set_xlim(0, 8); ax[0].set_ylim(-50, 2); ax[0].set_xlabel("noise frequency × T"); ax[0].set_ylabel("|Y(f)|² (dB)")
ax[0].set_title("filter functions: DD turns a low-pass into a band-pass"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

def ou_noise(tau_c, sigma, n_real, rng):
    """Ornstein-Uhlenbeck frequency noise, correlation time tau_c, rms sigma (rad / unit time)."""
    a = np.exp(-(T / NT) / tau_c)
    x = np.empty((n_real, NT)); x[:, 0] = rng.normal(0, sigma, n_real)
    kick = rng.normal(0, sigma * np.sqrt(1 - a**2), (n_real, NT))
    for k in range(1, NT):
        x[:, k] = a * x[:, k - 1] + kick[:, k]
    return x

rng = np.random.default_rng(13)
print(f"{'noise':<34} | " + " | ".join(f"{k:>12}" for k in SEQS))
rows = {}
for label, tau in (("slow (τc = 10 T, 'drift')", 10.0), ("fast (τc = T/200, ~white)", 1 / 200)):
    sigma = 3.0 if tau > 1 else 15.0          # rms chosen so free evolution loses most of its coherence in both cases
    x = ou_noise(tau, sigma, 4000, rng)
    rows[label] = [np.mean(np.cos(x @ switching(n) * T / NT)) for n in SEQS.values()]
    print(f"{label:<34} | " + " | ".join(f"{c:>12.3f}" for c in rows[label]))
ax[1].bar(np.arange(3) - 0.2, rows[list(rows)[0]], 0.4, label=list(rows)[0])
ax[1].bar(np.arange(3) + 0.2, rows[list(rows)[1]], 0.4, label=list(rows)[1])
ax[1].set_xticks(range(3), list(SEQS)); ax[1].set_ylabel("coherence ⟨cos φ⟩"); ax[1].legend(fontsize=8)
ax[1].set_title("DD rescues slow noise, not white noise"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
```

    noise                              | free (no DD) |   echo (1 X) |       CPMG-4
    slow (τc = 10 T, 'drift')          |        0.010 |        0.928 |        0.995
    fast (τc = T/200, ~white)          |        0.334 |        0.314 |        0.335
    


    
![png](13_error_mitigation_dynamic_range_files/13_error_mitigation_dynamic_range_5_1.png)
    


**What to take away:**
- Against slow noise, one echo restores almost all the coherence. Against near-white noise, no sequence helps, and real pulses would even add a little error of their own.
- **Simulator caveat:** FakeFez's noise model is Markovian (white): $T_1$/$T_2$ relaxation plus depolarizing gates. It has **no slow noise and no crosstalk**, so DD *can't* help in the rehearsal. Only hardware can tell whether the idle qubits in filter B suffer from slow noise.

## 3. Pauli twirling: turning a spur into noise

**Theory: coherent errors add in amplitude, twirled errors add in power.**
- Suppose every CZ carries a small unwanted rotation $e^{-i\varepsilon ZZ/2}$, a typical residual coupling. Repeating the gate $N$ times, the angles **add**: total angle $N\varepsilon$, error probability about $(N\varepsilon)^2/4$. That's quadratic in $N$, like a spur adding coherently over $N$ pulses.
- **Twirling** (notebook 08): wrap each CZ in a random Pauli $P$ before and the matching $Q = \mathrm{CZ}\,P\,\mathrm{CZ}^\dagger$ after. The ideal gate is unchanged, but the error is conjugated by $Q$: $e^{\mp i\varepsilon ZZ/2}$ with a **random sign**.
- The angles now perform a random walk: total error about $N\varepsilon^2/4$, linear in $N$. That's **dithering**: the deterministic spur is converted into a raised noise floor, which averages instead of building up.
- Twirling also makes the noise a *Pauli channel*, the well-behaved kind that ZNE extrapolates correctly (next section).

**This cell:** applies $N$ CZ gates with a coherent $ZZ$ error of $\varepsilon = 0.05$ rad to $|{+}{+}\rangle$ (ideal result: $N$ even gives back $|{+}{+}\rangle$). It compares the error without twirling and averaged over 400 random twirls, on a log-log plot. Slope 2 means coherent build-up; slope 1 means incoherent.


```python
I2, X2, Y2, Z2 = np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
PAULI = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}
CZm = np.diag([1, 1, 1, -1]).astype(complex)
EPS_ZZ = 0.05
ERR = np.diag(np.exp(-1j * EPS_ZZ / 2 * np.array([1, -1, -1, 1])))     # exp(-i eps ZZ / 2)
plus2 = np.ones(4) / 2

def noisy_cz(rng=None):
    if rng is None:
        return ERR @ CZm
    a, b = rng.choice(list("IXYZ"), 2)
    P = np.kron(PAULI[a], PAULI[b])
    Q = CZm @ P @ CZm.conj().T                                          # the matching Pauli after the gate
    return Q @ ERR @ CZm @ P

rng = np.random.default_rng(3)
Ns = np.array([2, 4, 8, 16, 32, 64])
err_coh, err_tw = [], []
for N in Ns:
    U = np.eye(4)
    for _ in range(N):
        U = noisy_cz() @ U
    err_coh.append(1 - abs(plus2.conj() @ U @ plus2)**2)
    fids = []
    for _ in range(400):
        U = np.eye(4)
        for _ in range(N):
            U = noisy_cz(rng) @ U
        fids.append(abs(plus2.conj() @ U @ plus2)**2)
    err_tw.append(1 - np.mean(fids))
s_coh, s_tw = np.polyfit(np.log(Ns), np.log(err_coh), 1)[0], np.polyfit(np.log(Ns), np.log(err_tw), 1)[0]
plt.loglog(Ns, err_coh, "o-", label=f"no twirling (slope {s_coh:.2f})")
plt.loglog(Ns, err_tw, "s-", label=f"twirled, 400 instances (slope {s_tw:.2f})")
plt.xlabel("number of CZ gates N"); plt.ylabel("error 1 − F"); plt.grid(alpha=.3, which="both"); plt.legend()
plt.title("coherent errors add in amplitude (N²); twirled errors add in power (N)"); plt.show()
print(f"at N = 64: error {err_coh[-1]:.3f} without twirling, {err_tw[-1]:.3f} with")
```


    
![png](13_error_mitigation_dynamic_range_files/13_error_mitigation_dynamic_range_9_0.png)
    


    at N = 64: error 0.999 without twirling, 0.038 with
    

For a single gate, twirling changes nothing on average: the error *per gate* is the same. Its value shows up in deep circuits, where coherent errors would otherwise pile up. Filter B has 18 CZ, deep enough for this to matter on hardware.

FakeFez's gate errors are already incoherent (depolarizing), so again the simulator can't show the benefit.

## 4. Zero-noise extrapolation by folding, and its blind spot

**Theory: gate folding.**
- Replace each gate $G$ by $G\,(G^\dagger G)^k$. The ideal circuit is unchanged, but each gate is applied $2k+1$ times, so incoherent noise is scaled by $\lambda = 2k + 1$.
- On IBM hardware, $\mathrm{CZ}^\dagger = \mathrm{CZ}$ and $X^\dagger = X$. For $\sqrt X$ we use $\sqrt X^\dagger = R_Z(\pi)\,\sqrt X\,R_Z(\pi)$, since $Z$ conjugation flips the rotation direction. The $R_Z$ are virtual, so they cost nothing.
- Measure at $\lambda = 1, 3, 5$ and fit back to $\lambda = 0$:
  - **linear** least squares: weights $(1.083, 0.333, -0.417)$, standard error × 1.21;
  - **Richardson** (an exact quadratic through 3 points): weights $(1.875, -1.25, 0.375)$, standard error × 2.28.

  Less bias costs more variance, the usual trade-off.
- **The Y-factor analogy:** a noise-figure meter measures output power at two known source noise temperatures and extrapolates the straight line to zero. ZNE does the same with known noise multipliers.

**The blind spot.** Folding scales only errors that **don't cancel** in $G^\dagger G$.
- A coherent over-rotation of $\sqrt X$ by $\varepsilon$ gives $R_X(\pi/2+\varepsilon)$. Its folded inverse is $R_Z(\pi) R_X(\pi/2+\varepsilon) R_Z(\pi) = R_X(-\pi/2-\varepsilon)$: the error **cancels exactly**.
- So the folded circuit has the *same* coherent error as the original, the measured value doesn't change with $\lambda$, and ZNE extrapolates a flat line. It **doesn't remove** the error.
- That's why twirling and ZNE are used together. Filter A is a single qubit without twirling, so on hardware the slope with $\lambda$ will tell us what kind of error sets its floor:
  - a slope means incoherent error, which ZNE can remove;
  - flat means coherent error, which only better calibration or twirling can remove.

**This cell:** simulates filter A (d = 13) exactly with a $2\times2$ density matrix, under two error models of similar raw size: (a) 0.25 % depolarizing per `sx`; (b) a coherent 0.06 rad over-rotation of every `sx`. It prints the stopband mean at $\lambda = 1, 3, 5$ and after ZNE.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

LAMS = (1, 3, 5)
W_LIN = np.array([13, 4, -5]) / 12          # linear least-squares fit through lambda = 1, 3, 5, evaluated at 0
W_RICH = np.array([15, -10, 3]) / 8         # exact quadratic through the 3 points, evaluated at 0

def fold(circ, lam):
    """Gate folding: every cz / x / sx is applied lam = 2k+1 times in total; rz (virtual) is left alone."""
    k = (lam - 1) // 2
    out = circ.copy_empty_like()
    for inst in circ.data:
        out.append(inst)
        name, q = inst.operation.name, inst.qubits
        if name in ("cz", "x"):                       # self-inverse: G G G
            for _ in range(2 * k):
                out.append(inst)
        elif name == "sx":                            # sx^dagger = rz(pi) sx rz(pi)
            for _ in range(k):
                out.rz(np.pi, q[0]); out.append(inst); out.rz(np.pi, q[0]); out.append(inst)
    return out

pm_basis = generate_preset_pass_manager(optimization_level=3, basis_gates=["rz", "sx", "x"])
A13_basis = pm_basis.run(qsp_circuit(designs[13]))
RX = lambda a: np.array([[np.cos(a / 2), -1j * np.sin(a / 2)], [-1j * np.sin(a / 2), np.cos(a / 2)]])
RZ = lambda a: np.diag([np.exp(-1j * a / 2), np.exp(1j * a / 2)])

def p0_exact(circ, th, p_dep=0.0, eps=0.0):
    """Exact P(0) of a 1-qubit rz/sx/x circuit with per-pulse depolarizing p_dep or over-rotation eps."""
    rho = np.diag([1.0, 0.0]).astype(complex)
    for inst in circ.assign_parameters({theta: th}).data:
        name = inst.operation.name
        if name == "rz":
            U = RZ(float(inst.operation.params[0]))
        elif name in ("sx", "x"):
            U = RX((np.pi / 2 if name == "sx" else np.pi) * (1 + eps / (np.pi / 2)))
        else:
            continue
        rho = U @ rho @ U.conj().T
        if name in ("sx", "x") and p_dep:
            rho = (1 - p_dep) * rho + p_dep * np.trace(rho) * np.eye(2) / 2
    return rho[0, 0].real

print(f"{'error model':<31} | stopband mean at λ = 1 / 3 / 5     | linear ZNE | Richardson | design")
for label, kw in (("depolarizing 0.25 % per sx", dict(p_dep=0.0025)), ("coherent over-rotation 0.06 rad", dict(eps=0.06))):
    sb = np.array([np.mean([p0_exact(fold(A13_basis, lam), th, **kw) for th in THETAS[SB]]) for lam in LAMS])
    dB = lambda v: f"{10 * np.log10(max(v, 1e-5)):6.1f} dB"
    print(f"{label:<31} | {' / '.join(dB(v) for v in sb)} | {dB(W_LIN @ sb)} | {dB(W_RICH @ sb)} | {dB(ideal_A[13][SB].mean())}")
```

    error model                     | stopband mean at λ = 1 / 3 / 5     | linear ZNE | Richardson | design
    depolarizing 0.25 % per sx      |  -13.0 dB /   -9.8 dB /   -8.2 dB |  -16.0 dB |  -17.0 dB |  -17.1 dB
    coherent over-rotation 0.06 rad |  -14.3 dB /  -14.3 dB /  -14.3 dB |  -14.3 dB |  -14.3 dB |  -17.1 dB
    

The depolarizing floor climbs with $\lambda$, and the extrapolation brings it back near the design. The coherent floor is **identical at every λ**, so ZNE returns it unchanged. On hardware we'll see which behaviour filter A shows.

## 5. The experiment: one Sampler job, every variant

**Theory: the circuit transformations, all applied to the compiled (ISA) circuits.**
1. **`fold(circ, λ)`:** section 4.
2. **`twirl(circ, rng)`:** each CZ gets a random Pauli pair before it and the matching pair after it. $X$ is a pulse; $Z = R_Z(\pi)$ is virtual; $Y \propto X\,R_Z(\pi)$.
3. **`add_dd(circ, target)`:** schedules the circuit with the chip's gate durations (ALAP), then fills every idle window with an X–X pair, a CPMG-2 sequence. This is Qiskit's `PadDynamicalDecoupling`, the same pass IBM's runtime uses.

Every transformation must leave the ideal operator unchanged. The cell checks that on a small test circuit.

**Why build them by hand instead of switching on the runtime's options:**
- Every variant fits in **one job**, so all ladder steps see the same calibration and the same drift. A fair comparison, like interleaving measurements.
- Each technique stays visible and can be toggled in post-processing.
- The runtime's own DD and twirling are explicitly switched **off** for this job, so nothing is applied twice.

**This cell:** defines the three transformations and checks them with `Operator.equiv` (equal up to a global phase).


```python
from qiskit.circuit.library import XGate
from qiskit.quantum_info import Operator, Pauli
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling

CZ_CIRC = QuantumCircuit(2); CZ_CIRC.cz(0, 1)

def _pauli_gates(qc, label, q):
    if label == "X":
        qc.x(q)
    elif label == "Z":
        qc.rz(np.pi, q)
    elif label == "Y":
        qc.rz(np.pi, q); qc.x(q)                      # X Z = -i Y: Y up to a global phase

def twirl(circ, rng):
    """Random Pauli pair P before each CZ, Q = CZ P CZ^dagger after it (signs are a global phase)."""
    out = circ.copy_empty_like()
    for inst in circ.data:
        if inst.operation.name != "cz":
            out.append(inst)
            continue
        a, b = inst.qubits
        P = "".join(rng.choice(list("IXYZ"), 2))     # Qiskit label order: P[0] on b, P[1] on a
        Q = Pauli(P).evolve(CZ_CIRC, frame="s").to_label().lstrip("-i")
        _pauli_gates(out, P[1], a); _pauli_gates(out, P[0], b)
        out.append(inst)
        _pauli_gates(out, Q[1], a); _pauli_gates(out, Q[0], b)
    return out

def add_dd(circ, target):
    """X-X dynamical decoupling in every idle window, using the backend's gate durations."""
    return PassManager([ALAPScheduleAnalysis(target=target),
                        PadDynamicalDecoupling(target=target, dd_sequence=[XGate(), XGate()])]).run(circ)

test = QuantumCircuit(2); test.h(0); test.cz(0, 1); test.sx(1); test.cz(0, 1); test.x(0); test.rz(0.3, 1)
test = generate_preset_pass_manager(optimization_level=0, basis_gates=["cz", "sx", "x", "rz"]).run(test)
rng = np.random.default_rng(1)
checks = {"twirl": twirl(test, rng), "fold λ=3": fold(test, 3), "fold λ=5 of a twirl": fold(twirl(test, rng), 5)}
for name, c in checks.items():
    print(f"{name:<20}: same operator as the original? {Operator(c).equiv(Operator(test))}")
```

    twirl               : same operator as the original? True
    fold λ=3            : same operator as the original? True
    fold λ=5 of a twirl : same operator as the original? True
    

**Theory: the job layout and its cost.**
All PUBs use 1,000 shots (IBM's Sampler needs the same count in every PUB). Repeated PUBs are merged.

| block | PUBs | executions | purpose |
|---|---|---|---|
| A: 2 designs × λ = 1, 3, 5 | 6 (each swept over 9 angles) | 54 | raw, readout, ZNE for filter A |
| B plain | 4 repeats | 4 | raw / readout steps |
| B + DD | 4 repeats | 4 | DD step |
| B + DD + twirl, λ = 1, 3, 5 | 8 random twirls each | 24 | twirl step (λ = 1) and ZNE |
| readout calibration (all 0, all 1) | 4 repeats each | 8 | confusion matrices for the 5 qubits used |

That's 94,000 shots, about 30 s by the usual cost model.

**Qubit choice:**
- Filter B uses the transpiler's layout, as in notebook 10A.
- Filter A runs on the best remaining qubit, scored by readout plus `sx` error (notebook 10's rule, from 09A), so A and B share one calibration block.

**This cell:** defines `build_job(backend)`, which returns the PUBs and an index map. It's the same code for FakeFez and hardware, with seeded twirls, so a later re-run rebuilds identical circuits.


```python
SHOTS, REP, N_TWIRL = 1000, 4, 8

def build_job(backend, verbose=True):
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=7)
    isa_B = pm.run(spectral_filter(phis_B, N_B))
    lay_B = isa_B.layout.final_index_layout()
    props, tgt = backend.properties(), backend.target
    def score(q):
        sx = tgt["sx"].get((q,))
        return props.readout_error(q) + (sx.error if sx is not None and sx.error is not None else 1)
    q_A = min((q for q in range(backend.num_qubits) if q not in lay_B), key=score)
    pm_A = generate_preset_pass_manager(optimization_level=3, backend=backend, initial_layout=[q_A], seed_transpiler=7)
    isa_A = {d: pm_A.run(qsp_circuit(ph)) for d, ph in designs.items()}
    rng = np.random.default_rng(2026)
    tw_B = {lam: [add_dd(fold(twirl(isa_B, rng), lam), tgt) for _ in range(N_TWIRL)] for lam in LAMS}
    pm_cal = generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=[q_A] + list(lay_B))
    c0 = QuantumCircuit(5); c0.measure_all()
    c1 = QuantumCircuit(5); c1.x(range(5)); c1.measure_all()
    cal = [pm_cal.run(c0), pm_cal.run(c1)]
    assert cal[1].layout.final_index_layout() == [q_A] + list(lay_B)

    pubs, idx = [], {}
    def add(key, items):
        idx[key] = slice(len(pubs), len(pubs) + len(items)); pubs.extend(items)
    for d in DA:
        for lam in LAMS:
            add(("A", d, lam), [(fold(isa_A[d], lam), THETAS[:, None])])
    add(("B", "plain"), [(isa_B,)] * REP)
    add(("B", "dd"), [(add_dd(isa_B, tgt),)] * REP)
    for lam in LAMS:
        add(("B", "tw", lam), [(c,) for c in tw_B[lam]])
    add("cal0", [(cal[0],)] * REP)
    add("cal1", [(cal[1],)] * REP)
    if verbose:
        ops = lambda c: {k: c.count_ops().get(k, 0) for k in ("sx", "x", "cz", "delay")}
        print(f"{backend.name}: filter A on q{q_A}, filter B on qubits {lay_B} (ancilla last)")
        print(f"  A d=13: {ops(isa_A[13])} | A d=25: {ops(isa_A[25])}")
        print(f"  B plain: {ops(isa_B)} | B + DD: {ops(pubs[idx[('B', 'dd')]][0][0])}")
        print(f"  B + DD + twirl at λ = 5: {ops(tw_B[5][0])}")
        n_exec = sum(len(THETAS) if len(p) > 1 else 1 for p in pubs)
        print(f"  {len(pubs)} PUBs, {n_exec} circuit executions × {SHOTS} shots = {n_exec * SHOTS:,} shots")
    return pubs, idx
```

**Theory: from counts to the ladder, with error bars.**
- **Readout calibration:** from the all-0 and all-1 circuits, each qubit's $e_0 = P(1|0)$ and $e_1 = P(0|1)$. Each qubit's confusion matrix is $\begin{pmatrix}1-e_0 & e_1\\ e_0 & 1-e_1\end{pmatrix}$ (columns = true state). For filter B's 4 qubits, the full matrix is their Kronecker product (assuming uncorrelated readout), inverted once.
- **Statistics:** every step is *linear* in the measured probabilities (matrix inversion, averaging, extrapolation weights). So the shot-noise covariance $(\mathrm{diag}\,p - pp^T)/N$ propagates exactly, and every number comes with a ± standard error.
- **Metrics:**
  - A: stopband mean (5 angles) and passband mean (3 angles), compared with the design.
  - B: per-bin gains, passband/stopband **suppression in dB** (designed 7.7 dB), the **floor** in bin 7 (designed 0), and the RMS error over the 8 bins.
- A ZNE value can come out slightly *negative* in a deep stopband. That's shot noise after extrapolation, and it's shown as "≤ 0".

**This cell:** defines the analysis: `ladder(result, title)` prints both ladders, plots them, and returns the numbers.


```python
def merged(results):
    tot = {}
    for r in results:
        for k, v in r.data.meas.get_counts().items():
            tot[k] = tot.get(k, 0) + v
    return tot

def readout_cal(res, idx):
    c0, c1 = merged(res[idx["cal0"]]), merged(res[idx["cal1"]])
    n0, n1 = sum(c0.values()), sum(c1.values())
    e0 = np.array([sum(v for k, v in c0.items() if k[-1 - j] == "1") / n0 for j in range(5)])
    e1 = np.array([sum(v for k, v in c1.items() if k[-1 - j] == "0") / n1 for j in range(5)])
    return e0, e1                                     # index 0 = filter A's qubit, 1..4 = filter B's qubits

def est_A(res, idx, d, lam, cal=None):
    r = res[idx[("A", d, lam)]][0].data.meas
    p = np.array([r[j].get_counts().get("0", 0) / r.num_shots for j in range(len(THETAS))])
    var = p * (1 - p) / r.num_shots
    if cal is not None:
        g = 1 - cal[0][0] - cal[1][0]
        p, var = (p - cal[1][0]) / g, var / g**2
    return p, var

def est_B(res, idx, key, cal=None):
    cnt = merged(res[idx[key]]); n = sum(cnt.values())
    p = np.array([cnt.get(format(i, "04b"), 0) for i in range(16)]) / n
    cov = (np.diag(p) - np.outer(p, p)) / n
    if cal is not None:
        mats = [np.array([[1 - cal[0][j], cal[1][j]], [cal[0][j], 1 - cal[1][j]]]) for j in (4, 3, 2, 1)]
        Minv = np.linalg.inv(mats[0])
        for m in mats[1:]:
            Minv = np.kron(Minv, np.linalg.inv(m))    # ancilla (logical 3) is the leftmost bit
        p, cov = Minv @ p, Minv @ cov @ Minv.T
    return 2**N_B * p[:8], 4**N_B * cov[:8, :8]        # gain of bin x = 8 P(ancilla = 0, x)

def zne(estimates, w):
    """Linear combination of independent estimates (value, variance-or-covariance) with weights w."""
    return sum(wi * e[0] for wi, e in zip(w, estimates)), sum(wi**2 * e[1] for wi, e in zip(w, estimates))

def mean_se(v, var, mask):
    m = mask.sum()
    s = var[np.ix_(mask, mask)].sum() if var.ndim == 2 else var[mask].sum()
    return v[mask].mean(), np.sqrt(s) / m

def fmt(m, se):
    db = f"{10 * np.log10(m):6.1f} dB" if m > 0 else "   ≤ 0   "
    return f"{m:.4f} ± {se:.4f} ({db})"

def ladder(res, idx, title):
    cal = readout_cal(res, idx)
    print(f"{title}\nreadout calibration, P(1|0) / P(0|1) per qubit (A, then B's system qubits and ancilla): "
          + ", ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(*cal)))
    out = {"A": {}, "B": {}}
    # ---- filter A
    print(f"\nFILTER A (1 qubit): stopband mean, with standard error")
    print(f"{'step':<26} | {'d = 13':^32} | {'d = 25':^32} | shots per angle")
    stepsA = {}
    for d in DA:
        raw = est_A(res, idx, d, 1)
        cor = [est_A(res, idx, d, lam, cal) for lam in LAMS]
        stepsA[d] = {"raw": raw, "+ readout": cor[0], "+ ZNE (linear)": zne(cor, W_LIN),
                     "  (Richardson instead)": zne(cor, W_RICH), "_lam": cor}
    shots = {"raw": "1,000", "+ readout": "1,000 + cal", "+ ZNE (linear)": "3,000 + cal", "  (Richardson instead)": "3,000 + cal"}
    for step in ("raw", "+ readout", "+ ZNE (linear)", "  (Richardson instead)"):
        cells = [fmt(*mean_se(*stepsA[d][step], SB)) for d in DA]
        print(f"{step:<26} | {cells[0]:^32} | {cells[1]:^32} | {shots[step]}")
    print(f"{'design':<26} | " + " | ".join(f"{fmt(ideal_A[d][SB].mean(), 0):^32}" for d in DA))
    for d in DA:
        lam_sb = [mean_se(*e, SB)[0] for e in stepsA[d]["_lam"]]
        print(f"  d = {d}: readout-corrected stopband at λ = 1/3/5: " + " / ".join(f"{v:.4f}" for v in lam_sb)
              + f" -> slope {np.polyfit(LAMS, lam_sb, 1)[0]:+.4f} per unit λ;"
              + f" passband mean raw {stepsA[d]['raw'][0][PB].mean():.3f}, after ZNE {stepsA[d]['+ ZNE (linear)'][0][PB].mean():.3f}"
              + f" (design {ideal_A[d][PB].mean():.3f})")
    out["A"] = stepsA
    # ---- filter B
    stepsB = {"raw": est_B(res, idx, ("B", "plain")),
              "+ readout": est_B(res, idx, ("B", "plain"), cal),
              "+ DD": est_B(res, idx, ("B", "dd"), cal),
              "+ twirling": est_B(res, idx, ("B", "tw", 1), cal)}
    twl = [est_B(res, idx, ("B", "tw", lam), cal) for lam in LAMS]
    stepsB["+ ZNE (linear)"] = zne(twl, W_LIN)
    stepsB["  (Richardson instead)"] = zne(twl, W_RICH)
    shotsB = {"raw": "4,000", "+ readout": "4,000 + cal", "+ DD": "4,000 + cal", "+ twirling": "8,000 + cal",
              "+ ZNE (linear)": "24,000 + cal", "  (Richardson instead)": "24,000 + cal"}
    pbm, sbm = np.arange(8) < 3, np.arange(8) >= 4
    print(f"\nFILTER B (4 qubits, 8 bins): designed suppression {supp_B:.1f} dB, bin-7 floor 0")
    print(f"{'step':<24} | {'suppression':>15} | {'bin-7 floor':>16} | {'RMS error':>9} | shots")
    for step, (g, cov) in stepsB.items():
        (pb, pse), (sb, sse) = mean_se(g, cov, pbm), mean_se(g, cov, sbm)
        sup = 10 * np.log10(pb / sb) if sb > 0 else np.inf
        sup_se = 10 / np.log(10) * np.hypot(pse / pb, sse / max(sb, 1e-9))
        print(f"{step:<24} | {sup:6.1f} ± {sup_se:4.1f} dB | {g[7]:+.3f} ± {np.sqrt(cov[7, 7]):.3f} | "
              f"{np.sqrt(np.mean((g - gain_B)**2)):9.3f} | {shotsB[step]}")
        out["B"][step] = (g, cov)
    print(f"{'design':<24} | {supp_B:6.1f}         dB | {gain_B[7]:+.3f}          | {0:9.3f} |")
    # ---- plots
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    th_fine = np.linspace(0, np.pi, 400)
    dbc = lambda x: 10 * np.log10(np.maximum(x, 1e-3))
    for a, d in zip(ax[:2], DA):
        a.plot(th_fine, dbc(abs(qsp_response(designs[d], th_fine))**2), "k-", lw=1, label="design")
        for (step, mk) in (("raw", "o"), ("+ readout", "x"), ("+ ZNE (linear)", "s")):
            a.plot(THETAS, dbc(stepsA[d][step][0]), mk, ms=5, label=step)
        a.axvspan(PASS_EDGE, STOP_EDGE, color="grey", alpha=.15)
        a.set_ylim(-32, 2); a.set_xlabel("θ"); a.set_ylabel("P(0) in dB"); a.grid(alpha=.3)
        a.set_title(f"A: d = {d} (−30 dB = clipped / ≤ 0)"); a.legend(fontsize=7)
    w = 0.16
    ax[2].bar(np.arange(8) - 2 * w, gain_B, w, color="k", alpha=.3, label="design")
    for k, step in enumerate(("raw", "+ readout", "+ twirling", "+ ZNE (linear)")):
        g, cov = stepsB[step]
        ax[2].bar(np.arange(8) + (k - 1) * w, g, w, yerr=np.sqrt(np.diag(cov)), capsize=1.5, label=step)
    ax[2].set_xticks(range(8)); ax[2].set_xlabel("bin x (eigenphase x·π/7)"); ax[2].set_ylabel("gain")
    ax[2].set_title("B: 8-bin spectral filter"); ax[2].legend(fontsize=7); ax[2].grid(alpha=.3)
    fig.suptitle(title); plt.tight_layout(); plt.show()
    return out
```

## 6. FakeFez rehearsal

**What to expect:** FakeFez models readout error, depolarizing gates and $T_1$/$T_2$ relaxation, all incoherent. So:
- readout correction and ZNE should help;
- DD and twirling should do little or nothing (sections 2 and 3);
- ZNE on filter A should work, because its simulated errors are depolarizing.

**This cell:** builds the job for FakeFez and runs it on the local simulator. It takes about 5 minutes: the DD versions contain hundreds of `delay` instructions, which the simulator models as relaxation.


```python
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
pubs_fake, idx_fake = build_job(fake)
fake_res = Sampler(mode=fake).run(pubs_fake, shots=SHOTS).result()
fake_out = ladder(fake_res, idx_fake, "FakeFez rehearsal")
```

    fake_fez: filter A on q4, filter B on qubits [117, 124, 126, 125] (ancilla last)
      A d=13: {'sx': 26, 'x': 0, 'cz': 0, 'delay': 0} | A d=25: {'sx': 50, 'x': 0, 'cz': 0, 'delay': 0}
      B plain: {'sx': 35, 'x': 5, 'cz': 18, 'delay': 0} | B + DD: {'sx': 35, 'x': 21, 'cz': 18, 'delay': 187}
      B + DD + twirl at λ = 5: {'sx': 175, 'x': 285, 'cz': 90, 'delay': 199}
      46 PUBs, 94 circuit executions × 1000 shots = 94,000 shots
    FakeFez rehearsal
    readout calibration, P(1|0) / P(0|1) per qubit (A, then B's system qubits and ancilla): 0.000/0.001, 0.011/0.009, 0.003/0.006, 0.005/0.003, 0.009/0.011
    
    FILTER A (1 qubit): stopband mean, with standard error
    step                       |              d = 13              |              d = 25              | shots per angle
    raw                        |   0.0258 ± 0.0022 ( -15.9 dB)    |   0.0138 ± 0.0016 ( -18.6 dB)    | 1,000
    + readout                  |   0.0246 ± 0.0022 ( -16.1 dB)    |   0.0126 ± 0.0017 ( -19.0 dB)    | 1,000 + cal
    + ZNE (linear)             |   0.0212 ± 0.0028 ( -16.7 dB)    |   0.0034 ± 0.0024 ( -24.7 dB)    | 3,000 + cal
      (Richardson instead)     |   0.0177 ± 0.0054 ( -17.5 dB)    |   0.0022 ± 0.0046 ( -26.7 dB)    | 3,000 + cal
    design                     |   0.0194 ± 0.0000 ( -17.1 dB)    |   0.0016 ± 0.0000 ( -27.9 dB)   
      d = 13: readout-corrected stopband at λ = 1/3/5: 0.0246 / 0.0350 / 0.0410 -> slope +0.0041 per unit λ; passband mean raw 0.990, after ZNE 0.993 (design 0.997)
      d = 25: readout-corrected stopband at λ = 1/3/5: 0.0126 / 0.0322 / 0.0502 -> slope +0.0094 per unit λ; passband mean raw 0.989, after ZNE 0.996 (design 1.000)
    
    FILTER B (4 qubits, 8 bins): designed suppression 7.7 dB, bin-7 floor 0
    step                     |     suppression |      bin-7 floor | RMS error | shots
    raw                      |    6.6 ±  0.2 dB | +0.058 ± 0.011 |     0.043 | 4,000
    + readout                |    6.9 ±  0.2 dB | +0.044 ± 0.011 |     0.033 | 4,000 + cal
    + DD                     |    6.9 ±  0.3 dB | +0.048 ± 0.011 |     0.051 | 4,000 + cal
    + twirling               |    6.4 ±  0.2 dB | +0.061 ± 0.009 |     0.044 | 8,000 + cal
    + ZNE (linear)           |    7.2 ±  0.2 dB | +0.024 ± 0.012 |     0.024 | 24,000 + cal
      (Richardson instead)   |    7.3 ±  0.5 dB | +0.026 ± 0.023 |     0.029 | 24,000 + cal
    design                   |    7.7         dB | +0.000          |     0.000 |
    


    
![png](13_error_mitigation_dynamic_range_files/13_error_mitigation_dynamic_range_24_1.png)
    


## 7. Hardware run (one Sampler job)

**This cell:** connects (free) and picks a backend:
- if the job `13-mitigation` is already saved, the backend it ran on, so the rebuilt circuits match the job;
- otherwise the least-busy one.

It then builds the job for that chip, which also checks that DD scheduling works with the real gate durations, and shows the budget and cost estimate. Nothing is sent.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, print_job_cost, _load_jobs

LABEL = "13-mitigation"
service = QiskitRuntimeService()
saved = _load_jobs().get(LABEL)
hw = service.backend(saved["backend"]) if saved else service.least_busy(operational=True, simulator=False)
pubs_hw, idx_hw = build_job(hw)
show_usage(service)
estimate_cost(n_circuits=sum(len(THETAS) if len(p) > 1 else 1 for p in pubs_hw), shots_per_circuit=SHOTS);
```

    ibm_marrakesh: filter A on q5, filter B on qubits [6, 17, 8, 7] (ancilla last)
      A d=13: {'sx': 26, 'x': 0, 'cz': 0, 'delay': 0} | A d=25: {'sx': 50, 'x': 0, 'cz': 0, 'delay': 0}
      B plain: {'sx': 37, 'x': 3, 'cz': 18, 'delay': 0} | B + DD: {'sx': 37, 'x': 19, 'cz': 18, 'delay': 188}
      B + DD + twirl at λ = 5: {'sx': 185, 'x': 275, 'cz': 90, 'delay': 200}
      46 PUBs, 94 circuit executions × 1000 shots = 94,000 shots
    QPU time used in the last 28 days: 200 s of 600 s (400 s left)
    Window: 2026-11-16 -> now (rolling; a job's time frees up 28 days after it ran)
    94 circuits x 1000 shots = 94,000 shots -> roughly 30 s of QPU time
    

**This cell:** reloads or submits job `13-mitigation`. Set `RUN_ON_HARDWARE = True` once, then save the notebook. The runtime's own DD and twirling are switched off, so only the hand-built versions are applied. It then prints both ladders and records the cost.


```python
RUN_ON_HARDWARE = True   # set True to submit once (the saved label reloads either way)

OFF = {"dynamical_decoupling": {"enable": False}, "twirling": {"enable_gates": False, "enable_measure": False}}
job, backend_name = run_sampler_cached(service, LABEL, pubs_hw, run=RUN_ON_HARDWARE, shots=SHOTS,
                                       max_seconds=60, backend=hw, transpile=False, options=OFF)
if job is not None:
    hw_out = ladder(job.result(), idx_hw, f"Hardware: {backend_name}")
    print_job_cost(job)
```

    QPU time used in the last 28 days: 200 s of 600 s (400 s left)
    Window: 2026-11-16 -> now (rolling; a job's time frees up 28 days after it ran)
    Using ibm_marrakesh
    Submitted dcfk6otorb1c738vb37g; saved as '13-mitigation', so re-running will not resubmit.
    Hardware: ibm_marrakesh
    readout calibration, P(1|0) / P(0|1) per qubit (A, then B's system qubits and ancilla): 0.004/0.005, 0.001/0.006, 0.008/0.011, 0.002/0.022, 0.024/0.035
    
    FILTER A (1 qubit): stopband mean, with standard error
    step                       |              d = 13              |              d = 25              | shots per angle
    raw                        |   0.0438 ± 0.0029 ( -13.6 dB)    |   0.0494 ± 0.0031 ( -13.1 dB)    | 1,000
    + readout                  |   0.0386 ± 0.0029 ( -14.1 dB)    |   0.0443 ± 0.0031 ( -13.5 dB)    | 1,000 + cal
    + ZNE (linear)             |   0.0317 ± 0.0036 ( -15.0 dB)    |   0.0319 ± 0.0038 ( -15.0 dB)    | 3,000 + cal
      (Richardson instead)     |   0.0407 ± 0.0068 ( -13.9 dB)    |   0.0591 ± 0.0070 ( -12.3 dB)    | 3,000 + cal
    design                     |   0.0194 ± 0.0000 ( -17.1 dB)    |   0.0016 ± 0.0000 ( -27.9 dB)   
      d = 13: readout-corrected stopband at λ = 1/3/5: 0.0386 / 0.0431 / 0.0588 -> slope +0.0050 per unit λ; passband mean raw 0.984, after ZNE 0.992 (design 0.997)
      d = 25: readout-corrected stopband at λ = 1/3/5: 0.0443 / 0.0405 / 0.0709 -> slope +0.0067 per unit λ; passband mean raw 0.976, after ZNE 0.989 (design 1.000)
    
    FILTER B (4 qubits, 8 bins): designed suppression 7.7 dB, bin-7 floor 0
    step                     |     suppression |      bin-7 floor | RMS error | shots
    raw                      |    5.7 ±  0.2 dB | +0.082 ± 0.013 |     0.079 | 4,000
    + readout                |    6.1 ±  0.2 dB | +0.046 ± 0.014 |     0.068 | 4,000 + cal
    + DD                     |    7.9 ±  0.3 dB | +0.013 ± 0.010 |     0.085 | 4,000 + cal
    + twirling               |    7.5 ±  0.2 dB | +0.038 ± 0.009 |     0.048 | 8,000 + cal
    + ZNE (linear)           |    8.6 ±  0.3 dB | +0.005 ± 0.012 |     0.052 | 24,000 + cal
      (Richardson instead)   |    7.3 ±  0.5 dB | +0.027 ± 0.023 |     0.079 | 24,000 + cal
    design                   |    7.7         dB | +0.000          |     0.000 |
    


    
![png](13_error_mitigation_dynamic_range_files/13_error_mitigation_dynamic_range_29_1.png)
    


    QPU time charged for this job: 28 s
    Session-log line: hardware `13-mitigation` on ibm_marrakesh (job `dcfk6otorb1c738vb37g`, ran 2026-12-14 01:16 UTC), cost 28 s.
    

## Conclusions (hardware: ibm_marrakesh, 2026-12-14 01:16 UTC, job `13-mitigation`, 28 s)
**Filter A (one qubit, q5): stopband mean**

| step | d = 13 | d = 25 |
|---|---|---|
| raw | 0.044 (−13.6 dB) | 0.049 (−13.1 dB) |
| + readout | 0.039 (−14.1 dB) | 0.044 (−13.5 dB) |
| + ZNE (linear) | 0.032 ± 0.004 (−15.0 dB) | 0.032 ± 0.004 (−15.0 dB) |
| design | 0.019 (−17.1 dB) | 0.002 (−27.9 dB) |

1. **Mitigation buys about 1.5 dB on filter A, and d = 25 still isn't better than d = 13.**
   - The floor *does* rise with the noise multiplier λ: +0.005 and +0.007 per unit λ for d = 13 and 25. So part of it is incoherent, and ZNE removes that part.
   - But that's only about a third of the excess over the design (0.007 of 0.019 for d = 13; 0.012 of 0.043 for d = 25).
   - The remaining floor of about 0.03 doesn't scale with folding. Section 4 showed that this is the signature of a **coherent (calibration) error**, which `sx` folding cancels and can't amplify.
   - Notebook 10's design rule stands: use the lowest d that meets the spec. To go lower, the next step is fixing the coherent part: single-qubit twirling plus ZNE (exercise 3), or BB1-style composite pulses (notebook 10A), which cancel exactly this kind of error.
   - Readout correction gave 0.4–0.5 dB, as in notebook 10.
   - This chip and qubit started 1.6 dB worse than notebook 10's ibm_fez q147 (−13.6 vs −15.2 dB raw at d = 13). Floors are qubit-specific.

**Filter B (4 qubits, 6/17/8/7; 18 CZ): 8-bin spectral filter**

| step | gains, bins 0–7 | suppression | bin-7 floor | RMS error |
|---|---|---|---|---|
| raw | 0.86 0.94 0.72 0.64 0.43 0.26 0.14 0.08 | 5.7 ± 0.2 dB | 0.082 ± 0.013 | 0.079 |
| + readout | 0.87 0.96 0.73 0.65 0.43 0.24 0.11 0.05 | 6.1 ± 0.2 dB | 0.046 ± 0.014 | 0.068 |
| + DD | 1.05 1.14 0.69 0.68 0.35 0.20 0.06 0.01 | 7.9 ± 0.3 dB | 0.013 ± 0.010 | 0.085 |
| + twirling | 0.97 1.01 0.71 0.60 0.34 0.21 0.06 0.04 | 7.5 ± 0.2 dB | 0.038 ± 0.009 | 0.048 |
| + ZNE (linear) | 1.02 1.00 0.72 0.58 0.30 0.16 0.04 0.01 | 8.6 ± 0.3 dB | 0.005 ± 0.012 | 0.052 |
| design | 1.00 0.95 0.81 0.61 0.39 0.19 0.05 0.00 | 7.7 dB | 0 | 0 |

2. **On filter B, the full ladder removes the noise floor.**
   - The bin-7 floor fell from 0.082 to 0.005 ± 0.012, consistent with the design's 0. That's at least 4.5 dB lower at 2σ.
   - The raw-to-ZNE RMS error fell from 0.079 to 0.052.
   - Suppression went from 5.7 dB to 8.6 dB, which **overshoots** the design (7.7 dB) by 0.9 ± 0.3 dB. The extrapolation pushed the stopband bins 4–5 slightly below their designed values. Linear ZNE is biased when the noise isn't exactly linear in λ.
   - Richardson extrapolation was worse here: 2× the error bars, and a larger RMS error of 0.079.
3. **DD helped on hardware, where FakeFez said it couldn't.** It gave the largest single gain, +1.8 dB of suppression, and took the floor from 0.046 to 0.013.
   - That's direct evidence of **slow noise on idle qubits**, most likely ZZ crosstalk from neighbours, which the simulator doesn't model (section 2).
   - It wasn't a clean improvement, though. The passband bins 0–1 overshot to 1.05 and 1.14, about 4σ above design, and the RMS error got *worse*. DD changed the error rather than only removing it.
4. **Twirling traded suppression for accuracy.** Suppression dipped from 7.9 to 7.5 dB, but the RMS error dropped from 0.085 to 0.048, the best shape of any step. Dithering turned the structured error into a smaller, unstructured one, and it's the step that makes the following ZNE trustworthy.
5. **The price:**
   - Filter B's full ladder used 24,000 shots (6× the raw 4,000) plus a shared readout calibration.
   - ZNE also roughly doubles the deepest circuit's error budget, and its error bars are about 1.2× (linear) or 2.3× (Richardson) the raw ones.
   - The whole job cost 28 s for 94,000 shots.
   - In radar terms, mitigation is processing gain paid for with integration time, and the gain is largest where the errors are incoherent and multi-qubit.
6. **The general lesson for the capstones:**
   - Multi-qubit circuits (filter B, and by extension notebooks 09A, 10A, 11) were limited mostly by incoherent CZ error and idle-qubit crosstalk. Those respond well to DD + twirling + ZNE.
   - Long single-qubit pulse trains (filter A, notebook 10, the phase estimation of notebook 12) were limited mostly by coherent pulse error, which needs different tools: composite pulses or single-qubit twirling.

## Exercises (free)
1. **Exponential extrapolation.** Noise pulls every probability toward its fully mixed value, so $p(\lambda) = p_\infty + (p_0 - p_\infty)e^{-c\lambda}$ may fit better than a line. Fit it to the λ = 1, 3, 5 data of filter A. Does it change the answer, and by how much does its uncertainty grow?
2. **Better DD sequences.** Replace X–X by XY4 ($X\,Y\,X\,Y$) in `add_dd`. Plot both filter functions as in section 2. Why does XY4 also tolerate pulse errors in the DD pulses themselves?
3. **Twirl the single qubit.** `sx` is a Clifford gate too. Write a one-qubit twirl for filter A and check, with the over-rotation model of section 4, that twirling plus ZNE now removes a coherent error.
4. **The Y-factor link.** Show that linear ZNE with two points (λ = 1, 3) is the same formula as the Y-factor intercept. When does compression toward 0.5 (the "fully mixed" level) bias it, like gain compression in a receiver?
5. **Cost model.** From the hardware ladder, compute "dB gained per extra 1,000 shots" for each step. Which steps are worth paying for in a budget-limited experiment?

## Session log
### 2026-12-13
- Notebook created:
  - DD filter functions (low-pass → band-pass) and an OU-noise simulation;
  - twirling (error growth N² → N);
  - ZNE by gate folding, and its blind spot for coherent over-rotations (exact 1-qubit simulation);
  - hand-built fold / twirl / DD transforms, checked with `Operator.equiv`;
  - the full ladder rehearsed on FakeFez.
- `qnotes.run_sampler_cached` gained an `options` argument (used to switch off the runtime's own DD and twirling).
- Hardware job `13-mitigation` prepared (~31 s); ran later (see below).
- **Hardware:** `13-mitigation` on ibm_marrakesh (job `dcfk6otorb1c738vb37g`, ran 2026-12-14 01:16 UTC), cost 28 s.
  - A (q5): stopband −13.6 → −15.0 dB for both d = 13 and d = 25 (designs −17.1 / −27.9). The floor slope with λ shows about a third is incoherent; the rest is coherent.
  - B (qubits 6/17/8/7): suppression 5.7 → 6.1 (readout) → 7.9 (DD) → 7.5 (twirl) → 8.6 dB (ZNE), designed 7.7. Bin-7 floor 0.082 → 0.005 ± 0.012; RMS error 0.079 → 0.052.
  - DD gave the biggest single gain, but distorted the passband.
