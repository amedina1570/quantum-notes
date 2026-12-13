# 11 · Capstone B: Quantum illumination, a qubit model of "quantum radar"
**Paper reproduced:** S. Lloyd, *Enhanced Sensitivity of Photodetection via Quantum Illumination*, Science **321**, 1463 (2008).
**Context:**
- S.-H. Tan et al., PRL **101**, 253601 (2008) (the Gaussian-state version, with up to 6 dB gain in error exponent);
- S. Barzanjeh et al., Science Advances **6**, eabb0451 (2020) (a microwave experiment).

**Builds on:** 03 (Bell pairs, Bell measurement, partial trace) · 04 (Bell-measurement receiver) · 05 (majority vote, i.e. binary integration) · 08 (readout asymmetry, noise) · 09A (best-chain layout).

**The radar problem.** Is a weakly reflecting target present in a very bright thermal background? The transmitter sends probes, and the receiver must decide between $H_0$ (absent) and $H_1$ (present) from what comes back.

**Lloyd's claim.**
- Entangle each signal with an **idler** kept at the receiver, and measure the return **jointly** with the idler. This beats every unentangled transmitter of the same kind, by a factor that grows with the number of entangled modes.
- The striking part: the advantage survives even when noise has **destroyed all entanglement** between return and idler.

**What we reproduce, in a qubit model:**
1. The target is a weak **beam splitter** (a partial SWAP) that mixes the probe with a thermal bath qubit.
2. **Single shot:** the entangled probe is more distinguishable than the best unentangled probe.
3. **Entanglement breaking:** the advantage remains where the received state has zero entanglement.
4. **Many probes:** in the high-noise limit the error exponent is **3× larger** (4.8 dB), a processing gain.
5. **Radar-style ROC curves** for $N$-probe integration, ideal vs FakeFez vs hardware.

**An honest caveat.** Real quantum radar uses microwave fields (continuous variables). Its advantage is modest, needs very low signal levels, and needs receivers that are hard to build. Its practical value is debated. This notebook is a faithful **qubit toy model** of the paper's mechanism, not a radar.

## 1. The model: target as a beam splitter into a thermal bath

**Theory: the channel.**
- **Qubits:** I (idler, kept at home), S (signal, sent out), E (environment / thermal background), P (a "purifier" that makes E mixed).
- **Background:** $E$ is put in the thermal state $\sigma_b = (1-b)|0\rangle\langle0| + b|1\rangle\langle1|$ by $R_Y$ on E followed by a CX onto P. Tracing out P leaves E mixed. $b = 1/2$ is maximum noise (the "bright background" limit).
- **Target:** a partial SWAP, the qubit version of a beam splitter, $U(\varphi) = e^{-i\varphi\,\text{SWAP}} = \cos\varphi\,\mathbb 1 - i\sin\varphi\,\text{SWAP}$. The reflectivity is $\eta = \cos^2\varphi$.
  - Target **present:** small $\eta$, so the return is mostly the bath plus a little of the probe.
  - Target **absent:** $\eta = 0$ ($\varphi = \pi/2$, a full swap), so the return is pure bath. Using the same gates for both hypotheses keeps the hardware comparison fair.
- In Qiskit, $e^{-i\varphi\,\text{SWAP}} \propto R_{XX}(\varphi)R_{YY}(\varphi)R_{ZZ}(\varphi)$, because $\text{SWAP} = (II+XX+YY+ZZ)/2$ and the three terms commute.
- **For $b = 1/2$** the channel is exactly $\rho_S \to \eta\rho_S + (1-\eta)\,\mathbb 1/2$: a depolarizing channel with transmissivity $\eta$.

**Probes:**
- **Entangled:** Bell pair $|\Phi^+\rangle$ on (S, I).
- **Unentangled ("classical"):** a single pure qubit state on S; the idler is not used. The best choice depends on $b$ (section 3).

**This cell:**
- Builds the circuit family `qi_circuit(probe, eta, b, measure)`.
- Checks the received state $\rho_{IS}$ against the formula $\eta|\Phi^+\rangle\langle\Phi^+| + (1-\eta)\mathbb 1/4$ at $b = 1/2$.
- Draws the entangled circuit as a diagram, receiver included.


```python
from IPython.display import display
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit.quantum_info import DensityMatrix, partial_trace

I_, S_, E_, P_ = 0, 1, 2, 3                       # qubit roles

def qi_circuit(probe, eta, b, measure=False, probe_angles=(np.pi, 0.0)):
    """probe: 'ent' (Bell pair S-I) or 'cls' (single qubit RY(th) RZ(ph)|0> on S, idler unused)."""
    phi = np.arccos(np.sqrt(eta))
    q = QuantumRegister(4, "q")
    qc = QuantumCircuit(q)
    if probe == "ent":
        qc.h(S_); qc.cx(S_, I_)
    else:
        qc.ry(probe_angles[0], S_); qc.rz(probe_angles[1], S_)
    qc.ry(2 * np.arcsin(np.sqrt(b)), E_); qc.cx(E_, P_)              # thermal background
    qc.rxx(phi, S_, E_); qc.ryy(phi, S_, E_); qc.rzz(phi, S_, E_)    # target = partial SWAP
    if measure:
        if probe == "ent":                                           # Bell receiver: |Φ+> -> 00
            qc.cx(S_, I_); qc.h(S_)
            c = ClassicalRegister(2, "c"); qc.add_register(c); qc.measure([I_, S_], c)
        else:                                                        # direct detection of S
            c = ClassicalRegister(1, "c"); qc.add_register(c); qc.measure(S_, c[0])
    return qc

def received(probe, eta, b, **kw):
    """Received two-qubit state on (I, S)."""
    return partial_trace(DensityMatrix(qi_circuit(probe, eta, b, **kw)), [E_, P_]).data

PHI = np.zeros(4); PHI[0] = PHI[3] = 1 / np.sqrt(2)
eta = 0.3
expected = eta * np.outer(PHI, PHI) + (1 - eta) * np.eye(4) / 4
print(f"b = 1/2, eta = {eta}: max |received - formula| = {np.max(abs(received('ent', eta, 0.5) - expected)):.1e}")
display(qi_circuit("ent", 0.2, 0.5, measure=True).draw("mpl", fold=30))
```

    b = 1/2, eta = 0.3: max |received - formula| = 5.7e-17
    


    
![png](11_quantum_illumination_files/11_quantum_illumination_3_1.png)
    


## 2. One probe: how distinguishable are 'present' and 'absent'?

**Theory: the Helstrom bound.**
With one probe and equal priors, the best possible error probability of *any* receiver is
$P_e = \tfrac12\left(1 - D(\rho_0, \rho_1)\right)$, where $D = \tfrac12\lVert\rho_1-\rho_0\rVert_1$ is the **trace distance**.

In radar terms, $D = \max(P_d - P_{fa})$ over all single-shot detectors: the best height of the "knee" of a single-pulse ROC.
- **At $b = 1/2$, entangled probe:** $\rho_1 - \rho_0 = \eta\,(|\Phi^+\rangle\langle\Phi^+| - \mathbb 1/4)$, which gives $D = \tfrac34\eta$.
- **At $b = 1/2$, any unentangled probe:** $\eta\,(|\psi\rangle\langle\psi| - \mathbb 1/2)$, which gives $D = \tfrac12\eta$.

That's a 1.5× single-shot advantage at maximum noise.

For $b < 1/2$ the bath isn't isotropic, so the best unentangled probe has to be **searched**. We scan the Bloch sphere and keep the best, so the comparison is fair.

**This cell:**
- Computes $D$ for the entangled probe and for the best unentangled probe (Bloch-sphere grid search) over background levels $b$ at $\eta = 0.1$.
- Plots both curves and the advantage ratio.


```python
def trace_distance(a, c):
    return 0.5 * np.abs(np.linalg.eigvalsh(a - c)).sum()

BLOCH = [(th, ph) for th in np.linspace(0, np.pi, 13) for ph in np.linspace(0, np.pi, 5)]

def best_classical(metric, eta, b):
    vals = [(metric(received("cls", eta, b, probe_angles=a), received("cls", 0, b, probe_angles=a)), a) for a in BLOCH]
    return max(vals, key=lambda v: v[0])

ETA = 0.1
bs = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
D_ent = np.array([trace_distance(received("ent", ETA, b), received("ent", 0, b)) for b in bs])
D_cls = np.array([best_classical(trace_distance, ETA, b)[0] for b in bs])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
ax[0].plot(bs, D_ent, "o-", label="entangled probe (optimal receiver)")
ax[0].plot(bs, D_cls, "s-", label="best unentangled probe")
ax[0].set_xlabel("background b (1/2 = maximum noise)"); ax[0].set_ylabel("trace distance D = best (Pd - Pfa)")
ax[0].legend(fontsize=8); ax[0].grid(alpha=.3); ax[0].set_title(f"single probe, η = {ETA}")
ax[1].plot(bs, D_ent / D_cls, "o-"); ax[1].axhline(1.5, ls=":", c="k")
ax[1].set_xlabel("background b"); ax[1].set_ylabel("advantage ratio"); ax[1].grid(alpha=.3)
ax[1].set_title("single-shot advantage (1.5 at b = 1/2)")
plt.tight_layout(); plt.show()
for b, de, dc in zip(bs, D_ent, D_cls):
    print(f"b = {b:.2f}: D entangled {de:.4f} | best unentangled {dc:.4f} | ratio {de / dc:.2f}")
```


    
![png](11_quantum_illumination_files/11_quantum_illumination_6_0.png)
    


    b = 0.02: D entangled 0.1793 | best unentangled 0.1598 | ratio 1.12
    b = 0.05: D entangled 0.1707 | best unentangled 0.1508 | ratio 1.13
    b = 0.10: D entangled 0.1565 | best unentangled 0.1363 | ratio 1.15
    b = 0.20: D entangled 0.1290 | best unentangled 0.1083 | ratio 1.19
    b = 0.30: D entangled 0.1037 | best unentangled 0.0823 | ratio 1.26
    b = 0.40: D entangled 0.0835 | best unentangled 0.0614 | ratio 1.36
    b = 0.50: D entangled 0.0750 | best unentangled 0.0500 | ratio 1.50
    

## 3. The surprise: the advantage survives with no entanglement left

**Theory: entanglement breaking.**
For two qubits, a state is entangled exactly when its **partial transpose** has a negative eigenvalue (the PPT criterion, exact for 2×2). The **negativity** $\mathcal N = \max(0, -\lambda_{\min}(\rho^{T_S}))$ measures how much entanglement there is.

At $b = 1/2$ the received state is a Werner state, $\eta|\Phi^+\rangle\langle\Phi^+| + (1-\eta)\mathbb 1/4$, which is **separable for $\eta \le 1/3$**. In a radar the reflectivity is tiny, so the return is never entangled with the idler. Yet section 2 showed a 1.5× advantage there.

Lloyd's point: the benefit doesn't come from surviving entanglement. It comes from the *correlations* between signal and idler, which the background cannot imitate.

**This cell:** maps the negativity of the received state over $(b, \eta)$, and overlays the region where the entangled probe still beats the best unentangled one (single shot).


```python
def negativity(r):
    pt = r.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)     # partial transpose on S
    return max(0.0, -np.linalg.eigvalsh(pt).min())

bs_map = np.linspace(0.0, 0.5, 11)
etas_map = np.linspace(0.02, 0.6, 12)
NEG = np.array([[negativity(received("ent", e, b)) for b in bs_map] for e in etas_map])
plt.figure(figsize=(6, 3.8))
plt.pcolormesh(bs_map, etas_map, NEG, shading="auto", cmap="viridis")
plt.colorbar(label="negativity of received state")
plt.contour(bs_map, etas_map, NEG, levels=[1e-9], colors="w", linewidths=2)
plt.xlabel("background b"); plt.ylabel("reflectivity η")
plt.title("white line: entanglement boundary (below/right: none left)"); plt.show()
for e in (0.05, 0.1, 0.2):
    print(f"b = 0.5, η = {e}: negativity {negativity(received('ent', e, 0.5)):.3f}, "
          f"single-shot advantage {trace_distance(received('ent', e, .5), received('ent', 0, .5)) / (e / 2):.2f}x")
```


    
![png](11_quantum_illumination_files/11_quantum_illumination_9_0.png)
    


    b = 0.5, η = 0.05: negativity 0.000, single-shot advantage 1.50x
    b = 0.5, η = 0.1: negativity 0.000, single-shot advantage 1.50x
    b = 0.5, η = 0.2: negativity 0.000, single-shot advantage 1.50x
    

## 4. Many probes: the error exponent (where the 'quantum radar' gain lives)

**Theory: the quantum Chernoff bound.**
With $N$ independent probes and the best possible joint receiver, the error falls as $P_e \sim e^{-N\xi}$, where
$\xi = -\log\min_{0\le s\le1}\operatorname{Tr}\!\left(\rho_0^{s}\rho_1^{1-s}\right)$.
- $\xi$ plays the role of **SNR per pulse** in radar detection theory: a probe with twice the $\xi$ needs half the pulses.
- Tan et al. (2008) proved up to a **6 dB** gain in $\xi$ for Gaussian states. Lloyd's discrete analysis gives a gain that grows with the number of entangled modes.

**The qubit limit, where we can compute everything by hand.** At $b = 1/2$, both hypotheses are diagonal in the Bell basis (entangled) or the Z basis (unentangled), so **simple receivers are optimal**:
- **Entangled, Bell measurement:** the signal sits in one of 4 outcomes. $P_{fa} = 1/4$ per probe, $P_d = 1/4 + \tfrac34\eta$.
- **Unentangled, direct detection:** the signal sits in one of 2 outcomes. $P_{fa} = 1/2$, $P_d = 1/2 + \tfrac12\eta$.

For small $\eta$ the Chernoff exponent of a Bernoulli test is $\xi \approx \delta^2 / (8p_0(1-p_0))$, which gives $\xi_{ent}/\xi_{cls} \to 3$, about **4.8 dB**.

**The radar reading is processing gain.** The idler spreads the background over $M^2 = 4$ outcome "bins" while the return stays in one bin, like pulse compression spreading noise over the time-bandwidth product. With $k$ entangled pairs per probe ($M = 2^k$), the ratio grows to $M^2 - 1$, which is Lloyd's "gain grows with the number of modes" (exercise 2).

**This cell:**
- Computes $\xi$ for the entangled probe and for the best unentangled probe (Bloch search) over $b$ at $\eta = 0.1$.
- Plots the ratio in dB, which approaches $10\log_{10}3 = 4.8$ dB at $b = 1/2$.
- Checks the $b = 1/2$ formula.


```python
def mpow(r, s):
    w, v = np.linalg.eigh(r)
    return (v * np.clip(w, 0, None) ** s) @ v.conj().T

def chernoff(a, c):
    return -np.log(min(np.trace(mpow(a, s) @ mpow(c, 1 - s)).real for s in np.linspace(0.01, 0.99, 99)))

xi_ent = np.array([chernoff(received("ent", ETA, b), received("ent", 0, b)) for b in bs])
xi_cls = np.array([best_classical(chernoff, ETA, b)[0] for b in bs])
gain_db = 10 * np.log10(xi_ent / xi_cls)
plt.plot(bs, gain_db, "o-"); plt.axhline(10 * np.log10(3), ls=":", c="k", label="4.8 dB (ratio 3)")
plt.xlabel("background b"); plt.ylabel("error-exponent gain (dB)"); plt.grid(alpha=.3); plt.legend()
plt.title(f"Quantum illumination gain vs background, η = {ETA}"); plt.show()
for b, xe, xc, g in zip(bs, xi_ent, xi_cls, gain_db):
    print(f"b = {b:.2f}: ξ entangled {xe:.5f} | best unentangled {xc:.5f} | gain {g:+.2f} dB")
for e in (0.1, 0.01):
    print(f"b = 1/2, η = {e}: ratio {chernoff(received('ent', e, .5), received('ent', 0, .5)) / chernoff(received('cls', e, .5), received('cls', 0, .5)):.3f}")
```


    
![png](11_quantum_illumination_files/11_quantum_illumination_12_0.png)
    


    b = 0.02: ξ entangled 0.03659 | best unentangled 0.02326 | gain +1.97 dB
    b = 0.05: ξ entangled 0.02923 | best unentangled 0.01693 | gain +2.37 dB
    b = 0.10: ξ entangled 0.02161 | best unentangled 0.01201 | gain +2.55 dB
    b = 0.20: ξ entangled 0.01246 | best unentangled 0.00660 | gain +2.76 dB
    b = 0.30: ξ entangled 0.00720 | best unentangled 0.00355 | gain +3.07 dB
    b = 0.40: ξ entangled 0.00435 | best unentangled 0.00191 | gain +3.58 dB
    b = 0.50: ξ entangled 0.00345 | best unentangled 0.00125 | gain +4.39 dB
    b = 1/2, η = 0.1: ratio 2.750
    b = 1/2, η = 0.01: ratio 2.971
    

## 5. Radar view: ROC curves for N-probe integration

**Theory: non-coherent integration.**
- The receiver counts detections over $N$ probes (Bell outcome $00$ for the entangled probe; outcome $1$ for direct detection) and declares "target" when the count $k \ge t$.
- With per-probe probabilities $p_0$ (absent) and $p_1$ (present), the count is binomial: $P_{fa}(t) = \Pr[\text{Bin}(N,p_0)\ge t]$ and $P_d(t) = \Pr[\text{Bin}(N,p_1)\ge t]$. Sweeping $t$ traces the ROC.
- A radar engineer's summary: **how many pulses $N$ are needed to reach $P_d = 0.9$ at $P_{fa} = 10^{-3}$?** The 3× exponent gain should show up as about 3× fewer probes.

**This cell:**
- Plots ideal ROC curves at $b = 1/2$, $\eta = 0.1$, for $N = 50$ and $N = 200$.
- Finds the $N$ needed for $P_d = 0.9$ at $P_{fa} \le 10^{-3}$ for both probes.


```python
def per_probe(probe, eta):          # b = 1/2 closed forms (section 4)
    return (0.25 + 0.75 * eta) if probe == "ent" else (0.5 + 0.5 * eta)

P0 = {"ent": 0.25, "cls": 0.5}

def roc(p0, p1, N):
    t = np.arange(N + 2)
    return binom.sf(t - 1, N, p0), binom.sf(t - 1, N, p1)

def pulses_needed(p0, p1, pd=0.9, pfa=1e-3, nmax=20000):
    for N in range(1, nmax):
        t = binom.isf(pfa, N, p0) + 1                    # smallest threshold with Pfa <= pfa
        if binom.sf(t - 1, N, p1) >= pd:
            return N
    return np.inf

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, N in zip(axes, (50, 200)):
    for probe, name in (("ent", "entangled + Bell receiver"), ("cls", "unentangled + direct")):
        fa, d = roc(P0[probe], per_probe(probe, ETA), N)
        ax.semilogx(fa, d, ".-", label=name)
    ax.set_xlim(1e-5, 1); ax.set_xlabel("P_fa"); ax.set_ylabel("P_d"); ax.grid(alpha=.3, which="both")
    ax.set_title(f"N = {N} probes, η = {ETA}, b = 1/2"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
for e in (0.05, 0.1, 0.2):
    ne, nc = pulses_needed(0.25, per_probe("ent", e)), pulses_needed(0.5, per_probe("cls", e))
    print(f"η = {e}: probes for Pd 0.9 @ Pfa 1e-3: entangled {ne}, unentangled {nc} -> {nc / ne:.2f}x fewer")
```


    
![png](11_quantum_illumination_files/11_quantum_illumination_15_0.png)
    


    η = 0.05: probes for Pd 0.9 @ Pfa 1e-3: entangled 2659, unentangled 7662 -> 2.88x fewer
    η = 0.1: probes for Pd 0.9 @ Pfa 1e-3: entangled 687, unentangled 1908 -> 2.78x fewer
    η = 0.2: probes for Pd 0.9 @ Pfa 1e-3: entangled 183, unentangled 479 -> 2.62x fewer
    

## 6. Hardware plan, and a FakeFez rehearsal

**Theory: what can go wrong on a chip.**
- The entangled receiver needs a Bell pair, a partial swap and a Bell measurement, about 5–6 CZ in total. The unentangled probe needs one gate less on S but the same bath gates.
- Gate and readout errors raise $P_{fa}$ and lower $P_d$. The Bell receiver, with 4 outcomes, is more fragile than direct detection.
- So hardware noise can eat into the advantage. Whether the 3× survives is the experimental question.

**Layout (lesson from notebook 09A):** the circuit is a chain P–E–S–I, so we search every 4-qubit path on the chip and score it by the readout errors of I and S plus the three two-qubit-gate errors along the path. The best path is pinned with `initial_layout`.

**Experiment ($b = 1/2$):** for each probe, target absent ($\eta = 0$) and present with $\eta = 0.1, 0.2, 0.4$. That's 8 circuits × 4,000 shots.

**This cell:**
- Defines the path search and the circuit set.
- Rehearses on FakeFez.
- Computes per-probe $p_0, p_1$, and compares $P_d - P_{fa}$ with the ideal values $\tfrac34\eta$ and $\tfrac12\eta$.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeFez

ETAS_HW = (0.1, 0.2, 0.4)
SHOTS = 4000
CONFIGS = [(probe, eta) for probe in ("ent", "cls") for eta in (0.0, *ETAS_HW)]

def best_chain(backend):
    """Best 4-qubit path (P, E, S, I) by readout(I) + readout(S) + 2-qubit-gate errors on the 3 links."""
    tgt, props = backend.target, backend.properties()
    g2 = next(g for g in ("cz", "ecr", "cx") if g in tgt.operation_names)
    err = {k: v.error for k, v in tgt[g2].items() if v is not None and v.error is not None and v.error < 1}
    e2 = lambda a, b: min(err.get((a, b), 1), err.get((b, a), 1))
    nbrs = {}
    for a, b in err:
        nbrs.setdefault(a, set()).add(b); nbrs.setdefault(b, set()).add(a)
    best, best_s = None, np.inf
    for e, s in err:
        for p in nbrs[e] - {s}:
            for i in nbrs[s] - {e, p}:
                score = props.readout_error(i) + props.readout_error(s) + e2(p, e) + e2(e, s) + e2(s, i)
                if score < best_s:
                    best, best_s = (i, s, e, p), score
    return list(best), best_s                       # ordered as circuit qubits I, S, E, P

def build(backend):
    layout, score = best_chain(backend)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, initial_layout=layout, seed_transpiler=7)
    return layout, score, [pm.run(qi_circuit(p, e, 0.5, measure=True)) for p, e in CONFIGS]

def detect_prob(result, probe):
    counts = result.data.c.get_counts()
    hit = "00" if probe == "ent" else "1"
    return counts.get(hit, 0) / sum(counts.values())

def summarize(probs, title):
    print(title)
    for probe in ("ent", "cls"):
        p0 = probs[(probe, 0.0)]
        ideal_slope = 0.75 if probe == "ent" else 0.5
        row = " | ".join(f"η={e}: Pd-Pfa {probs[(probe, e)] - p0:+.3f} (ideal {ideal_slope * e:.3f})" for e in ETAS_HW)
        print(f"  {probe}: Pfa {p0:.3f} (ideal {P0[probe]:.2f}) | {row}")

fake = FakeFez()
lay_f, score_f, isa_fake = build(fake)
print(f"FakeFez best chain I,S,E,P = {lay_f} (score {score_f:.4f}); CZ per circuit:",
      [c.count_ops().get("cz", 0) for c in isa_fake])
fake_res = Sampler(mode=fake).run(isa_fake, shots=SHOTS).result()
fake_probs = {cfg: detect_prob(r, cfg[0]) for cfg, r in zip(CONFIGS, fake_res)}
summarize(fake_probs, "FakeFez:")
```

    FakeFez best chain I,S,E,P = [103, 96, 83, 84] (score 0.0159); CZ per circuit: [6, 6, 6, 6, 4, 4, 4, 4]
    FakeFez:
      ent: Pfa 0.250 (ideal 0.25) | η=0.1: Pd-Pfa +0.067 (ideal 0.075) | η=0.2: Pd-Pfa +0.132 (ideal 0.150) | η=0.4: Pd-Pfa +0.293 (ideal 0.300)
      cls: Pfa 0.492 (ideal 0.50) | η=0.1: Pd-Pfa +0.058 (ideal 0.050) | η=0.2: Pd-Pfa +0.112 (ideal 0.100) | η=0.4: Pd-Pfa +0.205 (ideal 0.200)
    

**Theory: from measured probabilities to radar numbers.**
- We turn the measured per-probe $p_0, p_1$ into the radar summary: probes needed for $P_d = 0.9$ at $P_{fa} = 10^{-3}$, using the binomial model.
- We also build **empirical ROC curves**: cut the 4,000 shots into blocks of $N = 40$ probes, which gives 100 trials per hypothesis, and count detections per block. No model is assumed there.
- If hardware errors shrink the entangled $P_d - P_{fa}$ more than the unentangled one, the "probes needed" ratio drops below 3.

**This cell:** defines the radar-summary function and applies it to the ideal model and to FakeFez.


```python
N_BLOCK = 40

def radar_summary(probs, label, results=None):
    print(label)
    for e in ETAS_HW:
        ne = pulses_needed(probs[("ent", 0.0)], probs[("ent", e)])
        nc = pulses_needed(probs[("cls", 0.0)], probs[("cls", e)])
        print(f"  η = {e}: probes for Pd 0.9 @ Pfa 1e-3: entangled {ne}, unentangled {nc} -> ratio {nc / ne:.2f}")
    if results is None:
        return
    fig, axes = plt.subplots(1, len(ETAS_HW), figsize=(14, 3.3), sharey=True)
    for ax, e in zip(axes, ETAS_HW):
        for probe in ("ent", "cls"):
            hit = "00" if probe == "ent" else "1"
            def block_counts(cfg):
                bits = np.array(results[CONFIGS.index(cfg)].data.c.get_bitstrings()) == hit
                return bits[: len(bits) // N_BLOCK * N_BLOCK].reshape(-1, N_BLOCK).sum(1)
            k0, k1 = block_counts((probe, 0.0)), block_counts((probe, e))
            ts = np.arange(N_BLOCK + 2)
            ax.plot([np.mean(k0 >= t) for t in ts], [np.mean(k1 >= t) for t in ts], ".-", label=f"{probe} (empirical)")
            fa, d = roc(probs[(probe, 0.0)], probs[(probe, e)], N_BLOCK)
            ax.plot(fa, d, ":", c=ax.lines[-1].get_color())
        ax.set_title(f"η = {e}, N = {N_BLOCK}"); ax.set_xlabel("P_fa"); ax.grid(alpha=.3)
    axes[0].set_ylabel("P_d"); axes[0].legend(fontsize=8)
    fig.suptitle(f"{label}: empirical ROC (dots) and binomial model (dotted)"); plt.tight_layout(); plt.show()

ideal_probs = {(p, e): (P0[p] if e == 0 else per_probe(p, e)) for p, e in CONFIGS}
radar_summary(ideal_probs, "Ideal:")
radar_summary(fake_probs, "FakeFez:", fake_res)
```

    Ideal:
      η = 0.1: probes for Pd 0.9 @ Pfa 1e-3: entangled 687, unentangled 1908 -> ratio 2.78
      η = 0.2: probes for Pd 0.9 @ Pfa 1e-3: entangled 183, unentangled 479 -> ratio 2.62
      η = 0.4: probes for Pd 0.9 @ Pfa 1e-3: entangled 52, unentangled 117 -> ratio 2.25
    FakeFez:
      η = 0.1: probes for Pd 0.9 @ Pfa 1e-3: entangled 848, unentangled 1439 -> ratio 1.70
      η = 0.2: probes for Pd 0.9 @ Pfa 1e-3: entangled 236, unentangled 377 -> ratio 1.60
      η = 0.4: probes for Pd 0.9 @ Pfa 1e-3: entangled 52, unentangled 112 -> ratio 2.15
    


    
![png](11_quantum_illumination_files/11_quantum_illumination_20_1.png)
    


## 7. Hardware run (one Sampler job)

**This cell:** connects to IBM, picks the least-busy backend and its best 4-qubit chain, transpiles, and shows the budget and the estimate. All of this is free.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
hw = service.least_busy(operational=True, simulator=False)
lay_h, score_h, isa_hw = build(hw)
print(f"{hw.name}: best chain I,S,E,P = {lay_h} (score {score_h:.4f}); two-qubit gates per circuit:",
      [sum(c.count_ops().get(g, 0) for g in ("cz", "ecr", "cx")) for c in isa_hw])
show_usage(service)
estimate_cost(n_circuits=len(CONFIGS), shots_per_circuit=SHOTS);
```

    ibm_marrakesh: best chain I,S,E,P = [5, 6, 7, 17] (score 0.0130); two-qubit gates per circuit: [6, 6, 6, 6, 4, 4, 4, 4]
    QPU time used in the last 28 days: 169 s of 600 s (431 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    8 circuits x 4000 shots = 32,000 shots -> roughly 12 s of QPU time
    

**This cell:** reloads or submits job `11-qi`. Set `RUN_ON_HARDWARE = True` once. It then prints the detection probabilities, the radar summary and the empirical ROC curves, and records the cost.


```python
RUN_ON_HARDWARE = False   # set True to submit once (the saved label reloads either way)

job, backend_name = run_sampler_cached(service, "11-qi", isa_hw, run=RUN_ON_HARDWARE, shots=SHOTS,
                                       max_seconds=45, backend=hw, transpile=False)
if job is not None:
    hw_res = job.result()
    hw_probs = {cfg: detect_prob(r, cfg[0]) for cfg, r in zip(CONFIGS, hw_res)}
    summarize(hw_probs, f"Hardware ({backend_name}):")
    radar_summary(hw_probs, f"Hardware ({backend_name})", hw_res)
    print_job_cost(job)
```

    Reusing saved job '11-qi' (dcfdvkl97ukc738tosp0): no QPU time spent.
    Hardware (ibm_fez):
      ent: Pfa 0.254 (ideal 0.25) | η=0.1: Pd-Pfa +0.066 (ideal 0.075) | η=0.2: Pd-Pfa +0.143 (ideal 0.150) | η=0.4: Pd-Pfa +0.287 (ideal 0.300)
      cls: Pfa 0.507 (ideal 0.50) | η=0.1: Pd-Pfa +0.055 (ideal 0.050) | η=0.2: Pd-Pfa +0.099 (ideal 0.100) | η=0.4: Pd-Pfa +0.173 (ideal 0.200)
    Hardware (ibm_fez)
      η = 0.1: probes for Pd 0.9 @ Pfa 1e-3: entangled 903, unentangled 1564 -> ratio 1.73
      η = 0.2: probes for Pd 0.9 @ Pfa 1e-3: entangled 200, unentangled 482 -> ratio 2.41
      η = 0.4: probes for Pd 0.9 @ Pfa 1e-3: entangled 52, unentangled 156 -> ratio 3.00
    


    
![png](11_quantum_illumination_files/11_quantum_illumination_25_1.png)
    


    QPU time charged for this job: 11 s
    Session-log line: hardware `11-qi` on ibm_fez (job `dcfdvkl97ukc738tosp0`, ran 2026-12-13 18:11 UTC), cost 11 s.
    

## 8. Follow-up: settling η = 0.1 with 16,000 shots
**Why the first run was inconclusive.** At η = 0.1 the ideal single-shot advantages are small: $P_d - P_{fa} = 0.075$ (entangled) against $0.050$ (unentangled), a **gap of only 0.025**. Each $P_d - P_{fa}$ is a difference of two shot-noise estimates:
$$\sigma(P_d - P_{fa}) = \sqrt{\frac{p_1(1-p_1)}{n} + \frac{p_0(1-p_0)}{n}},$$
and the gap between the probes adds the two errors in quadrature. With $n = 4{,}000$ shots the error on the gap is about 0.015, so even the ideal gap would be only 1.7σ. The first run measured a gap of about 0.010, which is 0.7σ. That can't tell "advantage" from "no advantage".

**The follow-up.** Only η = 0.1 is re-measured: entangled and unentangled probes, target present and absent. That's 4 circuits at **16,000 shots each**, on the **same backend as the first run** (re-scoring its best 4-qubit chain today), so the two runs can be compared and pooled. It's 4× the shots, so the error is halved. The expected error on the gap is about 0.0075, so the ideal gap would show at about 3.3σ.

Radar reading: this is the weak-target regime, where you integrate longer to pull a small signal out of noise. The question is whether the quantum advantage survives at the reflectivity where it matters most, or whether hardware noise eats it.

**This cell:** prints the predicted errors for 4,000 and 16,000 shots, the first run's gap in units of its own error, and the cost estimate (all free).



```python
ETA_FU, SHOTS_FU = 0.1, 16000
CONFIGS_FU = [("ent", 0.0), ("ent", ETA_FU), ("cls", 0.0), ("cls", ETA_FU)]

def sigma_diff(p1, p0, n):
    """Shot-noise error of P_d - P_fa with n shots per hypothesis."""
    return np.sqrt(p1 * (1 - p1) / n + p0 * (1 - p0) / n)

gap_ideal = (0.75 - 0.5) * ETA_FU
print(f"Ideal at η = {ETA_FU}: entangled {0.75 * ETA_FU:.3f}, unentangled {0.5 * ETA_FU:.3f}, gap {gap_ideal:.3f}")
for n in (SHOTS, SHOTS_FU):
    se = sigma_diff(per_probe("ent", ETA_FU), P0["ent"], n)
    sc = sigma_diff(per_probe("cls", ETA_FU), P0["cls"], n)
    print(f"  {n:>6} shots: σ entangled {se:.4f}, σ unentangled {sc:.4f} -> ideal gap = {gap_ideal / np.hypot(se, sc):.1f}σ")

if "hw_probs" in globals():
    de = hw_probs[("ent", ETA_FU)] - hw_probs[("ent", 0.0)]
    dc = hw_probs[("cls", ETA_FU)] - hw_probs[("cls", 0.0)]
    sg = np.hypot(sigma_diff(hw_probs[("ent", ETA_FU)], hw_probs[("ent", 0.0)], SHOTS),
                  sigma_diff(hw_probs[("cls", ETA_FU)], hw_probs[("cls", 0.0)], SHOTS))
    print(f"First hardware run: gap {de - dc:+.3f} ± {sg:.3f} = {(de - dc) / sg:.1f}σ (inconclusive)")
estimate_cost(n_circuits=len(CONFIGS_FU), shots_per_circuit=SHOTS_FU);

```

    Ideal at η = 0.1: entangled 0.075, unentangled 0.050, gap 0.025
        4000 shots: σ entangled 0.0101, σ unentangled 0.0112 -> ideal gap = 1.7σ
       16000 shots: σ entangled 0.0050, σ unentangled 0.0056 -> ideal gap = 3.3σ
    First hardware run: gap +0.010 ± 0.015 = 0.7σ (inconclusive)
    4 circuits x 16000 shots = 64,000 shots -> roughly 21 s of QPU time
    

**This cell:** builds the 4 follow-up circuits on the first run's backend (its best 4-qubit chain today), and reloads or submits job `11-qi-eta01`. Set `RUN_FOLLOWUP = True` once; the 45 s cap protects the budget. It then prints:
1. **Each run's $P_d - P_{fa}$** with its error, the entangled/unentangled ratio (ideal 1.5) and the gap in σ, for the first run and the follow-up.
2. **Pooled values**, if both runs used the same backend: 20,000 shots per configuration. Calibration can drift between runs, so the pooled number assumes the device didn't change much.
3. **Probes needed** for $P_d = 0.9$ at $P_{fa} = 10^{-3}$, from the follow-up's probabilities.
4. **Empirical ROC curves** for $N = 40$-probe integration: 400 blocks per hypothesis now, against 100 in the first run.

**How to read it:**
- A gap above about 3σ, with a ratio near 1.5, means the advantage holds at weak reflectivity.
- A ratio well below 1.5 with small error bars means the entangled circuit's extra gates eat part of the advantage at this η.
- A gap consistent with 0 means the advantage is lost to hardware noise at this η.



```python
RUN_FOLLOWUP = True   # set True to submit once (the saved label reloads either way)

hw_fu = service.backend(backend_name) if "backend_name" in globals() and backend_name else hw   # same chip as the first run
lay_fu, score_fu = best_chain(hw_fu)
pm_fu = generate_preset_pass_manager(optimization_level=3, backend=hw_fu, initial_layout=lay_fu, seed_transpiler=7)
isa_fu = [pm_fu.run(qi_circuit(p, e, 0.5, measure=True)) for p, e in CONFIGS_FU]
print(f"{hw_fu.name}: best chain today I,S,E,P = {lay_fu} (first run used [143, 144, 145, 146])")

job_fu, backend_fu = run_sampler_cached(service, "11-qi-eta01", isa_fu, run=RUN_FOLLOWUP, shots=SHOTS_FU,
                                        max_seconds=45, backend=hw_fu, transpile=False)
if job_fu is not None:
    res_fu = job_fu.result()
    probs_fu = {cfg: detect_prob(r, cfg[0]) for cfg, r in zip(CONFIGS_FU, res_fu)}
    n_fu = res_fu[0].data.c.num_shots

    def gap_line(probs, n, label):
        de, dc = probs[("ent", ETA_FU)] - probs[("ent", 0.0)], probs[("cls", ETA_FU)] - probs[("cls", 0.0)]
        se = sigma_diff(probs[("ent", ETA_FU)], probs[("ent", 0.0)], n)
        sc = sigma_diff(probs[("cls", ETA_FU)], probs[("cls", 0.0)], n)
        sg = np.hypot(se, sc)
        print(f"{label:<26} | ent {de:.3f}±{se:.3f} | cls {dc:.3f}±{sc:.3f} | ratio {de / dc:4.2f} | "
              f"gap {de - dc:+.3f}±{sg:.3f} ({(de - dc) / sg:4.1f}σ) | Pfa ent {probs[('ent', 0.0)]:.3f}, cls {probs[('cls', 0.0)]:.3f}")

    print(f"\n{'':<26} | P_d - P_fa (ideal: ent 0.075, cls 0.050, ratio 1.50, gap +0.025)")
    if "hw_probs" in globals():
        gap_line(hw_probs, SHOTS, f"first run ({SHOTS:,} shots)")
    gap_line(probs_fu, n_fu, f"follow-up ({n_fu:,} shots)")
    if "hw_probs" in globals() and backend_fu == backend_name:
        pooled = {cfg: (hw_probs[cfg] * SHOTS + probs_fu[cfg] * n_fu) / (SHOTS + n_fu) for cfg in CONFIGS_FU}
        gap_line(pooled, SHOTS + n_fu, f"pooled ({SHOTS + n_fu:,} shots)")
    elif "hw_probs" in globals():
        print(f"(not pooled: first run on {backend_name}, follow-up on {backend_fu})")

    ne = pulses_needed(probs_fu[("ent", 0.0)], probs_fu[("ent", ETA_FU)])
    nc = pulses_needed(probs_fu[("cls", 0.0)], probs_fu[("cls", ETA_FU)])
    print(f"\nProbes for Pd 0.9 @ Pfa 1e-3 (follow-up): entangled {ne}, unentangled {nc} -> ratio {nc / ne:.2f} (ideal 2.78)")

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for probe, col in (("ent", "C0"), ("cls", "C1")):
        hit = "00" if probe == "ent" else "1"
        def blocks(r):
            bits = np.array(r.data.c.get_bitstrings()) == hit
            return bits[: len(bits) // N_BLOCK * N_BLOCK].reshape(-1, N_BLOCK).sum(1)
        k0, k1 = blocks(res_fu[CONFIGS_FU.index((probe, 0.0))]), blocks(res_fu[CONFIGS_FU.index((probe, ETA_FU))])
        ts = np.arange(N_BLOCK + 2)
        ax.plot([np.mean(k0 >= t) for t in ts], [np.mean(k1 >= t) for t in ts], ".-", c=col,
                label=f"{probe}: follow-up ({len(k0)} blocks)")
        fa, d = roc(P0[probe], per_probe(probe, ETA_FU), N_BLOCK)
        ax.plot(fa, d, ":", c=col, label=f"{probe}: ideal")
    ax.set_xlabel("P_fa"); ax.set_ylabel("P_d"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f"η = {ETA_FU}, N = {N_BLOCK} probes: {backend_fu}"); plt.show()
    print_job_cost(job_fu)

```

    ibm_fez: best chain today I,S,E,P = [143, 144, 145, 146] (first run used [143, 144, 145, 146])
    QPU time used in the last 28 days: 169 s of 600 s (431 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    Using ibm_fez
    Submitted dcfg0mlorb1c738v5v2g; saved as '11-qi-eta01', so re-running will not resubmit.
    
                               | P_d - P_fa (ideal: ent 0.075, cls 0.050, ratio 1.50, gap +0.025)
    first run (4,000 shots)    | ent 0.066±0.010 | cls 0.055±0.011 | ratio 1.19 | gap +0.010±0.015 ( 0.7σ) | Pfa ent 0.254, cls 0.507
    follow-up (16,000 shots)   | ent 0.068±0.005 | cls 0.046±0.006 | ratio 1.48 | gap +0.022±0.008 ( 3.0σ) | Pfa ent 0.252, cls 0.500
    pooled (20,000 shots)      | ent 0.068±0.005 | cls 0.048±0.005 | ratio 1.41 | gap +0.020±0.007 ( 2.9σ) | Pfa ent 0.252, cls 0.501
    
    Probes for Pd 0.9 @ Pfa 1e-3 (follow-up): entangled 834, unentangled 2254 -> ratio 2.70 (ideal 2.78)
    


    
![png](11_quantum_illumination_files/11_quantum_illumination_29_1.png)
    


    QPU time charged for this job: 19 s
    Session-log line: hardware `11-qi-eta01` on ibm_fez (job `dcfg0mlorb1c738v5v2g`, ran 2026-12-13 20:30 UTC), cost 19 s.
    

## Conclusions (hardware, 2026-12-13)
**Hardware: ibm_fez, chain I,S,E,P = q143–q146, 4,000 shots per configuration, b = ½** (job `11-qi`, 11 s).

Per-probe $P_d - P_{fa}$ (statistical error about ±0.010):

| η | entangled: ideal / hardware | unentangled: ideal / hardware | hardware ratio (ideal 1.5) |
|---|---|---|---|
| 0.1 | 0.075 / 0.066 | 0.050 / 0.055 | 1.20 |
| 0.2 | 0.150 / 0.143 | 0.100 / 0.099 | 1.44 |
| 0.4 | 0.300 / 0.287 | 0.200 / 0.173 | 1.66 |

Probes needed for $P_d = 0.9$ at $P_{fa} = 10^{-3}$, from the measured probabilities:

| η | entangled | unentangled | ratio (ideal) |
|---|---|---|---|
| 0.1 | 903 | 1,564 | 1.73 (2.78) |
| 0.2 | 200 | 482 | 2.41 (2.62) |
| 0.4 | 52 | 156 | 3.00 (2.25) |

1. **The quantum-illumination advantage reproduces on hardware.** At η = 0.2 and 0.4, the entangled probe's single-shot $P_d - P_{fa}$ is 1.44× and 1.66× the unentangled one, against an ideal 1.5×. That's well outside the ±0.01 statistical error. The received state has **zero entanglement** in this regime, so this is Lloyd's effect.
2. **False-alarm rates were nearly ideal** (0.254 vs 0.25, and 0.507 vs 0.50). Hardware noise acts mostly as a small loss of $P_d$.
3. **η = 0.1, first run inconclusive, settled by the follow-up (section 8).** The first run's gap, +0.010 ± 0.015 (0.7σ), could not decide. The 16,000-shot follow-up on the same qubits (ibm_fez q143–146) gave:

   | η = 0.1 | entangled $P_d - P_{fa}$ | unentangled $P_d - P_{fa}$ | ratio | gap |
   |---|---|---|---|---|
   | ideal | 0.075 | 0.050 | 1.50 | +0.025 |
   | first run, 4,000 shots | 0.066 ± 0.010 | 0.055 ± 0.011 | 1.19 | +0.010 ± 0.015 (0.7σ) |
   | follow-up, 16,000 shots | 0.068 ± 0.005 | 0.046 ± 0.006 | **1.48** | **+0.022 ± 0.008 (3.0σ)** |
   | pooled, 20,000 shots | 0.068 ± 0.005 | 0.048 ± 0.005 | 1.41 | +0.020 ± 0.007 (2.9σ) |

   **Why the two runs differ:** shot noise, not the hardware.
   - The entangled values agree (0.066 vs 0.068).
   - The first run's unentangled value was high by about 0.009. That's 0.7σ of the combined error, an ordinary fluctuation, and it hid most of the gap.
   - With 4× the shots, the ratio came out at 1.48, essentially the ideal 1.5. Probes needed for $P_d = 0.9$ at $P_{fa} = 10^{-3}$: 834 entangled vs 2,254 unentangled, **2.70× fewer** (ideal 2.78).
   - False-alarm rates were again nearly ideal (0.252, 0.500).
   - **The advantage holds at the weakest reflectivity tested.** The entangled probe keeps about 91 % of its ideal $P_d - P_{fa}$ (0.068 of 0.075), similar to η = 0.2 and 0.4 (about 95 %). The hardware cost of its extra gates is a small, roughly constant fraction.
4. **The "probes needed" ratios scatter around the ideal** (1.7–3.0 vs 2.3–2.8). They depend on small differences in $P_d$, so they inherit the shot noise. The η = 0.4 value above ideal comes from a weak unentangled result (0.173 vs 0.200), not from extra entangled gain.
5. **Caveat:** this is a qubit toy model. It confirms the mechanism (correlations outlive entanglement and give processing gain), not a practical microwave radar.

## Exercises (free)
1. **The low-noise regime:** at $b = 0.05$, the Bell receiver is no longer optimal for the entangled probe. Compare its $P_d - P_{fa}$ with the Helstrom $D$ from section 2. A practical receiver is a real problem in quantum radar.
2. **More modes, more gain:** with $k$ Bell pairs per probe, the $b = 1/2$ Bell-basis receiver has $P_{fa} = 1/4^k$ and $P_d = 1/4^k + \eta(1 - 1/4^k)$. Show that the Chernoff ratio approaches $4^k - 1$ (15 for $k = 2$). Check it with the binomial `pulses_needed`. This is the Lloyd scaling with the number of entangled modes.
3. **Fair power accounting:** the entangled transmitter uses 2 qubits per probe and only 1 is sent. Does that change the comparison if the cost counted is *sent* photons rather than prepared qubits?
4. **Mitigation:** apply readout correction (as in notebook 10) to the hardware counts. Does the entangled advantage recover?

## Session log
### 2026-12-13
- Notebook created: partial-SWAP target model, Helstrom and Chernoff comparison against the best unentangled probe (Bloch search), negativity map (advantage with zero entanglement), ROC and probes-needed analysis, FakeFez rehearsal on the best 4-qubit chain. Hardware job `11-qi` prepared (8 circuits × 4,000 shots); ran later the same day (see below).
- **Hardware:** `11-qi` on ibm_fez, q143–q146 (job `dcfdvkl97ukc738tosp0`, ran 18:11 UTC), cost 11 s.
  - Entangled vs unentangled $P_d - P_{fa}$: 0.066 / 0.055 at η = 0.1 (inconclusive), 0.143 / 0.099 at 0.2, and 0.287 / 0.173 at 0.4. The advantage is reproduced at η ≥ 0.2.
- The notebook file was closed without the hardware outputs saved. It was re-executed from the saved job (no QPU time) to restore them.
- 2026-12-13 (maintenance): circuit drawing in section 1 changed from ASCII text to a Matplotlib diagram. Re-executed; the saved hardware job reloaded at no QPU cost.
- 2026-12-13 (follow-up): added section 8, re-measuring η = 0.1 with 16,000 shots per circuit (4 circuits, ~21 s) to settle the inconclusive first result. Job `11-qi-eta01` prepared; ran the same day (see below).
- **Hardware:** `11-qi-eta01` on ibm_fez q143–146 (job `dcfg0mlorb1c738v5v2g`, ran 20:30 UTC), cost 19 s. At η = 0.1: entangled 0.068 ± 0.005, unentangled 0.046 ± 0.006, ratio 1.48, gap +0.022 ± 0.008 (**3.0σ**); pooled with the first run, 2.9σ. The first run's 0.7σ was a shot-noise fluctuation in the unentangled value.
