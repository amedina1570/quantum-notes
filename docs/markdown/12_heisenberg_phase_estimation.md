# 12 · Capstone C: Heisenberg-limited phase estimation, Doppler estimation beyond 1/√N
**Paper reproduced:** B. L. Higgins, D. W. Berry, S. D. Bartlett, H. M. Wiseman & G. J. Pryde, *Entanglement-free Heisenberg-limited phase estimation*, Nature **450**, 393 (2007).
We use its **non-adaptive** variant from the follow-up, B. L. Higgins et al., *Demonstrating Heisenberg-limited unambiguous phase estimation without adaptive measurements*, New J. Phys. **11**, 073023 (2009).

**The claim.** Estimate an unknown phase $\phi$ using $N$ applications ("passes") of a phase-shifting element.
- Independent single passes give the **standard quantum limit (SQL)**, $\Delta\phi \propto 1/\sqrt N$: the familiar averaging of noise.
- Passing one probe through the element $m = 1, 2, 4, \dots$ times, and combining the results cleverly, reaches the **Heisenberg limit**, $\Delta\phi \propto 1/N$. No entanglement is needed, just repeated passes of a single qubit.

**Builds on:** 01 (I/Q via Z and Y measurements, shot noise) · 02 (barriers keep each pass a real pulse) · 04 (feed-forward, for the adaptive version) · 07 (phase estimation, the $2^k$ ladder) · 08 (T1/T2, i.e. contrast loss) · 09A (best-qubit selection).

**The radar picture:**

| Phase estimation | Radar |
|---|---|
| unknown phase $\phi$ per pass | Doppler phase shift per pulse, $2\pi f_D T$ |
| $m$ passes before measuring | coherent processing interval (CPI) of $m$ pulses |
| measuring $\cos m\phi$ and $\sin m\phi$ | I/Q samples |
| larger $m$ is more precise but repeats every $2\pi/m$ | longer CPI gives finer Doppler resolution but has blind speeds / ambiguities |
| combining $m = 1, 2, 4, \dots$ | **staggered PRFs / multiple CPIs** to resolve ambiguity |
| too few repetitions at small $m$ | wrong ambiguity lobe picked (gross error) |
| decoherence limits the largest useful $m$ | target/clutter decorrelation limits the CPI |

## 1. The probe: m passes, then I/Q readout

**Theory: one qubit, m passes.**
- The "unknown element" is a rotation $R_X(\phi)$. Applying it $m$ times gives $R_X(m\phi)$, which moves the Bloch vector from $(0,0,1)$ to $(0, -\sin m\phi, \cos m\phi)$.
- **I channel:** measure $Z$: $\Pr(0) = (1+\cos m\phi)/2$.
- **Q channel:** measure $Y$ (apply $S^\dagger$ then $H$, then measure $Z$): $\Pr(0) = (1-\sin m\phi)/2$.

Together, I and Q fix $m\phi$ modulo $2\pi$, exactly like I/Q samples fix a phase without the ± ambiguity of a single channel.

**Why barriers:** the transpiler would merge $m$ consecutive $R_X(\phi)$ into a single rotation, which would make the passes "free". The `barrier` between passes forces each pass to be a real physical operation (2 `sx` pulses). That's the honest resource count: $m$ passes cost $m$ times the time and error.

**This cell:** builds `pe_circuit(m, quad)` with $\phi$ as a `Parameter`, and checks both channels against the formulas with `Statevector`.


```python
from IPython.display import display
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector

phi = Parameter("φ")

def pe_circuit(m, quad, measure=True):
    qc = QuantumCircuit(1, 1 if measure else 0)
    for _ in range(m):
        qc.rx(phi, 0)
        qc.barrier()
    if quad == "Q":                       # measure Y: S† then H maps |+i> -> |0>
        qc.sdg(0); qc.h(0)
    if measure:
        qc.measure(0, 0)
    return qc

def p0_model(m, quad, ph):
    return (1 + np.cos(m * ph)) / 2 if quad == "I" else (1 - np.sin(m * ph)) / 2

for m, quad, ph in ((1, "I", 0.7), (4, "Q", 0.7), (8, "I", 2.3), (8, "Q", 2.3)):
    sv = Statevector(pe_circuit(m, quad, measure=False).assign_parameters({phi: ph}))
    print(f"m = {m}, {quad}: Statevector P(0) = {sv.probabilities()[0]:.6f}   formula {p0_model(m, quad, ph):.6f}")
display(pe_circuit(3, "Q").draw("mpl"))
```

    m = 1, I: Statevector P(0) = 0.882421   formula 0.882421
    m = 4, Q: Statevector P(0) = 0.332506   formula 0.332506
    m = 8, I: Statevector P(0) = 0.950320   formula 0.950320
    m = 8, Q: Statevector P(0) = 0.717283   formula 0.717283
    


    
![png](12_heisenberg_phase_estimation_files/12_heisenberg_phase_estimation_3_1.png)
    


## 2. Ambiguity, and how staggered CPIs remove it

**Theory: the likelihood.**
- After $n_0$ zeros and $n_1$ ones in channel $(m, q)$, the log-likelihood of a candidate phase $\phi'$ is $n_0\log p_{m,q}(\phi') + n_1\log(1-p_{m,q}(\phi'))$.
- One level $m$ alone gives a likelihood with **$m$ identical peaks**, spaced $2\pi/m$ apart. That's the ambiguity of a long CPI.
- Adding levels multiplies the likelihoods (sums the logs). Only the true peak lines up across all levels, as in multi-PRF ambiguity resolution.
- **Estimate:** the circular mean of the posterior, $\hat\phi = \arg\sum_{\phi'} L(\phi')\,e^{i\phi'}$ on a fine grid.

**This cell:** for a true $\phi = 1.0$, simulates $M = 20$ shots per channel at $m = 1, 2, 4, 8, 16$, and plots the likelihood of each level alone and of their product.


```python
GRID = np.linspace(0, 2 * np.pi, 8192, endpoint=False)
rng = np.random.default_rng(12)

def loglik_table(ms):
    """Rows: (m, I), (m, Q) for each m. Returns log p and log(1-p) on GRID."""
    P = np.array([p0_model(m, q, GRID) for m in ms for q in ("I", "Q")])
    P = np.clip(P, 1e-4, 1 - 1e-4)
    return np.log(P), np.log(1 - P)

phi_true, M_demo, ms_demo = 1.0, 20, [1, 2, 4, 8, 16]
L0, L1 = loglik_table(ms_demo)
n0 = np.array([rng.binomial(M_demo, p0_model(m, q, phi_true)) for m in ms_demo for q in ("I", "Q")])
ll_rows = n0[:, None] * L0 + (M_demo - n0)[:, None] * L1

fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
for i, m in enumerate(ms_demo):
    ll = ll_rows[2 * i] + ll_rows[2 * i + 1]
    axes[0].plot(GRID, np.exp(ll - ll.max()), label=f"m = {m} alone")
total = ll_rows.sum(0)
axes[1].plot(GRID, np.exp(total - total.max()), "k")
for ax in axes:
    ax.axvline(phi_true, c="r", ls=":", lw=1); ax.grid(alpha=.3)
axes[0].legend(fontsize=8, ncol=5); axes[0].set_ylabel("likelihood")
axes[0].set_title("each CPI length alone: m ambiguous peaks")
axes[1].set_title("all levels combined: one unambiguous peak"); axes[1].set_xlabel("candidate φ")
plt.tight_layout(); plt.show()
w = np.exp(total - total.max())
print(f"true φ = {phi_true}, estimate = {np.angle(w @ np.exp(1j * GRID)) % (2 * np.pi):.4f}")
```


    
![png](12_heisenberg_phase_estimation_files/12_heisenberg_phase_estimation_6_0.png)
    


    true φ = 1.0, estimate = 0.9932
    

## 3. The scaling law: SQL vs Heisenberg (ideal simulation)

**Theory: the protocol and the error measure.**
- **Levels:** $m_k = 2^k$ for $k = 0..K-1$. Each level gets $M_k = G + F\,(K-1-k)$ shots per channel, so coarse levels get **more** repetitions. A wrong lobe at a coarse level ruins everything finer (Higgins et al. 2009).
- **Resources:** total passes $N = \sum_k 2\,M_k\,m_k$ (2 channels).
- **Error measure:** the papers' **Holevo variance**, $V_H = \lvert\langle e^{i(\hat\phi-\phi)}\rangle\rvert^{-2} - 1$, averaged over random true phases. We plot $\Delta\phi = \sqrt{V_H}$.
- **Baselines:**
  - SQL: $m = 1$ only, so $\Delta\phi \approx 1/\sqrt N$.
  - Heisenberg: $\Delta\phi \approx \pi/N$ (a constant factor away from the ultimate bound).

**Choosing G and F (from building this notebook):**
- $(G, F) = (3, 2)$ keeps $N\Delta\phi$ flat, at about 6–7, up to $N \approx 1200$.
- $(2, 1)$ is cheaper but occasionally picks the wrong lobe, so $N\Delta\phi$ jumps around.

**This cell:**
- Simulates 3,000 estimation trials per $K = 1..7$ for both schedules, plus the SQL baseline.
- Plots $\Delta\phi$ against $N$ on log-log axes.


```python
def estimate(n0, n1, ms):
    """Posterior circular-mean estimates for a batch of trials (rows of n0, n1)."""
    L0, L1 = loglik_table(ms)
    ll = n0 @ L0 + n1 @ L1
    w = np.exp(ll - ll.max(1, keepdims=True))
    return np.angle(w @ np.exp(1j * GRID))

def holevo_dphi(est, truth):
    return np.sqrt(abs(np.mean(np.exp(1j * (est - truth))))**-2 - 1)

def schedule(K, G, F):
    ms = [2**k for k in range(K)]
    Ms = [G + F * (K - 1 - k) for k in range(K)]
    return ms, Ms, 2 * sum(a * b for a, b in zip(ms, Ms))

def ideal_trials(K, G, F, trials=3000):
    ms, Ms, N = schedule(K, G, F)
    truth = rng.uniform(0, 2 * np.pi, trials)
    p = np.stack([p0_model(m, q, truth) for m in ms for q in ("I", "Q")], 1)
    shots = np.repeat(Ms, 2)
    n0 = rng.binomial(shots, p)
    return N, holevo_dphi(estimate(n0, shots - n0, ms), truth)

def ideal_sql(Mq, trials=3000):
    truth = rng.uniform(0, 2 * np.pi, trials)
    p = np.stack([p0_model(1, q, truth) for q in ("I", "Q")], 1)
    n0 = rng.binomial(Mq, p)
    return 2 * Mq, holevo_dphi(estimate(n0, Mq - n0, [1]), truth)

KS = range(1, 8)
curves = {f"Heisenberg protocol (G, F) = {gf}": [ideal_trials(K, *gf) for K in KS] for gf in ((3, 2), (2, 1))}
curves["SQL: single passes"] = [ideal_sql(Mq) for Mq in (3, 6, 12, 25, 50, 100, 300)]
Ns = np.logspace(0.5, 3.3, 50)
for name, pts in curves.items():
    plt.loglog(*zip(*pts), "o-", label=name)
plt.loglog(Ns, 1 / np.sqrt(Ns), "k:", lw=1, label="1/√N")
plt.loglog(Ns, np.pi / Ns, "k--", lw=1, label="π/N")
plt.xlabel("total passes N"); plt.ylabel("Δφ (Holevo)"); plt.grid(alpha=.3, which="both"); plt.legend(fontsize=8)
plt.title("SQL vs Heisenberg scaling (ideal)"); plt.show()
for name, pts in curves.items():
    print(name + ":", "  ".join(f"N={N}: NΔφ={N * d:.1f}" if "SQL" not in name else f"N={N}: √NΔφ={np.sqrt(N) * d:.2f}" for N, d in pts))
```


    
![png](12_heisenberg_phase_estimation_files/12_heisenberg_phase_estimation_9_0.png)
    


    Heisenberg protocol (G, F) = (3, 2): N=6: NΔφ=3.2  N=22: NΔφ=5.0  N=58: NΔφ=6.7  N=134: NΔφ=6.1  N=290: NΔφ=6.5  N=606: NΔφ=7.2  N=1242: NΔφ=7.2
    Heisenberg protocol (G, F) = (2, 1): N=4: NΔφ=2.8  N=14: NΔφ=4.4  N=36: NΔφ=7.3  N=82: NΔφ=9.5  N=176: NΔφ=7.7  N=366: NΔφ=15.2  N=748: NΔφ=10.3
    SQL: single passes: N=6: √NΔφ=1.33  N=12: √NΔφ=1.20  N=24: √NΔφ=1.16  N=50: √NΔφ=1.15  N=100: √NΔφ=1.08  N=200: √NΔφ=1.06  N=600: √NΔφ=1.04
    

## 4. Taking it to hardware: pools of shots, resampled into trials

**Theory: an efficient experiment design.**
Running thousands of independent estimation trials on hardware would cost far too much. Instead:
1. Choose 24 true phases $\phi_j$ spread over $[0, 2\pi)$.
2. For each $\phi_j$, each level $m \in \{1, 2, \dots, 64\}$ and each channel (I/Q), record a **pool of 150 shots**. That's one PUB per $(m, q)$ with 24 parameter values: 14 PUBs, 336 circuit executions.
3. Build each "trial" by drawing $M_k$ shots *without replacement* from the pools, then run the estimator.

Draws overlap between trials, so trials are not fully independent. With $M_k \le 15$ out of 150 that effect is small. The SQL baseline uses at most 48 of 150 shots. We use 150 resampled trials per phase, 3,600 per point.

**A statistical warning.** The Holevo variance is dominated by rare **gross errors**, where a coarse level picks the wrong lobe, so a handful of such trials can lift a single point well above the trend. When this notebook was built, 60 trials per phase gave a spike at $N = 290$ even for ideal data. Read the curves as trends, not point by point.

**What noise should do:**
- Each pass costs 2 `sx` pulses, so $m = 64$ is 128 pulses (notebook 10 found a noise floor near 26–50 pulses).
- Lost contrast makes the likelihood peaks broader and lower, and at high $m$ the I/Q data become nearly uninformative.
- Expect the Heisenberg curve to follow the ideal one at small $N$ and **flatten** once $m$ is large enough for decoherence to dominate. That's the coherence-time (CPI) limit.

**Qubit choice:** the best single qubit by readout + `sx` error (as in notebook 10).

**This cell:**
- Defines the pool format and the resampling trial builder.
- Makes an *ideal* pool set with the same shape, to check that the resampling pipeline reproduces section 3.


```python
PHIS = 2 * np.pi * (np.arange(24) + 0.37) / 24
LEVELS = [2**k for k in range(7)]               # m = 1 .. 64
QUADS = ("I", "Q")
POOL = 150
G, F = 3, 2
SQL_M = (3, 6, 12, 24, 48)

def ideal_pools():
    """pools[(m, q)] -> bool array (n_phi, POOL), True = outcome 0."""
    return {(m, q): rng.random((len(PHIS), POOL)) < p0_model(m, q, PHIS)[:, None] for m in LEVELS for q in QUADS}

def trials_from_pools(pools, K, reps=150):
    ms, Ms, N = schedule(K, G, F)
    n0, truth = [], []
    for j in range(len(PHIS)):
        for _ in range(reps):
            n0.append([pools[(m, q)][j, rng.choice(POOL, Mk, replace=False)].sum() for m, Mk in zip(ms, Ms) for q in QUADS])
            truth.append(PHIS[j])
    n0 = np.array(n0); shots = np.repeat(Ms, 2)
    return N, holevo_dphi(estimate(n0, shots - n0, ms), np.array(truth))

def sql_from_pools(pools, Mq, reps=150):
    n0, truth = [], []
    for j in range(len(PHIS)):
        for _ in range(reps):
            n0.append([pools[(1, q)][j, rng.choice(POOL, Mq, replace=False)].sum() for q in QUADS])
            truth.append(PHIS[j])
    n0 = np.array(n0)
    return 2 * Mq, holevo_dphi(estimate(n0, Mq - n0, [1]), np.array(truth))

def analyse(pools):
    return [trials_from_pools(pools, K) for K in range(1, len(LEVELS) + 1)], [sql_from_pools(pools, Mq) for Mq in SQL_M]

ideal_hl, ideal_sq = analyse(ideal_pools())
print("ideal pools, Heisenberg:", "  ".join(f"N={N}: NΔφ={N * d:.1f}" for N, d in ideal_hl))
print("ideal pools, SQL:       ", "  ".join(f"N={N}: √NΔφ={np.sqrt(N) * d:.2f}" for N, d in ideal_sq))
```

    ideal pools, Heisenberg: N=6: NΔφ=3.2  N=22: NΔφ=5.0  N=58: NΔφ=6.1  N=134: NΔφ=6.2  N=290: NΔφ=6.8  N=606: NΔφ=7.8  N=1242: NΔφ=6.9
    ideal pools, SQL:        N=6: √NΔφ=1.33  N=12: √NΔφ=1.24  N=24: √NΔφ=1.21  N=48: √NΔφ=1.14  N=96: √NΔφ=1.08
    

**Theory: contrast per level is the diagnostic.**
For each level, the measured I/Q points $(2p_I - 1,\; 1 - 2p_Q)$ should lie on the unit circle at angle $m\phi_j$. Their mean radius is the **contrast** (visibility) $v_m$: 1 for a perfect qubit, shrinking with decoherence and pulse error. In radar terms it's the coherent integration loss. Plotting $v_m$ against $m$ shows directly where the "CPI" stops paying.

**This cell:**
- Defines `pools_from_result` (hardware/FakeFez results → pools) and `plot_all` (scaling plot + contrast plot).
- Rehearses the full experiment on FakeFez.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeFez

CHANNELS = [(m, q) for m in LEVELS for q in QUADS]

def best_qubit(backend):
    props, tgt = backend.properties(), backend.target
    def score(q):
        sx = tgt["sx"].get((q,))
        return props.readout_error(q) + (sx.error if sx is not None and sx.error is not None else 1)
    return min(range(backend.num_qubits), key=score)

def build_pubs(backend):
    q = best_qubit(backend)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, initial_layout=[q], seed_transpiler=7)
    isa = [pm.run(pe_circuit(m, quad)) for m, quad in CHANNELS]
    return q, isa, [(c, PHIS[:, None]) for c in isa]

def pools_from_result(result):
    return {ch: (r.data.c.array[..., 0] & 1) == 0 for ch, r in zip(CHANNELS, result)}

def contrast(pools):
    out = {}
    for m in LEVELS:
        i = 2 * pools[(m, "I")].mean(1) - 1
        qv = 1 - 2 * pools[(m, "Q")].mean(1)
        out[m] = np.mean(np.real(np.exp(-1j * m * PHIS) * (i + 1j * qv)))   # projection on the ideal direction
    return out

def plot_all(sets, title):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    Ns = np.logspace(0.5, 3.3, 50)
    for name, (hl, sq) in sets.items():
        l = ax[0].loglog(*zip(*hl), "o-", label=f"{name}: Heisenberg protocol")[0]
        ax[0].loglog(*zip(*sq), "s--", c=l.get_color(), label=f"{name}: SQL")
    ax[0].loglog(Ns, 1 / np.sqrt(Ns), "k:", lw=1); ax[0].loglog(Ns, np.pi / Ns, "k--", lw=1)
    ax[0].set_xlabel("total passes N"); ax[0].set_ylabel("Δφ (Holevo)"); ax[0].grid(alpha=.3, which="both")
    ax[0].legend(fontsize=7); ax[0].set_title(title)
    for name, pools in sets_pools.items():
        c = contrast(pools); ax[1].semilogx(list(c), list(c.values()), "o-", base=2, label=name)
    ax[1].set_xlabel("passes m"); ax[1].set_ylabel("contrast v_m"); ax[1].set_ylim(0, 1.05); ax[1].grid(alpha=.3)
    ax[1].legend(fontsize=8); ax[1].set_title("coherent-integration loss")
    plt.tight_layout(); plt.show()

fake = FakeFez()
q_f, isa_fake, pubs_fake = build_pubs(fake)
print(f"FakeFez qubit q{q_f}; sx pulses per circuit:", [c.count_ops().get("sx", 0) for c in isa_fake[::2]])
fake_pools = pools_from_result(Sampler(mode=fake).run(pubs_fake, shots=POOL).result())
fake_hl, fake_sq = analyse(fake_pools)
sets_pools = {"ideal": ideal_pools(), "FakeFez": fake_pools}
plot_all({"ideal": (ideal_hl, ideal_sq), "FakeFez": (fake_hl, fake_sq)}, "Rehearsal")
print("FakeFez Heisenberg:", "  ".join(f"N={N}: NΔφ={N * d:.1f}" for N, d in fake_hl))
print("FakeFez contrast:", {m: round(v, 3) for m, v in contrast(fake_pools).items()})
```

    FakeFez qubit q4; sx pulses per circuit: [2, 4, 8, 16, 32, 64, 128]
    


    
![png](12_heisenberg_phase_estimation_files/12_heisenberg_phase_estimation_14_1.png)
    


    FakeFez Heisenberg: N=6: NΔφ=3.4  N=22: NΔφ=5.1  N=58: NΔφ=6.6  N=134: NΔφ=6.2  N=290: NΔφ=6.9  N=606: NΔφ=7.3  N=1242: NΔφ=7.7
    FakeFez contrast: {1: np.float64(0.984), 2: np.float64(0.992), 4: np.float64(1.002), 8: np.float64(0.996), 16: np.float64(0.993), 32: np.float64(0.97), 64: np.float64(0.932)}
    

## 5. Hardware run (one Sampler job)

**This cell:** connects to IBM, picks the least-busy backend and its best qubit, and shows the budget and the estimate (free). 14 PUBs × 24 phases = 336 executions × 150 shots, about 50,000 shots.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
hw = service.least_busy(operational=True, simulator=False)
q_h, isa_hw, pubs_hw = build_pubs(hw)
print(f"{hw.name}: best qubit q{q_h}")
show_usage(service)
estimate_cost(n_circuits=len(CHANNELS) * len(PHIS), shots_per_circuit=POOL);
```

    ibm_fez: best qubit q147
    QPU time used in the last 28 days: 169 s of 600 s (431 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    336 circuits x 150 shots = 50,400 shots -> roughly 17 s of QPU time
    

**This cell:**
- Reloads or submits job `12-hl`. Set `RUN_ON_HARDWARE = True` once; the 60 s cap protects the budget.
- Then compares hardware with ideal and FakeFez: Δφ against N, and contrast against m.
- Records the cost.


```python
RUN_ON_HARDWARE = True   # set True to submit once (the saved label reloads either way)

job, backend_name = run_sampler_cached(service, "12-hl", pubs_hw, run=RUN_ON_HARDWARE, shots=POOL,
                                       max_seconds=60, backend=hw, transpile=False)
if job is not None:
    hw_pools = pools_from_result(job.result())
    hw_hl, hw_sq = analyse(hw_pools)
    sets_pools["hardware"] = hw_pools
    plot_all({"ideal": (ideal_hl, ideal_sq), "FakeFez": (fake_hl, fake_sq), "hardware": (hw_hl, hw_sq)},
             f"Hardware: {backend_name}")
    print(f"{'N':>6} | NΔφ ideal / FakeFez / hardware")
    for (N, a), (_, b), (_, c) in zip(ideal_hl, fake_hl, hw_hl):
        print(f"{N:>6} | {N * a:5.1f} / {N * b:5.1f} / {N * c:5.1f}")
    print("SQL √NΔφ hardware:", [f"{np.sqrt(N) * d:.2f}" for N, d in hw_sq])
    print("contrast hardware:", {m: round(v, 3) for m, v in contrast(hw_pools).items()})
    print_job_cost(job)
```

    Reusing saved job '12-hl' (dcfeje0m0k8s738nng00): no QPU time spent.

    
    


    
![png](12_heisenberg_phase_estimation_files/12_heisenberg_phase_estimation_19_2.png)
    


         N | NΔφ ideal / FakeFez / hardware
         6 |   3.2 /   3.4 /   3.3
        22 |   5.0 /   5.1 /   5.2
        58 |   6.1 /   6.6 /   6.3
       134 |   6.2 /   6.2 /   9.1
       290 |   6.8 /   6.9 /  12.6
       606 |   7.8 /   7.3 /   8.6
      1242 |   6.9 /   7.7 /   9.9
    SQL √NΔφ hardware: ['1.38', '1.27', '1.21', '1.15', '1.11']
    contrast hardware: {1: np.float64(0.982), 2: np.float64(0.961), 4: np.float64(0.938), 8: np.float64(0.914), 16: np.float64(0.97), 32: np.float64(0.919), 64: np.float64(0.87)}
    QPU time charged for this job: 16 s
    Session-log line: hardware `12-hl` on ibm_fez (job `dcfeje0m0k8s738nng00`, ran 2026-12-13 18:53 UTC), cost 16 s.
    

## Conclusions (hardware, 2026-12-13)
**Hardware: ibm_fez q147** (job `12-hl`, 16 s). 24 phases × 14 channels × 150 shots, resampled into 3,600 trials per point.

| N (passes) | NΔφ ideal | NΔφ FakeFez | NΔφ hardware | Δφ hardware (rad) |
|---|---|---|---|---|
| 6 | 3.2 | 3.1 | 3.3 | 0.55 |
| 22 | 5.0 | 5.0 | 5.2 | 0.24 |
| 58 | 6.1 | 5.9 | 6.3 | 0.11 |
| 134 | 6.2 | 6.5 | 9.1 | 0.068 |
| 290 | 6.8 | 7.1 | 12.6 | 0.043 |
| 606 | 7.8 | 7.5 | 8.6 | 0.014 |
| 1242 | 6.9 | 7.9 | 9.9 | **0.0080** |

1. **Beyond the standard limit on real hardware.** A log-log fit of Δφ against N (N ≥ 22) gives a slope of **−0.84** on hardware, against −0.92 ideal and −0.5 for the SQL. At N = 1242 passes the hardware error is 0.0080 rad, against about 0.031 rad for the SQL with the same passes (√NΔφ ≈ 1.1). That's **3.9× better** than plain averaging, and only 1.4× worse than ideal.
2. **The single-pass baseline behaved ideally** (√NΔφ = 1.38 → 1.11, as in simulation), so readout and state preparation on q147 were clean.
3. **Coherent-integration loss is real but mild.** Contrast fell from 0.98 (m = 1) to 0.87 (m = 64). FakeFez predicted 0.97, again too optimistic, as in notebooks 09A and 10. The loss isn't monotonic (0.91 at m = 8, then 0.97 at m = 16), which points to coherent pulse errors interfering, not just decoherence.
4. **The bump at N = 134–290** (NΔφ 9–13) comes from wrong-lobe gross errors at the middle levels, where contrast dipped. It's the multi-PRF failure mode. It recovers at larger N, because the extra levels carry more repetitions at the coarse end of each schedule. A contrast-aware likelihood (exercise 1) should reduce it.
5. **Radar takeaway:** staggered CPI lengths with more repetitions at the coarse levels give an estimate whose error falls like 1/N in total pulses. On this qubit, the CPI could reach at least 64 passes before decoherence started to cost.

## Exercises (free)
1. **Noise-aware estimator:** replace $p = (1 \pm \dots)/2$ in the likelihood by $p = (1 \pm v_m \cdots)/2$, using the measured contrast $v_m$. Does the hardware curve improve at large $N$? This is the radar habit of matching the detector to the real (lossy) signal model.
2. **Coprime "PRFs":** use levels $m \in \{7, 8, 9\}$ instead of powers of 2. Can three coprime levels resolve the ambiguity (Chinese remainder theorem)? What happens with noise?
3. **Cut-off:** find the largest $m$ worth including on hardware, the point where adding a level stops reducing $\Delta\phi$, and relate it to the measured contrast.
4. **Adaptive version (Higgins 2007):** with dynamic circuits (notebook 04) you can choose the next measurement basis from earlier results. Sketch how an `if_test` would rotate the measurement basis by the current estimate.

## Session log
### 2026-12-13
- Notebook created: ambiguity and staggered-CPI demo, ideal SQL vs Heisenberg scaling, schedule $(G, F) = (3, 2)$ ($N\Delta\phi \approx$ 6–7, flat up to $N \approx 1200$), pool-resampling design, FakeFez rehearsal with contrast vs $m$. Hardware job `12-hl` prepared (14 PUBs × 24 phases × 150 shots); ran later the same day (see below).
- **Hardware:** `12-hl` on ibm_fez q147 (job `dcfeje0m0k8s738nng00`, ran 18:53 UTC), cost 16 s.
  - Log-log slope −0.84 (ideal −0.92, SQL −0.5); Δφ = 0.0080 rad at N = 1242, 3.9× below the SQL.
  - Contrast 0.98 → 0.87 from m = 1 to m = 64, against 0.97 at m = 64 on FakeFez.
  - Gross-error bump at N = 134–290.
- 2026-12-13 (maintenance): circuit drawing in section 1 changed from ASCII text to a Matplotlib diagram. Re-executed; the saved hardware job reloaded at no QPU cost.
