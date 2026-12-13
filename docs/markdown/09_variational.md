# 09 · Variational algorithms: VQE and QAOA
**Goal:** learn the *hybrid* quantum-classical approach that today's noisy chips are built around. A short parameterized circuit runs on the quantum computer, and a classical optimizer tunes its parameters.
Two flagship examples:
- **VQE** for the ground-state energy of the H₂ molecule;
- **QAOA** for the MaxCut graph problem.

**The budget rule:** an optimizer needs hundreds of circuit evaluations, which would use up the whole QPU budget. So **every optimization runs on the simulator**, and the hardware only evaluates the final, optimized circuits.

Plan: the variational principle → the H₂ Hamiltonian → VQE (ansatz, optimizer, convergence) → QAOA for MaxCut (cost Hamiltonian, the p = 1 landscape, p = 2) → FakeFez → hardware: VQE energy at resilience levels 0 and 1, and QAOA samples against random guessing.
Everything is free except the last section, which is switched off by default.

**Why this matters for the capstone (notebooks 10–12):**
- **QSP design (10) is a variational problem.** Choosing the phases means minimizing a cost function over circuit parameters with a classical optimizer, just as VQE does, and with the same **local minima**. QSP needed 20 random restarts for the same reason.
- **QAOA has the QSP structure:** it alternates two kinds of rotation (cost and mixer) with tunable angles, just as QSP alternates signal and phase rotations.
- An energy as a **weighted sum of Pauli terms** is what 09A takes apart, term by term, to find the faulty qubit.
- The hardware VQE result here (+91.5 mHa, far worse than FakeFez) started the qubit-selection method used in every capstone.

## 1. The variational principle and the H₂ Hamiltonian

**Theory: why minimizing works.**
For any Hamiltonian $H$ (the energy observable) and *any* state $|\psi(\theta)\rangle$, the expected energy is at least the ground-state energy:

$$E(\theta) = \langle\psi(\theta)|H|\psi(\theta)\rangle \;\ge\; E_0 .$$

So you can prepare a parameterized state, measure $E(\theta)$ (an Estimator job, notebook 03), and let a classical optimizer push $\theta$ downhill. The lowest value it finds is an **upper bound** on $E_0$, and it's close to $E_0$ if the circuit (the **ansatz**) can express the ground state.

**The H₂ molecule.** Quantum chemistry software turns a molecule into a qubit Hamiltonian, a weighted sum of Pauli strings.
For H₂ in the minimal STO-3G basis at the equilibrium bond length (0.735 Å), the parity mapping with two-qubit reduction gives a 2-qubit Hamiltonian with five terms. These are the standard published coefficients, in hartree (Ha):

$$H = -1.0524\,II + 0.3979\,IZ - 0.3979\,ZI - 0.0113\,ZZ + 0.1809\,XX .$$

The total molecular energy adds the constant repulsion between the two nuclei, 0.7200 Ha.
**Chemical accuracy** means getting within 1.6 mHa (1 kcal/mol) of the exact answer.

**This cell:** builds $H$ as a `SparsePauliOp` and diagonalizes its 4×4 matrix exactly. That's possible only because it's tiny; this exact answer is the target for VQE.


```python
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp

H2 = SparsePauliOp.from_list([
    ("II", -1.052373245772859), ("IZ", 0.39793742484318045), ("ZI", -0.39793742484318045),
    ("ZZ", -0.01128010425623538), ("XX", 0.18093119978423156)])
E_NUC = 0.7199689944489797                         # nuclear repulsion (Ha)

evals, evecs = np.linalg.eigh(H2.to_matrix())
E0 = evals[0]
print(f"electronic ground-state energy: {E0:.6f} Ha")
print(f"total H2 energy:                {E0 + E_NUC:.6f} Ha")
print("ground state amplitudes (|00>, |01>, |10>, |11>):", np.round(evecs[:, 0].real, 4))
```

    electronic ground-state energy: -1.857275 Ha
    total H2 energy:                -1.137306 Ha
    ground state amplitudes (|00>, |01>, |10>, |11>): [ 0.      0.9938 -0.1115 -0.    ]
    

## 2. VQE: ansatz, optimizer, convergence

**Theory: choosing the ansatz.**
- A **hardware-efficient ansatz** uses layers of single-qubit rotations and CZ/CX gates that fit the chip. It's cheap, but it isn't built from chemistry.
- A **chemistry ansatz** (UCCSD, *unitary coupled cluster*) is built from the physics, but is much deeper.
- For 2 qubits with real amplitudes (the ground state above is real), RY on each qubit, a CX, then RY on each again can reach any real 2-qubit state. That's 4 parameters and 1 CX.

**The optimizer.** COBYLA is a derivative-free method that needs only energy values, which suits noisy measurements. Gradient methods need more evaluations per step, since each gradient component costs extra circuits (the *parameter-shift rule*).

**Pitfalls at scale:**
- **barren plateaus**: in big random ansätze the gradients vanish exponentially;
- **local minima**;
- **shot noise** flattening the landscape.
Keeping ansätze shallow and problem-inspired helps.

**This cell:** builds the ansatz and runs COBYLA on the exact `StatevectorEstimator`, recording the energy at every step, from a fixed random starting point.


```python
from scipy.optimize import minimize
from qiskit.primitives import StatevectorEstimator

theta = ParameterVector("θ", 4)
ansatz = QuantumCircuit(2)
ansatz.ry(theta[0], 0); ansatz.ry(theta[1], 1)
ansatz.cx(0, 1)
ansatz.ry(theta[2], 0); ansatz.ry(theta[3], 1)

exact_est = StatevectorEstimator()
history = []

def energy(params):
    e = exact_est.run([(ansatz, H2, params)]).result()[0].data.evs.item()
    history.append(e)
    return e

rng = np.random.default_rng(7)
x0 = rng.uniform(-np.pi, np.pi, 4)
opt = minimize(energy, x0, method="COBYLA", options={"maxiter": 300, "rhobeg": 0.5})
theta_opt = opt.x
print(f"VQE energy: {opt.fun:.6f} Ha after {len(history)} evaluations;  exact {E0:.6f} Ha;  "
      f"error {1000 * (opt.fun - E0):.3f} mHa  (chemical accuracy: 1.6 mHa)")
plt.plot(history, lw=1)
plt.axhline(E0, color="k", ls=":", label="exact ground state")
plt.axhspan(E0, E0 + 0.0016, color="C2", alpha=.3, label="chemical accuracy")
plt.xlabel("energy evaluation"); plt.ylabel("E (Ha)"); plt.legend(); plt.grid(alpha=.3)
plt.title("VQE convergence (exact simulator)"); plt.show()
ansatz.draw("mpl")
```

    VQE energy: -1.857275 Ha after 68 evaluations;  exact -1.857275 Ha;  error 0.000 mHa  (chemical accuracy: 1.6 mHa)
    


    
![png](09_variational_files/09_variational_6_1.png)
    





    
![png](09_variational_files/09_variational_6_2.png)
    



**Theory: how many measurements does a hardware energy need?**
On hardware every energy is an *estimate* built from shots. The Estimator groups $H$'s terms by measurement basis: $IZ$, $ZI$ and $ZZ$ share one circuit, $XX$ needs another, and $II$ is just a constant.
If each term has standard error $\sigma$, the energy's error is about $\sigma\sqrt{\sum_i c_i^2}$ over the non-constant coefficients $c_i$.
Reaching chemical accuracy (1.6 mHa) with $\sigma \approx 1/\sqrt{\text{shots}}$ needs tens of thousands of shots per circuit, and that's *per optimizer step*. That's why optimizing on hardware would use up the budget.

**This cell:** for several shot counts, computes the energy's statistical error and how many shots per circuit chemical accuracy would need.


```python
c = np.array([abs(coef) for p, coef in zip(H2.paulis.to_labels(), H2.coeffs.real) if p != "II"])
for shots in (1_000, 4_444, 10_000, 100_000):
    print(f"{shots:>7} shots per circuit -> energy error ≈ {1000 * np.sqrt((c**2).sum()) / np.sqrt(shots):.2f} mHa")
need = (np.sqrt((c**2).sum()) / 0.0016) ** 2
print(f"chemical accuracy (1.6 mHa) needs ≈ {need:,.0f} shots per circuit, before any hardware noise")
```

       1000 shots per circuit -> energy error ≈ 18.70 mHa
       4444 shots per circuit -> energy error ≈ 8.87 mHa
      10000 shots per circuit -> energy error ≈ 5.91 mHa
     100000 shots per circuit -> energy error ≈ 1.87 mHa
    chemical accuracy (1.6 mHa) needs ≈ 136,551 shots per circuit, before any hardware noise
    

## 3. QAOA for MaxCut

**Theory: optimization as a ground-state problem.**
**MaxCut:** split a graph's nodes into two groups so that as many edges as possible cross between the groups. It's NP-hard in general. Encode each node as a qubit (0 = group A, 1 = group B). An edge $(i, j)$ is cut when its bits differ, so the number of cut edges is

$$C = \sum_{(i,j)} \tfrac12\left(1 - Z_i Z_j\right).$$

Maximizing $C$ is the same as finding the ground state of $-C$.

**QAOA** (Farhi, Goldstone, Gutmann, 2014) alternates two operations $p$ times, starting from $|{+}\rangle^{\otimes n}$ (every cut at once):
- the **cost layer** $e^{-i\gamma C}$: an `rzz` gate on every edge, which adds phases that depend on the cut value;
- the **mixer layer** $e^{-i\beta \sum_i X_i}$: an `rx` on every qubit, which lets amplitude flow between cuts.

The $2p$ angles $(\gamma_k, \beta_k)$ are tuned to maximize $\langle C\rangle$. As $p \to \infty$, QAOA can find the optimum exactly; the open research question is whether small $p$ ever beats the best classical algorithms.

The **approximation ratio** $\langle C\rangle / C_{\max}$ measures quality: random guessing gives $\tfrac{\#\text{edges}}{2} / C_{\max}$.

**This cell:** defines a 5-node graph with 6 edges, finds the maximum cut by checking all 32 assignments, and draws the graph with one optimal cut.


```python
import rustworkx as rx
from rustworkx.visualization import mpl_draw

N_NODES = 5
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)]

def cut_value(bits):
    """bits: a bitstring as printed by Qiskit (node 0 is the rightmost character)."""
    return sum(bits[-1 - i] != bits[-1 - j] for i, j in EDGES)

all_bits = [format(k, f"0{N_NODES}b") for k in range(2**N_NODES)]
C_MAX = max(cut_value(b) for b in all_bits)
optimal = sorted(b for b in all_bits if cut_value(b) == C_MAX)
print(f"maximum cut = {C_MAX} of {len(EDGES)} edges, reached by {len(optimal)} assignments: {optimal}")
print(f"random guessing: expected cut {len(EDGES) / 2}, ratio {len(EDGES) / 2 / C_MAX:.3f}")

g = rx.PyGraph(); g.add_nodes_from(range(N_NODES)); g.add_edges_from_no_data(EDGES)
best = optimal[0]
mpl_draw(g, pos=rx.circular_layout(g), with_labels=True, labels=str, node_size=600,
         node_color=["C1" if best[-1 - i] == "1" else "C0" for i in range(N_NODES)])
plt.title(f"one maximum cut ({best}): orange vs blue, {C_MAX} edges cut"); plt.show()
```

    maximum cut = 5 of 6 edges, reached by 4 assignments: ['01001', '01011', '10100', '10110']
    random guessing: expected cut 3.0, ratio 0.600
    


    
![png](09_variational_files/09_variational_11_1.png)
    


**Theory: the p = 1 landscape.**
With one layer there are only two angles, so the whole landscape $\langle C\rangle(\gamma, \beta)$ can be plotted. It's periodic, and has symmetric copies of its peaks.
In general, landscapes for bigger $p$ can't be scanned like this, which is why we need an optimizer, and good starting points.

**This cell:** builds the QAOA circuit for any $p$ and the observable $\sum Z_iZ_j$. It evaluates $\langle C\rangle$ on a 50 × 50 grid of $(\gamma, \beta)$ in a **single** Estimator call (broadcasting 2,500 parameter sets), and plots the landscape.


```python
from qiskit.circuit import Parameter

def qaoa(p, measure=False):
    gammas, betas = ParameterVector("γ", p), ParameterVector("β", p)
    qc = QuantumCircuit(N_NODES)
    qc.h(range(N_NODES))
    for k in range(p):
        for i, j in EDGES:
            qc.rzz(2 * gammas[k], i, j)            # cost layer
        qc.rx(2 * betas[k], range(N_NODES))        # mixer layer
    if measure:
        qc.measure_all()
    return qc

ZZ_SUM = SparsePauliOp.from_sparse_list([("ZZ", [i, j], 1.0) for i, j in EDGES], num_qubits=N_NODES)

def expected_cut(zz_sum):
    return (len(EDGES) - zz_sum) / 2              # C = sum (1 - Z_i Z_j) / 2

gs, bs = np.linspace(0, np.pi, 50), np.linspace(0, np.pi / 2, 50)
grid = np.array([[[gm, bt] for gm in gs] for bt in bs])          # shape (50, 50, 2)
qc1 = qaoa(1)
# parameters are ordered alphabetically by name: β[0], γ[0]  -> swap the grid's columns
landscape = expected_cut(exact_est.run([(qc1, ZZ_SUM, grid[..., ::-1])]).result()[0].data.evs)
print("circuit parameters:", qc1.parameters)
plt.imshow(landscape, origin="lower", extent=(0, np.pi, 0, np.pi / 2), aspect="auto", cmap="viridis")
plt.colorbar(label="⟨C⟩ (expected cut)")
plt.xlabel("γ"); plt.ylabel("β"); plt.title(f"QAOA p = 1 landscape (max cut = {C_MAX})"); plt.show()
print(f"best grid point: ⟨C⟩ = {landscape.max():.3f}, ratio {landscape.max() / C_MAX:.3f}")
```

    circuit parameters: ParameterView([ParameterVectorElement(β[0]), ParameterVectorElement(γ[0])])
    


    
![png](09_variational_files/09_variational_13_1.png)
    


    best grid point: ⟨C⟩ = 4.110, ratio 0.822
    

**Theory: optimizing p = 1 and p = 2.**
- Start p = 1 from the best grid point.
- For p = 2, a common trick (*interpolation*) starts from the p = 1 angles, repeated. Good starting points matter more as $p$ grows.
- Deeper QAOA expresses more, so $\langle C\rangle$ should rise, but on hardware each layer adds 6 `rzz` gates (each 2 CZs, plus routing for the triangle).

**This cell:** optimizes both with COBYLA on the exact simulator. It then samples the optimized circuits (Aer's ideal Sampler) and reports the approximation ratio, P(an optimal cut), and the most frequent bitstrings.


```python
from qiskit_aer.primitives import SamplerV2 as AerSampler

def neg_cut(params, qc):
    return -expected_cut(exact_est.run([(qc, ZZ_SUM, params)]).result()[0].data.evs.item())

bi, gi = np.unravel_index(np.argmax(landscape), landscape.shape)
starts = {1: np.array([bs[bi], gs[gi]]),                          # [β0, γ0]
          2: None}
params_opt = {}
for p in (1, 2):
    qc = qaoa(p)
    x0 = starts[p] if p == 1 else np.repeat(params_opt[1], 2)      # [β0, β1, γ0, γ1]
    res = minimize(neg_cut, x0, args=(qc,), method="COBYLA", options={"maxiter": 400, "rhobeg": 0.3})
    params_opt[p] = res.x
    print(f"p = {p}: ⟨C⟩ = {-res.fun:.3f}  (ratio {-res.fun / C_MAX:.3f})  in {res.nfev} evaluations")

SHOTS = 4000

def sample_report(counts, label):
    shots = sum(counts.values())
    mean_cut = sum(cut_value(b) * c for b, c in counts.items()) / shots
    p_opt = sum(c for b, c in counts.items() if b in optimal) / shots
    top = sorted(counts.items(), key=lambda x: -x[1])[:4]
    print(f"{label:<26} ratio {mean_cut / C_MAX:.3f} | P(optimal cut) {p_opt:.3f} | top {top}")
    return mean_cut / C_MAX, p_opt

baseline = QuantumCircuit(N_NODES); baseline.h(range(N_NODES)); baseline.measure_all()   # random guessing
qaoa_circuits = {"random guess (H only)": baseline,
                 "QAOA p=1": qaoa(1, True).assign_parameters(params_opt[1]),
                 "QAOA p=2": qaoa(2, True).assign_parameters(params_opt[2])}
ideal_res = AerSampler(seed=1).run(list(qaoa_circuits.values()), shots=SHOTS).result()
ideal_q = {name: sample_report(r.data.meas.get_counts(), name) for name, r in zip(qaoa_circuits, ideal_res)}
```

    p = 1: ⟨C⟩ = 4.110  (ratio 0.822)  in 28 evaluations
    

    p = 2: ⟨C⟩ = 4.623  (ratio 0.925)  in 73 evaluations
    random guess (H only)      ratio 0.601 | P(optimal cut) 0.125 | top [('11110', 146), ('00010', 146), ('11010', 146), ('11000', 137)]
    QAOA p=1                   ratio 0.818 | P(optimal cut) 0.406 | top [('01011', 420), ('01001', 410), ('10110', 400), ('10100', 392)]
    QAOA p=2                   ratio 0.922 | P(optimal cut) 0.697 | top [('10100', 743), ('01011', 711), ('01001', 685), ('10110', 650)]
    

## 4. Rehearse on FakeFez (free)

**Theory: noise on variational circuits.**
- Noise pulls every expectation value towards zero: the energy rises above the true minimum, and QAOA's samples drift towards random cuts.
- Variational algorithms are *somewhat* resilient, because the optimizer can partly compensate. But here the parameters are fixed in advance on an ideal simulator, so FakeFez shows the plain effect of noise.

**This cell:** transpiles the optimized VQE circuit and the three QAOA circuits for FakeFez. It evaluates the VQE energy (raw, `BackendEstimatorV2`) and samples the QAOA circuits (runtime Sampler), and reports the energy error in mHa and the QAOA metrics.


```python
from qiskit.primitives import BackendEstimatorV2
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
pm_fake = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=7)
PRECISION = 0.015                                    # ~4,400 shots per circuit

vqe_final = ansatz.assign_parameters(theta_opt)
isa_vqe = pm_fake.run(vqe_final)
fake_E = BackendEstimatorV2(backend=AerSimulator.from_backend(fake), options={"default_precision": PRECISION}) \
    .run([(isa_vqe, H2.apply_layout(isa_vqe.layout))]).result()[0]
print(f"VQE on FakeFez (raw): E = {fake_E.data.evs.item():.4f} ± {fake_E.data.stds.item():.4f} Ha  "
      f"(exact {E0:.4f}; error {1000 * (fake_E.data.evs.item() - E0):+.1f} mHa)\n")

isa_qaoa = [pm_fake.run(c) for c in qaoa_circuits.values()]
print("QAOA CZ counts:", {n: c.count_ops().get("cz", 0) for n, c in zip(qaoa_circuits, isa_qaoa)})
fake_res = Sampler(mode=fake).run(isa_qaoa, shots=SHOTS).result()
fake_q = {name: sample_report(r.data.meas.get_counts(), name) for name, r in zip(qaoa_circuits, fake_res)}
```

    VQE on FakeFez (raw): E = -1.8412 ± 0.0061 Ha  (exact -1.8573; error +16.0 mHa)
    
    QAOA CZ counts: {'random guess (H only)': 0, 'QAOA p=1': 19, 'QAOA p=2': 41}
    

    random guess (H only)      ratio 0.599 | P(optimal cut) 0.120 | top [('11000', 144), ('00000', 143), ('00100', 142), ('11100', 138)]
    QAOA p=1                   ratio 0.809 | P(optimal cut) 0.389 | top [('10110', 420), ('10100', 384), ('01011', 381), ('01001', 371)]
    QAOA p=2                   ratio 0.880 | P(optimal cut) 0.606 | top [('10100', 623), ('01011', 613), ('01001', 604), ('10110', 584)]
    

## 5. On real hardware (three small jobs)

**The plan:**
- **`09-vqe-raw`** and **`09-vqe-final`:** the optimized VQE circuit, evaluated by the Estimator at resilience level 0 (raw) and level 1 (TREX readout mitigation). Same circuit; only the mitigation differs. Precision 0.015: 2 measurement bases × about 4,400 shots each.
- **`09-qaoa`:** a Sampler job with the three QAOA circuits (random baseline, p = 1, p = 2), 4,000 shots each.

**Cost.** Roughly 5 s + 6 s (level 1 costs a little more; notebook 08 measures how much) + 6 s, so about **15–20 s** in total.

**This cell:** connects (free), shows the budget and prints the estimates.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, estimate_cost, run_sampler_cached, run_estimator_cached, print_job_cost

service = QiskitRuntimeService()
show_usage(service)
print("each VQE job:"); estimate_cost(2, int(np.ceil(1 / PRECISION**2)))
print("09-qaoa:"); estimate_cost(len(qaoa_circuits), SHOTS);
```

    QPU time used in the last 28 days: 91 s of 600 s (509 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    each VQE job:
    2 circuits x 4445 shots = 8,890 shots -> roughly 5 s of QPU time
    09-qaoa:
    3 circuits x 4000 shots = 12,000 shots -> roughly 6 s of QPU time
    

**This cell:** transpiles the VQE circuit against the **live** chip, then reloads or submits the two VQE jobs (set the switches), and prints each energy with its error relative to the exact value.

**What to look for:** how far is the raw energy from exact (in mHa)? How much does TREX recover? Is either within chemical accuracy (1.6 mHa)?


```python
RUN_VQE = {0: False, 1: False}     # resilience level -> submit? (saved labels reload either way)
VQE_LABELS = {0: "09-vqe-raw", 1: "09-vqe-final"}

hw = service.least_busy(operational=True, simulator=False)       # free: picks a chip, sends nothing
pm_hw = generate_preset_pass_manager(optimization_level=3, backend=hw, seed_transpiler=7)
hw_vqe = pm_hw.run(vqe_final)
hw_pub = [(hw_vqe, H2.apply_layout(hw_vqe.layout))]

for level, run in RUN_VQE.items():
    job, backend_name = run_estimator_cached(service, VQE_LABELS[level], hw_pub, run=run, precision=PRECISION,
                                             resilience_level=level, max_seconds=45, backend=hw, transpile=False)
    if job is not None:
        r = job.result()[0]
        e, s = r.data.evs.item(), r.data.stds.item()
        print(f"{backend_name}, level {level}: E = {e:.4f} ± {s:.4f} Ha  ->  error {1000 * (e - E0):+.1f} mHa "
              f"(total molecular energy {e + E_NUC:.4f} Ha vs exact {E0 + E_NUC:.4f})")
        print_job_cost(job)
```

    Reusing saved job '09-vqe-raw' (dcfd7clorb1c738v2qlg): no QPU time spent.
    

    ibm_fez, level 0: E = -1.7658 ± 0.0050 Ha  ->  error +91.5 mHa (total molecular energy -1.0458 Ha vs exact -1.1373)
    QPU time charged for this job: 5 s
    Session-log line: hardware `09-vqe-raw` on ibm_fez (job `dcfd7clorb1c738v2qlg`, ran 2026-12-13 17:19 UTC), cost 5 s.
    Reusing saved job '09-vqe-final' (dcfd7f597ukc738to040): no QPU time spent.
    

    ibm_fez, level 1: E = -1.8088 ± 0.0059 Ha  ->  error +48.5 mHa (total molecular energy -1.0889 Ha vs exact -1.1373)
    QPU time charged for this job: 6 s
    Session-log line: hardware `09-vqe-final` on ibm_fez (job `dcfd7f597ukc738to040`, ran 2026-12-13 17:19 UTC), cost 6 s.
    

**This cell:** transpiles the three QAOA circuits against the live chip, then reloads or submits `09-qaoa`, and prints the hardware metrics next to the ideal and FakeFez values.

**What to look for:** does QAOA on hardware still beat random guessing (ratio 0.60, P(optimal) 0.125)? Does p = 2 beat p = 1 on hardware, or does its extra depth cost more than it gains?


```python
RUN_QAOA = False   # set True to submit once (the saved label reloads either way)

hw_qaoa = [pm_hw.run(c) for c in qaoa_circuits.values()]
job, backend_name = run_sampler_cached(service, "09-qaoa", hw_qaoa, run=RUN_QAOA, shots=SHOTS,
                                       max_seconds=45, backend=hw, transpile=False)
if job is not None:
    hw_q = {name: sample_report(r.data.meas.get_counts(), f"{name} [{backend_name}]")
            for name, r in zip(qaoa_circuits, job.result())}
    print(f"\n{'circuit':<22} | ratio: ideal / FakeFez / hardware | P(optimal): ideal / FakeFez / hardware")
    for name in qaoa_circuits:
        print(f"{name:<22} | {ideal_q[name][0]:.3f} / {fake_q[name][0]:.3f} / {hw_q[name][0]:.3f}"
              f"            | {ideal_q[name][1]:.3f} / {fake_q[name][1]:.3f} / {hw_q[name][1]:.3f}")
    print_job_cost(job)
```

    Reusing saved job '09-qaoa' (dcfd7hnamn1s73asotkg): no QPU time spent.
    

    random guess (H only) [ibm_fez] ratio 0.596 | P(optimal cut) 0.122 | top [('11011', 157), ('11101', 157), ('11111', 152), ('11010', 140)]
    QAOA p=1 [ibm_fez]         ratio 0.800 | P(optimal cut) 0.379 | top [('10110', 446), ('10100', 379), ('01011', 358), ('01001', 332)]
    QAOA p=2 [ibm_fez]         ratio 0.881 | P(optimal cut) 0.614 | top [('10110', 691), ('10100', 633), ('01001', 584), ('01011', 547)]
    
    circuit                | ratio: ideal / FakeFez / hardware | P(optimal): ideal / FakeFez / hardware
    random guess (H only)  | 0.601 / 0.599 / 0.596            | 0.125 / 0.120 / 0.122
    QAOA p=1               | 0.818 / 0.809 / 0.800            | 0.406 / 0.389 / 0.379
    QAOA p=2               | 0.922 / 0.880 / 0.881            | 0.697 / 0.606 / 0.614
    QPU time charged for this job: 5 s
    Session-log line: hardware `09-qaoa` on ibm_fez (job `dcfd7hnamn1s73asotkg`, ran 2026-12-13 17:20 UTC), cost 5 s.
    

## Exercises (free)
1. Restart VQE from 5 different random starting points. Do they all reach the same energy? How many evaluations does each take?
2. Replace COBYLA with SPSA-style noisy optimization: add Gaussian noise of 0.01 Ha to `energy()` and see how convergence changes. That's what optimizing on hardware would feel like.
3. QAOA: optimize p = 3 starting from the p = 2 angles. How much does the approximation ratio improve? Count the CZs after transpiling.
4. Try MaxCut on a 6-node ring (only even cycles can be cut completely). What does QAOA p = 1 achieve there?

## Session log
### 2026-12-13
- Notebook written: variational principle, H₂ Hamiltonian, VQE (ansatz, COBYLA, shot budget), QAOA MaxCut (landscape, p = 1 and p = 2), FakeFez rehearsal.
- H₂ (STO-3G, 0.735 Å, parity mapping, 2 qubits): exact electronic E0 = −1.857275 Ha, total −1.137306 Ha. The ground state is mostly |01⟩ (0.994) with a little |10⟩ (−0.112).
- VQE (RY-CX-RY, 4 parameters, COBYLA on the exact simulator): **E = −1.857275 Ha in 68 evaluations, error 0.000 mHa.**
- Shot budget: σ_E ≈ 18.7 mHa at 1k shots per circuit, 5.9 mHa at 10k. **Chemical accuracy needs ≈ 137k shots per circuit per energy**, before hardware noise. That's why the optimizer loop stays on the simulator.
- MaxCut graph: 5 nodes, 6 edges (a 5-ring plus chord 0–2). Max cut 5, reached by 4 assignments; random guessing gives ratio 0.600.
- QAOA ideal: p = 1 (landscape grid then COBYLA) ⟨C⟩ = 4.110 (ratio 0.822); p = 2 (interpolated start) ⟨C⟩ = 4.623 (ratio 0.925). Sampled: P(optimal cut) 0.406 at p = 1 and **0.697** at p = 2, vs 0.125 random.
- FakeFez: VQE raw E = −1.8502 ± 0.0058 Ha (**+7.0 mHa**). QAOA (19 / 41 CZ): ratio 0.804 / 0.890, P(optimal) 0.384 / 0.638.
- Hardware jobs prepared: `09-vqe-raw` (level 0, ~5 s), `09-vqe-final` (level 1, ~5–8 s), `09-qaoa` (~6 s); **all three ran the same day, see below**.
- **Hardware, VQE** on **ibm_fez** (ran 17:19 UTC), optimized parameters from the simulator:

  | | energy (Ha) | error vs exact | cost | job |
  |---|---|---|---|---|
  | level 0 (raw) | −1.7658 ± 0.0050 | **+91.5 mHa** | 5 s | `dcfd7clorb1c738v2qlg` |
  | level 1 (TREX) | −1.8088 ± 0.0059 | **+48.5 mHa** | 6 s | `dcfd7f597ukc738to040` |
  | FakeFez raw | −1.850 / −1.841 (two runs) | +7 / +16 mHa | | |

  - TREX halved the error for 1 extra second. But even at level 1 it's **30× chemical accuracy**, and the raw hardware error was 6–13× FakeFez's, for a circuit with only one CX.
  - Open question: why so much worse than FakeFez? Today's calibration of the chosen qubit pair may differ from the snapshot. (Reading the job's circuit back failed: the runtime now stores inputs as a `quantum_program`.) Worth checking the physical qubits' errors before a future chemistry run, and trying level 2.
- **Hardware, `09-qaoa`** on **ibm_fez** (job `dcfd7hnamn1s73asotkg`, ran 17:20 UTC), cost **5 s**:

  | circuit | ratio: ideal / FakeFez / hw | P(optimal cut): ideal / FakeFez / hw |
  |---|---|---|
  | random guess | 0.601 / 0.599 / 0.596 | 0.125 / 0.120 / 0.122 |
  | QAOA p = 1 (19 CZ) | 0.818 / 0.809 / 0.800 | 0.406 / 0.389 / 0.379 |
  | QAOA p = 2 (41 CZ) | 0.922 / 0.880 / **0.881** | 0.697 / 0.606 / **0.614** |

  - **QAOA held up well on hardware:** p = 2 still beat p = 1, and found an optimal cut 5× as often as random guessing. Hardware matched FakeFez almost exactly.
  - The contrast with VQE: QAOA only needs the *most likely* bitstrings to be right, which is robust to noise. VQE needs a precise *expectation value*, which every error shifts.
- Re-executed the notebook afterwards to save the hardware output (jobs reloaded, no QPU time). FakeFez VQE came out at +16.0 mHa this time (unseeded noise).
