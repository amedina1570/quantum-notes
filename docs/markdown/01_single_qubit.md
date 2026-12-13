# 01 · The single qubit
**Goal:** understand qubit states, gates and measurement before adding more qubits.

Plan: exact states (free) → sampled measurements (free) → one parameter sweep on FakeFez (free) → the same sweep on real hardware (one small job).

**Why this matters for the capstone (notebooks 10–12):**
- **Notebooks 10 and 12 are single-qubit experiments.** Everything they do is rotations on the Bloch sphere (`RX`, `RZ`) followed by a measurement. That's this notebook.
- The RY sweep here, $P(1) = \sin^2(\theta/2)$ against the angle, is the simplest **QSP filter response** (degree $d = 1$, no processing phases). It's also one **pass** of the Doppler-style phase estimation in 12. The capstones make the same plot with designed sequences.
- **Measuring in another basis** (rotate, then measure Z) is how 12 gets its **Q channel**: $S^\dagger$ then $H$ gives a Y measurement. Together with the Z measurement (I channel), that makes I/Q readout.
- **Shots cost precision:** the $\sqrt{p(1-p)/N}$ error bar decides how deep a QSP stopband you can see (600 shots ≈ −28 dB) and how many shots quantum illumination needs at weak reflectivity.

## 1. A qubit's state
A qubit's state is $|\psi\rangle = \alpha|0\rangle + \beta|1\rangle$, with $|\alpha|^2 + |\beta|^2 = 1$.
`Statevector` computes it exactly. It isn't a measurement, just the maths.

**Theory: states are vectors, gates are matrices.**
A qubit's state is a column of two complex numbers, $\begin{pmatrix}\alpha \\ \beta\end{pmatrix}$, with $|0\rangle = \begin{pmatrix}1 \\ 0\end{pmatrix}$ and $|1\rangle = \begin{pmatrix}0 \\ 1\end{pmatrix}$.
A gate is a 2×2 **unitary** matrix that multiplies that vector. For example, $H = \frac{1}{\sqrt2}\begin{pmatrix}1 & 1 \\ 1 & -1\end{pmatrix}$, so $H|0\rangle = \frac{1}{\sqrt2}(|0\rangle + |1\rangle) = |+\rangle$.
*Unitary* means the matrix preserves length: probabilities still add up to 1 after any gate, and every gate can be undone.

**This cell:** `Statevector(qc)` simulates the circuit exactly and prints the amplitudes. `[1, 0]` is $|0\rangle$; after H both amplitudes are $1/\sqrt2 \approx 0.707$.


```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_bloch_multivector, plot_histogram

qc = QuantumCircuit(1)
print("start:", Statevector(qc).draw("text"))
qc.h(0)
print("after H:", Statevector(qc).draw("text"))
Statevector(qc).draw("latex")
```

    start: [1.+0.j,0.+0.j]
    after H: [0.70710678+0.j,0.70710678+0.j]
    




$$\frac{\sqrt{2}}{2} |0\rangle+\frac{\sqrt{2}}{2} |1\rangle$$



## 2. Gates are rotations on the Bloch sphere
Every single-qubit state is a point on a sphere: |0⟩ at the north pole, |1⟩ at the south pole, |+⟩ and |−⟩ on the equator.
Gates rotate the point: X is a half-turn about the x-axis, H swaps the z- and x-axes, S and T turn about z.

**Theory: the Bloch sphere.**
Any single-qubit state can be written as $|\psi\rangle = \cos\frac{\theta}{2}|0\rangle + e^{i\varphi}\sin\frac{\theta}{2}|1\rangle$.
An overall *global phase* can't be observed, so it's dropped. The angles $(\theta, \varphi)$ are the polar and azimuthal angles of a point on a sphere of radius 1.
Opposite points on the sphere are orthogonal states: $|0\rangle$ and $|1\rangle$, $|+\rangle$ and $|-\rangle$.
- $R_Y(\theta)$ rotates by θ about the y-axis. So $R_Y(\pi/3)|0\rangle$ tilts 60° from the north pole towards +x.
- S multiplies the $|1\rangle$ amplitude by $i$, a quarter-turn about z. It moves $|+\rangle$ to $|{+i}\rangle$ on the y-axis.

**This cell:** `bloch()` builds a circuit from a list of gates and draws the resulting state. For example, `("ry", np.pi/3)` becomes `qc.ry(np.pi/3, 0)`.


```python
def bloch(*gates, title=""):
    qc = QuantumCircuit(1)
    for g, *args in gates:
        getattr(qc, g)(*args, 0)
    return plot_bloch_multivector(Statevector(qc), title=title or " ".join(g for g, *_ in gates) or "|0>")

display(bloch(title="|0>"))
display(bloch(("x",), title="X|0> = |1>"))
display(bloch(("h",), title="H|0> = |+>"))
display(bloch(("h",), ("s",), title="S H|0> = |+i>"))
display(bloch(("ry", np.pi / 3), title="RY(pi/3)|0>"))
```


    
![png](01_single_qubit_files/01_single_qubit_6_0.png)
    



    
![png](01_single_qubit_files/01_single_qubit_6_1.png)
    



    
![png](01_single_qubit_files/01_single_qubit_6_2.png)
    



    
![png](01_single_qubit_files/01_single_qubit_6_3.png)
    



    
![png](01_single_qubit_files/01_single_qubit_6_4.png)
    


## 3. Measurement gives probabilities, and shots cost precision
Measuring gives 0 with probability $|\alpha|^2$. Each shot is one 0-or-1 result, so the estimate has an error of about $\sqrt{p(1-p)/\text{shots}}$.
**Budget lesson:** 4× the shots only halves the error. Choose shots to fit the precision you need.

**Theory: where the error formula comes from.**
Each shot is a coin toss that gives 1 with probability p (a *Bernoulli trial*). Over N shots, the number of 1s follows a binomial distribution with standard deviation $\sqrt{Np(1-p)}$.
So the estimate $\hat p$ = (number of 1s) ÷ N has a standard error of $\sqrt{p(1-p)/N}$.
About 68 % of experiments land within ±1 standard error of the true value, and 95 % within ±2.

**This cell:** prepares $R_Y(\pi/3)|0\rangle$, whose exact P(1) is $\sin^2(\pi/6) = 0.25$. It reads the exact probabilities with `Statevector`, after removing the measurements first. Then it samples the circuit with 100, 1,000 and 10,000 shots.


```python
from qiskit_aer import AerSimulator
sim = AerSimulator()

qc = QuantumCircuit(1)
qc.ry(np.pi / 3, 0)                 # exact P(1) = sin^2(pi/6) = 0.25
qc.measure_all()
exact = {str(k): round(float(v), 3) for k, v in Statevector(qc.remove_final_measurements(inplace=False)).probabilities_dict().items()}
print("exact:", exact)

for shots in (100, 1_000, 10_000):
    c = sim.run(qc, shots=shots).result().get_counts()
    p1 = c.get("1", 0) / shots
    err = np.sqrt(0.25 * 0.75 / shots)
    print(f"{shots:>6} shots: P(1) = {p1:.3f}   (expected 0.250 ± {err:.3f})")
```

    exact: {'0': 0.75, '1': 0.25}
       100 shots: P(1) = 0.240   (expected 0.250 ± 0.043)
      1000 shots: P(1) = 0.257   (expected 0.250 ± 0.014)
     10000 shots: P(1) = 0.247   (expected 0.250 ± 0.004)
    

## 4. Measurement basis
Hardware only measures in the Z basis (0/1). To measure in the X basis, rotate first: apply H, then measure.
|+⟩ looks random in Z but gives the same answer every time in X.

**Theory: measuring in another basis.**
The hardware can only measure along z. To measure along another axis, first apply the rotation that turns that axis into z, then measure.
H swaps the x- and z-axes, so "H, then measure" is an **X-basis** measurement: $|+\rangle$ gives 0 and $|-\rangle$ gives 1. For the **Y basis**, use S† then H.
Every expectation value such as ⟨X⟩ or ⟨Y⟩ is measured this way, including by the Estimator in notebook 03.

**This cell:** prepares $|+\rangle$ twice. One copy is measured directly, giving 50/50. The other gets an extra H first, and always gives 0.


```python
plus_z = QuantumCircuit(1); plus_z.h(0); plus_z.measure_all()
plus_x = QuantumCircuit(1); plus_x.h(0); plus_x.h(0); plus_x.measure_all()   # prepare |+>, rotate X->Z, measure
cz = sim.run(plus_z, shots=1000).result().get_counts()
cx = sim.run(plus_x, shots=1000).result().get_counts()
plot_histogram([cz, cx], legend=["|+> measured in Z", "|+> measured in X"])
```




    
![png](01_single_qubit_files/01_single_qubit_12_0.png)
    



## 5. One circuit, many angles: a parameter sweep
`RY(θ)|0⟩` gives $P(1) = \sin^2(\theta/2)$. Instead of building 21 circuits, build **one** circuit with a `Parameter` and pass all 21 values in one Sampler call.
This is the main QPU-saving pattern: one job, one setup cost, many data points.

**Theory: parameters and PUBs.**
A `Parameter` is a placeholder (θ) whose value is filled in at run time, so the circuit is built and transpiled only once.
A **PUB** is a tuple `(circuit, parameter_values)`. `parameter_values` is an array with one row per data point and one column per parameter: here its shape is (21, 1).
The Sampler returns one set of bitstrings per row, and `get_counts(i)` gives the counts for row i.

**This cell:** builds `RY(θ)` followed by a measurement, makes 21 values of θ from 0 to 2π, and runs all of them in one call to Aer's ideal SamplerV2. `p1_from` turns the counts into an array of P(1) values.


```python
from qiskit.circuit import Parameter
from qiskit_aer.primitives import SamplerV2 as AerSampler

theta = Parameter("θ")
sweep = QuantumCircuit(1)
sweep.ry(theta, 0)
sweep.measure_all()

thetas = np.linspace(0, 2 * np.pi, 21)
values = thetas.reshape(-1, 1)          # one row per data point, one column per parameter
SHOTS = 1000

def p1_from(pub_result):
    bits = pub_result.data.meas
    return np.array([bits.get_counts(i).get("1", 0) / SHOTS for i in range(len(thetas))])

p1_ideal = p1_from(AerSampler().run([(sweep, values)], shots=SHOTS).result()[0])
sweep.draw("mpl")
```




    
![png](01_single_qubit_files/01_single_qubit_15_0.png)
    



**Theory: what to expect.**
$R_Y(\theta)|0\rangle = \cos\frac{\theta}{2}|0\rangle + \sin\frac{\theta}{2}|1\rangle$, so $P(1) = \sin^2\frac{\theta}{2} = \frac{1 - \cos\theta}{2}$.
That's 0 at θ = 0, 1 at θ = π, and 0 again at 2π. The measured points scatter around the curve because of shot noise: about ±0.016 at P = 0.5 with 1000 shots.

**This cell:** `plot_sweep` draws the exact curve plus any number of measured series, passed as keyword arguments. The same function compares the simulator, FakeFez and hardware later on.


```python
import matplotlib.pyplot as plt

def plot_sweep(**series):
    fine = np.linspace(0, 2 * np.pi, 200)
    plt.plot(fine, np.sin(fine / 2) ** 2, "k-", lw=1, label="theory sin²(θ/2)")
    for (name, p), m in zip(series.items(), "os^"):
        plt.plot(thetas, p, m, label=name)
    plt.xlabel("θ (rad)"); plt.ylabel("P(1)"); plt.legend(); plt.grid(alpha=.3)
    plt.show()

plot_sweep(ideal_simulator=p1_ideal)
```


    
![png](01_single_qubit_files/01_single_qubit_17_0.png)
    


## 6. Rehearse on FakeFez (free)
Same sweep, with ibm_fez's noise model. A 1-qubit circuit has few gates, so the only error you'd notice is *readout error* at θ = 0 and θ = π.
The transpiler places the circuit on one of the chip's best qubits, so here the points are almost ideal. Real hardware usually drifts a bit more than its snapshot.

**Theory: readout error.**
A superconducting qubit is measured by reading a faint microwave signal, and sometimes a 1 is read as a 0 or the other way round (typically 0.5–2 % per qubit).
So a state that should give P(1) = 0 shows a small P(1) > 0, and P(1) = 1 comes out slightly lower.
A single `sx` pulse is much more accurate (median error about 2×10⁻⁴, from notebook 02), so readout is the main source of error here.

**This cell:** transpiles the parameterized sweep once for FakeFez, then runs all 21 points in one Sampler call with the noise model. Index 10 is θ = π.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
isa_sweep = generate_preset_pass_manager(optimization_level=3, backend=fake).run(sweep)
p1_fake = p1_from(Sampler(mode=fake).run([(isa_sweep, values)], shots=SHOTS).result()[0])
print(f"FakeFez at θ=0: P(1)={p1_fake[0]:.3f}   at θ=π: P(1)={p1_fake[10]:.3f}")
plot_sweep(ideal_simulator=p1_ideal, FakeFez=p1_fake)
```

    FakeFez at θ=0: P(1)=0.001   at θ=π: P(1)=0.999
    


    
![png](01_single_qubit_files/01_single_qubit_20_1.png)
    


## 7. The same sweep on real hardware (one small job)
21 data points × 1000 shots in **one** job, capped at 30 s of QPU time (expect a few seconds).
Re-running this cell reloads the saved result for free.

**This cell:** connects to IBM Quantum and shows how much QPU time is left. Both steps are free: nothing is sent to a chip.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qnotes import show_usage, run_sampler_cached, print_job_cost

service = QiskitRuntimeService()
show_usage(service);
```

    QPU time used in the last 28 days: 14 s of 600 s (586 s left)
    Window: 2026-11-15 -> now (rolling; a job's time frees up 28 days after it ran)
    

**How `run_sampler_cached` works.**
If the label `01-ry-sweep` is already in `hardware_jobs.json`, it reloads that job for free.
Otherwise, and only if `RUN_ON_HARDWARE` is True, it checks the budget, transpiles against the live backend's calibration, submits the job with a 30 s cap, and saves the job ID.

**This cell:** gets the job, plots ideal, FakeFez and hardware results together, and prints the QPU time charged.
Expect the hardware to drift a little from FakeFez: the chip is recalibrated every day, and FakeFez is an older snapshot.


```python
RUN_ON_HARDWARE = False  # set True to submit once (the saved label reloads either way)

job, backend_name = run_sampler_cached(
    service, "01-ry-sweep", [(sweep, values)], run=RUN_ON_HARDWARE, shots=SHOTS, max_seconds=30
)
if job is not None:
    print("Status:", job.status(), "(waiting in the queue is free)")
    p1_hw = p1_from(job.result()[0])
    print_job_cost(job)
    plot_sweep(ideal_simulator=p1_ideal, FakeFez=p1_fake, **{backend_name: p1_hw})
```

    Reusing saved job '01-ry-sweep' (dcccmgco4aoc73ffpu4g): no QPU time spent.
    

    Status: DONE (waiting in the queue is free)
    

    QPU time charged for this job: 8 s
    


    
![png](01_single_qubit_files/01_single_qubit_25_3.png)
    


## Exercises (all free, on the simulator)
1. Put `X` then `H` on |0⟩. Where is the point on the Bloch sphere? What do Z-basis and X-basis measurements give?
2. Measure in the **Y** basis: apply `sdg` then `h` before measuring. Which state from section 2 gives the same answer every time?
3. Sweep `RX(θ)` instead of `RY(θ)`. Does P(1) change? What about the Bloch-sphere path?
4. How many shots would you need to estimate P(1) = 0.25 to within ±0.005?

## Session log
### 2026-12-08
- Shots vs. precision: for an exact P(1) = 0.25, 100 / 1,000 / 10,000 shots gave 0.200 / 0.272 / 0.249. The error shrinks like 1/√shots.
- FakeFez sweep endpoints: P(1) = 0.002 at θ = 0 and 1.000 at θ = π. Single-qubit noise is small.
- Hardware: `01-ry-sweep` on **ibm_fez** (job `dcccmgco4aoc73ffpu4g`, submitted 21:30 local). Budget before: 2 s used; before the next job (02): 10 s, so this 21-point sweep cost about **8 s**.
- The hardware plot isn't in the saved output. Re-running the hardware cell reloads the job for free.

### 2026-12-13 (code review)
- Confirmed cost of `01-ry-sweep`: **8 s** for 21 points × 1000 shots. The hardware plot is now in the saved output (the job was reloaded for free).
- Re-executed: this time 100 / 1,000 / 10,000 shots gave 0.240 / 0.257 / 0.247. Different numbers, same 1/√shots behaviour.
- `RUN_ON_HARDWARE` defaults to `False`; job cost printed with `print_job_cost`.
- Added a theory and "This cell" explanation before each of the 9 code cells. Not re-executed: code and outputs unchanged.
