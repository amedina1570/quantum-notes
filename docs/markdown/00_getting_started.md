# Quantum computing notes
Learning log with Qiskit, simulator first, then real IBM hardware.
Keep one dated section per session at the bottom (see **Session log**).

**Goal:** run one circuit, a Bell state, through the whole workflow: ideal simulator → noisy fake backend → real IBM hardware.

Plan: build and simulate a Bell state → connect to IBM Quantum → rehearse on FakeFez → one small hardware job, saved so it reloads for free.

**Why this matters for the capstone (notebooks 10–12):**
- Every capstone result came from exactly this pipeline: ideal theory, then a FakeFez rehearsal, then one saved hardware job. The QSP filter responses (10), the ROC curves (11) and the 1/N scaling plot (12) were all produced this way.
- Every quantum result is a **probability estimated from shots**: a histogram here, a measured filter response in 10, $P_d$ and $P_{fa}$ in 11. Reading counts and expecting small noise in them starts here.
- The noise you see here (a few `01`/`10` counts) is the same hardware imperfection that later sets QSP's −15 dB floor and the contrast loss in 12.

## 1. Hello, Bell state (local simulator)

**Theory: qubits, superposition and the Bell state.**
A classical bit is 0 or 1. A qubit's state is a combination $|\psi\rangle = \alpha|0\rangle + \beta|1\rangle$ of the two, with complex *amplitudes* $\alpha, \beta$ and $|\alpha|^2 + |\beta|^2 = 1$.
Measuring it gives 0 with probability $|\alpha|^2$ and 1 with probability $|\beta|^2$ (the *Born rule*), and the state collapses to the result.

Two qubits have four basis states, $|00\rangle, |01\rangle, |10\rangle, |11\rangle$, and a general state is a combination of all four.
- **H (Hadamard)** turns $|0\rangle$ into $\frac{1}{\sqrt2}(|0\rangle + |1\rangle)$: an equal superposition.
- **CX (CNOT)** flips the *target* qubit when the *control* qubit is 1, and does nothing when it's 0.

H on qubit 0, then CX from qubit 0 to qubit 1, gives the **Bell state** $|\Phi^+\rangle = \frac{1}{\sqrt2}(|00\rangle + |11\rangle)$.
It's **entangled**: it can't be written as "a state of qubit 0" times "a state of qubit 1". Each qubit alone gives a random result, yet the two always agree.

**This cell:** builds that circuit. `measure_all()` adds a barrier and measures every qubit into a classical register named `meas`.
Qiskit prints bitstrings with qubit 0 on the **right** (`q1 q0`).


```python
import qiskit
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram

print("qiskit", qiskit.__version__)

qc = QuantumCircuit(2)
qc.h(0)          # superposition on qubit 0
qc.cx(0, 1)      # entangle qubit 1 with qubit 0
qc.measure_all()
qc.draw("mpl")
```

    qiskit 2.6.3
    




    
![png](00_getting_started_files/00_getting_started_3_1.png)
    



**Theory: shots and counts.**
A quantum computer never shows you the amplitudes. Each run (a **shot**) returns one bitstring, chosen at random by the Born rule.
Repeating the circuit gives **counts**, and counts ÷ shots estimates each probability.
For $|\Phi^+\rangle$, P(00) = P(11) = ½ exactly. With 1024 shots, expect about 512 of each, give or take $\sqrt{1024 \cdot \frac12 \cdot \frac12} = 16$.

**This cell:** runs the circuit 1024 times on `AerSimulator`, an ideal (noise-free) simulator on your own computer, and plots the counts.


```python
sim = AerSimulator()
counts = sim.run(qc, shots=1024).result().get_counts()
print(counts)
plot_histogram(counts)
```

    {'11': 514, '00': 510}
    




    
![png](00_getting_started_files/00_getting_started_5_1.png)
    



**Expect:** roughly 50/50 between `00` and `11`, and never `01` / `10`. That correlation is entanglement.

## 2. Connect to IBM Quantum
Credentials were saved by `connect_ibm.py` (stored in `~/.qiskit/qiskit-ibm.json`, never in this notebook).
Open plan: 10 minutes (600 s) of QPU time in any **rolling** 28-day window, so test on the simulator first.

**How the cloud connection works.**
`QiskitRuntimeService()` reads the saved credentials and connects to IBM Quantum Platform.
A **backend** is one quantum processor (QPU). The chips listed here are IBM **Heron** processors with 156 superconducting qubits each: tiny circuits cooled to about 10 mK and driven by microwave pulses.
`pending_jobs` is the queue length. Jobs run one at a time, and waiting in the queue is free.

**This cell:** connects, then lists the real chips that are online (`operational=True, simulator=False`) with their queue lengths.


```python
from qiskit_ibm_runtime import QiskitRuntimeService
service = QiskitRuntimeService()
for b in service.backends(operational=True, simulator=False):
    print(f"{b.name:<20} {b.num_qubits:>4} qubits  queue: {b.status().pending_jobs}")
```

    ibm_fez               156 qubits  queue: 0
    

    ibm_kingston          156 qubits  queue: 0
    

    ibm_marrakesh         156 qubits  queue: 0
    

### Check your QPU budget (free)
Only time the chip spends executing counts. Queue time, transpiling and simulators are free.

**Theory: how the budget is counted.**
`service.usage()` returns your account's usage record. On the Open plan you get 600 s of QPU time in any **rolling** 28-day window: the window always covers the last 28 days, so each job's time stops counting 28 days after it ran.
Only the time the chip spends running your circuits counts. Queueing, transpiling and simulating are free.

**This cell:** defines `show_usage()` and calls it. Later notebooks import the same helper from `qnotes.py`.


```python
def show_usage():
    u = service.usage()
    print(f"QPU time used in the last 28 days: {u['usage_consumed_seconds']:.0f} s of {u['usage_limit_seconds']} s "
          f"({u['usage_remaining_seconds']:.0f} s left)")
    print("Window:", u["usage_period"]["start_time"][:10], "-> now (rolling: a job frees up 28 days after it ran)")
    return u

show_usage();
```

    QPU time used in the last 28 days: 169 s of 600 s (431 s left)
    Window: 2026-11-15 -> now (rolling: a job frees up 28 days after it ran)
    

## 3. Rehearse on a fake backend (free, runs locally)
`FakeFez` copies the real ibm_fez: same qubit layout, native gates and a realistic noise model.
If a circuit works here, it will run on the real chip. Only then spend QPU time on it.

**Theory: transpiling, noise and the Sampler.**
- **Transpiling.** A real chip only understands a few *native* gates (`rz`, `sx`, `x`, `cz`), and only on pairs of qubits that are physically connected.
  Your circuit has to be rewritten in that form, called an **ISA circuit** (instruction set architecture), before it can run. Notebook 02 covers this in depth.
  `generate_preset_pass_manager(optimization_level=3, backend=...)` builds the transpiler, and `.run(qc)` returns the ISA circuit.
- **Noise.** Real gates and measurements are imperfect. FakeFez's noise model includes gate errors, decoherence (T1 and T2) and readout errors.
  So you'll see a few `01` and `10` results, which are impossible in the ideal case.
- **SamplerV2** is Qiskit's standard *primitive* for getting bitstrings. You pass it a list of **PUBs** (*primitive unified blocs*; here a PUB is just a circuit) and get one result per PUB.
  `result[0].data.meas` holds the bits recorded in the `meas` register.

**This cell:** transpiles the Bell circuit for FakeFez, prints its depth and gate counts on the chip, runs it on the noisy simulator, and plots ideal and noisy results side by side.


```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeFez

fake = FakeFez()
isa_fake = generate_preset_pass_manager(optimization_level=3, backend=fake).run(qc)
print("depth on chip:", isa_fake.depth(), "| gates:", dict(isa_fake.count_ops()))

fake_counts = Sampler(mode=fake).run([isa_fake], shots=1024).result()[0].data.meas.get_counts()
print(fake_counts)
plot_histogram([counts, fake_counts], legend=["ideal simulator", "FakeFez (noisy)"])
```

    depth on chip: 7 | gates: {'rz': 5, 'sx': 3, 'measure': 2, 'cz': 1, 'barrier': 1}
    

    {'00': 554, '11': 464, '10': 3, '01': 3}
    




    
![png](00_getting_started_files/00_getting_started_15_2.png)
    



## 4. Run on real hardware (spends QPU time)
Safe to re-run: each result is saved by `JOB_LABEL` in `hardware_jobs.json`. A label that is already there reloads the old result for free. Use a new label for a new experiment.

**Budget rules:** rehearse on FakeFez first · put several circuits in one `run([c1, c2, ...])` · 1k–4k shots · Estimator `resilience_level` 0–1 · keep the `MAX_SECONDS` cap.

**How a hardware job runs.**
1. Pick the least busy real backend.
2. Transpile against *its* current calibration.
3. `Sampler(mode=backend).run(...)` submits a **job** to IBM's queue and returns straight away with a job ID.
4. `job.result()` waits until the job finishes, then downloads the result.

`max_execution_time` is a safety cap: IBM stops the job if it would use more QPU seconds than that.
The job ID is saved in `hardware_jobs.json` under `JOB_LABEL`, so re-running the cell reloads the result instead of submitting again.

All of this is wrapped in `run_sampler_cached` from `qnotes.py`, the helper every later notebook uses. It also checks the remaining budget before submitting, and explains instead of failing if a saved job belongs to a different IBM account.

**This cell:** reloads the saved job, or submits a new one if `RUN_ON_HARDWARE` is True and the label is new. It then plots the hardware counts next to the simulator's and prints the QPU time charged.


```python
from qnotes import run_sampler_cached, print_job_cost

RUN_ON_HARDWARE = False  # set True to submit; only a NEW label spends QPU time (saved labels reload either way)
JOB_LABEL = "bell-1024"   # same label = reuse saved result; new label = new job
MAX_SECONDS = 30          # hard cap on QPU time for this job

# least-busy backend, transpile at level 3, submit with the cap, save the job ID under JOB_LABEL
job, backend_name = run_sampler_cached(service, JOB_LABEL, [qc], run=RUN_ON_HARDWARE,
                                       shots=1024, max_seconds=MAX_SECONDS)
if job is not None:
    print("Status:", job.status(), "(waiting in the queue is free)")
    hw_counts = job.result()[0].data.meas.get_counts()
    print_job_cost(job)       # job.usage() would show 0 until IBM finalizes the cost
    display(plot_histogram([counts, hw_counts], legend=["simulator", backend_name]))
```

    Reusing saved job 'bell-1024' (dcccdbntgevs73f0jhjg): no QPU time spent.
    Status: DONE (waiting in the queue is free)
    

    QPU time charged for this job: 2 s
    Session-log line: hardware `bell-1024` on ibm_fez (job `dcccdbntgevs73f0jhjg`, ran 2026-12-09 03:10 UTC), cost 2 s.
    


    
![png](00_getting_started_files/00_getting_started_18_2.png)
    


**Expect on hardware:** mostly `00` and `11`, plus a few `01` / `10`, which is real device noise.
Open plan runs in *job mode* (no sessions/batches).

## Session log
### 2026-12-08
- Set up environment, ran Bell state on simulator.
- **Questions:** why does the transpiler change the circuit? What is the native gate set of the chosen backend?
- First hardware run: `bell-1024` on **ibm_fez** (job `dcccdbntgevs73f0jhjg`, submitted 21:10 local). Budget before: 0 s of 600 s used; after: 2 s.
- Backends available on the Open plan: ibm_fez, ibm_kingston, ibm_marrakesh (156 qubits each, queue 0 at the time).
- Gotcha: `job.usage()` printed 0 s right after the job, though the period total went up by 2 s. Trust `show_usage` before and after a job, not the per-job number.

### 2026-12-13 (code review)
- **The 0 s mystery, solved.** `job.usage()` returns 0 until IBM finishes the usage calculation. The real charge comes from `job.metrics()["usage"]["qpu_charge_time_seconds"]`, now wrapped as `job_cost` / `print_job_cost` in `qnotes.py`. `bell-1024` cost **2 s**.
- **The budget is a rolling 28-day window, not a fixed period.** `usage_period` runs from 28 days ago to now, so the old "Period ends" line just printed the current time. Each job stops counting 28 days after it ran: the 12-08 jobs (14 s) free up on 2027-01-06.
- `RUN_ON_HARDWARE` now defaults to `False`, so a new label can't be sent by accident; a saved label still reloads.
- Re-executed the notebook (free). Simulator counts differ from 12-08 because shots are random.
- Added a theory and "This cell" explanation before each of the 6 code cells. Not re-executed: code and outputs unchanged.
- 2026-12-13 (maintenance): the hardware cell now uses `run_sampler_cached` from `qnotes.py`, like every later notebook (same label, shots and cap). It explains instead of crashing when a saved job belongs to another IBM account. Re-executed; the saved `bell-1024` job reloaded at no QPU cost.


```python

```
