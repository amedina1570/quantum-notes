---
title: "Quantum Computing Through a Radar Lens"
subtitle: "Capstone results from the quantum-notes project: three paper reproductions and one hardware diagnosis on IBM quantum processors"
date: "December 2026"
---

## Summary

This report summarizes the capstone experiments of a self-study project in quantum computing. Each one ran on a real IBM quantum processor (156-qubit superconducting devices: ibm_fez, ibm_kingston, ibm_marrakesh) through the free IBM Open plan. Three of them reproduce published results chosen because they map onto radar signal processing:

| # | Experiment | Radar/DSP analogue | Hardware outcome |
|---|---|---|---|
| 10 | Quantum signal processing (Low & Chuang 2017; Martyn et al. 2021) | FIR filter design | Designed low-pass responses reproduced; hardware noise floor about −15 dB |
| 10A | QSP applications: composite pulses, spectral filtering (Wimperis 1994; Low et al. 2016; QSVT) | Robust control; filtering an operator's spectrum | BB1 held P(1) ≥ 0.984 over ±30 % pulse error (plain pulse 0.79); 8-eigenvalue filter at 6.3 dB (designed 7.7 dB) |
| 11 | Quantum illumination (Lloyd 2008) | Target detection in bright clutter | Entangled-probe advantage 1.48× / 1.44× / 1.66× (ideal 1.5×) at η = 0.1 / 0.2 / 0.4 |
| 12 | Heisenberg-limited phase estimation (Higgins et al. 2007, 2009) | Doppler estimation with staggered CPIs | Error scaling $N^{-0.84}$ (ideal $N^{-0.91}$, classical averaging $N^{-0.5}$); 3.9× below the averaging limit |
| 13 | Error mitigation on the QSP filters (DD, twirling, ZNE) | Recovering receiver dynamic range | 4-qubit filter: noise floor 0.082 → 0.005 (design 0); 1-qubit filter: only +1.4 dB, limited by coherent pulse error |
| 09A | Diagnosis of a failed VQE energy measurement | Receiver fault isolation | Cause found: one qubit with 9.5 % readout error, plus an uncalibrated error on its neighbour |

Together they used **137 s of quantum-processor time**, including a 16,000-shot follow-up to settle the weakest-target case. The common lessons:

- Calibration-aware qubit selection matters as much as the algorithm.
- Calibration-based noise models were optimistic in every case.
- A pulse-count "noise floor" limits how much processing gain a circuit can deliver. Error mitigation removes it for multi-qubit circuits, but not for coherent single-qubit pulse error.

## 1. Method

**Platform.** The circuits were written in Qiskit 2.6 and executed with IBM Qiskit Runtime primitives:
- **Sampler** returns measurement counts.
- **Estimator** returns expectation values, optionally with error mitigation.

The budget is 600 s of processor time per rolling 28-day window, so every experiment was designed to cost 10–35 s.

**Workflow.** Each experiment followed the same three steps:
1. **Ideal simulation**, to check the theory.
2. **Noisy simulation** with *FakeFez*, a snapshot of the real device's calibration (gate errors, coherence times, readout errors).
3. **One hardware job**, saved by ID so the results can be reloaded at no cost.

**Qubit selection.** The 09A diagnosis showed that the compiler's default qubit choice can be poor. From 09A on, every experiment scored the device's qubits from the current calibration (readout error plus gate errors along the circuit's path) and pinned the best ones.

**A note for readers new to qubits.** Some terms used below:

| Term | Meaning, in radar language |
|---|---|
| **Qubit** | A two-level system whose state is a unit vector on a sphere. |
| **Measurement** | Returns 0 or 1 with probabilities set by that vector, so every result is a probability estimated from repeated *shots*. |
| **Gate** | A pulse that rotates the qubit's state vector. |
| **Readout error** | The receiver mis-classifying 0 and 1. |
| **Decoherence** | Loss of phase memory, comparable to target or clutter decorrelation. |

## 2. Diagnosing a hardware result (notebook 09A)

**The problem.** A variational (VQE) calculation of the H₂ ground-state energy, the project's notebook 09, came out **+91.5 mHa** above the exact value on hardware. The noisy simulator had predicted only +7 to +16 mHa.

**The investigation:**
1. The energy is a weighted sum of four measured terms. Measuring the terms separately localizes the error, much like checking each receiver channel separately.
2. An error budget showed that +91 mHa needs about 11 % depolarizing noise or about 5.5 % readout error per qubit. Neither is typical, so a single bad component was likely.
3. The compiler's automatic qubit pair turned out to include **q131, with 9.5 % readout error**, about 9× the chip median.

**The hardware test.** Three resilience levels were compared, each on two layouts. Errors are in mHa against the exact −1.857275 Ha.

| Mitigation | Automatic layout | Best-calibrated pair |
|---|---|---|
| none | **+92.0** (reproduces the original) | +37.2 |
| readout correction (TREX) | +34.6 | +29.4 |
| TREX + zero-noise extrapolation | +32.1 | **+2.6** |

**Findings:**
- Readout correction removed q131's contribution: the ZI term went from +52.8 to +5.7 mHa.
- A second error on the *neighbouring* qubit (IZ term, about +30 mHa) survived every mitigation. Its calibration numbers looked normal.
- On the well-chosen pair, full mitigation brought the result within 2.6 mHa of exact, close to "chemical accuracy" (1.6 mHa).

**Radar takeaway:** reported calibration is a snapshot and misses some faults. Built-in test (measuring components separately) and selecting channels from fresh calibration data pay off.

## 3. Quantum signal processing as FIR filter design (notebook 10)

**Claim (Low & Chuang 2017; Martyn et al. 2021).** A single qubit rotated by an unknown "signal" angle θ, d times, with chosen phase rotations in between, has a response that is a degree-d polynomial. Choosing the phases shapes that polynomial almost arbitrarily.

**The DSP view, verified numerically:**
- The probability of measuring 0, $\lvert P(\theta)\rvert^2$, contains only harmonics 0…d of θ. **It is a zero-phase FIR power response with 2d + 1 taps**, bounded between 0 and 1, and the phases are its design parameters.
- Low-pass designs (passband |θ| ≤ π/3, stopband |θ| ≥ π/2) were found by least-squares optimization. The worst-case stopband reached −4.7, −11.7 and −21.4 dB at d = 5, 13 and 25.
- The error fell exponentially with d, as the papers predict and as Kaiser's FIR formula predicts classically.

**Hardware (ibm_fez, best qubit q147, 33 frequencies × 3 designs):**

| d | passband mean (design / measured) | stopband mean, dB (design / measured) |
|---|---|---|
| 5 | 0.872 / 0.888 | −9.6 / −8.5 |
| 13 | 0.995 / 0.966 | −19.6 / −15.2 |
| 25 | 0.999 / 0.966 | −29.9 / −14.5 |

![Measured QSP filter responses on ibm_fez (dots), against the designed responses (lines). The grey band is the transition band.](../docs/markdown/10_quantum_signal_processing_files/10_quantum_signal_processing_25_2.png)

**Findings.** The filter shapes reproduce, and d = 13 even tracks its sidelobe structure. But there is a **noise floor of about −15 dB**: d = 25 is no better than d = 13, because each extra signal call adds pulse error.
- Readout correction gained only 0.5 dB, so the floor comes from the gates, not the readout.
- The noisy simulator predicted −19 dB.

**Radar takeaway:** as with a receiver noise floor, the best filter order on today's hardware is set by noise, not by ideal theory.

## 3b. Where QSP beats classical DSP, and where it doesn't (notebook 10A)

**The distinction that decides it.** QSP doesn't beat classical DSP on *sampled* data:
- loading $N$ samples into a quantum state costs at least ~$N$ operations;
- outputs come back one shot at a time;
- the measured dynamic range is about 15 dB, against about 96 dB for a 16-bit ADC.

QSP can win only when the signal is **already quantum**: a pulse error, a phase sensed by a quantum probe, or the eigenvalues of an operator.

| Application | Status | Result |
|---|---|---|
| **Composite pulses** (BB1; NMR/MRI, qubit control) | In use today | A maximally flat filter in the pulse error: infidelity $\propto \varepsilon^6$ instead of $\varepsilon^2$. **On hardware:** P(1) 0.984–0.996 over ±30 % injected error, against 0.79–0.998 for a plain pulse. |
| **Threshold detection on a quantum phase** | Sensing; needs lower error | Calls ∝ 1/Δ vs 1/Δ² for averaging (49 vs 167 at Δ = 0.18). This needs about 1 % single-shot error, below the −15 dB floor seen in notebook 10. |
| **Spectral filtering in superposition** (QSVT) | Algorithmic; needs fault tolerance | One ancilla and d calls filter all 2ⁿ eigenvalues at once. **On hardware:** 8 eigenvalues, 3 calls, 6.3 dB suppression (designed 7.7 dB). An advantage needs a classically hard operator at scale. |

**Radar takeaway:** the realistic contact point is quantum *sensors*, devices whose output is already a quantum phase. There, QSP-type sequences are the "front-end DSP". They are not a replacement for FPGA processing of sampled returns.

## 4. Quantum illumination: a qubit model of "quantum radar" (notebook 11)

**Claim (Lloyd 2008).** To detect a weak reflector in bright thermal noise, send a probe entangled with an *idler* kept at the receiver, and measure the return jointly with the idler. This beats any unentangled probe, **even though the noise destroys the entanglement** before detection.

**Model.**
- The target is a weak beam splitter (a partial SWAP gate) with reflectivity η. It mixes the probe with a thermal "bath" qubit whose noise level b runs from 0 to ½ (½ = brightest background).
- "Target absent" uses the same gates with η = 0, so both hypotheses face identical hardware noise.
- The unentangled competitor is the *best* single-qubit probe, found by searching all probe states.

**Theory results (ideal):**
- **Single shot:** the entangled probe is 1.12× (b = 0.02) to 1.50× (b = ½) more distinguishable than the best unentangled one. In radar terms, that is a larger maximum $P_d - P_{fa}$.
- **Entanglement breaking:** at b = ½ the received state has **zero entanglement** (negativity 0), yet the 1.5× advantage remains.
- **Many probes:** the error exponent, the quantum analogue of SNR per pulse, improves by +2.0 dB (low noise) to +4.4 dB (b = ½, η = 0.1), approaching **4.8 dB (3×)**.

  The 3× is a **processing gain**: a joint idler/return (Bell) measurement spreads the background over 4 outcome bins, while the reflected signal stays in one. With k entangled pairs per probe the gain grows to $4^k - 1$, which is Lloyd's "gain grows with the number of modes".
- **Radar figure of merit:** for $P_d = 0.9$ at $P_{fa} = 10^{-3}$, the entangled probe needs about **2.8× fewer probes** (687 vs 1,908 at η = 0.1).

**Hardware (ibm_fez, qubits 143–146, b = ½, 4,000 shots per configuration):**

| η | entangled $P_d - P_{fa}$ (ideal / measured) | unentangled $P_d - P_{fa}$ (ideal / measured) | measured ratio (ideal 1.5) |
|---|---|---|---|
| 0.1, first run | 0.075 / 0.066 | 0.050 / 0.055 | 1.19 (0.7σ, inconclusive) |
| 0.1, follow-up (16,000 shots) | 0.075 / 0.068 | 0.050 / 0.046 | **1.48** (gap 3.0σ) |
| 0.2 | 0.150 / 0.143 | 0.100 / 0.099 | **1.44** |
| 0.4 | 0.300 / 0.287 | 0.200 / 0.173 | **1.66** |

![Empirical ROC curves from hardware shots (blocks of N = 40 probes), entangled (blue) vs unentangled (orange), with the binomial model (dotted).](../docs/markdown/11_quantum_illumination_files/11_quantum_illumination_25_3.png)

**Findings.**
- The quantum-illumination advantage **reproduces on hardware** at every reflectivity tested, with the predicted size.
- False-alarm rates matched the ideal (0.254 vs 0.25, and 0.507 vs 0.50).
- **The weakest target needed more shots.** At η = 0.1 the first run (4,000 shots) was inconclusive: its unentangled value fluctuated up by 0.7σ and hid the gap. A 16,000-shot follow-up on the same qubits gave a ratio of 1.48 at 3.0σ, and 2.70× fewer probes for $P_d = 0.9$ at $P_{fa} = 10^{-3}$ (ideal 2.78). The entangled probe kept about 91–95 % of its ideal $P_d - P_{fa}$ at every η.

**Caveat.** This is a qubit toy model of the mechanism. Real quantum radar uses microwave fields; its advantage is limited to very low signal levels and needs receivers that are hard to build, and its practical value is debated.

## 5. Heisenberg-limited phase estimation as Doppler estimation (notebook 12)

**Claim (Higgins et al. 2007; non-adaptive protocol from Higgins et al. 2009).** Estimating a phase from N independent passes gives an error $\propto 1/\sqrt{N}$ (the *standard quantum limit*, ordinary averaging). Letting a single qubit pass the phase element m = 1, 2, 4, … times and combining the results gives error $\propto$ **1/N** (the *Heisenberg limit*), without entanglement.

**Radar mapping:**

| Phase estimation | Radar |
|---|---|
| phase per pass | Doppler phase per pulse |
| m passes | a CPI of m pulses |
| the two measurement bases | I/Q samples |
| larger m | finer but more ambiguous |
| combining m = 1, 2, 4, … | **staggered PRFs / CPIs** to resolve ambiguity |

Each pass was forced to be a real pulse pair on the hardware, so the resource count is honest.

**Ideal check.**
- With repetitions $M_k = 3 + 2(K-1-k)$, which gives more shots at the coarse levels, $N\,\Delta\phi$ stays flat at about 6–7 from N = 22 to 1,242. Averaging keeps $\sqrt{N}\,\Delta\phi \approx 1.1$.
- Too few coarse repetitions cause wrong-lobe gross errors: the multi-PRF failure mode.

**Hardware (ibm_fez q147, 24 phases × 14 settings × 150 shots, resampled into 3,600 trials per point):**

![Phase error versus total passes N for ideal, noisy-simulator and hardware data (left; dotted line 1/√N, dashed line π/N), and the measured contrast versus CPI length m (right).](../docs/markdown/12_heisenberg_phase_estimation_files/12_heisenberg_phase_estimation_19_1.png)

**Findings:**
- The fitted slope of log Δφ against log N is **−0.84** on hardware, against −0.91 ideal and −0.5 for averaging.
- At N = 1,242 passes the error is **0.0080 rad**: 3.9× below the averaging limit and only 1.4× above ideal.
- Contrast (coherent-integration efficiency) fell from 0.98 at m = 1 to 0.87 at m = 64. The noisy simulator predicted 0.97.
- A temporary bump at N = 134–290 comes from wrong-lobe errors at the levels where contrast dipped.

## 5b. Buying back dynamic range with error mitigation (notebook 13)

**Question.** How much of the noise floor in notebooks 10 and 10A can error mitigation remove, and which technique removes which part?

**Method.** Four techniques were built by hand into the circuits, so all variants ran in one job (ibm_marrakesh, 28 s), on the same chip at the same time:
- **Readout correction** ≈ ADC calibration.
- **Dynamical decoupling (DD):** X pulses on idle qubits. Its filter function is a band-pass that rejects slow noise, like a chopper-stabilized amplifier.
- **Pauli twirling** ≈ dithering: a coherent error that grows with N² becomes noise that grows with N.
- **Zero-noise extrapolation (ZNE)** by gate folding, at 1×, 3× and 5× the noise ≈ a Y-factor extrapolation to zero noise.

Each was applied cumulatively to two filters.

| Step | 1-qubit low-pass, d = 13 (stopband) | 4-qubit 8-bin filter (suppression / floor) |
|---|---|---|
| raw | −13.6 dB | 5.7 dB / 0.082 |
| + readout | −14.1 dB | 6.1 dB / 0.046 |
| + DD | n/a | 7.9 dB / 0.013 |
| + twirling | n/a | 7.5 dB / 0.038 |
| + ZNE | −15.0 dB | 8.6 dB / 0.005 ± 0.012 |
| design | −17.1 dB | 7.7 dB / 0 |

**Findings:**
- **Multi-qubit circuit:** the stack removed the floor. DD gave the largest single gain, which shows slow idle-qubit noise (crosstalk) that the simulator doesn't model; it also distorted the passband. Twirling restored the shape, and ZNE slightly overshot the design.
- **Single-qubit pulse train:** only about a third of the floor scaled with folding, so it was incoherent. The rest is coherent pulse error, which folding cancels by construction. d = 25 remained no better than d = 13 (both −15.0 dB after ZNE).
- **Cost:** 6× the shots for the full stack on the 4-qubit filter.

## 6. Cross-cutting lessons

1. **Select qubits from fresh calibration.** A single bad qubit cost a factor of 35 in accuracy (+92 vs +2.6 mHa). Scoring and pinning qubits is cheap and was decisive in every later experiment.
2. **Calibration-based noise models are optimistic.** They under-predicted the error every time. The VQE energy came out at +37 vs +11 mHa predicted by a model built from the live calibration. FakeFez, the stored calibration snapshot, predicted a −19 dB QSP floor (measured −15 dB) and a phase-estimation contrast of 0.97 at m = 64 (measured 0.87). Expect real hardware to be several dB worse than the model.
3. **Processing gain stops at a pulse-count floor.** Deeper circuits buy sharper responses (QSP) or finer estimates (phase estimation) only until accumulated pulse error dominates. On this device that happened somewhere between about 26 and 128 single-qubit pulses, depending on how sensitive the measurement is.
4. **Statistics need care.** Gross errors dominate circular variance (phase estimation), and small effects need many shots: at η = 0.1 a 0.7σ fluctuation made the illumination advantage look absent until 4× more shots showed it at 3σ. The same caution applies as for low-P_fa radar detection estimates.
5. **The quantum advantages are real but modest on a qubit scale:**
   - 1.5× single-shot distinguishability and 3× error exponent (illumination);
   - a 1/N instead of 1/√N error law (phase estimation).

   Both survived real hardware noise at least in part.
6. **Match the mitigation to the error type.** DD + twirling + ZNE recovered the 4-qubit filter's floor (multi-qubit, incoherent, crosstalk). It gained only 1.4 dB on a 1-qubit pulse train whose floor is mostly coherent. That needs composite pulses or calibration instead (notebook 13).

## Appendix A. Hardware job ledger (capstone)

| Job | Device / qubits | Size | QPU time |
|---|---|---|---|
| `09A-level0/1/2` | ibm_fez q131–132, q143–144 | 3 Estimator jobs, 2 layouts × 5 observables | 7 + 8 + 18 s |
| `10-qsp` | ibm_fez q147 | 99 circuits × 600 shots | 18 s |
| `10A-apps` | ibm_kingston q38, q48–50 | 36 PUBs × 1,000 shots (BB1 sweep + spectral filter) | 12 s |
| `11-qi` | ibm_fez q143–146 | 8 circuits × 4,000 shots | 11 s |
| `11-qi-eta01` | ibm_fez q143–146 | 4 circuits × 16,000 shots (η = 0.1 follow-up) | 19 s |
| `12-hl` | ibm_fez q147 | 336 circuits × 150 shots | 16 s |
| `13-mitigation` | ibm_marrakesh q5; q6, q7, q8, q17 | 46 PUBs, 94,000 shots (mitigation ladder) | 28 s |
| **Total** | | | **137 s** |

All jobs ran on 2026-12-13, except `13-mitigation` (2026-12-14 01:16 UTC). The full project (notebooks 00–13) used 228 s of the 600 s budget.

## Appendix B. Where to find the details

Each experiment is a notebook in the repository. Each notebook gives the theory before every code cell, the noisy-simulator rehearsal, the hardware cell (reloads the saved job) and a dated session log. Readable versions:

- Markdown, rendered on GitHub: `docs/markdown/`
- PDF: `docs/pdf/`

Notebooks: `09A_vqe_followup`, `10_quantum_signal_processing`, `10A_qsp_applications`, `11_quantum_illumination`, `12_heisenberg_phase_estimation`, `13_error_mitigation_dynamic_range`.

## References

1. G. H. Low and I. L. Chuang, "Optimal Hamiltonian simulation by quantum signal processing," *Phys. Rev. Lett.* **118**, 010501 (2017).
2. J. M. Martyn, Z. M. Rossi, A. K. Tan and I. L. Chuang, "Grand unification of quantum algorithms," *PRX Quantum* **2**, 040203 (2021).
3. Y. Dong, X. Meng, K. B. Whaley and L. Lin, "Efficient phase-factor evaluation in quantum signal processing," *Phys. Rev. A* **103**, 042419 (2021).
4. S. Lloyd, "Enhanced sensitivity of photodetection via quantum illumination," *Science* **321**, 1463 (2008).
5. S.-H. Tan et al., "Quantum illumination with Gaussian states," *Phys. Rev. Lett.* **101**, 253601 (2008).
6. S. Barzanjeh et al., "Microwave quantum illumination using a digital receiver," *Science Advances* **6**, eabb0451 (2020).
7. B. L. Higgins, D. W. Berry, S. D. Bartlett, H. M. Wiseman and G. J. Pryde, "Entanglement-free Heisenberg-limited phase estimation," *Nature* **450**, 393 (2007).
8. B. L. Higgins et al., "Demonstrating Heisenberg-limited unambiguous phase estimation without adaptive measurements," *New J. Phys.* **11**, 073023 (2009).
9. S. Wimperis, "Broadband, narrowband, and passband composite pulses for use in advanced NMR experiments," *J. Magn. Reson. A* **109**, 221 (1994).
10. G. H. Low, T. J. Yoder and I. L. Chuang, "Methodology of resonant equiangular composite quantum gates," *Phys. Rev. X* **6**, 041067 (2016).
11. A. Gilyén, Y. Su, G. H. Low and N. Wiebe, "Quantum singular value transformation and beyond," *Proc. STOC* (2019).
12. L. Viola, E. Knill and S. Lloyd, "Dynamical decoupling of open quantum systems," *Phys. Rev. Lett.* **82**, 2417 (1999).
13. J. J. Wallman and J. Emerson, "Noise tailoring for scalable quantum computation via randomized compiling," *Phys. Rev. A* **94**, 052325 (2016).
14. K. Temme, S. Bravyi and J. M. Gambetta, "Error mitigation for short-depth quantum circuits," *Phys. Rev. Lett.* **119**, 180509 (2017).
