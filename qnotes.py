"""Shared helpers for the quantum-notes notebooks.

QPU budget check, job cost, and *cached* hardware runs (Sampler and Estimator): a job is saved under a label in
hardware_jobs.json, so re-running a cell reloads the result instead of resubmitting.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2 as Estimator, SamplerV2 as Sampler

JOBS_FILE = Path(__file__).with_name("hardware_jobs.json")


def show_usage(service):
    """Print and return QPU usage over the last 28 days (free to call).

    The Open plan's 600 s is a *rolling* 28-day window, not a fixed period: usage_period runs from
    28 days ago to now, and each job stops counting 28 days after it ran.
    """
    u = service.usage()
    print(f"QPU time used in the last 28 days: {u['usage_consumed_seconds']:.0f} s of "
          f"{u['usage_limit_seconds']} s ({u['usage_remaining_seconds']:.0f} s left)")
    print(f"Window: {u['usage_period']['start_time'][:10]} -> now (rolling; a job's time frees up 28 days after it ran)")
    return u


def job_cost(job):
    """QPU seconds charged for a finished job, or None if IBM hasn't finalized it yet (free to call).

    Prefer this to job.usage(), which returns 0 until IBM finishes the usage calculation.
    """
    usage = job.metrics().get("usage") or {}
    return usage.get("qpu_charge_time_seconds") if usage.get("status") == "complete" else None


def print_job_cost(job):
    """Print the job's QPU cost, record cost and run time in hardware_jobs.json, and print a session-log line.

    Called at the end of every hardware cell, so each job that ran is recorded even if nobody edits the
    notebook's session log by hand. Free to call.
    """
    cost = job_cost(job)
    if cost is None:
        print("QPU time for this job is not final yet: re-run later, or compare show_usage before/after.")
        return
    print(f"QPU time charged for this job: {cost} s")
    ran = (job.metrics().get("timestamps") or {}).get("running")
    jobs = _load_jobs()
    for label, rec in jobs.items():
        if rec["job_id"] == job.job_id():
            if rec.get("qpu_seconds") != cost or rec.get("ran_utc") != (ran or "")[:16]:
                rec.update(qpu_seconds=cost, ran_utc=(ran or "")[:16])
                JOBS_FILE.write_text(json.dumps(jobs, indent=2))
            print(f"Session-log line: hardware `{label}` on {rec['backend']} (job `{job.job_id()}`, "
                  f"ran {rec['ran_utc'].replace('T', ' ')} UTC), cost {cost} s.")
            break


def estimate_cost(n_circuits, shots_per_circuit):
    """Rough QPU seconds for one job, from the 00-02 jobs: ~2 s per job + ~0.3 s per 1,000 shots."""
    total = n_circuits * shots_per_circuit
    est = 2 + 0.3 * total / 1000
    print(f"{n_circuits} circuits x {shots_per_circuit} shots = {total:,} shots -> roughly {est:.0f} s of QPU time")
    return est


def _load_jobs():
    return json.loads(JOBS_FILE.read_text()) if JOBS_FILE.exists() else {}


def _reuse_or_prepare(service, label, run, max_seconds, backend, transpile):
    """Shared first half of the cached runners.

    Returns ("reuse", job, backend_name), ("off", None, None) or ("submit", None, backend).
    """
    jobs = _load_jobs()
    if label in jobs:
        try:
            job = service.job(jobs[label]["job_id"])
        except Exception as e:  # e.g. another IBM account, or the job expired on IBM's side
            print(f"Saved job '{label}' ({jobs[label]['job_id']}) can't be loaded with this IBM account "
                  f"({type(e).__name__}). Its results are recorded in this notebook's session log.\n"
                  f"To run it yourself, remove '{label}' from hardware_jobs.json and set the run switch to True.")
            return "off", None, None
        print(f"Reusing saved job '{label}' ({jobs[label]['job_id']}): no QPU time spent.")
        return "reuse", job, jobs[label]["backend"]
    if not run:
        print(f"Hardware run is off and '{label}' has no saved job: nothing sent.")
        return "off", None, None
    if show_usage(service)["usage_remaining_seconds"] < max_seconds:
        raise RuntimeError("Less QPU time left than this job's cap; not submitting.")
    if not transpile and backend is None:
        raise ValueError("transpile=False needs the backend the circuits were transpiled for.")
    backend = backend or service.least_busy(operational=True, simulator=False)
    print("Using", backend.name)
    return "submit", None, backend


def _save_job(label, job, backend):
    jobs = _load_jobs()
    jobs[label] = {"job_id": job.job_id(), "backend": backend.name,
                   "submitted": datetime.now().isoformat(timespec="seconds")}
    JOBS_FILE.write_text(json.dumps(jobs, indent=2))
    print(f"Submitted {job.job_id()}; saved as '{label}', so re-running will not resubmit.")


def run_sampler_cached(service, label, pubs, *, run=False, shots=1024, max_seconds=30, backend=None,
                       transpile=True, options=None):
    """Return (job, backend_name) for `label`, or (None, None) if nothing was sent.

    - label already saved  -> reload that job (no QPU time).
    - else if run=True     -> check budget, transpile, submit with a QPU-time cap, save the job ID.
    - else                 -> do nothing.

    pubs: list of circuits, or (circuit, parameter_values) tuples, as for SamplerV2.run.
    Use labels that are unique across notebooks, e.g. "01-ry-sweep".
    transpile=False sends the circuits as given: they must already be ISA circuits for `backend`.
    options: extra SamplerV2 options, e.g. {"dynamical_decoupling": {"enable": False}} (notebook 13).
    """
    state, job, backend = _reuse_or_prepare(service, label, run, max_seconds, backend, transpile)
    if state != "submit":
        return job, backend

    if transpile:
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
        isa_pubs = [(pm.run(p[0]), *p[1:]) if isinstance(p, tuple) else pm.run(p) for p in pubs]
    else:
        isa_pubs = list(pubs)

    sampler = Sampler(mode=backend)
    sampler.options.max_execution_time = max_seconds
    if options:
        sampler.options.update(**options)
    job = sampler.run(isa_pubs, shots=shots)
    _save_job(label, job, backend)
    return job, backend.name


def _map_observables(obs, layout):
    """Apply a transpiled circuit's layout to an observable or a (nested) list/array of them."""
    if isinstance(obs, (list, tuple, np.ndarray)):
        return [_map_observables(o, layout) for o in obs]
    return SparsePauliOp(obs).apply_layout(layout)


def run_estimator_cached(service, label, pubs, *, run=False, precision=0.04, resilience_level=0,
                         max_seconds=30, backend=None, transpile=True):
    """Estimator version of run_sampler_cached: return (job, backend_name), or (None, None).

    pubs: (circuit, observables) or (circuit, observables, parameter_values) tuples, as for EstimatorV2.run.
    precision: target standard error per expectation value; shots per circuit ~ 1 / precision**2.
    resilience_level: 0 = raw results (default here); 1-2 add error mitigation and cost more (notebook 08).
    transpile=True also maps the observables onto the physical qubits the transpiler chose.
    """
    state, job, backend = _reuse_or_prepare(service, label, run, max_seconds, backend, transpile)
    if state != "submit":
        return job, backend

    if transpile:
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
        isa_pubs = []
        for circ, obs, *rest in pubs:
            isa = pm.run(circ)
            isa_pubs.append((isa, _map_observables(obs, isa.layout), *rest))
    else:
        isa_pubs = list(pubs)

    estimator = Estimator(mode=backend)
    estimator.options.max_execution_time = max_seconds
    estimator.options.resilience_level = resilience_level
    estimator.options.default_precision = precision
    job = estimator.run(isa_pubs)
    _save_job(label, job, backend)
    return job, backend.name
