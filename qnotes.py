"""Shared helpers for the quantum-notes notebooks.

QPU budget check and *cached* hardware runs: a job is saved under a label in
hardware_jobs.json, so re-running a cell reloads the result instead of resubmitting.
"""
import json
from datetime import datetime
from pathlib import Path

from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler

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
    cost = job_cost(job)
    print(f"QPU time charged for this job: {cost} s" if cost is not None
          else "QPU time for this job is not final yet: re-run later, or compare show_usage before/after.")


def _load_jobs():
    return json.loads(JOBS_FILE.read_text()) if JOBS_FILE.exists() else {}


def run_sampler_cached(service, label, pubs, *, run=False, shots=1024, max_seconds=30, backend=None,
                       transpile=True):
    """Return (job, backend_name) for `label`, or (None, None) if nothing was sent.

    - label already saved  -> reload that job (no QPU time).
    - else if run=True     -> check budget, transpile, submit with a QPU-time cap, save the job ID.
    - else                 -> do nothing.

    pubs: list of circuits, or (circuit, parameter_values) tuples, as for SamplerV2.run.
    Use labels that are unique across notebooks, e.g. "01-ry-sweep".
    transpile=False sends the circuits as given: they must already be ISA circuits for `backend`.
    """
    jobs = _load_jobs()
    if label in jobs:
        print(f"Reusing saved job '{label}' ({jobs[label]['job_id']}): no QPU time spent.")
        return service.job(jobs[label]["job_id"]), jobs[label]["backend"]
    if not run:
        print(f"Hardware run is off and '{label}' has no saved job: nothing sent.")
        return None, None

    if show_usage(service)["usage_remaining_seconds"] < max_seconds:
        raise RuntimeError("Less QPU time left than this job's cap; not submitting.")
    if not transpile and backend is None:
        raise ValueError("transpile=False needs the backend the circuits were transpiled for.")
    backend = backend or service.least_busy(operational=True, simulator=False)
    print("Using", backend.name)

    if transpile:
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
        isa_pubs = [(pm.run(p[0]), *p[1:]) if isinstance(p, tuple) else pm.run(p) for p in pubs]
    else:
        isa_pubs = list(pubs)

    sampler = Sampler(mode=backend)
    sampler.options.max_execution_time = max_seconds
    job = sampler.run(isa_pubs, shots=shots)

    jobs[label] = {"job_id": job.job_id(), "backend": backend.name,
                   "submitted": datetime.now().isoformat(timespec="seconds")}
    JOBS_FILE.write_text(json.dumps(jobs, indent=2))
    print(f"Submitted {job.job_id()}; saved as '{label}', so re-running will not resubmit.")
    return job, backend.name
