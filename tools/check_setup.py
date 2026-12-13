"""Check that this machine can run the project. Free: no QPU time is used.

    python tools/check_setup.py [--kernel quantum-notes]

Each line is OK, WARN (optional part missing) or FAIL (the notebooks won't run). Exit code 1 on any FAIL.
"""
import importlib.metadata as md
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
fails = 0


def report(status, what, detail=""):
    global fails
    fails += status == "FAIL"
    print(f"[{status:<4}] {what}" + (f": {detail}" if detail else ""))


# 1. Python
v = sys.version_info
report("OK" if v[:2] == (3, 12) else ("WARN" if (3, 10) <= v[:2] <= (3, 13) else "FAIL"),
       "Python", f"{v.major}.{v.minor}.{v.micro} (tested with 3.12)")

# 2. Pinned packages
for line in (ROOT / "requirements.txt").read_text().splitlines():
    m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)", line.strip())
    if not m:
        continue
    name, want = m.groups()
    try:
        have = md.version(name)
        report("OK" if have == want else "WARN", name, have if have == want else f"{have} installed, {want} tested")
    except md.PackageNotFoundError:
        report("WARN" if name == "pypandoc_binary" else "FAIL", name, "not installed")

# 3. Jupyter kernel
kernel = sys.argv[sys.argv.index("--kernel") + 1] if "--kernel" in sys.argv else "quantum-notes"
try:
    specs = json.loads(subprocess.run([sys.executable, "-m", "jupyter", "kernelspec", "list", "--json"],
                                      capture_output=True, text=True).stdout)["kernelspecs"]
    if kernel in specs:
        argv0 = specs[kernel]["spec"]["argv"][0]
        same = Path(argv0).resolve() == Path(sys.executable).resolve()
        report("OK" if same else "WARN", f"Jupyter kernel '{kernel}'",
               "uses this .venv" if same else f"points to {argv0}, not this .venv (re-run setup)")
    else:
        report("FAIL", f"Jupyter kernel '{kernel}'", "not registered (run setup)")
except Exception as e:  # noqa: BLE001
    report("FAIL", "Jupyter", str(e))

# 4. A real simulation
try:
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    qc = QuantumCircuit(2); qc.h(0); qc.cx(0, 1); qc.measure_all()
    counts = AerSimulator(seed_simulator=1).run(qc, shots=1000).result().get_counts()
    ok = set(counts) == {"00", "11"}
    report("OK" if ok else "FAIL", "Bell-state simulation (Aer)", str(counts))
except Exception as e:  # noqa: BLE001
    report("FAIL", "Bell-state simulation (Aer)", str(e))

# 5. IBM credentials (optional: only the hardware cells need them)
cred = Path.home() / ".qiskit" / "qiskit-ibm.json"
report("OK" if cred.exists() else "WARN", "IBM Quantum credentials",
       str(cred) if cred.exists() else "none; simulator cells work, hardware cells need: python connect_ibm.py")
jobs = json.loads((ROOT / "hardware_jobs.json").read_text()) if (ROOT / "hardware_jobs.json").exists() else {}
report("OK", "Saved hardware jobs", f"{len(jobs)} in hardware_jobs.json (reload only with the IBM account that ran them)")

# 6. PDF toolchain (optional: only tools/build_docs.py needs it)
try:
    from build_docs import find_lualatex
    lua = find_lualatex()
    report("OK" if lua else "WARN", "lualatex (PDF builds)", lua or "not found; run setup with -Docs / --docs")
except Exception as e:  # noqa: BLE001
    report("WARN", "lualatex (PDF builds)", str(e))
try:
    import pypandoc
    report("OK", "pandoc", pypandoc.get_pandoc_version())
except Exception:  # noqa: BLE001
    report("WARN", "pandoc", "not available (pip install pypandoc_binary)")

print("\nAll required checks passed." if not fails else f"\n{fails} required check(s) failed.")
sys.exit(1 if fails else 0)
