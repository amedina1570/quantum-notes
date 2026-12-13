#!/usr/bin/env bash
# One-time setup on macOS / Linux. Safe to re-run.
#   ./setup.sh               # .venv + packages + Jupyter kernel + IBM credentials (asked once)
#   ./setup.sh --docs        # also install the PDF toolchain (TinyTeX + LaTeX packages)
#   ./setup.sh --skip-ibm    # don't ask for IBM credentials
set -euo pipefail
cd "$(dirname "$0")"
DOCS=0; SKIP_IBM=0; KERNEL=quantum-notes
for a in "$@"; do case "$a" in
  --docs) DOCS=1 ;; --skip-ibm) SKIP_IBM=1 ;; --kernel=*) KERNEL="${a#*=}" ;;
  *) echo "unknown option $a"; exit 2 ;; esac; done

# 1. Python 3.12 virtual environment (3.10-3.13 work)
if [ ! -d .venv ]; then
  PY=$(command -v python3.12 || command -v python3)
  "$PY" -m venv .venv
fi
py=.venv/bin/python
"$py" -c "import sys; v=sys.version_info; print(f'Python {v.major}.{v.minor}.{v.micro}'); sys.exit(0 if (3,10)<=v[:2]<=(3,13) else 1)" \
  || { echo "Python 3.10-3.13 is required (3.12 recommended). Delete .venv and install Python 3.12."; exit 1; }

# 2. Packages  3. Kernel
"$py" -m pip install --upgrade pip
"$py" -m pip install -r requirements.txt
"$py" -m ipykernel install --user --name "$KERNEL" --display-name "Python ($KERNEL)"

# 4. IBM credentials (stored in ~/.qiskit, never in this repo)
if [ "$SKIP_IBM" = 1 ]; then
  echo "Skipping IBM credentials. Hardware cells need: .venv/bin/python connect_ibm.py"
elif [ -f "$HOME/.qiskit/qiskit-ibm.json" ]; then
  echo "IBM credentials already saved in ~/.qiskit/qiskit-ibm.json"
else
  "$py" connect_ibm.py
fi

# 5. Optional PDF toolchain  6. Check
[ "$DOCS" = 1 ] && bash tools/setup_docs.sh
"$py" tools/check_setup.py --kernel "$KERNEL"
echo "Done. Start Jupyter with: .venv/bin/python -m jupyterlab"
