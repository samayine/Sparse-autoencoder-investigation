#!/usr/bin/env bash
# Run from any directory on Linux x86-64 with Python 3.12.
set -euo pipefail
cd "$(dirname "$0")"
if [ -n "${PYTHONOPTIMIZE:-}" ] && [ "$PYTHONOPTIMIZE" != 0 ]; then
    echo "Unset PYTHONOPTIMIZE to enable the experiment's integrity checks." >&2
    exit 1
fi
if [ -z "${SAE_PYTHON:-}" ]; then
    python3.12 -m venv .venv
    SAE_PYTHON="$PWD/.venv/bin/python"
    "$SAE_PYTHON" -m pip install --timeout 180 'torch==2.6.0+cpu' --index-url https://download.pytorch.org/whl/cpu
    "$SAE_PYTHON" -m pip install --timeout 180 -r requirements.txt
    "$SAE_PYTHON" -m pip freeze > local-versions.txt
fi
dest="replication-$(date -u +%Y%m%d-%H%M%S)"
"$SAE_PYTHON" run.py --out "$dest"
"$SAE_PYTHON" analyze.py --out "$dest"
"$SAE_PYTHON" paraphrases.py --out "$dest/paraphrases"
echo "Experiment and analysis complete. Results saved in $dest/"
