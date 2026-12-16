#!/usr/bin/env bash
# Run from any directory on Linux x86-64 with Python 3.12.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --from-source ) ]]; then
    echo "Usage: bash reproduce.sh [--from-source]" >&2
    exit 2
fi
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
source_dir="$PWD"
dest="$PWD/replication-$(date -u +%Y%m%d-%H%M%S)"
if [[ ${1:-} == --from-source ]]; then
    # Start with code and checkpoint metadata only. All derived files stay in this run.
    export SAE_MODELS="${SAE_MODELS:-$PWD/models}"
    source_dir=$(mktemp -d "$PWD/replication-source-XXXXXXXX")
    cp checkpoints.json engine.py select_features.py dev.py heldout.py wording.py \
        freeze.py run.py analyze.py paraphrases.py "$source_dir/"
    echo "Selecting features and freezing both plans in ${source_dir##*/}/"
    "$SAE_PYTHON" "$source_dir/select_features.py"
    "$SAE_PYTHON" "$source_dir/freeze.py"
fi
echo "Running the CPU experiment in ${dest##*/}/"
"$SAE_PYTHON" "$source_dir/run.py" --out "$dest"
"$SAE_PYTHON" "$source_dir/analyze.py" --out "$dest"
"$SAE_PYTHON" "$source_dir/paraphrases.py" --out "$dest/paraphrases"
if [[ ${1:-} == --from-source ]]; then
    mv -T "$source_dir" "$dest/source"
fi
echo "Experiment and analysis complete. Results saved in ${dest##*/}/"
