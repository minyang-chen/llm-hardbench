#!/bin/bash
# step1_setenv.sh — clean up the environment and rebuild .venv from requirements.txt.
#
# Why: the old .venv was created on another machine path with a python built for
# a newer glibc, so .venv/bin/python cannot run here. This script removes it,
# recreates the venv with a working python (>= 3.10), installs requirements.txt,
# and smoke-tests the two scorer dependencies.
#
#   bash step1_setenv.sh
set -euo pipefail
cd "$(dirname "$0")"

# --- pick a working python -------------------------------------------------
PY=""
for cand in python3.11 python3.12 python3.13 python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PY="$(command -v "$cand")"
        break
    fi
done
[ -n "$PY" ] || { echo "error: no python >= 3.10 found" >&2; exit 1; }
echo "using $PY ($("$PY" -V 2>&1))"

# --- cleanup -----------------------------------------------------------------
if [ -d .venv ]; then
    echo "removing old .venv"
    rm -rf .venv
fi

# --- create + install --------------------------------------------------------
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip wheel
.venv/bin/pip install -r requirements.txt

# --- smoke test --------------------------------------------------------------
.venv/bin/python - <<'EOF'
import lm_eval, math_verify  # noqa: F401
from lm_eval.tasks.ifeval import utils  # the official IFEval checker
print("imports ok: lm_eval", lm_eval.__version__)
EOF

echo
echo "done. next steps:"
echo "  .venv/bin/python hardbench.py run --label NAME --model MODEL --workers N --limit 2   # smoke test"
echo "  .venv/bin/python hardbench.py run --label NAME --model MODEL --workers N             # full run"