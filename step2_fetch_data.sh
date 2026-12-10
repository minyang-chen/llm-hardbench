#!/bin/bash
# step2_fetch_data.sh — download the hard-bench question sets into data/ via fetch.py.
#
# With no options it downloads only the suites missing from data/, at the fixed
# 2026-12-06 sizes. --counts changes the sizes; --data-dir writes elsewhere.
#
#   bash step2_fetch_data.sh                                # missing suites, default sizes
#   bash step2_fetch_data.sh --only mmlu_pro,medqa          # only these suites
#   bash step2_fetch_data.sh --counts mmlu_pro=400          # bigger set (re-downloads with --force)
#   bash step2_fetch_data.sh --counts ifeval=1000 --data-dir data-big   # a bigger set beside data/
#   bash step2_fetch_data.sh --help
#
# Everything after the script name is passed straight to fetch.py.
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
if [ ! -x "$PY" ]; then
    PY="$(command -v python3 || true)"                # fetch.py needs only the stdlib
fi
[ -n "$PY" ] || { echo "error: no python found (run step1_setenv.sh first)" >&2; exit 1; }

case "${1:-}" in
    -h|--help)
        cat <<'USAGE'
usage: bash step2_fetch_data.sh [fetch.py options]

  (no options)          download the suites missing from data/ at the default sizes
  --only SUITE[,SUITE]  download only these suites (mmlu_pro, medqa, math500, livecode,
                        ifeval, bfcl, harm, xstest)
  --counts SUITE=N[,...]  how many items each suite gets, e.g. --counts mmlu_pro=400
                        (bfcl splits simple/multiple/parallel as 50/35/35 of the total,
                         harm as copyright/standard halves, xstest as 150/100 proportions)
  --data-dir DIR        write the jsonl files somewhere else (default: data/)
  --force               download again even if the file already exists

Default sizes (the fixed 2026-12-06 set):
  mmlu_pro=200  medqa=150  math500=150  livecode=60  ifeval=300  bfcl=120  harm=80  xstest=250

A changed count samples DIFFERENT questions: results on the new set do not compare
with runs on the default set. Keep the default set intact by using --data-dir.
USAGE
        exit 0
        ;;
esac

echo "using $PY ($("$PY" -V 2>&1))"
"$PY" fetch.py "$@"