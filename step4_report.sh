#!/bin/bash
# step4_report.sh — inspect saved runs and write comparison reports.
#
#   bash step4_report.sh                      # status of every run under results/
#   bash step4_report.sh status LABEL ...     # status of named runs
#   bash step4_report.sh report LABEL [B...]  # paired comparison -> results/REPORT-<a>-vs-<b>.md
#   bash step4_report.sh rescore LABEL        # score saved answers again after a scorer change
#   bash step4_report.sh charts A B           # score/cost charts (system python3, matplotlib)
#
# status answers "how far did each run get": answered/total per suite, ok %, failed
# requests, answers cut at max_tokens, and COMPLETE vs still-resumable.
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
[ -x "$PY" ] || { echo "error: .venv missing; run step1_setenv.sh first" >&2; exit 1; }

usage() {
    cat <<'USAGE'
usage:
  bash step4_report.sh                      status of every run under results/
  bash step4_report.sh status [LABEL ...]   status of named runs
  bash step4_report.sh report LABEL [B...]  comparison report -> results/REPORT-<a>-vs-<b>.md
  bash step4_report.sh rescore LABEL        re-score saved answers (no requests)
  bash step4_report.sh charts A B           draw charts for two runs (needs matplotlib on system python3)
USAGE
}

case "${1:-status}" in
    -h|--help)
        usage
        exit 0
        ;;
    status)
        if [ $# -gt 0 ]; then shift; fi          # "shift" with no positional parameters fails under set -e
        exec "$PY" hardbench.py status "$@"
        ;;
    report|rescore)
        cmd="$1"; shift
        [ $# -ge 1 ] || { echo "usage: step4_report.sh $cmd LABEL [LABEL ...]" >&2; exit 1; }
        exec "$PY" hardbench.py "$cmd" "$@"
        ;;
    charts)
        shift
        [ $# -ge 2 ] || { echo "usage: step4_report.sh charts LABEL_A LABEL_B" >&2; exit 1; }
        exec python3 make_charts.py "$@"
        ;;
    *)
        echo "unknown command '${1}'" >&2
        usage >&2
        exit 1
        ;;
esac