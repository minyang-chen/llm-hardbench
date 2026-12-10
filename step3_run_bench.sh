#!/bin/bash
# step3_run_bench.sh — run hardbench.py against a model behind the OpenAI-compatible server.
#
#   bash step3_run_bench.sh LABEL MODEL [options]   # a run; the same LABEL again resumes
#   bash step3_run_bench.sh report LABEL [LABEL...] # compare runs -> results/REPORT-<a>-vs-<b>.md
#
# A stopped run resumes where it stopped (answered items are skipped); --retry-errors
# also runs the items whose request failed again.
#
# The 2026-12-06 comparison (the old run_pair.sh) was:
#   bash step3_run_bench.sh qwen4-gguf strata-qwen4-35b-a3b-ud-q4_k_xl --workers 2 --retry-errors
#   bash step3_run_bench.sh inkling-q8 strata-inkling-2-mini-q8kxl    --workers 4 --retry-errors
#   bash step3_run_bench.sh report qwen4-gguf inkling-q8
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
[ -x "$PY" ] || { echo "error: .venv missing; run step1_setenv.sh first" >&2; exit 1; }

usage() {
    cat <<'USAGE'
usage:
  bash step3_run_bench.sh smoke MODEL [options]      is this server and model usable? (fails loudly if not)
  bash step3_run_bench.sh LABEL MODEL [options]      run the bench (options below)
  bash step3_run_bench.sh report LABEL [LABEL ...]   compare saved runs, writes results/REPORT-*.md

smoke options: --host, --limit (default 2), --suites, --workers, --effort, --label, --accept-meta-change
  It checks the model id against /v1/models, runs 2 items of every suite, and fails (exit 1) if any suite
  got no answer at all - printing the server's own first error, e.g. a llama-swap "engine stopped".

run options (passed to hardbench.py, defaults shown):
  --workers N       requests at once (default 2; use the model's parallel slots)
  --host URL        OpenAI-compatible server (default http://127.0.0.1:18020, llama-swap)
  --effort LEVEL    reasoning_effort: off | low | high | xhigh (default high)
  --temperature T   sampling temperature (default 0)
  --suites LIST     comma list, e.g. math500,livecode (default: all 8 suites)
  --limit N         first N items of each suite (a smoke test; try --limit 2)
  --retry-errors    run the items whose request failed again
  --api-key KEY     or set HARDBENCH_API_KEY
  --data-dir DIR    question sets to read (default data/; e.g. data-big from step2)
  --accept-meta-change
                    resume a label whose saved model/effort/temperature/host differ (mixes runs)

examples:
  bash step3_run_bench.sh smoke strata-qwen4-35b-a3b-ud-q4_k_xl --host http://192.168.1.206:18020
  bash step3_run_bench.sh smoke test-model --limit 2          # 2 items of every suite, then a verdict
  bash step3_run_bench.sh mylabel my-model --workers 4        # full run
  bash step3_run_bench.sh report mylabel otherlabel           # paired comparison
USAGE
}

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    "")
        usage >&2
        exit 1
        ;;
    smoke)
        shift
        [ $# -ge 1 ] || { echo "usage: step3_run_bench.sh smoke MODEL [options]  (see --help)" >&2; exit 1; }
        MODEL="$1"; shift
        exec "$PY" -u hardbench.py smoke --model "$MODEL" "$@"
        ;;
    report)
        shift
        [ $# -ge 1 ] || { echo "usage: step3_run_bench.sh report LABEL [LABEL ...]" >&2; exit 1; }
        exec "$PY" hardbench.py report "$@"
        ;;
esac

[ $# -ge 2 ] || { echo "usage: step3_run_bench.sh LABEL MODEL [options]  (see --help)" >&2; exit 1; }
LABEL="$1"; MODEL="$2"; shift 2
exec "$PY" -u hardbench.py run --label "$LABEL" --model "$MODEL" "$@"