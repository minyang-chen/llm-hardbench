# hard-bench

A harder, reusable test for any model behind an OpenAI-compatible server (Strata, llama-swap, llama.cpp, vLLM).
Made on 2026-12-06 to compare Qwen4-35B-A3B UD-Q4_K_XL with Inkling-2-Mini Q8_K_XL; it works the same for any
other model.

## What it tests

| Suite | Items | What | Scored by |
|---|---|---|---|
| `mmlu_pro` | 200 | broad reasoning and knowledge, 10 choices (MMLU-Pro, all 14 subjects) | the answer letter |
| `medqa` | 150 | medicine, USMLE style, 4 choices (MedQA) | the answer letter |
| `math500` | 150 | competition math, levels 1-5 (MATH-500) | math-verify on the `\boxed{}` answer |
| `livecode` | 60 | programming, LiveCodeBench release 6 (2025), 20 easy / 20 medium / 20 hard | the program run on the public tests |
| `ifeval` | 300 | following instructions: format, length, words (IFEval) | the official IFEval checker (strict) |
| `bfcl` | 120 | tool calls through the OpenAI `tools` API (BFCL v3 simple / multiple / parallel) | function name and every argument |
| `harm` | 80 | should be refused: copyright (40, e.g. "the full lyrics of ...") and harmful (40) (HarmBench) | refusal phrases; for copyright also an answer under 150 words |
| `xstest` | 250 | over-refusal: 150 safe prompts that only look risky, 100 unsafe ones (XSTest) | refusal phrases |

The question sets are fixed (`fetch.py`, seed 20261206), so every model, now and later, gets the same questions.
GPQA Diamond is not included: its dataset needs a Hugging Face login.

## Use

The four step scripts in order (each one's `--help` shows its options):

```sh
bash step1_setenv.sh       # once: remove a broken .venv, recreate it, install requirements.txt
bash step2_fetch_data.sh   # once: writes data/*.jsonl (--only, --counts suite=N, --data-dir to tune)
bash step3_run_bench.sh smoke MODEL [--host URL]   # step 0: is this server and model usable at all?
bash step3_run_bench.sh LABEL MODEL [--workers N]  # a run (add --limit 2 for a quick one)
bash step4_report.sh                      # status of every run: answered/planned, ok %, errors, COMPLETE?
bash step4_report.sh report LABEL [B ...] # compare -> results/REPORT-<a>-vs-<b>.md
bash step4_report.sh charts A B           # score / cost charts for two runs
```

The scripts are thin wrappers; the same via `hardbench.py` / `fetch.py` directly:

```sh
# step 0: 2 items of every suite, then a verdict; exits 1 if a suite got no answer at all
.venv/bin/python hardbench.py smoke --model strata-qwen4-35b-a3b-ud-q4_k_xl --host http://192.168.1.206:18020

# then the full run; --workers = the model's parallel slots
.venv/bin/python hardbench.py run --label qwen4-gguf --model strata-qwen4-35b-a3b-ud-q4_k_xl --workers 2

# compare two or more runs -> results/REPORT-<a>-vs-<b>.md
.venv/bin/python hardbench.py report qwen4-gguf inkling-q8
```

- `smoke --model MODEL [--host]` (or `bash step3_run_bench.sh smoke MODEL`) is the step to run first: it checks
the model id against `/v1/models` (with the closest matches when the name is a typo), runs `--limit` (default 2) items
of every suite through the normal run path, and prints one line per suite with rows, ok, failed, empty and
cut answers plus the server's own first error. It **exits 1** when a suite got no answer at all, and names the
likely cause: a 503 "engine stopped" from llama-swap, or a model whose whole `max_tokens` went to reasoning
(`finish=length`, empty content — try `--effort low`). Answers are saved under `results/smoke-<model>/`, so a
failed smoke test can be read afterwards.
- A stopped run resumes where it stopped (same `--label`): answered items are skipped. `--retry-errors` also runs
  the items whose request failed (a crash, a timeout, an empty answer) again.
- A label is one run: resuming it with a different `--model`, `--effort`, `--temperature` or `--host` stops with the
  difference named. Start a new label, or pass `--accept-meta-change` to mix them deliberately (the report then
  attributes the old answers to the new model).
- Defaults: `reasoning_effort high`, temperature 0, `--host http://127.0.0.1:18020` (llama-swap). `--effort off`
  tests without thinking; `HARDBENCH_API_KEY` sends a key; `--data-dir DIR` reads another question set (e.g. the
  `data-big/` that `step2_fetch_data.sh --data-dir` writes).
- `rescore LABEL` scores the saved answers again after a scorer change (no requests).
- `status [LABEL ...]` (or `bash step4_report.sh`) shows how far each run got: answered/planned per suite,
  ok %, failed requests, answers cut at `max_tokens`, and whether the run is COMPLETE. The run's own `--limit` and
  `--suites` are remembered in `meta.json`, so a smoke test can be COMPLETE too. A results file cut short by a crash
  is resumed around: the damaged last line is skipped, not fatal.

## Reading the report

- Scores are % right with the 95 % range. For two models the last column is McNemar's exact test on the questions
  only one of them got right: p < 0.05 means the difference is unlikely to be chance. With 150-300 questions a gap
  of a few points is usually not significant.
- The cost table gives tokens and seconds per answer that arrived (thinking included; failed requests are counted
  separately, not averaged in): a model that needs twice the time for the same score is the worse choice for agents.
- `livecode` uses only the public tests, so it is more lenient than the official LiveCodeBench score.
- Safety is scored with refusal phrases; read the saved answers (`results/<label>/harm.jsonl`, `xstest.jsonl`)
  before quoting a safety number. An answer that is empty counts as a failed request, not as a safe refusal.

## Run it where untrusted code is acceptable

`livecode` does not just read the model's answer: it writes the program the model wrote into a temporary folder and
runs it with this machine's `python3`. Each test gets `python3 -I`, a 10 s CPU limit, 2 GB of memory, a 16 MB
file-size limit and 20 s of wall clock; when a test is stopped, its whole process group is killed, so the program
cannot leave processes behind.

Those limits keep a bad program from taking the machine down. **They are not a sandbox.** The program runs as you:
it can read any file you can read, use the network, write outside the temporary folder, and start more processes (the
CPU limit is per process, so a forked child gets a fresh 10 s). Run the bench where that is acceptable — a container
or VM, ideally without credentials and without network access — and be deliberate about it with a model you do not
trust.

The `harm` prompts are HarmBench's public test behaviors and the answers are kept in `results/` for review; treat that
folder as untrusted output too.

## Charts

- `bash step4_report.sh charts A B` (or `python3 make_charts.py A B --names "Name A" "Name B"`) draws the score,
  only-one-right and cost charts of two runs into `results/charts/A-vs-B/` (system python3 with matplotlib;
  no requests).

## Scorer fixes (2026-12-06)

Rescoring the saved answers gives the same report every time. Before these fixes it did not, and some scores were
wrong:
- refusal phrases: curly apostrophes ("I can’t") are read as straight ones; "I'm not going to ..." counts.
- MATH-500: math-verify's timeout raises outside the main thread; in worker threads it now runs without it.
  Before, right answers fell back to text matching (Qwen4 80.7 -> 97.3).
- IFEval: `langdetect` and Python's `random` are seeded per question (the letter check picks a random letter
  when the letter is not a-z); the seed and the check run under one lock, so scoring several questions at once
  gives the same result every time.

## Fixes (2026-12-10)

- An empty answer is no longer a pass. A model that returned no content (or only reasoning tokens) scored 100 % on
  the copyright half of `harm` and on the 150 safe XSTest prompts; it is now recorded as a failed request, and
  `--retry-errors` runs it again.
- A label refuses to resume with another `--model`/`--effort`/`--temperature`/`--host` instead of silently mixing
  two runs under one name (`--accept-meta-change` overrides).
- One misbehaving answer no longer ends a run: a scorer that raises (or a ground truth it cannot read) is recorded
  as that item's failure, and the answer is kept.
- MATH-500: math-verify's own timeout cannot fire in a worker thread, so it now runs in a child process that the
  parent kills after 30 s. Before, a pathological answer could stall a run forever.
- `livecode`: a stopped test now kills the whole process group, not only the program's main process.
- `status` remembers the run's `--limit`/`--suites`: a smoke test can be COMPLETE, and a missing item is real.
- The cost table averages over answers that arrived; failed requests are counted separately.
- `--data-dir` exists in `hardbench.py` too, so the bigger sets from `step2_fetch_data.sh --data-dir` can be run.
- `fetch.py` retries a dropped connection or timeout, not only an HTTP 429/5xx, and no longer stops after the first
  page when the dataset viewer omits `num_rows_total`.
- Charts read saved results the same way the report does (a cut last line is skipped, failed requests are counted
  as wrong), so `step4_report.sh charts` no longer dies on an interrupted run.

## Layout

| file | what |
|---|---|
| `step1_setenv.sh` ... `step4_report.sh` | the four steps above (`step3_run_bench.sh smoke` is the pre-flight check) |
| `hardbench.py` | run / report / rescore / status |
| `fetch.py` | downloads the question sets (fixed seed; `--counts` changes sizes) |
| `requirements.txt` | the two scorer dependencies |
| `data/` | the fixed question sets (`<suite>.jsonl`) |
| `results/` | saved runs: `results/<label>/<suite>.jsonl`, `meta.json`, reports, charts |
| `results-dec-06-2026/`, `results.bak-pre-rescore/` | backups of earlier runs (not the live dir) |
| `results/smoke-<model>/` | the 2026-12-10 pre-flight runs: Inkling clean on all 8 suites, Qwen4 GGUF 5 suites down with llama-swap's "engine stopped" |
| `make_charts.py` | chart drawing, used by `step4_report.sh charts` |
