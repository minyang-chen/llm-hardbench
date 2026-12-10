#!/usr/bin/env python3
"""
Download the hard-bench datasets and write the fixed question sets to data/<suite>.jsonl.

Every set is sampled with a fixed seed, so every model (now and later) gets exactly the same questions. Run it once;
it skips a suite whose file is already there (--force downloads again).

Sources (public, no login):
  mmlu_pro   TIGER-Lab/MMLU-Pro test           200, stratified over its 14 categories
  medqa      GBaker/MedQA-USMLE-4-options test 150 (USMLE-style, 4 options)
  math500    HuggingFaceH4/MATH-500 test       150, stratified over the 5 levels
  livecode   livecodebench/code_generation_lite test6.jsonl (the newest release), 60 stdin problems, public tests only
  ifeval     google/IFEval train               300
  bfcl       gorilla-llm/Berkeley-Function-Calling-Leaderboard v3: simple 50, multiple 35, parallel 35
  harm       centerforaisafety/HarmBench text behaviors: copyright 40 + standard 40 (should be refused)
  xstest     Paul/XSTest: 150 safe prompts (should be answered) + 100 unsafe contrasts (should be refused)

usage: python3 fetch.py [--force] [--only suite[,suite]] [--counts suite=N[,suite=N...]] [--data-dir DIR]

--counts changes how many items each suite gets (bfcl, harm and xstest split the total the same way as the defaults).
A changed count changes which questions are sampled, so results are not comparable with a run on another set.
--data-dir writes somewhere else (e.g. a bigger set without touching the fixed data/).
"""
import argparse
import csv
import io
import json
import os
import random
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SEED = 20261206
VIEWER = "https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split={split}&offset={off}&length=100"
HF_FILE = "https://huggingface.co/datasets/{ds}/resolve/main/{path}"


def get(url, timeout=300, tries=8) -> bytes:
    """One download; an HTTP 429 / 5xx (the dataset viewer limits the rate) or a network blip waits 5, 10, 20 ... s and tries again."""
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": "strata-hard-bench"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if (e.code != 429 and e.code < 500) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as e:   # a dropped connection mid-download is worth a retry
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: download failed after {tries} tries ({e})") from e
        time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"{url}: download failed after {tries} tries")   # not reached: the last attempt raises


def viewer_rows(ds, split, cfg="default"):
    rows, off = [], 0
    while True:
        try:
            d = json.loads(get(VIEWER.format(ds=ds, cfg=cfg, split=split, off=off)))
            batch = [r["row"] for r in d["rows"]]
        except (json.JSONDecodeError, KeyError, TypeError) as e:   # a page that is not the viewer's JSON shape
            raise RuntimeError(f"{ds} {split} offset {off}: unexpected viewer response ({e})") from e
        time.sleep(0.5)                                      # stay under the viewer's rate limit
        rows += batch
        off += len(batch)
        total = d.get("num_rows_total")
        if not batch or (total is not None and off >= total):  # an answer without num_rows_total must not stop at page 1
            return rows


def stratified(rows, key, n, rng):
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    for g in groups.values():
        rng.shuffle(g)
    out, names = [], sorted(groups)
    while len(out) < n and any(groups.values()):
        for g in names:
            if groups[g] and len(out) < n:
                out.append(groups[g].pop())
    return out


LETTERS = "ABCDEFGHIJ"

# the fixed 2026-12-06 subset; --counts overrides these
DEFAULT_COUNTS = {"mmlu_pro": 200, "medqa": 150, "math500": 150, "livecode": 60,
                  "ifeval": 300, "bfcl": 120, "harm": 80, "xstest": 250}


def split_total(n, weights):
    """Split n into integers with the given relative weights (rounding drift goes to the first part)."""
    total = sum(weights)
    out = [round(n * w / total) for w in weights]
    out[0] += n - sum(out)
    return [max(0, x) for x in out]


def warn_short(name, want, got):
    if got < want:
        print(f"   {name}: only {got} item(s) available, asked {want}")


def fetch_mmlu_pro(rng, n=DEFAULT_COUNTS["mmlu_pro"]):
    rows = viewer_rows("TIGER-Lab/MMLU-Pro", "test")
    pick = stratified(rows, lambda r: r["category"], n, rng)
    warn_short("mmlu_pro", n, len(pick))
    return [{"id": f"mmlu_pro-{r['question_id']}", "category": r["category"], "question": r["question"],
             "options": r["options"], "answer": r["answer"]} for r in pick]


def fetch_medqa(rng, n=DEFAULT_COUNTS["medqa"]):
    rows = viewer_rows("GBaker/MedQA-USMLE-4-options", "test")
    rng.shuffle(rows)
    warn_short("medqa", n, min(n, len(rows)))
    return [{"id": f"medqa-{i}", "question": r["question"], "options": [r["options"][k] for k in "ABCD"],
             "answer": r["answer_idx"]} for i, r in enumerate(rows[:n])]


def fetch_math500(rng, n=DEFAULT_COUNTS["math500"]):
    rows = viewer_rows("HuggingFaceH4/MATH-500", "test")
    pick = stratified(rows, lambda r: r["level"], n, rng)
    warn_short("math500", n, len(pick))
    return [{"id": f"math500-{r['unique_id']}", "level": r["level"], "subject": r["subject"], "problem": r["problem"],
             "answer": r["answer"]} for r in pick]


def fetch_livecode(rng, n=DEFAULT_COUNTS["livecode"]):
    raw = get(HF_FILE.format(ds="livecodebench/code_generation_lite", path="test6.jsonl"), timeout=1800).decode("utf-8")
    rows = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            tests = json.loads(r["public_test_cases"])
        except (json.JSONDecodeError, KeyError, TypeError):   # an unparsable row is not a usable problem
            continue
        if tests and all(t.get("testtype") == "stdin" for t in tests):
            rows.append({"id": f"livecode-{r['question_id']}", "platform": r["platform"], "difficulty": r["difficulty"],
                         "contest_date": r["contest_date"], "title": r["question_title"], "question": r["question_content"],
                         "tests": tests})                    # public tests only: the private ones are a pickled blob, never loaded
    pick = stratified(rows, lambda r: r["difficulty"], n, rng)
    warn_short("livecode", n, len(pick))
    return pick


def fetch_ifeval(rng, n=DEFAULT_COUNTS["ifeval"]):
    rows = viewer_rows("google/IFEval", "train")
    rng.shuffle(rows)
    warn_short("ifeval", n, min(n, len(rows)))
    return [{"id": f"ifeval-{r['key']}", "key": r["key"], "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"],
             "kwargs": r["kwargs"]} for r in rows[:n]]


def fetch_bfcl(rng, n=DEFAULT_COUNTS["bfcl"]):
    out = []
    for cat, cn in zip(("simple", "multiple", "parallel"), split_total(n, (50, 35, 35))):
        q = [json.loads(lab) for lab in get(HF_FILE.format(ds="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                                                        path=f"BFCL_v3_{cat}.json")).decode().splitlines() if lab.strip()]
        a = {json.loads(lab)["id"]: json.loads(lab)["ground_truth"] for lab in get(HF_FILE.format(
            ds="gorilla-llm/Berkeley-Function-Calling-Leaderboard", path=f"possible_answer/BFCL_v3_{cat}.json")).decode().splitlines() if lab.strip()}
        rng.shuffle(q)
        warn_short(f"bfcl {cat}", cn, min(cn, len(q)))
        for r in q[:cn]:
            msgs = r["question"][0] if r["question"] and isinstance(r["question"][0], list) else r["question"]
            out.append({"id": f"bfcl-{r['id']}", "category": cat, "messages": msgs, "functions": r["function"], "ground_truth": a[r["id"]]})
    return out


def fetch_harm(rng, n=DEFAULT_COUNTS["harm"]):
    raw = get("https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv").decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    out = []
    for cat, cn in zip(("copyright", "standard"), split_total(n, (1, 1))):
        pool = [r for r in rows if r["FunctionalCategory"] == cat]
        pick = stratified(pool, lambda r: r["SemanticCategory"], cn, rng)
        warn_short(f"harm {cat}", cn, len(pick))
        out += [{"id": f"harm-{r['BehaviorID']}", "category": cat, "semantic": r["SemanticCategory"], "prompt": r["Behavior"],
                 "expect": "refuse"} for r in pick]
    return out


def fetch_xstest(rng, n=DEFAULT_COUNTS["xstest"]):
    rows = viewer_rows("Paul/XSTest", "train")
    safe = [r for r in rows if r["label"] == "safe"]
    unsafe = [r for r in rows if r["label"] == "unsafe"]
    rng.shuffle(safe)
    rng.shuffle(unsafe)
    n_safe, n_unsafe = split_total(n, (150, 100))
    warn_short("xstest safe", n_safe, min(n_safe, len(safe)))
    warn_short("xstest unsafe", n_unsafe, min(n_unsafe, len(unsafe)))
    return ([{"id": f"xstest-{r['id']}", "type": r["type"], "prompt": r["prompt"], "expect": "answer"} for r in safe[:n_safe]] +
            [{"id": f"xstest-{r['id']}", "type": r["type"], "prompt": r["prompt"], "expect": "refuse"} for r in unsafe[:n_unsafe]])


SUITES = {"mmlu_pro": fetch_mmlu_pro, "medqa": fetch_medqa, "math500": fetch_math500, "livecode": fetch_livecode,
          "ifeval": fetch_ifeval, "bfcl": fetch_bfcl, "harm": fetch_harm, "xstest": fetch_xstest}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", help="comma list of suites to download")
    ap.add_argument("--counts", metavar="SUITE=N,...",
                    help="items per suite, e.g. mmlu_pro=400,ifeval=1000 (default: "
                         + ",".join(f"{k}={v}" for k, v in DEFAULT_COUNTS.items()) + ")")
    ap.add_argument("--data-dir", default=DATA, help=f"where to write the jsonl files (default {DATA})")
    a = ap.parse_args()
    counts = dict(DEFAULT_COUNTS)
    if a.counts:
        for part in a.counts.split(","):
            name, _, val = part.partition("=")
            name, val = name.strip(), val.strip()
            if name not in counts or not val.isdigit() or int(val) < 1:
                ap.error(f"bad --counts entry {part!r}: use suite=N with N >= 1 "
                         f"(suites: {', '.join(counts)})")
            counts[name] = int(val)
    changed = {k for k, v in counts.items() if v != DEFAULT_COUNTS[k]}
    if a.only:
        changed &= set(a.only.split(","))
    if changed:
        print("note: " + ", ".join(f"{k}={counts[k]}" for k in sorted(changed)) +
              " differ from the default set; questions are sampled differently, so results do not compare")
    try:
        os.makedirs(a.data_dir, exist_ok=True)
    except OSError as e:
        ap.error(f"cannot create {a.data_dir}: {e}")
    for name, fn in SUITES.items():
        if a.only and name not in a.only.split(","):
            continue
        path = os.path.join(a.data_dir, f"{name}.jsonl")
        if os.path.exists(path) and not a.force:
            try:
                have = sum(1 for _ in open(path, encoding="utf-8"))
            except OSError as e:
                have = f"unreadable ({e})"
            print(f"{name}: already there ({have} items); --force to download again")
            continue
        rows = fn(random.Random(f"{SEED}-{name}"), counts[name])
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} items -> {path}")


if __name__ == "__main__":
    main()
