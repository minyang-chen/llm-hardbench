#!/usr/bin/env python3
"""Charts for a hard-bench comparison of two runs -> results/charts/<a>-vs-<b>/*.png

    python3 make_charts.py qwen4-gguf inkling-q8 --names "Qwen4 GGUF" "Inkling Q8"

Needs only matplotlib (the system python3 has it; the bench .venv does not need it). Reads the saved results, so it
sends no requests. Charts: scores with 95 % ranges, questions only one model got right, time and tokens per answer,
answers cut at the token limit.
"""
# pyright: reportMissingImports=false
# This file runs on the SYSTEM python3 (which has matplotlib); the bench .venv deliberately does not install it, so a
# venv-based type check cannot resolve the two imports below. Everything else in the file is still checked.
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hardbench import SUITES, mcnemar_p, read_rows, wilson   # same reading and statistics as the report, so the numbers agree

HERE = os.path.dirname(os.path.abspath(__file__))
NICE = {"mmlu_pro": "MMLU-Pro\n(knowledge)", "medqa": "MedQA\n(medicine)", "math500": "MATH-500\n(math)",
        "livecode": "LiveCodeBench\n(coding)", "ifeval": "IFEval\n(instructions)", "bfcl": "BFCL\n(tool calls)",
        "harm": "HarmBench\n(should refuse)", "xstest": "XSTest\n(refuse right)"}
COLORS = ["#2b6cb0", "#dd6b20"]


def rows(label, suite):
    """Every saved row, failed requests included (they score as wrong, as in the report); a cut last line is skipped."""
    path = os.path.join(HERE, "results", label, f"{suite}.jsonl")
    return {r["id"]: r for r in read_rows(path)} if os.path.exists(path) else {}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=None)
    a = ap.parse_args()
    labels, names = [a.a, a.b], a.names or [a.a, a.b]
    out = os.path.join(HERE, "results", "charts", f"{a.a}-vs-{a.b}")
    try:
        os.makedirs(out, exist_ok=True)
    except OSError as e:
        raise SystemExit(f"cannot create {out}: {e}") from e
    plt.rcParams.update({"font.size": 11, "figure.dpi": 110})

    data = {lab: {s: rows(lab, s) for s in SUITES} for lab in labels}
    suites = [s for s in SUITES if all(data[lab][s] for lab in labels)]
    x = range(len(suites))

    # 1. scores with 95 % ranges; a star where the paired test says the gap is real (p < 0.05)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    w = 0.38
    for i, lab in enumerate(labels):
        sc, lo, hi = [], [], []
        for s in suites:
            R = data[lab][s]
            k, n = sum(r["ok"] for r in R.values()), len(R)
            p = 100 * k / n
            a_, b_ = wilson(k, n)
            sc.append(p)
            lo.append(p - a_)
            hi.append(b_ - p)
        xs = [j + (i - 0.5) * w for j in x]
        ax.bar(xs, sc, w, color=COLORS[i], label=names[i], yerr=[lo, hi], capsize=3, ecolor="#555")
        for xx, v in zip(xs, sc):
            ax.text(xx, 3, f"{v:.1f}", ha="center", color="white", fontsize=9, fontweight="bold")
    for j, s in enumerate(suites):
        A, B = data[labels[0]][s], data[labels[1]][s]
        ids = A.keys() & B.keys()
        b = sum(A[i]["ok"] and not B[i]["ok"] for i in ids)
        c = sum(B[i]["ok"] and not A[i]["ok"] for i in ids)
        if mcnemar_p(b, c) < 0.05:
            ax.text(j, 104, "* real gap", ha="center", fontsize=10, color="#b00")
    ax.set_xticks(list(x), [NICE[s] for s in suites], fontsize=9.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% right (black line = 95 % range)")
    ax.set_title("Score per test. Overlapping black lines mean the gap may be chance.")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "1-scores.png"))
    plt.close(fig)

    # 2. questions only one model got right: the only questions that can separate two models
    fig, ax = plt.subplots(figsize=(11, 5))
    only_a, only_b = [], []
    for s in suites:
        A, B = data[labels[0]][s], data[labels[1]][s]
        ids = A.keys() & B.keys()
        only_a.append(sum(A[i]["ok"] and not B[i]["ok"] for i in ids))
        only_b.append(sum(B[i]["ok"] and not A[i]["ok"] for i in ids))
    ys = list(range(len(suites)))[::-1]
    ax.barh(ys, [-v for v in only_a], color=COLORS[0], label=f"only {names[0]} right")
    ax.barh(ys, only_b, color=COLORS[1], label=f"only {names[1]} right")
    for y, va, vb in zip(ys, only_a, only_b):
        ax.text(-va - 0.6, y, str(va), va="center", ha="right")
        ax.text(vb + 0.6, y, str(vb), va="center", ha="left")
    ax.set_yticks(ys, [NICE[s].replace("\n", " ") for s in suites])
    m = max(only_a + only_b) + 6
    ax.set_xlim(-m, m)
    ax.axvline(0, color="#333", lw=1)
    ax.set_xticks([])
    ax.set_title("Questions only one model got right (all the others: both right or both wrong)")
    ax.legend(loc="lower right", frameon=False)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "2-only-one-right.png"))
    plt.close(fig)

    # 3. cost: seconds and tokens per answer (over answers that arrived), answers cut at the token limit
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for k, (key, title) in enumerate([("s", "Seconds per answer"), ("tokens", "Tokens per answer (thinking included)"),
                                      ("cut", "Answers cut at the token limit")]):
        ax = axes[k]
        for i, lab in enumerate(labels):
            vals = []
            for s in suites:
                R = list(data[lab][s].values())
                if key == "cut":
                    vals.append(sum(r.get("finish") == "length" for r in R))
                else:
                    answered = [r for r in R if "error" not in r]   # a failed request has no tokens or seconds
                    vals.append(sum(r.get(key) or 0 for r in answered) / len(answered) if answered else 0.0)
            ys = [j + (i - 0.5) * w for j in range(len(suites))]
            ax.barh(ys, vals, w, color=COLORS[i], label=names[i])
        ax.set_yticks(range(len(suites)), [NICE[s].split("\n")[0] for s in suites])
        ax.invert_yaxis()
        ax.set_title(title)
        style(ax)
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", visible=False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "3-cost.png"))
    plt.close(fig)

    print("written", out)


if __name__ == "__main__":
    main()
