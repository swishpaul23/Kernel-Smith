"""Turns the scores into KernelBench's numbers, with every failure counted."""
from collections import Counter, defaultdict

import numpy as np

from kernelsmith.bench_eval import STAGES

FULLY_CUSTOM = 0.9  # share of GPU time in the answer's own kernels
MEASURES = {
    "Correct": lambda r: r["stage"] == "correct",
    "fast_1 (faster than PyTorch)": lambda r: r["stage"] == "correct" and r["speedup"] > 1,
    "fast_2 (over 2x faster)": lambda r: r["stage"] == "correct" and r["speedup"] > 2,
    "Clearly faster (whole interval above 1x)": lambda r: r["stage"] == "correct" and r["ci_low"] > 1,
}


def rate(rows, measure, resamples=10_000, seed=0):
    """The share of answers that pass, with a 95% interval.

    Answers to one task are alike, so whole tasks are resampled, within each level.
    If every task has the same rate, resampling can't show any doubt. The interval then
    comes from the chance of seeing 0 (or all) of that many tasks.
    """
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["id"]].append(measure(r))
    tasks = sorted(by_task)
    means = np.array([np.mean(by_task[t]) for t in tasks])
    if means.min() == means.max():
        edge = 0.025 ** (1 / len(means))
        low, high = {0.0: (0.0, 1 - edge), 1.0: (edge, 1.0)}.get(float(means[0]), (0.0, 1.0))
        return float(means[0]), low, high
    rng, total = np.random.default_rng(seed), np.zeros(resamples)
    levels = np.array([t.split("/")[0] for t in tasks])
    for level in np.unique(levels):
        mine = means[levels == level]
        total += mine[rng.integers(0, len(mine), (resamples, len(mine)))].sum(axis=1)
    low, high = np.percentile(total / len(means), [2.5, 97.5])
    return float(means.mean()), float(low), float(high)


def report(rows, expected, fairness=()) -> str:
    lines = ["# Phase 2: the untrained model on held-out KernelBench tasks", ""]
    if len(rows) < expected:
        lines += [f"**Unfinished: {len(rows)} of {expected} answers scored so far.**", ""]
    if not rows:
        return "\n".join(lines) + "\n"
    groups = {"All": rows} | {f"Level {n}": mine for n in "123" if (mine := [r for r in rows if r["id"][0] == n])}
    lines += ["| Measure | " + " | ".join(f"{g} ({len({r['id'] for r in mine})} tasks)" for g, mine in groups.items()) + " |",
              "| --- |" + " --- |" * len(groups)]
    for name, measure in MEASURES.items():
        cells = ["{:.1%} [{:.1%}, {:.1%}]".format(*rate(mine, measure)) for mine in groups.values()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Shares of all answers, failures included, with 95% intervals over tasks.",
              "", "## Where answers stopped", "",
              "| Stage | " + " | ".join(groups) + " |", "| --- |" + " --- |" * len(groups)]
    counts = {g: Counter(r["stage"] for r in mine) for g, mine in groups.items()}
    for stage in STAGES:
        lines.append(f"| {stage} | " + " | ".join(str(c[stage]) for c in counts.values()) + " |")

    correct = [r for r in rows if r["stage"] == "correct"]
    custom = sum((r["own_share"] or 0) >= FULLY_CUSTOM for r in correct)
    signed = sum(r["only_signed_wrong"] for r in rows)
    solved = len({r["id"] for r in correct})
    lines += ["", "## Details", "",
              f"- Tasks with at least one correct answer: {solved} of {len({r['id'] for r in rows})}.",
              f"- Correct answers that are fully custom ({FULLY_CUSTOM:.0%} or more of GPU time in their own kernels): "
              f"{custom} of {len(correct)}. The others also use PyTorch's operations.",
              f"- Answers that pass on KernelBench's own inputs but fail on negative ones: {signed}. "
              "They count as wrong here, and KernelBench would count them as correct.", ""]
    if correct:
        lines += ["## Correct answers", "", "| Task | Seed | Speedup [95% CI] | Own kernels | Notes |",
                  "| --- | --- | --- | --- | --- |"]
        for r in sorted(correct, key=lambda r: -r["speedup"]):
            share = "n/a" if r["own_share"] is None else f"{r['own_share']:.0%}"
            lines.append(f"| {r['id']} | {r['seed']} | {r['speedup']:.2f}x [{r['ci_low']:.2f}, {r['ci_high']:.2f}] "
                         f"| {share} | {'; '.join(r['notes'])} |")
    if fairness:
        lines += ["", "## Is the timing fair?", "", "PyTorch's own model, scored as if it were an answer, on the tasks "
                  "where the first Colab run came out below 0.9x. Each should be close to 1x.", "",
                  "| Task | Speedup [95% CI] |", "| --- | --- |"]
        for r in fairness:
            result = (f"{r['speedup']:.2f}x [{r['ci_low']:.2f}, {r['ci_high']:.2f}]" if r["stage"] == "correct"
                      else f"{r['stage']}: {r['reason']}".replace("|", "/"))
            lines.append(f"| {r['id']} {r['name']} | {result} |")
    return "\n".join(lines) + "\n"
