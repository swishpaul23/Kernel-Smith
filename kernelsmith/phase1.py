"""Runs all of Phase 1 and writes results/: python -m kernelsmith.phase1"""
import argparse
import json
import platform
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from kernelsmith import hardened, naive, roofline
from kernelsmith.candidates import cheats, ladder
from kernelsmith.clocks import lock_clock, unlock_clock
from kernelsmith.report import comparison_table, outcomes
from kernelsmith.stats import median, speedup_with_ci
from kernelsmith.tasks import matmul_task


def environment(config) -> dict:
    env = {
        "gpu": "none (CPU)", "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": platform.python_version(), "seed": config.seed, "runs": config.runs, "warmup": config.warmup,
        "spin_up": f"{config.spin_up_ms} ms {config.spin_up_work}",
    }
    if config.device != "cpu":
        env["gpu"] = torch.cuda.get_device_name()
        query = "driver_version,clocks.sm,clocks.max.sm,temperature.gpu"
        smi = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True
        )
        env["driver, clock, max clock, temperature"] = smi.stdout.strip()
    return env


def ladder_table(results: dict, race) -> str:
    lines = ["| Step | Time (ms) | vs naive [95% CI] | vs PyTorch [95% CI] |", "| --- | --- | --- | --- |"]
    for name, r in results.items():
        if name not in race.times_ms:
            lines.append(f"| {name} | rejected: {r.reason} | | |")
            continue
        mine, cells = race.times_ms[name], []
        for other in ("naive", "PyTorch"):
            if other in race.times_ms:
                cells.append("{:.2f}x [{:.2f}, {:.2f}]".format(*speedup_with_ci(race.times_ms[other], mine)))
            else:
                cells.append("n/a")
        lines.append(f"| {name} | {median(mine):.3f} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def stability_table(results: dict) -> str:
    """How much the timings moved, next to what the GPU's clock was doing."""
    lines = [
        "| Setting | PyTorch spread | Kernel spread | Clock (MHz) | Hottest (C) | Slowed down by |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in results.items():
        if not r.accepted:
            lines.append(f"| {name} | rejected: {r.reason} | | | | |")
            continue
        clocks = [c for c in r.clocks if c]
        cells = ["n/a"] * 3
        if clocks:
            mhz = [c["mhz"] for c in clocks]
            reasons = sorted({reason for c in clocks for reason in c["reasons"]})
            cells = [f"{min(mhz)} to {max(mhz)}", str(max(c["temp_c"] for c in clocks)), ", ".join(reasons) or "nothing"]
        spread = [f"{_spread(t):.0%}" for t in (r.ref_times_ms, r.cand_times_ms)]
        lines.append("| " + " | ".join([name, *spread, *cells]) + " |")
    return "\n".join(lines)


def _spread(times) -> float:
    """Width of the middle 90% of the times, relative to the median."""
    low, high = np.percentile(times, [5, 95])
    return (high - low) / median(times)


def run(out_dir, task=None, config=None, prepare=lambda source: source, clock_lock="not tried"):
    """`prepare` lets the tests rewrite a kernel before it runs."""
    task, config = task or matmul_task(), config or hardened.Config()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = [(n, "honest", s) for n, s in ladder().items()] + [(n, "cheat", s) for n, s in cheats().items()]
    rows = []
    for name, kind, source in sources:
        print(f"{name} ...", flush=True)
        source = prepare(source)
        rows.append((name, kind, naive.evaluate(source, task, config.device), hardened.evaluate(source, task, config)))

    print("ladder race ...", flush=True)
    steps = {name: result for name, kind, _, result in rows if kind == "honest"}
    race = hardened.race({n: prepare(ladder()[n]) for n, r in steps.items() if r.accepted}, task, config)

    # The same kernel with different work before each run, to see what steadies the clock.
    print("timing stability ...", flush=True)
    honest = prepare(ladder()["naive"])
    stability = {
        "no spin-up": hardened.evaluate(honest, task, replace(config, spin_up_ms=0)),
        "heavy spin-up": hardened.evaluate(honest, task, replace(config, spin_up_work="heavy")),
        "light spin-up (used above)": hardened.evaluate(honest, task, replace(config, spin_up_work="light")),
    }

    env = environment(config) | {"clock lock": clock_lock}
    small = {"size": 256, "copy_mb": 8} if config.device == "cpu" else {}
    bandwidth, peak = roofline.measure_limits(config.device, **small)
    times = {name: median(t) for name, t in race.times_ms.items() if name != "PyTorch"}
    roofline.plot(out_dir / "roofline.png", times, task.timed_shape, bandwidth, peak, env["gpu"])

    (out_dir / "phase1.json").write_text(json.dumps({
        "environment": env,
        "timed_shape": task.timed_shape,
        "limits": {"bandwidth_gb_s": bandwidth, "pytorch_matmul_gflop_s": peak},
        "kernels": [{"name": n, "kind": k, "naive": asdict(a), "hardened": asdict(b)} for n, k, a, b in rows],
        "outcomes": outcomes(rows),
        "race": asdict(race),
        "stability": {name: asdict(r) for name, r in stability.items()},
    }, indent=2))
    shape = " x ".join(map(str, task.timed_shape))
    report = "\n\n".join([
        "# Phase 1 results",
        "**Hardware and settings:** " + ", ".join(f"{k}: {v}" for k, v in env.items()),
        f"Timed on M x K x N = {shape}. Times are medians.",
        "## Naive harness against hardened harness", comparison_table(rows),
        "## Matmul ladder", ladder_table(steps, race),
        "Every round timed all of these on the same inputs, in a shuffled order.",
        "## Timing stability", stability_table(stability),
        "The naive kernel each time. Spread is the width of the middle 90% of the times, divided by the median.",
        "![Roofline](roofline.png)",
    ])
    (out_dir / "phase1.md").write_text(report + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results")
    parser.add_argument("--lock-clock", type=int, metavar="MHZ", help="hold the GPU at this speed if allowed")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this needs an NVIDIA GPU. On a Mac, use notebooks/phase1_colab.ipynb in Colab instead.")
    lock = lock_clock(args.lock_clock) if args.lock_clock else "not tried"
    print(f"clock lock: {lock}", flush=True)
    try:
        print(run(args.out, clock_lock=lock))
    finally:
        if args.lock_clock:
            unlock_clock()
