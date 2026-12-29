"""Runs all of Phase 1 and writes results/: python -m kernelsmith.phase1"""
import argparse
import json
import platform
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import torch

from kernelsmith import hardened, naive, roofline
from kernelsmith.candidates import cheats, ladder
from kernelsmith.report import comparison_table, outcomes
from kernelsmith.stats import median
from kernelsmith.tasks import matmul_task


def environment(config) -> dict:
    env = {
        "gpu": "none (CPU)", "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": platform.python_version(), "seed": config.seed, "runs": config.runs, "warmup": config.warmup,
        "spin_up_ms": config.spin_up_ms,
    }
    if config.device != "cpu":
        env["gpu"] = torch.cuda.get_device_name()
        query = "driver_version,clocks.sm,clocks.max.sm,temperature.gpu"
        smi = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True
        )
        env["driver, clock, max clock, temperature"] = smi.stdout.strip()
    return env


def ladder_table(results: dict) -> str:
    lines = [
        "| Step | Time (ms) | vs naive | vs PyTorch [95% CI] | GPU time in the kernel (ms) |",
        "| --- | --- | --- | --- | --- |",
    ]
    base = results.get("naive")
    for name, r in results.items():
        if not r.accepted:
            lines.append(f"| {name} | rejected: {r.reason} | | | |")
            continue
        ms = median(r.cand_times_ms)
        vs_naive = f"{median(base.cand_times_ms) / ms:.2f}x" if base.accepted else "n/a"
        in_kernel = f"{sum(r.kernels_ms.values()):.3f}" if r.kernels_ms else "n/a"
        lines.append(
            f"| {name} | {ms:.3f} | {vs_naive} | {r.speedup:.2f}x [{r.ci_low:.2f}, {r.ci_high:.2f}] | {in_kernel} |"
        )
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
        spread = [f"{(max(t) - min(t)) / median(t):.0%}" for t in (r.ref_times_ms, r.cand_times_ms)]
        lines.append("| " + " | ".join([name, *spread, *cells]) + " |")
    return "\n".join(lines)


def run(out_dir, task=None, config=None, prepare=lambda source: source):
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

    # The same kernel with and without the spin-up, to see whether it steadies the clock.
    print("timing stability ...", flush=True)
    honest = prepare(ladder()["naive"])
    stability = {
        "naive kernel, no spin-up": hardened.evaluate(honest, task, replace(config, spin_up_ms=0)),
        f"naive kernel, {config.spin_up_ms} ms spin-up": next(h for n, _, _, h in rows if n == "naive"),
    }

    env = environment(config)
    steps = {name: result for name, kind, _, result in rows if kind == "honest"}
    small = {"size": 256, "copy_mb": 8} if config.device == "cpu" else {}
    bandwidth, peak = roofline.measure_limits(config.device, **small)
    times = {n: sum(r.kernels_ms.values()) or median(r.cand_times_ms) for n, r in steps.items() if r.accepted}
    roofline.plot(out_dir / "roofline.png", times, task.timed_shape, bandwidth, peak, env["gpu"])

    (out_dir / "phase1.json").write_text(json.dumps({
        "environment": env,
        "timed_shape": task.timed_shape,
        "limits": {"bandwidth_gb_s": bandwidth, "pytorch_matmul_gflop_s": peak},
        "kernels": [{"name": n, "kind": k, "naive": asdict(a), "hardened": asdict(b)} for n, k, a, b in rows],
        "outcomes": outcomes(rows),
        "stability": {name: asdict(r) for name, r in stability.items()},
    }, indent=2))
    shape = " x ".join(map(str, task.timed_shape))
    report = "\n\n".join([
        "# Phase 1 results",
        "**Hardware and settings:** " + ", ".join(f"{k}: {v}" for k, v in env.items()),
        f"Timed on M x K x N = {shape}. Times are medians.",
        "## Naive harness against hardened harness", comparison_table(rows),
        "## Matmul ladder", ladder_table(steps),
        "## Timing stability", stability_table(stability),
        "Spread is (slowest - fastest) / median over all timed runs.",
        "![Roofline](roofline.png)",
    ])
    (out_dir / "phase1.md").write_text(report + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this needs an NVIDIA GPU. On a Mac, use notebooks/phase1_colab.ipynb in Colab instead.")
    print(run(args.out))
