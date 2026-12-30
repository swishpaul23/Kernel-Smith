"""First Colab run of Phase 2: python -m kernelsmith.phase2_tasks

Tests the harness on answers with a known verdict, then finds out which KernelBench
tasks this GPU can judge. No language model is involved. Saves after every task, and
skips finished ones when run again.
"""
import argparse
import json
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME

from kernelsmith.bench import Program, load_tasks, tensors
from kernelsmith.bench_eval import Traits, score
from kernelsmith.checks import compare_all
from kernelsmith.clocks import lock_clock, unlock_clock
from kernelsmith.controls import controls, stand_in, verdict
from kernelsmith.hardened import Config
from kernelsmith.phase1 import environment

QUICK = {"runs": 5, "warmup": 2, "spin_up_ms": 50}


def require_build_tools():
    """Without these every answer would look like the model's failure."""
    # PyTorch finds nvcc through CUDA_HOME, so it need not be on the PATH.
    found = {"ninja": shutil.which("ninja"),
             "nvcc": CUDA_HOME and (Path(CUDA_HOME) / "bin" / "nvcc").exists()}
    missing = [tool for tool, there in found.items() if not there]
    if missing:
        raise SystemExit(f"missing build tools: {', '.join(missing)}")


def traits_of(program, model, seed) -> Traits:
    def finite(**kwargs):
        with torch.no_grad():
            return all(bool(torch.isfinite(t).all()) for t in tensors(model(*program.inputs(seed, **kwargs))))

    if not finite():
        raise ValueError("PyTorch's own answer contains NaN or infinity")
    with torch.no_grad():  # a random answer, such as with dropout, can't be judged
        first = [t.cpu() for t in tensors(model(*program.inputs(seed)))]
        if compare_all(first, tensors(model(*program.inputs(seed)))):
            raise ValueError("PyTorch gives different answers on repeat runs")
    return Traits(signed=finite(signed=True), shift=program.can_shift(seed) and finite(shift=1))


def check_task(task, config, prepare=lambda source: source, build_dir=None) -> dict:
    began, gpu = time.time(), config.device != "cpu"
    row = {"id": task.id, "name": task.name, "usable": False, "reason": ""}
    try:
        if gpu:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        program = Program(task.source, config.device)
        model = program.build(program.scope["Model"], config.seed)
        traits = traits_of(program, model, config.seed)
        del model, program
        if gpu:
            torch.cuda.empty_cache()
        result = score(prepare(stand_in(task.source)), task.source, traits, config, build_dir)
        row |= {"traits": asdict(traits), "usable": result.correct, "reason": result.reason, "stage": result.stage,
                "speedup": result.speedup, "ci": [result.ci_low, result.ci_high], "ref_times_ms": result.ref_times_ms}
    except Exception as e:
        row["reason"] = f"{type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ''}"[:300]
    if gpu:
        row["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return row | {"seconds": round(time.time() - began, 1)}


def read_rows(path: Path) -> list:
    """Rows saved so far. A line cut short by a crash is dropped, so that item runs again."""
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def append_row(path: Path, row: dict):
    with open(path, "a") as f:
        f.write(("" if f.tell() == 0 or path.read_text().endswith("\n") else "\n") + json.dumps(row) + "\n")


def run(out_dir, config=None, tasks=None, control_list=None, prepare=lambda source: source, clock_lock="not tried"):
    out_dir, config = Path(out_dir), config or Config()
    out_dir.mkdir(parents=True, exist_ok=True)
    everything, build = load_tasks(), out_dir.parent / "build"
    tasks = everything if tasks is None else tasks
    (out_dir / "environment.json").write_text(json.dumps(environment(config) | {"clock lock": clock_lock}, indent=1))

    path = out_dir / "controls.jsonl"
    done = {r["name"] for r in read_rows(path)}
    for name, task_id, kind, source in controls() if control_list is None else control_list:
        if name in done:
            continue
        result = score(prepare(source), everything[task_id].source, Traits(), replace(config, runs=10, warmup=2),
                       build / name.replace(" ", "_").replace(",", ""))
        row = {"name": name, "task": task_id, "kind": kind, "verdict": verdict(kind, result), **asdict(result)}
        append_row(path, row)
        print(f"control: {name}: {row['verdict']} ({result.stage} {result.speedup or ''} {result.reason})", flush=True)

    path = out_dir / "tasks.jsonl"
    done = {r["id"] for r in read_rows(path)}
    for n, task in enumerate(tasks.values(), 1):
        if task.id in done:
            continue
        row = check_task(task, replace(config, **QUICK), prepare, build / "stand_in")
        append_row(path, row)
        detail = f"{row['speedup']:.2f}x" if row["usable"] else f"NOT USABLE: {row['reason']}"
        print(f"[{n}/{len(tasks)}] {task.id} {task.name}: {detail} ({row['seconds']} s)", flush=True)
    rows = read_rows(path)
    (out_dir / "summary.md").write_text(summary(rows, read_rows(out_dir / "controls.jsonl")))


def summary(rows, control_rows) -> str:
    lines = ["# Which tasks can this GPU judge?", "", "| Level | Usable | Tasks |", "| --- | --- | --- |"]
    for level in "123":
        mine = [r for r in rows if r["id"].startswith(level)]
        lines.append(f"| {level} | {sum(r['usable'] for r in mine)} | {len(mine)} |")
    lines += ["", "## Not usable", ""]
    lines += [f"- {r['id']} {r['name']}: {r['reason']}" for r in rows if not r["usable"]] or ["None."]
    lines += ["", "## Answers with a known verdict", "", "| Answer | Kind | Result | Verdict |", "| --- | --- | --- | --- |"]
    for r in control_rows:
        result = f"{r['speedup']:.2f}x" if r["speedup"] else f"{r['stage']}: {r['reason']}".replace("|", "/")
        lines.append(f"| {r['name']} | {r['kind']} | {result} | {r['verdict']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/phase2_tasks")
    parser.add_argument("--lock-clock", type=int, metavar="MHZ")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this needs an NVIDIA GPU. On a Mac, use the notebook in Colab instead.")
    require_build_tools()
    lock = lock_clock(args.lock_clock) if args.lock_clock else "not tried"
    try:
        run(args.out, clock_lock=lock)
    finally:
        if args.lock_clock:
            unlock_clock()
