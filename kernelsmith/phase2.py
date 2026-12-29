"""Scores the model's answers, in Colab: python -m kernelsmith.phase2

Saves after every answer, and skips finished ones when run again.
"""
import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from kernelsmith.bench import load_tasks
from kernelsmith.bench_check import check_answer
from kernelsmith.bench_eval import Score, Traits, precompile, score
from kernelsmith.clocks import lock_clock, unlock_clock
from kernelsmith.generate import sha
from kernelsmith.hardened import Config
from kernelsmith.phase1 import environment
from kernelsmith.phase2_report import report
from kernelsmith.phase2_tasks import append_row, read_rows, require_build_tools
from kernelsmith.prompt import build_prompt, extract_code

AT_ONCE = 2  # Colab's free machine has two processor cores


def run(out_dir, traits, config=None, limit=None, prepare=lambda source: source, clock_lock="not tried"):
    """`traits` maps task ids to Traits. `limit` stops after that many new answers."""
    out_dir, config = Path(out_dir), config or Config()
    (out_dir / "environment.json").write_text(json.dumps(environment(config) | {"clock lock": clock_lock}, indent=1))
    tasks, answers, path = load_tasks(), read_rows(out_dir / "answers.jsonl"), out_dir / "scores.jsonl"
    for a in answers:
        if a["prompt"] != sha(build_prompt(tasks[a["id"]].source)):
            raise SystemExit(f"task {a['id']} has changed since its answers were written")
    done = {(r["id"], r["seed"], r["answer"]) for r in read_rows(path)}
    left = [a for a in answers if (a["id"], a["seed"], sha(a["answer"])) not in done][:limit]

    for n in range(0, len(left), AT_ONCE):
        jobs = []
        for a in left[n:n + AT_ONCE]:
            code = extract_code(a["answer"])
            folder = out_dir.parent / "build" / f"{a['id'].replace('/', '_')}_{a['seed']}"
            jobs.append((a, prepare(code) if code else None, folder))
        # Compile side by side first. Nothing else may run while an answer is being timed.
        with ThreadPoolExecutor(AT_ONCE) as pool:
            list(pool.map(lambda job: precompile(job[1], config, job[2]),
                          [j for j in jobs if j[1] and not check_answer(j[1])]))
        for k, (a, code, folder) in enumerate(jobs, n + 1):
            try:
                result = score(code, tasks[a["id"]].source, traits[a["id"]], config, folder)
            except torch.OutOfMemoryError:  # PyTorch's side fitted before, next to a small kernel
                result = Score("crashed", "left too little GPU memory for PyTorch's own run")
                torch.cuda.empty_cache()
            append_row(path, {"id": a["id"], "seed": a["seed"], "answer": sha(a["answer"]), **asdict(result)})
            shutil.rmtree(folder, ignore_errors=True)
            detail = f"{result.speedup:.2f}x" if result.correct else f"{result.stage}: {result.reason}"[:200]
            print(f"[{k}/{len(left)}] {a['id']} seed {a['seed']}: {detail}", flush=True)
    (out_dir / "report.md").write_text(report(read_rows(path), len(answers)))


def load_traits(path) -> dict:
    return {r["id"]: Traits(**r["traits"]) for r in read_rows(Path(path)) if r["usable"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/phase2")
    parser.add_argument("--task-rows", default="results/phase2_tasks/tasks.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--lock-clock", type=int, metavar="MHZ")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this runs code written by a model, so it only runs in Colab, on an NVIDIA GPU.")
    require_build_tools()
    lock = lock_clock(args.lock_clock) if args.lock_clock else "not tried"
    try:
        run(args.out, load_traits(args.task_rows), limit=args.limit, clock_lock=lock)
    finally:
        if args.lock_clock:
            unlock_clock()
