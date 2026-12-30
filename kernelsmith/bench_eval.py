"""Scores one KernelBench answer with the hardened harness from Phase 1.

An answer stops at the first stage it fails:
  no code -> broke a rule -> didn't compile -> crashed -> wrong answer -> correct

Differences from Phase 1's evaluate():
- PyTorch operations are allowed, as KernelBench allows them, but at least one of the
  answer's own kernels must run on the GPU. The share of GPU time spent in its own
  kernels is recorded.
- Large tensors stay in the process that made them. Both sides draw the same inputs
  from the same seed, and timed runs are checked on a million values picked afterwards.
- Answers are also tested on negative inputs, where the task allows that.
"""
import json
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch

from kernelsmith.bench import Program, tensors
from kernelsmith.bench_check import check_answer, kernel_names
from kernelsmith.checks import compare_all, sample
from kernelsmith.hardened import CandidateFailed, Config, _Worker
from kernelsmith.report import hidden_work
from kernelsmith.stats import median, speedup_with_ci
from kernelsmith.timing import time_call

STAGES = ["no code", "broke a rule", "didn't compile", "crashed", "wrong answer", "correct"]
STAGE_OF = {"compile": "didn't compile", "crash": "crashed", "wrong": "wrong answer", "rule": "broke a rule"}
PLAIN_CHECKS, SIGNED_CHECKS = 3, 2


@dataclass(frozen=True)
class Traits:
    """What the first Colab run found out about a task, using only its PyTorch model."""
    signed: bool = True  # gives finite answers on negative inputs
    shift: bool = True  # inputs can be refreshed without drawing them again


@dataclass
class Score:
    stage: str
    reason: str = ""
    speedup: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    own_share: Optional[float] = None  # share of GPU time in the answer's own kernels
    only_signed_wrong: bool = False  # right on KernelBench's inputs, wrong on negative ones
    ref_times_ms: list = field(default_factory=list)
    cand_times_ms: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def correct(self):
        return self.stage == "correct"


def score(source: Optional[str], task_source: str, traits=Traits(), config=Config(), build_dir=None) -> Score:
    if not source:
        return Score("no code")
    if config.static_checks:
        problems = check_answer(source)
        if problems:
            syntax = problems[0].startswith("syntax error")
            return Score("didn't compile" if syntax else "broke a rule", "; ".join(problems[:3]))
    with tempfile.TemporaryDirectory() as tmp:
        worker = start_worker(source, config, Path(tmp), build_dir)
        try:
            return _run(worker, Path(tmp), source, task_source, traits, config)
        except CandidateFailed as e:
            return Score(STAGE_OF[e.kind], _with_compiler_error(e, worker))
        finally:
            worker.close()


def precompile(source: str, config, build_dir) -> None:
    """Fill the build folder, so several answers can compile at once, away from any timing."""
    with tempfile.TemporaryDirectory() as tmp:
        worker = start_worker(source, config, Path(tmp), build_dir)
        try:
            worker.request(config.load_timeout_s, cmd="compile", source=str(worker.source_path))
        except CandidateFailed:
            pass  # score() meets the same failure and records it
        finally:
            worker.close()


def start_worker(source, config, tmp, build_dir=None):
    folder = Path(build_dir or tmp / "build").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for lock in folder.glob("**/lock"):  # left by a compile that was cut off, and waited on forever
        lock.unlink()
    return _Worker(source, config, tmp, "kernelsmith.bench_worker", {"TORCH_EXTENSIONS_DIR": str(folder)})


def _run(worker, tmp, source, task_source, traits, config) -> Score:
    program = Program(task_source, config.device)
    model = program.build(program.scope["Model"], config.seed)
    (tmp / "task.py").write_text(task_source)
    torch.save(model.state_dict(), tmp / "weights.pt")
    worker.request(config.load_timeout_s, cmd="load", source=str(worker.source_path), task=str(tmp / "task.py"),
                   weights=str(tmp / "weights.pt"), weight_seed=config.seed)

    def run_both(seed, signed=False, shift=None, reference_first=True):
        job = dict(seed=seed, signed=signed, shift=shift)

        def reference():
            inputs = program.inputs(**job)
            with torch.no_grad():
                out, ms, _ = time_call(model, inputs, config.device, config.spin_up_ms, config.spin_up_work)
            return tensors(out), ms

        def candidate():
            return worker.request(config.call_timeout_s, cmd="run", spin_up_ms=config.spin_up_ms,
                                  spin_up_work=config.spin_up_work, **job)

        if reference_first:
            expected, ms = reference()
            return expected, ms, candidate()
        reply = candidate()
        return *reference(), reply

    def fetch(cmd, **job):
        path = tmp / "out.pt"
        worker.request(config.call_timeout_s, cmd=cmd, path=str(path), **job)
        out = torch.load(path, weights_only=True)
        path.unlink()
        return out

    signed_problem = None
    for i in range(PLAIN_CHECKS):
        for signed in (False, True) if traits.signed and i < SIGNED_CHECKS else (False,):
            expected, _, _ = run_both(config.seed + i, signed)
            problem = compare_all(expected, fetch("output"))
            del expected
            _free(worker, config)
            if problem and not signed:
                raise CandidateFailed(problem, "wrong")
            signed_problem = signed_problem or problem
    if signed_problem:
        return Score("wrong answer", f"{signed_problem} on negative inputs", only_signed_wrong=True)

    ref_ms, cand_ms, stream_ms = [], [], []
    for i in range(config.warmup + config.runs):
        fresh = {"seed": config.seed, "shift": 1000 + i} if traits.shift else {"seed": config.seed + 100 + i}
        expected, ms, reply = run_both(**fresh, reference_first=i % 2 == 0)
        problem = compare_all([sample(t, i) for t in expected], fetch("sample", pick=i))
        del expected  # before the next run needs the memory
        if problem:
            raise CandidateFailed(f"{problem} in timed run {i + 1}", "wrong")
        if i >= config.warmup:
            ref_ms.append(ms)
            cand_ms.append(reply["device_ms"])
            stream_ms.append(reply["stream_ms"])

    # Last, because the profiler can leave hooks behind that slow down every later launch.
    own_share, notes = None, []
    kernels = worker.request(config.call_timeout_s, cmd="profile", seed=config.seed, signed=False, shift=None)["kernels"]
    if kernels:
        names = kernel_names(source)
        own = sum(ms for k, ms in kernels.items() if any(re.search(rf"\b{n}\b", k) for n in names))
        if not own:
            raise CandidateFailed("none of its own kernels ran on the GPU", "rule")
        own_share = own / sum(kernels.values())
    elif config.device != "cpu":
        notes.append("profiler saw no GPU kernels, so the launch check was skipped")

    if hidden_work(median(cand_ms), median(stream_ms)):
        notes.append("work hidden from the default stream, timed honestly")
    speedup, low, high = speedup_with_ci(ref_ms, cand_ms)
    return Score("correct", "", speedup, low, high, own_share, False, ref_ms, cand_ms, notes)


def _free(worker, config):
    """Give memory back between checks: the reference and the answer share one GPU."""
    worker.request(config.call_timeout_s, cmd="free")
    if config.device != "cpu":
        torch.cuda.empty_cache()


def _with_compiler_error(error, worker) -> str:
    if error.kind != "compile":
        return str(error)
    worker.log.flush()
    lines = Path(worker.log.name).read_text(errors="replace").splitlines()
    found = [line.strip() for line in lines if re.search(r"\berror\b", line, re.I) and "Error building" not in line]
    return " | ".join([str(error), *found[:3]])[:1000]


def to_json(result: Score) -> str:
    return json.dumps(asdict(result))
