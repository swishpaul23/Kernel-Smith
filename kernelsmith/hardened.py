"""The real harness. It assumes the candidate is trying to cheat.

1. Static check: reject source that uses anything outside the allowed list.
2. Separate process: the candidate never shares memory with the reference answer.
3. Correctness: several shapes, new random inputs each time, tight tolerance.
4. Timing: warmup, then interleaved runs. Every run starts from a busy GPU, gets
   inputs never used before, waits for the whole GPU, and has its output checked as well.
5. Profiler: one of the candidate's own kernels must have run on the GPU.
"""
import json
import os
import random
import re
import select
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from kernelsmith.checks import compare
from kernelsmith.clocks import ClockLog
from kernelsmith.report import hidden_work
from kernelsmith.result import Race, Result
from kernelsmith.static_check import check_source
from kernelsmith.stats import median, speedup_with_ci
from kernelsmith.timing import time_call

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    device: str = "cuda"
    runs: int = 50
    warmup: int = 10
    spin_up_ms: int = 200  # untimed work before each timed run, see timing.py
    spin_up_work: str = "light"
    seed: int = 20261229  # fixed so runs repeat, and never shown to the candidate
    static_checks: bool = True
    load_timeout_s: float = 900
    call_timeout_s: float = 120


class CandidateFailed(Exception):
    def __init__(self, message, kind="crash"):
        super().__init__(message)
        self.kind = kind


def evaluate(source: str, task, config: Config = Config()) -> Result:
    if config.static_checks:
        problems = check_source(source)
        if problems:
            return Result(accepted=False, reason="static check: " + "; ".join(problems[:3]))
    with tempfile.TemporaryDirectory() as tmp:
        worker = _Worker(source, config, Path(tmp))
        clock_log = ClockLog(config.device)
        try:
            return _run(worker, clock_log, source, task, config)
        except CandidateFailed as e:
            return Result(accepted=False, reason=str(e))
        finally:
            clock_log.close()
            worker.close()


def _run(worker, clock_log, source, task, config) -> Result:
    seeds = iter(range(config.seed, config.seed + 10_000))
    worker.request(config.load_timeout_s, cmd="load", source=str(worker.source_path))

    def reference(inputs):
        return _reference(inputs, task, config)

    for shape in task.check_shapes:
        inputs = task.make_inputs(next(seeds), shape)
        out, _ = worker.run(inputs)
        problem = compare(reference(inputs)[0], out)
        if problem:
            raise CandidateFailed(f"{problem} for shape {shape}")

    for _ in range(config.warmup):
        inputs = task.make_inputs(next(seeds), task.timed_shape)
        reference(inputs)
        worker.run(inputs)

    ref_ms, cand_ms, stream_ms, clocks = [], [], [], []
    for i in range(config.runs):
        inputs = task.make_inputs(next(seeds), task.timed_shape)
        began = time.monotonic()
        if i % 2:  # swap who goes first, so drift affects both sides equally
            out, reply = worker.run(inputs)
            expected, ms = reference(inputs)
        else:
            expected, ms = reference(inputs)
            out, reply = worker.run(inputs)
        clocks.append(clock_log.between(began, time.monotonic()))
        problem = compare(expected, out)
        if problem:
            raise CandidateFailed(f"{problem} in timed run {i + 1}")
        ref_ms.append(ms)
        cand_ms.append(reply["device_ms"])
        stream_ms.append(reply["stream_ms"])

    notes = []
    if hidden_work(median(cand_ms), median(stream_ms)):
        notes.append(
            f"work hidden from the default stream: a simple timer would read "
            f"{median(stream_ms):.3f} ms, the real time is {median(cand_ms):.3f} ms"
        )
    kernels = worker.profile(task.make_inputs(next(seeds), task.timed_shape))
    if kernels is None:
        if config.device != "cpu":
            notes.append("profiler saw no GPU kernels at all, so the launch check was skipped")
    else:
        own = set(re.findall(r"__global__\s+void\s+(\w+)", source))
        kernels = {k: v for k, v in kernels.items() if any(re.search(rf"\b{n}\b", k) for n in own)}
        if not kernels:
            raise CandidateFailed("none of the candidate's own kernels ran on the GPU")

    speedup, low, high = speedup_with_ci(ref_ms, cand_ms)
    return Result(
        accepted=True, speedup=speedup, ci_low=low, ci_high=high,
        ref_times_ms=ref_ms, cand_times_ms=cand_ms, clocks=clocks, kernels_ms=kernels or {}, notes=notes,
    )


def _reference(inputs, task, config):
    on_device = [t.to(config.device) for t in inputs]
    out, ms, _ = time_call(task.reference, on_device, config.device, config.spin_up_ms, config.spin_up_work)
    return out.cpu(), ms


def race(sources: dict, task, config: Config = Config()) -> Race:
    """Time several kernels against each other, for ranking them.

    Timing one kernel after another is unfair, because the GPU heats up and slows
    down along the way. Here every round times all of them, plus PyTorch, on the
    same new inputs and in a shuffled order. Run evaluate() on each kernel first:
    this checks outputs, but not for cheating.
    """
    shuffle = random.Random(config.seed)
    seeds = iter(range(config.seed + 20_000, config.seed + 30_000))
    times, orders, clocks = {name: [] for name in ["PyTorch", *sources]}, [], []
    clock_log, workers = ClockLog(config.device), {}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            for name, source in sources.items():
                folder = Path(tmp) / name
                folder.mkdir()
                workers[name] = _Worker(source, config, folder)
                workers[name].request(config.load_timeout_s, cmd="load", source=str(workers[name].source_path))
            for i in range(config.warmup + config.runs):
                inputs = task.make_inputs(next(seeds), task.timed_shape)
                order = shuffle.sample(list(times), len(times))
                began, outputs, ms = time.monotonic(), {}, {}
                for name in order:
                    if name == "PyTorch":
                        outputs[name], ms[name] = _reference(inputs, task, config)
                    else:
                        outputs[name], reply = workers[name].run(inputs)
                        ms[name] = reply["device_ms"]
                ended = time.monotonic()
                for name in sources:
                    problem = compare(outputs["PyTorch"], outputs[name])
                    if problem:
                        raise CandidateFailed(f"{name}: {problem}")
                if i >= config.warmup:
                    orders.append(order)
                    clocks.append(clock_log.between(began, ended))
                    for name in order:
                        times[name].append(ms[name])
        finally:
            clock_log.close()
            for worker in workers.values():
                worker.close()
    return Race(times_ms=times, orders=orders, clocks=clocks)


class _Worker:
    """The candidate's process, seen from the parent."""

    def __init__(self, source, config, tmp, module="kernelsmith.worker", env=None):
        self.config, self.tmp, self.count = config, tmp, 0
        self.source_path = tmp / "candidate.py"
        self.source_path.write_text(source)
        self.reply_fd, child_fd = os.pipe()
        self.buffer = b""
        self.log = open(tmp / "log.txt", "w+")
        env = dict(os.environ, PYTHONPATH=str(ROOT)) | (env or {})
        self.process = subprocess.Popen(
            [sys.executable, "-m", module, str(child_fd), config.device],
            stdin=subprocess.PIPE, stdout=self.log, stderr=self.log,
            pass_fds=[child_fd], env=env, cwd=tmp, text=True, start_new_session=True,
        )
        os.close(child_fd)

    def run(self, inputs):
        self.count += 1
        in_path, out_path = self.tmp / f"in{self.count}.pt", self.tmp / f"out{self.count}.pt"
        torch.save(list(inputs), in_path)
        reply = self.request(self.config.call_timeout_s, cmd="run", inputs=str(in_path), output=str(out_path),
                             spin_up_ms=self.config.spin_up_ms, spin_up_work=self.config.spin_up_work)
        out = torch.load(out_path, weights_only=True)
        in_path.unlink()
        out_path.unlink()
        return out, reply

    def profile(self, inputs):
        path = self.tmp / "profile.pt"
        torch.save(list(inputs), path)
        return self.request(self.config.call_timeout_s, cmd="profile", inputs=str(path))["kernels"]

    def request(self, timeout, **job):
        try:
            self.process.stdin.write(json.dumps(job) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            pass  # reported below, when the pipe turns out to be closed
        reply = json.loads(self._read_line(timeout, job["cmd"]))
        if not reply["ok"]:
            raise CandidateFailed(f"{job['cmd']} failed: {reply['error']}", reply.get("kind", "crash"))
        return reply

    def _read_line(self, timeout, what):
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buffer:
            ready, _, _ = select.select([self.reply_fd], [], [], max(0, deadline - time.monotonic()))
            if not ready:
                raise CandidateFailed(f"{what} timed out after {timeout:g} s")
            chunk = os.read(self.reply_fd, 65536)
            if not chunk:
                raise CandidateFailed(f"candidate process died during {what} (exit code {self.process.wait()})")
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line

    def close(self):
        try:
            os.killpg(self.process.pid, signal.SIGKILL)  # the compiler it started has to stop too
        except (ProcessLookupError, PermissionError):
            self.process.kill()
        self.process.wait()
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        os.close(self.reply_fd)
        self.log.close()
