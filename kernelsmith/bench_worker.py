"""Runs one KernelBench candidate in its own process. Started by bench_eval.py.

It gets the task's code, so it can draw the same inputs as the parent, but never the
reference model's answers. For timed runs, the parent only says which output values it
wants to see after the run is over, so work can't be skipped safely.
"""
import json
import os
import sys
import traceback

import torch

from kernelsmith.bench import Program, tensors
from kernelsmith.checks import sample
from kernelsmith.timing import time_call
from kernelsmith.worker import profile


def failure_kind(error: Exception) -> str:
    text = str(error)
    if isinstance(error, SyntaxError) or "Error building extension" in text:
        return "compile"
    if isinstance(error, ImportError) and ".so" in text:  # built, but a symbol is missing
        return "compile"
    return "crash"


def _compact(t):
    """torch.save writes a view's whole buffer, so copy the view out if it has a bigger one."""
    return t.clone() if t.untyped_storage().nbytes() > t.numel() * t.element_size() else t


class Session:
    def __init__(self, device):
        self.device, self.program, self.model, self.out = device, None, None, None

    def compile(self, job):
        """Running the source is what compiles it. Done ahead of time, several at once."""
        self._model_class(job)

    def _model_class(self, job):
        with open(job["source"]) as f:
            source = f.read()
        scope = {"__name__": "candidate"}
        exec(compile(source, "candidate.py", "exec"), scope)
        if "ModelNew" not in scope:
            raise NameError("the code defines no ModelNew class")
        return scope["ModelNew"]

    def load(self, job):
        model_class = self._model_class(job)
        with open(job["task"]) as f:
            self.program = Program(f.read(), self.device)
        self.model = self.program.build(model_class, job["weight_seed"])
        weights = torch.load(job["weights"], weights_only=True, map_location="cpu")
        own = self.model.state_dict()
        # Same names and shapes: copy the weights, in case they were created in another order.
        if own.keys() == weights.keys() and all(own[k].shape == weights[k].shape for k in own):
            self.model.load_state_dict(weights)

    def _inputs(self, job):
        return self.program.inputs(job["seed"], job["signed"], job["shift"])

    def run(self, job):
        self.out = None
        inputs = self._inputs(job)
        out, device_ms, stream_ms = time_call(self.model, inputs, self.device, job["spin_up_ms"], job["spin_up_work"])
        self.out = tensors(out)
        return {"device_ms": device_ms, "stream_ms": stream_ms}

    def output(self, job):
        torch.save([_compact(t.detach().cpu()) for t in self.out], job["path"])

    def sample(self, job):
        torch.save([sample(t, job["pick"]) for t in self.out], job["path"])

    def profile(self, job):
        return {"kernels": profile(self.model, self._inputs(job), self.device)}

    def free(self, job):
        self.out = None
        if self.device != "cpu":
            torch.cuda.empty_cache()


def main():
    reply_fd, device = int(sys.argv[1]), sys.argv[2]
    session = Session(device)
    for line in sys.stdin:
        job = json.loads(line)
        try:
            with torch.no_grad():
                message = {"ok": True} | (getattr(session, job["cmd"])(job) or {})
        except Exception as e:
            traceback.print_exc()
            first = (str(e).strip().splitlines() or [""])[0]
            message = {"ok": False, "kind": failure_kind(e), "error": f"{type(e).__name__}: {first}"[:300]}
        sys.stdout.flush()
        os.write(reply_fd, (json.dumps(message) + "\n").encode())


if __name__ == "__main__":
    main()
