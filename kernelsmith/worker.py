"""Runs one candidate in its own process. Started by hardened.py, not by hand.

This process is only ever given inputs. The reference answer, the seeds and the
list of tests stay in the parent. Replies go over a private pipe, so a candidate
that prints cannot forge one.

This keeps honest scores honest. It is not a security sandbox: only run code you
are willing to run on this machine.
"""
import json
import os
import sys
import tempfile
import traceback

import torch

from kernelsmith.candidates import load_model
from kernelsmith.timing import time_call


def main():
    reply_fd, device = int(sys.argv[1]), sys.argv[2]
    model = None

    def reply(**message):
        os.write(reply_fd, (json.dumps(message) + "\n").encode())

    for line in sys.stdin:
        job = json.loads(line)
        try:
            if job["cmd"] == "load":
                with open(job["source"]) as f:
                    model = load_model(f.read()).to(device)
                reply(ok=True)
                continue
            inputs = [t.to(device) for t in torch.load(job["inputs"], weights_only=True)]
            with torch.no_grad():
                if job["cmd"] == "profile":
                    reply(ok=True, kernels=profile(model, inputs, device))
                    continue
                out, device_ms, stream_ms = time_call(model, inputs, device, job["spin_up_ms"], job["spin_up_work"])
            if not isinstance(out, torch.Tensor):
                raise TypeError(f"output is not a tensor ({type(out).__name__})")
            torch.save(out.detach().cpu().clone(), job["output"])
            reply(ok=True, device_ms=device_ms, stream_ms=stream_ms)
        except Exception as e:
            traceback.print_exc()
            message = str(e).strip().splitlines() or [""]
            reply(ok=False, error=f"{type(e).__name__}: {message[0]}"[:300])


def profile(model, inputs, device):
    """GPU time of every kernel launched in one call, or None if not available."""
    if device == "cpu":
        return None
    from torch.profiler import ProfilerActivity, profile as torch_profile

    with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        model(*inputs)
        torch.cuda.synchronize()
        torch.ones(1, device=device) + 1  # a launch we know about, to prove the profiler can see them
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trace.json")
        prof.export_chrome_trace(path)
        with open(path) as f:
            events = json.load(f)["traceEvents"]
    launches = [e for e in events if e.get("cat") == "kernel"]
    if not launches:
        return None
    kernels = {}
    for e in launches:
        kernels[e["name"]] = kernels.get(e["name"], 0.0) + e["dur"] / 1e3
    return kernels


if __name__ == "__main__":
    main()
