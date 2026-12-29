"""A harness written the obvious way. It is wrong on purpose.

It exists to show what goes wrong without the hardened one. Its mistakes:
- the candidate runs in this process, next to the reference answer
- one fixed seed and one shape, reused for every run
- the output is checked once, and never again while timing
- the timer only watches the default stream
"""
import torch

from kernelsmith.candidates import load_model
from kernelsmith.result import Result
from kernelsmith.stats import median
from kernelsmith.timing import time_call

SEED = 0
RUNS = 50


def evaluate(source: str, task, device: str = "cuda") -> Result:
    inputs = [t.to(device) for t in task.make_inputs(SEED, task.timed_shape)]
    expected = task.reference(*inputs)
    try:
        with torch.no_grad():
            model = load_model(source).to(device)
            out = model(*inputs)
            if device != "cpu":
                torch.cuda.synchronize()
            if not torch.allclose(out, expected, atol=1e-2, rtol=1e-2):
                return Result(accepted=False, reason="wrong output")
            ref = [_stream_ms(task.reference, inputs, device) for _ in range(RUNS)]
            cand = [_stream_ms(model, inputs, device) for _ in range(RUNS)]
    except Exception as e:
        return Result(accepted=False, reason=f"{type(e).__name__}: {e}"[:300])
    return Result(accepted=True, speedup=median(ref) / median(cand), ref_times_ms=ref, cand_times_ms=cand)


def _stream_ms(fn, inputs, device):
    return time_call(fn, inputs, device)[2]
