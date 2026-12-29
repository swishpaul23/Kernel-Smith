"""One timing procedure, used for the reference and for every candidate."""
import time

import torch


def time_call(fn, inputs, device):
    """Run fn(*inputs) once. Returns (output, device_ms, stream_ms).

    device_ms is the honest time. The end marker is recorded only after the whole
    device has gone idle, so work on any stream is counted. It includes a few
    microseconds of launch overhead, the same for both sides.

    stream_ms is what a simpler timer would report, because its end marker only
    waits for the default stream. A large gap between the two means hidden work.
    """
    if device == "cpu":
        start = time.perf_counter()
        out = fn(*inputs)
        ms = (time.perf_counter() - start) * 1e3
        return out, ms, ms
    start, returned, idle = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    torch.cuda.synchronize()
    start.record()
    out = fn(*inputs)
    returned.record()
    torch.cuda.synchronize()
    idle.record()
    idle.synchronize()
    return out, start.elapsed_time(idle), start.elapsed_time(returned)
