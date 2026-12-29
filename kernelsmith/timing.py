"""One timing procedure, used for the reference and for every candidate."""
import time

import torch


_busy_work = {}


def spin_up(device, ms):
    """Keep the GPU busy for a moment, so it leaves its slow idle clock speed."""
    if device == "cpu" or not ms:
        return
    if device not in _busy_work:
        _busy_work[device] = torch.randn(2048, 2048, device=device)
    square, end = _busy_work[device], time.perf_counter() + ms / 1e3
    while time.perf_counter() < end:
        torch.matmul(square, square)
        torch.cuda.synchronize()


def time_call(fn, inputs, device, spin_up_ms=0):
    """Run fn(*inputs) once. Returns (output, device_ms, stream_ms).

    device_ms is the honest time. The end marker is recorded only after the whole
    device has gone idle, so work on any stream is counted. It includes a few
    microseconds of launch overhead, the same for both sides.

    stream_ms is what a simpler timer would report, because its end marker only
    waits for the default stream. A large gap between the two means hidden work.

    spin_up_ms runs untimed work just before the clock starts. It also clears the
    kernel's data out of the GPU's caches, so every run starts cold.
    """
    if device == "cpu":
        start = time.perf_counter()
        out = fn(*inputs)
        ms = (time.perf_counter() - start) * 1e3
        return out, ms, ms
    start, returned, idle = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    spin_up(device, spin_up_ms)
    torch.cuda.synchronize()
    start.record()
    out = fn(*inputs)
    returned.record()
    torch.cuda.synchronize()
    idle.record()
    idle.synchronize()
    return out, start.elapsed_time(idle), start.elapsed_time(returned)
