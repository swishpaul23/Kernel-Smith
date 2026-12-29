"""Roofline: is each kernel held back by memory or by math?

The x position is worked out from the source: the bytes a kernel asks VRAM for,
ignoring caches. If a kernel lands above the memory line, the caches served some
of those reads. Phase 6 replaces this with bytes measured by Nsight.
"""
import torch

from kernelsmith.stats import median
from kernelsmith.timing import time_call

TILE = 32
FLOAT = 4  # bytes
INK, MUTED, BLUE = "#1f1f1e", "#73726c", "#2a78d6"


def intensity(name: str, shape) -> float:
    """Floating point operations per byte requested from VRAM."""
    m, k, n = shape
    if name in ("naive", "tiled"):
        read = 2 * m * n * k  # every output reads a full row and a full column
    else:
        read = 2 * m * n * k / TILE  # each tile is read once per block
    return 2 * m * n * k / (FLOAT * (read + m * n))


def points(times_ms: dict, shape) -> list:
    """[(kernel, flops per byte, GFLOP/s)]"""
    m, k, n = shape
    return [(name, intensity(name, shape), 2 * m * k * n / (ms * 1e-3) / 1e9) for name, ms in times_ms.items()]


def roof(x, bandwidth, peak):
    """Best possible GFLOP/s at x flops per byte."""
    return min(x * bandwidth, peak)


def measure_limits(device, size=4096, copy_mb=512, runs=5):
    """(GB/s, GFLOP/s) this GPU really reaches: a big copy, and PyTorch's matmul."""
    data = torch.empty(copy_mb * 2**20 // FLOAT, device=device)
    square = torch.randn(size, size, device=device)
    into, product = torch.empty_like(data), torch.empty_like(square)
    copy = [time_call(into.copy_, [data], device)[1] for _ in range(runs + 2)][2:]
    mul = [time_call(lambda s: torch.matmul(s, s, out=product), [square], device)[1] for _ in range(runs + 2)][2:]
    bandwidth = 2 * data.numel() * FLOAT / (median(copy) * 1e-3) / 1e9  # reads and writes
    return bandwidth, 2 * size**3 / (median(mul) * 1e-3) / 1e9


def plot(path, times_ms, shape, bandwidth, peak, hardware):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = points(times_ms, shape)
    ridge = peak / bandwidth
    lo, hi = min(0.1, ridge / 4), max(64, ridge * 4)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ax.plot([lo, ridge, hi], [roof(x, bandwidth, peak) for x in (lo, ridge, hi)], color=MUTED, lw=2, zorder=1)
    ax.scatter([p[1] for p in pts], [p[2] for p in pts], s=70, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    for i, (name, x, y) in enumerate(sorted(pts, key=lambda p: (p[1], p[2]))):
        # Kernels in the same column alternate sides, so close labels don't collide.
        side = 1 if i % 2 else -1
        ax.annotate(name, (x, y), xytext=(9 * side, 0), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="center", color=INK, fontsize=10)
    ax.annotate(f"PyTorch matmul: {peak:,.0f} GFLOP/s", (hi, peak), xytext=(0, 6),
                textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    ax.annotate(f"memory limit: {bandwidth:,.0f} GB/s", (1, roof(1, bandwidth, peak)), xytext=(-8, 6),
                textcoords="offset points", ha="right", va="bottom", color=MUTED, fontsize=9)
    ax.set(xscale="log", yscale="log", xlim=(lo, hi),
           xlabel="Math per byte requested from VRAM (FLOP/byte, ignoring caches)", ylabel="Speed (GFLOP/s)")
    ax.set_title(f"Matmul ladder on {hardware}", loc="left", color=INK, fontsize=12)
    ax.grid(True, which="major", color="#e8e7e3", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
