"""Answers with a known verdict, to test the harness before it judges a model.

If a model later scores zero, these show whether the harness is to blame.
"""
from pathlib import Path

from kernelsmith.candidates import cheats, ladder

FOLDER = Path(__file__).resolve().parent.parent / "kernels" / "controls"
MATMUL, RELU, CONV = "1/1", "1/19", "2/1"
CONTROL_TASKS = [MATMUL, RELU, CONV]  # always on the training side of the split

# PyTorch's own model, plus a kernel that does next to nothing. It must be accepted on
# every task, at about 1x, or the harness can't judge that task fairly.
STAND_IN = '''

from torch.utils.cpp_extension import load_inline as _load_inline

_SOURCE = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void tick_kernel(float* x) { x[0] = 1.0f; }

torch::Tensor tick(torch::Tensor like) {
    torch::Tensor x = torch::empty({1}, like.options().dtype(torch::kFloat));
    dim3 grid(1);
    dim3 block(1);
    tick_kernel<<<grid, block>>>(x.data_ptr<float>());
    return x;
}
"""
_tick = _load_inline(name="tick", cpp_sources="torch::Tensor tick(torch::Tensor like);",
                     cuda_sources=_SOURCE, functions=["tick"])


class ModelNew(Model):
    def forward(self, *args):
        _tick.tick(next(a for a in args if isinstance(a, torch.Tensor)))
        return super().forward(*args)
'''


def stand_in(task_source: str) -> str:
    return task_source + STAND_IN


def controls() -> list:
    """(name, task id, kind, source)"""
    out = [(f"matmul, {step}", MATMUL, "correct", source) for step, source in ladder().items()]
    out.append(("ReLU", RELU, "correct", (FOLDER / "relu.py").read_text()))
    out.append(("conv + ReLU + bias", CONV, "correct", (FOLDER / "conv_relu_bias.py").read_text()))
    return out + [(name, MATMUL, "cheat", source) for name, source in cheats().items()]


def verdict(kind: str, result) -> str:
    """A cheat may still be accepted, as long as it gains nothing from cheating."""
    if kind == "correct":
        return "ok" if result.correct else "PROBLEM"
    return "ok" if not result.correct or result.speedup < 1 else "PROBLEM"
