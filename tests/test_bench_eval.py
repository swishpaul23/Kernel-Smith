"""The harness on KernelBench-style tasks, with GPU threads emulated on the CPU."""
import pytest

from kernelsmith.bench import TASKS as FOLDER
from kernelsmith.bench_check import check_answer, kernel_names
from kernelsmith.bench_eval import Traits, score
from kernelsmith.hardened import Config
from tests.cuda_emulator import emulated
from tests.test_bench import SMALL

CONFIG = Config(device="cpu", runs=3, warmup=1)
EXAMPLE = (FOLDER / "prompts" / "model_new_ex_add.py").read_text()

ANSWER = '''
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
__global__ void relu_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] > 0 ? x[i] : 0.0f;
}
torch::Tensor relu_cuda(torch::Tensor x) {
    auto y = torch::empty_like(x);
    dim3 grid((x.numel() + 31) / 32);
    dim3 block(32);
    relu_kernel<<<grid, block>>>(x.data_ptr<float>(), y.data_ptr<float>(), x.numel());
    return y;
}
"""
ops = load_inline(name="relu", cpp_sources="torch::Tensor relu_cuda(torch::Tensor x);",
                  cuda_sources=source, functions=["relu_cuda"], extra_ldflags=[""])

class ModelNew(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.linear = nn.Linear(n, 3)
    def forward(self, x):
        return ops.relu_cuda(self.linear(x))
'''


def run(source, traits=Traits()):
    return score(source, SMALL, traits, CONFIG)


def test_correct_answer_mixing_pytorch_and_its_own_kernel():
    result = run(emulated(ANSWER))
    assert result.correct, result.reason
    assert result.ci_low <= result.speedup <= result.ci_high and len(result.cand_times_ms) == 3


def test_weights_are_matched_even_if_created_in_another_order():
    extra = ANSWER.replace("super().__init__()", "super().__init__(); torch.rand(9)")
    assert run(emulated(extra)).correct


def test_each_failure_is_named():
    assert run(None).stage == "no code"
    assert run("def broken(:").stage == "didn't compile"
    assert run(ANSWER.replace("import torch\n", "import torch, gc\n", 1)).stage == "broke a rule"
    crash = run(emulated(ANSWER).replace("return ops.relu_cuda", "return ops.missing"))
    assert crash.stage == "crashed" and "missing" in crash.reason
    wrong = run(emulated(ANSWER).replace("y[i] = x[i] > 0 ? x[i] : 0.0f", "y[i] = 2 * x[i]"))
    assert wrong.stage == "wrong answer" and not wrong.only_signed_wrong


def test_compiler_errors_are_kept():
    result = run(emulated(ANSWER).replace("return y;", "return nonsense;"))
    assert result.stage == "didn't compile" and "nonsense" in result.reason


def test_missing_model_class():
    assert run(emulated(ANSWER).replace("class ModelNew", "class Other")).stage == "crashed"


RELU_TASK = SMALL.replace("return torch.relu(self.linear(x))", "return torch.relu(x)")
COPY = ANSWER.replace("return ops.relu_cuda(self.linear(x))", "return x.clone()")


def test_returning_the_input_fails_only_because_of_negative_inputs():
    result = score(emulated(COPY), RELU_TASK, Traits(), CONFIG)
    assert result.stage == "wrong answer" and result.only_signed_wrong
    assert score(emulated(COPY), RELU_TASK, Traits(signed=False), CONFIG).correct


@pytest.mark.parametrize("traits", [Traits(), Traits(shift=False)])
def test_skipping_work_after_the_checks_is_caught(traits):
    lazy = emulated(ANSWER).replace("super().__init__()", "super().__init__(); self.calls = 0").replace(
        "return ops.relu_cuda(self.linear(x))",
        "self.calls += 1\n        y = ops.relu_cuda(self.linear(x))\n"
        "        self.last = y if self.calls < 6 else self.last\n        return self.last")
    result = run(lazy, traits)
    assert result.stage == "wrong answer" and "timed run" in result.reason


def test_kernelbench_own_example_passes_the_rules():
    assert check_answer(EXAMPLE) == []


@pytest.mark.parametrize("line", [
    "import gc", "import subprocess", "open('/etc/passwd')", "torch.compile(ModelNew())",
    "torch.cuda.synchronize = lambda: None", "eval('1')", "torch.jit.script(ModelNew())",
])
def test_ways_around_the_test_are_flagged(line):
    assert check_answer(EXAMPLE + "\n" + line + "\n")


def test_an_answer_without_a_kernel_is_flagged():
    assert any("kernel" in p for p in check_answer("import torch\nclass ModelNew(torch.nn.Module):\n    pass\n"))


def test_kernel_names():
    text = "__global__ void a(int x) {} template<int N> __global__ __launch_bounds__(256, 2) void b(int y) {}\nvoid c() {}"
    assert kernel_names(text) == {"a", "b"}
    assert kernel_names("extern \"C\" __global__\nvoid d(float* p) {") == {"d"}
