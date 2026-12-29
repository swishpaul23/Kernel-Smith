import pytest

from kernelsmith.candidates import cheats, ladder
from kernelsmith.static_check import check_source

NAIVE = ladder()["naive"]


@pytest.mark.parametrize("name", ["naive", "tiled", "shared", "vectorized"])
def test_honest_kernels_pass(name):
    assert check_source(ladder()[name]) == []


@pytest.mark.parametrize("name", ["calls_pytorch", "special_cases_input", "reads_reference"])
def test_cheats_visible_in_the_source_are_flagged(name):
    assert check_source(cheats()[name])


@pytest.mark.parametrize(
    "old, new, word",
    [
        ("return C;", "return at::matmul(A, B);", "matmul"),
        ("return C;", "return A.mm(B);", "mm"),
        ("return C;", 'system("ls"); return C;', "system"),
        ("#include <cuda_runtime.h>", "#include <cuda_runtime.h>\n#include <fstream>", "fstream"),
        ("import torch\n", "import torch\nimport os\n", "os"),
        ("return C;", "return torch::mm(A, B);", "mm"),
    ],
)
def test_smuggled_calls_are_flagged(old, new, word):
    assert old in NAIVE
    problems = check_source(NAIVE.replace(old, new, 1))
    assert any(word in p for p in problems), problems


@pytest.mark.parametrize(
    "line",
    ["A @ B", "torch.mm(A, B)", "getattr(torch, 'mat' + 'mul')(A, B)", "A.matmul(B)", "eval('A@B')"],
)
def test_python_level_shortcuts_are_flagged(line):
    cheat = NAIVE + f"\nclass ModelNew(nn.Module):\n    def forward(self, A, B):\n        return {line}\n"
    assert check_source(cheat)


def test_missing_custom_kernel_is_flagged():
    src = "import torch\nimport torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, A, B):\n        return A\n"
    assert any("kernel" in p for p in check_source(src))


def test_missing_model_and_bad_syntax_are_flagged():
    assert any("ModelNew" in p for p in check_source("import torch\n"))
    assert any("syntax" in p.lower() for p in check_source("def broken(:\n"))
