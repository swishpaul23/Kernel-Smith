"""Loading KernelBench tasks and making the same inputs twice."""
import hashlib

import pytest
import torch

from kernelsmith.bench import Program, load_tasks, near_copies, resize, tensors
from kernelsmith.prompt import build_prompt, extract_code

TASKS = load_tasks()

SMALL = """
import torch
import torch.nn as nn
batch_size = 4
class Model(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.linear = nn.Linear(n, 3)
    def forward(self, x):
        return torch.relu(self.linear(x))
def get_inputs():
    return [torch.rand(batch_size, 5)]
def get_init_inputs():
    return [5]
"""


def test_all_tasks_load_with_the_expected_counts():
    levels = [t.level for t in TASKS.values()]
    assert [levels.count(n) for n in (1, 2, 3)] == [100, 100, 50]
    assert TASKS["1/19"].name == "ReLU"


def test_shrinking_changes_one_line_only():
    original, small = load_tasks(shrunk=False)["1/19"].source, TASKS["1/19"].source
    changed = [(a, b) for a, b in zip(original.splitlines(), small.splitlines()) if a != b]
    assert changed == [("batch_size = 4096", "batch_size = 512")]


def test_resize_replaces_a_whole_expression():
    assert resize("N = 2048 * 2  # size\nM = 3\n", {"N": 16}) == "N = 16  # size\nM = 3\n"


def test_two_programs_agree_on_inputs_and_weights():
    a, b = Program(SMALL, "cpu"), Program(SMALL, "cpu")
    for kwargs in ({}, {"signed": True}, {"shift": 3}):
        assert torch.equal(a.inputs(1, **kwargs)[0], b.inputs(1, **kwargs)[0])
    one, two = a.build(a.scope["Model"], 7), b.build(b.scope["Model"], 7)
    assert torch.equal(one.linear.weight, two.linear.weight)


def test_input_variants():
    program = Program(SMALL, "cpu")
    plain, signed = program.inputs(1)[0], program.inputs(1, signed=True)[0]
    assert plain.min() >= 0 and signed.min() < 0
    first, second = program.inputs(1, shift=1)[0], program.inputs(1, shift=2)[0]
    assert not torch.equal(first, second)
    assert 0 <= first.min() and first.max() < 1


def test_overwriting_an_input_does_not_affect_the_next_run():
    program = Program(SMALL, "cpu")
    before = program.inputs(1)[0].clone()
    program.inputs(1)[0].zero_()
    assert torch.equal(program.inputs(1)[0], before)


def test_nested_outputs_are_flattened():
    a, b, c = torch.ones(1), torch.ones(2), torch.ones(3)
    assert [len(t) for t in tensors((a, (b, c)))] == [1, 2, 3]
    with pytest.raises(TypeError):
        tensors("no")


def test_near_copies_are_grouped():
    group = {i: g for g in near_copies(TASKS.values()) for i in g}
    assert group["1/50"] is group["1/63"]  # 2D convolutions of different shapes
    assert group["1/19"] == ["1/19"]
    assert group["2/33"] is group["2/39"]


def test_prompt_is_word_for_word_kernelbench():
    # Hash of KernelBench's own output for this task, at commit 423217d.
    text = build_prompt(load_tasks(shrunk=False)["1/19"].source)
    assert hashlib.sha256(text.encode()).hexdigest() == "56995842d7912c01e63ce302790ce34d04494a30e2ebdebd007cfa856020bf76"


def test_code_extraction():
    assert extract_code("Sure!\n```python\nx = 1\n```\nand\n```python\ny\n```") == "x = 1"
    assert extract_code("no code here") is None
    assert extract_code("```python\ncut off") is None
