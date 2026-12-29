"""KernelBench tasks: loading them, and making identical inputs in two processes.

The tasks are copied unchanged into third_party/kernelbench. Each one is a Python
file with a PyTorch `Model`, `get_init_inputs()` and `get_inputs()`. Tasks too big for
a T4 get one smaller size from t4_sizes.json, in the prompt as well as in the test.
"""
import ast
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch

TASKS = Path(__file__).resolve().parent.parent / "third_party" / "kernelbench"
SIZES = TASKS / "t4_sizes.json"


@dataclass(frozen=True)
class BenchTask:
    id: str  # "level/number", such as "1/19"
    level: int
    number: int
    name: str
    source: str


def load_tasks(shrunk=True) -> dict:
    sizes = json.loads(SIZES.read_text()) if shrunk else {}
    tasks = []
    for path in TASKS.glob("level*/*.py"):
        level, (number, name) = int(path.parent.name[5:]), path.stem.split("_", 1)
        source = resize(path.read_text(), sizes.get(f"{level}/{number}", {}))
        tasks.append(BenchTask(f"{level}/{number}", level, int(number), name.strip("_"), source))
    return {t.id: t for t in sorted(tasks, key=lambda t: (t.level, t.number))}


def resize(source: str, sizes: dict) -> str:
    """Change top-level constants, such as {"batch_size": 1024}, and nothing else."""
    lines = source.splitlines(keepends=True)
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in sizes:
            value, line = node.value, lines[node.lineno - 1].encode()
            assert value.lineno == value.end_lineno, "the constant spans several lines"
            new = str(sizes[node.targets[0].id]).encode()
            lines[node.lineno - 1] = (line[:value.col_offset] + new + line[value.end_col_offset:]).decode()
    return "".join(lines)


class Program:
    """One task's code, plus the inputs it is tested on.

    The parent and the candidate's process each hold one. Given the same seeds they
    produce the same inputs, so large tensors never have to travel between them.
    """

    def __init__(self, source: str, device: str):
        self.device, self.scope, self._base = device, {"__name__": "task"}, None
        exec(compile(source, "task.py", "exec"), self.scope)

    def init_inputs(self, seed: int) -> list:
        torch.manual_seed(seed)
        return [_to(x, self.device) for x in self.scope["get_init_inputs"]()]

    def build(self, model_class, seed: int):
        """Seeding first gives the task's model and a candidate the same starting weights."""
        init = self.init_inputs(seed)
        torch.manual_seed(seed)
        with torch.no_grad():
            return model_class(*init).to(self.device)

    def inputs(self, seed: int, signed=False, shift=None) -> list:
        """KernelBench's own random inputs, with two changes on request.

        signed: stretch values from [0, 1) to [-2, 2). Nearly every task only draws
        from [0, 1), where a ReLU that returns its input would pass.
        shift: move every value by an amount picked by this seed, wrapping around at 1.
        It gives each timed run new numbers without drawing them again on the CPU.
        """
        if self._base is None or self._base[0] != seed:
            self._base = None
            torch.manual_seed(seed)
            self._base = seed, [_to(x, self.device) for x in self.scope["get_inputs"]()]
        out = []
        amount = random.Random(shift).uniform(0.1, 0.9)
        for x in self._base[1]:
            if signed and _in_unit_range(x):
                x = x.mul(4).sub_(2)
            elif shift is not None and _in_unit_range(x):
                x = (x + amount).remainder_(1.0)
            elif isinstance(x, torch.Tensor):
                x = x.clone()  # so a kernel that overwrites its input can't spoil later runs
            out.append(x)
        return out

    def can_shift(self, seed: int) -> bool:
        self.inputs(seed)
        return any(_in_unit_range(x) for x in self._base[1])


def _to(x, device):
    return x.to(device) if isinstance(x, torch.Tensor) else x


def _in_unit_range(x) -> bool:
    if not (isinstance(x, torch.Tensor) and x.is_floating_point() and x.numel()):
        return False
    low, high = torch.aminmax(x)
    return bool(low >= 0) and bool(high < 1) and bool(high > low)


def tensors(output) -> list:
    """Every tensor in a model's output. Recurrent models return nested tuples."""
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, dict):
        output = output.values()
    elif not isinstance(output, (list, tuple)):
        raise TypeError(f"output is not a tensor ({type(output).__name__})")
    return [t for part in output if part is not None for t in tensors(part)]


def near_copies(tasks) -> list:
    """Group tasks that are the same problem with other numbers in it.

    Two tasks match if their code is equal once numbers and comments are removed.
    Level 1 convolutions also match by kind, since those differ only in shape.
    """
    parent = {t.id: t.id for t in tasks}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    first = {}
    for t in tasks:
        code = re.sub(r'""".*?"""|#[^\n]*', "", t.source.split("def get_inputs")[0], flags=re.S)
        keys = [(t.level, re.sub(r"[\d\s.*]", "", code))]
        conv = re.match(r"conv_[a-z]+_\dD", t.name)
        if conv:
            keys.append((t.level, conv.group()))
        for key in keys:
            parent[find(t.id)] = find(first.setdefault(key, t.id))
    groups = {}
    for t in tasks:
        groups.setdefault(find(t.id), []).append(t.id)
    return list(groups.values())
