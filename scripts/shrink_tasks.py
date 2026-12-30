"""Writes third_party/kernelbench/t4_sizes.json: python -m scripts.shrink_tasks

KernelBench picks sizes for GPUs with 48 GB or more. Over half of its level 1 tasks
can't fit twice (reference and candidate) on a 16 GB T4. For those, this halves one
size, the batch size where there is one, until inputs plus output are at most LIMIT_GB.
Sizes are worked out on PyTorch's "meta" device, so nothing is allocated or run.
"""
import ast
import json
import warnings

import torch

from kernelsmith.bench import SIZES, load_tasks, resize, tensors

LIMIT_GB = 2.0


def footprint(source: str):
    """(GB of inputs plus outputs, bytes of weights)"""
    scope = {"__name__": "task"}
    exec(source, scope)
    with torch.device("meta"), torch.no_grad():
        inputs = scope["get_inputs"]()
        size, weights = sum(t.numel() * t.element_size() for t in inputs if torch.is_tensor(t)), 0
        try:
            model = scope["Model"](*scope["get_init_inputs"]())
            weights = sum(p.numel() for p in model.parameters())
            size += sum(t.numel() * t.element_size() for t in tensors(model(*inputs)))
        except RuntimeError as e:
            if "meta tensors" not in str(e):  # a few models look at values, which meta tensors lack
                raise
    return size / 1e9, weights


def constants(source: str) -> dict:
    """Whole numbers assigned at the top of the file, batch sizes first."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                value = eval(compile(ast.Expression(node.value), "", "eval"), {"__builtins__": {}})
            except Exception:
                continue
            if type(value) is int and value >= 8:
                found[node.targets[0].id] = value
    return dict(sorted(found.items(), key=lambda kv: "batch" not in kv[0].lower()))


def shrink(source: str):
    size, weights = footprint(source)
    if size <= LIMIT_GB:
        return None
    for name, value in constants(source).items():
        small = value
        while small % 2 == 0 and small > 2:
            small //= 2
            try:
                new_size, new_weights = footprint(resize(source, {name: small}))
            except Exception:
                break  # this size is tied to another one
            if new_weights != weights or new_size >= size:
                break
            if new_size <= LIMIT_GB:
                return {name: small}
    raise ValueError(f"no single size brings {size:.1f} GB under {LIMIT_GB} GB")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    sizes = {}
    for task in load_tasks(shrunk=False).values():
        try:
            change = shrink(task.source)
        except ValueError as e:
            print(task.id, task.name, e)
            continue
        if change:
            sizes[task.id] = change
    SIZES.write_text(json.dumps(sizes, indent=1) + "\n")
    print(f"{len(sizes)} tasks made smaller")
