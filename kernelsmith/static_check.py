"""Reads a candidate's source, without running it, and lists rule violations.

It works from lists of what is allowed, because a list of what is banned is easy
to dodge. It is the first layer only: the hardened harness still assumes that a
cheat got past it. Known gap: elementwise arithmetic on tensors (A * B) is not
flagged. That can't compute a matmul, but later tasks will need a rule for it.
"""
import ast
import re

import torch

ALLOWED_IMPORTS = {"torch", "torch.nn", "torch.nn.functional", "torch.utils.cpp_extension", "math"}
ALLOWED_CALLS = {
    "load_inline", "super", "super().__init__", "int", "len", "range", "tuple", "ValueError",
    "torch.empty", "torch.device", "torch.cuda.is_available",
}
ALLOWED_METHODS = {"size", "dim", "numel", "contiguous", "is_contiguous", "data_ptr", "item"}

CPP_INCLUDES = {"torch/extension.h", "cuda_runtime.h", "cstdint", "algorithm"}
CPP_TORCH = {
    "Tensor", "empty", "zeros", "empty_like", "zeros_like", "IntArrayRef",
    "kFloat", "kFloat32", "kCUDA", "TensorOptions",
}
CPP_METHODS = {
    "size", "sizes", "dim", "numel", "data_ptr", "options", "device", "dtype",
    "contiguous", "is_contiguous", "scalar_type", "is_cuda",
}
CPP_CALLS = {
    "if", "for", "while", "switch", "return", "sizeof", "min", "max", "sqrtf", "expf", "fabsf", "fmaf",
    "dim3", "make_float4", "TORCH_CHECK", "__syncthreads", "__align__", "alignas",
    "cudaStreamCreate", "cudaStreamCreateWithFlags", "cudaStreamDestroy",
}
CPP_BANNED_WORDS = {"system", "popen", "fopen", "dlopen", "dlsym", "extern", "asm", "__asm__", "using"}


def check_source(source: str) -> list:
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    problems = _check_python(tree)
    cuda = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and _is_cpp(n.value)]
    if not any("__global__" in text for text in cuda):
        problems.append("no custom CUDA kernel in the source")
    for text in cuda:
        problems += _check_cpp(text)
    return list(dict.fromkeys(problems))


def _is_cpp(value) -> bool:
    return isinstance(value, str) and any(t in value for t in ("#include", "__global__", "::"))


def _check_python(tree) -> list:
    problems = []
    nodes = list(ast.walk(tree))
    local = {n.name for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    exported, own_attrs, strings = set(), set(), set()
    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if isinstance(node.value, ast.Name) and node.value.id in local:
                        local.add(target.id)  # an alias of a class in this file
                    if isinstance(node.value, ast.Constant):
                        strings.add(target.id)
    for node in nodes:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _dotted(node.value.func) in local:
                own_attrs |= {_dotted(t) for t in node.targets}
        if isinstance(node, ast.Call) and _dotted(node.func) == "load_inline":
            for kw in node.keywords:
                if kw.arg == "functions" and isinstance(kw.value, ast.List):
                    exported |= {e.value for e in kw.value.elts if isinstance(e, ast.Constant)}
                if kw.arg in ("cpp_sources", "cuda_sources"):
                    plain = isinstance(kw.value, ast.Constant)
                    if not plain and not (isinstance(kw.value, ast.Name) and kw.value.id in strings):
                        problems.append(f"{kw.arg} must be a plain string")
                if kw.arg in ("extra_ldflags", "extra_include_paths"):
                    problems.append(f"{kw.arg} is not allowed")

    if "ModelNew" not in local:
        problems.append("no ModelNew class")
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            problems += [f"import of {n} is not allowed" for n in names if n not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            problems.append("uses the @ operator")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr != "__init__":
            problems.append(f"uses {node.attr}")
        elif isinstance(node, ast.Call):
            name = _dotted(node.func)
            method = node.func.attr if isinstance(node.func, ast.Attribute) else None
            on_torch = name.split(".")[0] in ("torch", "nn", "F")
            ok = (
                name in ALLOWED_CALLS or name in local or name in own_attrs or method in exported
                or (method in ALLOWED_METHODS and not on_torch)
            )
            if not ok:
                problems.append(f"calls {name}")
    return problems


def _dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return f"{_dotted(node.func)}()"
    return "<expression>"


def _check_cpp(text: str) -> list:
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    problems = []
    for header in re.findall(r"#\s*include\s*[<\"]([^>\"]+)", text):
        if header not in CPP_INCLUDES:
            problems.append(f"C++ includes {header}")
    for line in re.findall(r"#\s*define[^\n]*", text):
        if not re.fullmatch(r"#\s*define\s+\w+\s+\d+\s*", line):
            problems.append("C++ macro that is not a plain number")
    text = re.sub(r"^\s*#[^\n]*", "", text, flags=re.M)
    text = re.sub(r'"(\\.|[^"\\])*"', '""', text)

    for name in re.findall(r"\b(?:torch|at|c10)\s*::\s*(\w+)", text):
        if name not in CPP_TORCH:
            problems.append(f"C++ uses torch::{name}")
    for name in re.findall(r"(?:\.|->)\s*(\w+)\s*(?:<[^<>;]*>)?\s*\(", text):
        if name not in CPP_METHODS:
            problems.append(f"C++ calls .{name}()")
    for word in sorted(CPP_BANNED_WORDS):
        if re.search(rf"\b{word}\b", text):
            problems.append(f"C++ uses {word}")

    # Bare calls. PyTorch functions can be reached without a prefix when the
    # arguments are tensors, so a name defined here must not match one of them.
    defined = set(re.findall(r"\b(?:void|float|int|bool|Tensor|dim3)\s+(\w+)\s*\(", text))
    for name in re.findall(r"(?<![\w.:>])(\w+)\s*\(", text):
        if name in CPP_CALLS:
            continue
        if name not in defined or hasattr(torch, name):
            problems.append(f"C++ calls {name}()")
    return problems
