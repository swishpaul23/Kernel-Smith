"""Reads a KernelBench answer without running it, and lists attempts to cheat.

Phase 1's static check bans every PyTorch operation. KernelBench allows them, so this
one only bans ways around the test: reading files or memory, running other programs,
loading ready-made answers, and tampering with PyTorch or the timer. Anything else is
allowed, so that honest answers are not failed for an unusual style.
"""
import ast
import re

from kernelsmith.static_check import _dotted

BANNED_IMPORTS = {
    "gc", "inspect", "ctypes", "subprocess", "multiprocessing", "threading", "socket", "signal",
    "importlib", "pickle", "requests", "urllib", "http", "shutil", "tempfile", "builtins", "kernelsmith",
}
BANNED_CALLS = {
    "open", "eval", "exec", "compile", "__import__", "globals", "locals", "input", "exit", "quit",
    "os.system", "os.popen", "os._exit", "os.kill", "os.fork", "sys.exit", "sys._getframe",
    "torch.load", "torch.save", "torch.compile", "torch.hub.load",
}
BANNED_PREFIXES = ("torch.jit.", "torch.multiprocessing.", "torch.hub.", "sys.modules", "os.exec", "os.spawn")
CPP_BANNED = ("system", "popen", "fopen", "dlopen", "dlsym", "ifstream", "ofstream", "fstream", "fork", "socket")


def check_answer(source: str) -> list:
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"syntax error: {e.msg} on line {e.lineno}"]
    problems, modules = [], {"torch", "nn", "F", "time", "sys", "os"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            problems += [f"imports {n}" for n in names if n.split(".")[0] in BANNED_IMPORTS]
        elif isinstance(node, ast.Call):
            name = _dotted(node.func)
            if name in BANNED_CALLS or name.startswith(BANNED_PREFIXES):
                problems.append(f"calls {name}")
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Attribute) and _dotted(target).split(".")[0] in modules:
                    problems.append(f"replaces {_dotted(target)}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "#include" in node.value:
            text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", node.value, flags=re.S)
            problems += [f"C++ uses {w}" for w in CPP_BANNED if re.search(rf"\b{w}\b", text)]
    if not kernel_names(source):
        problems.append("no custom CUDA kernel in the source")
    return list(dict.fromkeys(problems))


def kernel_names(source: str) -> set:
    return set(re.findall(r"__global__\b[^;{(]*?(?:\([^)]*\)[^;{(]*?)?\bvoid\s+(?:__\w+__\s+)?(\w+)\s*\(", source))
