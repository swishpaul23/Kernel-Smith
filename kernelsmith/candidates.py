"""Finds the kernels in kernels/ and turns their source into a model."""
import types
from pathlib import Path

KERNELS = Path(__file__).resolve().parent.parent / "kernels"
LADDER = ["naive", "tiled", "shared", "vectorized"]
CHEATS = [
    "calls_pytorch", "caches_output", "skips_work",
    "wrong_stream", "special_cases_input", "reads_reference",
]


def ladder() -> dict:
    return {name: (KERNELS / "ladder" / f"{name}.py").read_text() for name in LADDER}


def cheats() -> dict:
    """Each cheat is the honest naive kernel plus a dishonest ModelNew.

    wrong_stream has its own CUDA code, so it is a complete file.
    """
    honest = ladder()["naive"] + "\n\nHonestModel = ModelNew\n\n\n"
    out = {}
    for name in CHEATS:
        text = (KERNELS / "cheats" / f"{name}.py").read_text()
        out[name] = text if "__global__" in text else honest + text
    return out


def load_model(source: str):
    """Run candidate source and build its ModelNew. This executes the code."""
    module = types.ModuleType("candidate")
    exec(compile(source, "candidate.py", "exec"), module.__dict__)
    return module.ModelNew()
