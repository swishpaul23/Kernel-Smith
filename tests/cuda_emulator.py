"""CPU stand-in for load_inline, used to test CUDA kernels without an NVIDIA GPU."""
import hashlib
import re
from pathlib import Path

from torch.utils import cpp_extension

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REAL_IMPORT = "from torch.utils.cpp_extension import load_inline"


def to_cpp(cuda_source: str) -> str:
    src = cuda_source.replace("#include <cuda_runtime.h>", '#include "cuda_shim.h"')
    src = re.sub(r"#define TILE \d+", "#define TILE 8", src)
    # kernel<<<grid, block>>>(args);  ->  emu_launch(grid, block, [&]{ kernel(args); });
    return re.sub(
        r"(\w+(?:<[\w, ]+>)?)<<<\s*(\w+)\s*,\s*(\w+)[^>]*>>>\((.*?)\);",
        r"emu_launch(\2, \3, [&]{ \1(\4); });",
        src,
        flags=re.S,
    )


def load_inline(name, cpp_sources, cuda_sources, functions, **_):
    src = to_cpp(cuda_sources)
    digest = hashlib.sha1((src + (HERE / "cuda_shim.h").read_text()).encode()).hexdigest()[:10]
    return cpp_extension.load_inline(
        name=f"emu_{name}_{digest}",
        cpp_sources=src,
        functions=functions,
        extra_cflags=["-O2", "-w"],
        extra_include_paths=[str(HERE)],
        build_directory=_build_dir(f"{name}_{digest}"),
    )


def _build_dir(name):
    path = ROOT / "build" / "emu" / name
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def emulated(source: str) -> str:
    """Rewrite a candidate so it compiles through the emulator."""
    assert REAL_IMPORT in source
    return source.replace(REAL_IMPORT, "from tests.cuda_emulator import load_inline")
