import os
import sys
from pathlib import Path

# PyTorch looks for ninja on PATH, which misses it when the venv isn't activated.
os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
