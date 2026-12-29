import subprocess
import sys

import pytest
import torch


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_running_without_a_gpu_explains_itself(tmp_path):
    run = subprocess.run([sys.executable, "-m", "kernelsmith.phase1", "--out", str(tmp_path)], capture_output=True, text=True)
    assert run.returncode != 0 and "NVIDIA GPU" in run.stderr and "Traceback" not in run.stderr
