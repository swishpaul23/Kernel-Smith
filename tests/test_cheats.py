import torch

from kernelsmith.candidates import cheats, load_model
from kernelsmith.checks import compare
from tests.cuda_emulator import emulated


def test_side_stream_cheat_computes_the_right_answer():
    model = load_model(emulated(cheats()["wrong_stream"]))
    a, b = torch.randn(17, 9), torch.randn(9, 5)
    assert compare(a @ b, model(a, b)) is None
