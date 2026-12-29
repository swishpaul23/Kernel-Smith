"""The ladder race: every kernel is timed in every round, in a shuffled order."""
import pytest

from kernelsmith import hardened
from kernelsmith.phase1 import ladder_table
from kernelsmith.result import Race, Result
from kernelsmith.tasks import matmul_task

HEADER = "import torch\nimport torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, A, B):\n        "
FAST = HEADER + "return A @ B\n"
SLOW = HEADER + "import time; time.sleep(0.02); return A @ B\n"
WRONG = HEADER + "return (A @ B) * (2 if A.shape[0] == 32 else 1)\n"
TASK = matmul_task(check_shapes=[(4, 5, 6)], timed_shape=(32, 32, 32))
CONFIG = hardened.Config(device="cpu", runs=6, warmup=1, static_checks=False)


def test_every_kernel_and_pytorch_run_once_per_round():
    race = hardened.race({"fast": FAST, "slow": SLOW}, TASK, CONFIG)
    assert {name: len(t) for name, t in race.times_ms.items()} == {"PyTorch": 6, "fast": 6, "slow": 6}
    assert min(race.times_ms["slow"]) > max(race.times_ms["fast"])


def test_order_changes_between_rounds_and_repeats_between_races():
    first = hardened.race({"a": FAST, "b": FAST}, TASK, CONFIG).orders
    assert len({tuple(o) for o in first}) > 1
    assert first == hardened.race({"a": FAST, "b": FAST}, TASK, CONFIG).orders


def test_a_wrong_answer_stops_the_race_and_names_the_kernel():
    with pytest.raises(hardened.CandidateFailed, match="cheat.*wrong"):
        hardened.race({"cheat": WRONG}, TASK, CONFIG)


def test_ladder_table_uses_the_race_times():
    race = Race(times_ms={"PyTorch": [1.0] * 4, "naive": [8.0] * 4, "tiled": [4.0] * 4}, orders=[], clocks=[])
    results = {"naive": Result(True), "tiled": Result(True), "shared": Result(False, reason="wrong output")}
    lines = ladder_table(results, race).splitlines()
    assert "| tiled | 4.000 | 2.00x [2.00, 2.00] | 0.25x [0.25, 0.25] |" in lines
    assert any("shared" in l and "rejected: wrong output" in l for l in lines)
