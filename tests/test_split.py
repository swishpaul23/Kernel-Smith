import pytest

from kernelsmith.bench import load_tasks, near_copies
from kernelsmith.controls import CONTROL_TASKS
from kernelsmith.split import HELD_OUT, TRAIN, draw

TASKS = list(load_tasks().values())


@pytest.mark.parametrize("seed", range(5))
def test_sizes_and_separation(seed):
    split = draw(TASKS, seed)
    train, held = set(split["train"]), set(split["held_out"])
    for side, need in ((split["train"], TRAIN), (split["held_out"], HELD_OUT)):
        assert len(set(side)) == len(side)
        assert {n: sum(t.startswith(str(n)) for t in side) for n in need} == need
    assert not train & held
    assert set(CONTROL_TASKS) <= train
    for group in near_copies(TASKS):
        assert not (set(group) & train and set(group) & held)


def test_same_seed_same_split_whatever_the_order():
    assert draw(TASKS, 3) == draw(TASKS[::-1], 3) != draw(TASKS, 4)


def test_too_few_tasks_is_an_error():
    with pytest.raises(ValueError, match="level 1 has only"):
        draw(TASKS[:50] + TASKS[100:])
