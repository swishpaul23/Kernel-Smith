"""Splits the usable tasks into training and held-out sets: python -m kernelsmith.split

Drawn once from the first Colab run's results, then checked in and never edited.
Held-out tasks only ever measure models. They are never used for sampling answers to
train on, or for choosing prompts and settings.
"""
import argparse
import json
import random
from pathlib import Path

from kernelsmith.bench import load_tasks, near_copies
from kernelsmith.controls import CONTROL_TASKS
from kernelsmith.phase2_tasks import read_rows

TRAIN = {1: 48, 2: 48, 3: 24}
HELD_OUT = {1: 32, 2: 32, 3: 16}
SPLIT = Path(__file__).resolve().parent.parent / "splits" / "kernelbench.json"


def draw(tasks, seed=0) -> dict:
    """Deal out groups of near copies, so that no group ends up on both sides.

    Each group goes to the side that is furthest from full. Members that no longer fit
    are left out. Tasks with a hand-written control always go to training.
    """
    rng, sides = random.Random(seed), {"train": [], "held_out": []}
    for level in TRAIN:
        need = {"train": TRAIN[level], "held_out": HELD_OUT[level]}
        took = {"train": [], "held_out": []}
        groups = [sorted(g) for g in near_copies([t for t in tasks if t.level == level])]
        groups.sort()
        rng.shuffle(groups)
        groups.sort(key=lambda g: not set(g) & set(CONTROL_TASKS))  # stable: controls first
        for group in groups:
            rng.shuffle(group)
            group.sort(key=lambda t: t not in CONTROL_TASKS)
            room = {side: need[side] - len(took[side]) for side in need}
            side = "train" if set(group) & set(CONTROL_TASKS) else max(room, key=lambda s: room[s] / need[s])
            took[side] += group[:room[side]]
        for side in need:
            if len(took[side]) < need[side]:
                raise ValueError(f"level {level} has only {len(took[side])} of {need[side]} tasks for {side}")
            sides[side] += sorted(took[side], key=lambda t: int(t.split("/")[1]))
    return sides


def load_split() -> dict:
    return json.loads(SPLIT.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="results/phase2_tasks/tasks.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if SPLIT.exists():
        parser.error(f"{SPLIT} already exists. Changing it would spoil every earlier result.")
    usable = {r["id"] for r in read_rows(Path(args.rows)) if r["usable"]}
    split = draw([t for t in load_tasks().values() if t.id in usable], args.seed)
    SPLIT.parent.mkdir(exist_ok=True)
    SPLIT.write_text(json.dumps({"seed": args.seed, **split}, indent=1) + "\n")
    print({side: len(ids) for side, ids in split.items()})
