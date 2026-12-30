from dataclasses import replace

import pytest

from kernelsmith.generate import Settings, run
from kernelsmith.phase2_tasks import read_rows

IDS = ["1/1", "1/19", "2/1"]
SETTINGS = Settings(batch_size=2)


def writer(calls, fail_after=None):
    def make(settings):
        def write(prompts, seed):
            if len(calls) == fail_after:
                raise KeyboardInterrupt
            calls.append(seed)
            return [(f"answer {seed}", 2, "stop") for _ in prompts]
        return write
    return make


def test_a_stopped_run_carries_on_with_the_same_seeds(tmp_path):
    whole, first, second = [], [], []
    run(tmp_path / "a", IDS, [1, 2], SETTINGS, writer(whole))
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "b", IDS, [1, 2], SETTINGS, writer(first, fail_after=1))
    run(tmp_path / "b", IDS, [1, 2], SETTINGS, writer(second))
    assert first + second == whole and len(set(whole)) == 4
    rows = read_rows(tmp_path / "b" / "answers.jsonl")
    assert rows == read_rows(tmp_path / "a" / "answers.jsonl")
    assert [(r["id"], r["seed"]) for r in rows] == [(i, s) for s in (1, 2) for i in IDS]


def test_other_settings_need_another_folder(tmp_path):
    run(tmp_path, IDS, [1], SETTINGS, writer([]))
    with pytest.raises(SystemExit, match="other settings"):
        run(tmp_path, IDS, [1], replace(SETTINGS, temperature=0), writer([]))


def test_penalty_counts_each_word_of_the_answer_once():
    mx = pytest.importorskip("mlx.core")
    from kernelsmith.generate import presence_penalty
    process = presence_penalty(1.5, prompt_length=2)
    assert process(mx.array([0, 1]), mx.zeros((1, 5))).tolist() == [[0, 0, 0, 0, 0]]
    assert process(mx.array([0, 1, 3, 3, 4]), mx.zeros((1, 5))).tolist() == [[0, 0, 0, -1.5, -1.5]]
