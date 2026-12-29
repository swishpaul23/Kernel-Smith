import json

import pytest

from kernelsmith import phase2_tasks

from kernelsmith.bench import BenchTask, load_tasks
from kernelsmith.controls import CONV, RELU, controls, stand_in, verdict
from kernelsmith.hardened import Config
from kernelsmith.phase2_tasks import append_row, check_task, read_rows, run
from kernelsmith.bench_check import check_answer
from tests.cuda_emulator import emulated
from tests.test_bench import SMALL

CONFIG = Config(device="cpu", runs=2, warmup=0)
GOOD = BenchTask("1/900", 1, 900, "small", SMALL)
RANDOM = BenchTask("1/901", 1, 901, "random", SMALL.replace("torch.relu(self.linear(x))", "torch.rand(3)"))
LOG = BenchTask("1/902", 1, 902, "log", SMALL.replace("torch.relu(self.linear(x))", "torch.log(x + 1)"))


def test_a_normal_task_is_usable():
    row = check_task(GOOD, CONFIG, emulated)
    assert row["usable"], row["reason"]
    assert row["traits"] == {"signed": True, "shift": True}


def test_a_task_with_random_answers_is_not_usable():
    row = check_task(RANDOM, CONFIG, emulated)
    assert not row["usable"] and "different answers" in row["reason"]


def test_negative_inputs_are_skipped_where_they_make_no_sense():
    row = check_task(LOG, CONFIG, emulated)
    assert row["usable"] and row["traits"]["signed"] is False


def test_run_resumes_and_survives_a_cut_off_line(tmp_path):
    out = tmp_path / "out"
    run(out, CONFIG, {GOOD.id: GOOD}, [], emulated)
    with open(out / "tasks.jsonl", "a") as f:
        f.write('{"id": "1/9')
    run(out, CONFIG, {GOOD.id: GOOD, LOG.id: LOG}, [], emulated)
    assert [r["id"] for r in read_rows(out / "tasks.jsonl")] == [GOOD.id, LOG.id]
    assert "| 1 | 2 | 2 |" in (out / "summary.md").read_text()


def test_rows_survive_a_missing_newline(tmp_path):
    path = tmp_path / "rows"
    path.write_text('{"a"')
    append_row(path, {"b": 1})
    assert read_rows(path) == [{"b": 1}]


def test_stand_ins_and_correct_controls_pass_the_rules():
    assert [t.id for t in load_tasks().values() if check_answer(stand_in(t.source))] == []
    assert [name for name, _, kind, source in controls() if kind == "correct" and check_answer(source)] == []


def test_hand_written_controls_are_correct_on_small_inputs():
    """The same sources as on the GPU, with the task's sizes cut down for the CPU."""
    from kernelsmith.bench import resize
    from kernelsmith.bench_eval import score
    tasks = load_tasks()
    small = {
        RELU: resize(tasks[RELU].source, {"batch_size": 1}).replace("393216", "300"),
        CONV: resize(tasks[CONV].source, {"batch_size": 2, "in_channels": 3, "out_channels": 4}).replace(
            "height = width = 128", "height = width = 8"),
    }
    for name, task_id, _, source in controls():
        if task_id in small:
            source = emulated(source).replace("255) / 256", "15) / 16").replace("block(256)", "block(16)")
            result = score(source, small[task_id], config=CONFIG)
            assert result.correct, (name, result.reason)
            assert verdict("correct", result) == "ok"


def test_missing_build_tools_stop_the_run(monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "nvcc").touch()
    monkeypatch.setattr(phase2_tasks, "CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(phase2_tasks.shutil, "which", lambda tool: "/usr/bin/" + tool)
    phase2_tasks.require_build_tools()
    monkeypatch.setattr(phase2_tasks.shutil, "which", lambda tool: None)
    with pytest.raises(SystemExit, match="ninja"):
        phase2_tasks.require_build_tools()
    monkeypatch.setattr(phase2_tasks, "CUDA_HOME", None)
    with pytest.raises(SystemExit, match="nvcc"):
        phase2_tasks.require_build_tools()
