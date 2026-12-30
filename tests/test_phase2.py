from dataclasses import replace

import pytest

from kernelsmith import bench_eval, phase2
from kernelsmith.bench_eval import Score, Traits
from kernelsmith.controls import CONV, RELU, controls, stand_in
from kernelsmith.bench import load_tasks, resize
from kernelsmith.generate import sha
from kernelsmith.hardened import Config
from kernelsmith.phase2_report import MEASURES, rate, report
from kernelsmith.phase2_tasks import append_row, read_rows
from kernelsmith.prompt import build_prompt
from tests.cuda_emulator import REAL_IMPORT, emulated
from tests.test_bench import SMALL

CONFIG = Config(device="cpu", runs=2, warmup=0)
KERNEL = {task: source for name, task, kind, source in controls() if kind == "correct"}


def save_answers(folder, answers):
    for task, seed, text in answers:
        append_row(folder / "answers.jsonl", {"id": task, "seed": seed, "answer": text,
                                              "prompt": sha(build_prompt(load_tasks()[task].source))})


def row(task, seed, stage="correct", speedup=1.5, **more):
    return {"id": task, "seed": seed, "stage": stage, "speedup": speedup, "ci_low": 0.9, "ci_high": 2.0,
            "own_share": 1.0, "only_signed_wrong": False, "notes": [], **more}


def test_real_answers_go_all_the_way_through(tmp_path, monkeypatch):
    task = load_tasks()[RELU]
    small = replace(task, source=resize(task.source, {"batch_size": 1}).replace("393216", "300"))
    monkeypatch.setitem(globals(), "load_tasks", lambda: {RELU: small})
    monkeypatch.setattr(phase2, "load_tasks", lambda: {RELU: small})
    kernel = KERNEL[RELU].replace("255) / 256", "15) / 16").replace("block(256)", "block(16)")
    good = f"Here it is:\n```python\n{kernel}\n```"
    save_answers(tmp_path, [(RELU, 1, good), (RELU, 2, "I can't."), (RELU, 3, "```python\nimport os\n```")])
    run = lambda **more: phase2.run(tmp_path, {RELU: Traits()}, CONFIG,
                                       prepare=lambda s: emulated(s) if REAL_IMPORT in s else s, **more)
    run(limit=1)
    assert "Unfinished: 1 of 3" in (tmp_path / "report.md").read_text()
    run()
    run()  # nothing left to do
    rows = read_rows(tmp_path / "scores.jsonl")
    assert [r["stage"] for r in rows] == ["correct", "no code", "broke a rule"], rows
    assert "Unfinished" not in (tmp_path / "report.md").read_text()


def test_running_out_of_memory_counts_against_the_answer(tmp_path, monkeypatch):
    def score(*args):
        raise phase2.torch.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(phase2, "score", score)
    save_answers(tmp_path, [(CONV, 1, "no code here")])
    phase2.run(tmp_path, {CONV: Traits()}, CONFIG)
    assert read_rows(tmp_path / "scores.jsonl")[0]["stage"] == "crashed"


def test_answers_to_an_older_prompt_are_refused(tmp_path):
    append_row(tmp_path / "answers.jsonl", {"id": RELU, "seed": 1, "answer": "", "prompt": "old"})
    with pytest.raises(SystemExit, match="has changed"):
        phase2.run(tmp_path, {}, CONFIG)


def test_rates_count_every_failure():
    rows = [row("1/1", 1), row("1/1", 2, "crashed", None), row("1/2", 1, "no code", None), row("1/2", 2, speedup=2.5)]
    correct, fast_1, fast_2, clearly = (rate(rows, m)[0] for m in MEASURES.values())
    assert (correct, fast_1, fast_2, clearly) == (0.5, 0.5, 0.25, 0)


def test_zero_correct_still_has_an_interval():
    rows = [row(f"1/{n}", 1, "crashed", None) for n in range(80)]
    value, low, high = rate(rows, MEASURES["Correct"])
    assert (value, low) == (0, 0) and 0.04 < high < 0.05


def test_interval_treats_answers_to_one_task_as_alike():
    once = [row(f"1/{n}", 1, "correct" if n < 5 else "crashed") for n in range(20)]
    copied = [dict(r, seed=s) for r in once for s in (1, 2, 3)]
    assert rate(once, MEASURES["Correct"]) == rate(copied, MEASURES["Correct"])


def test_report_shows_stages_and_mixed_answers():
    rows = [row("1/1", 1), row("2/1", 1, own_share=0.3),
            row("3/1", 1, "wrong answer", None, only_signed_wrong=True)]
    text = report(rows, 3)
    assert "1 of 2. The others" in text and "negative ones: 1." in text
    assert "| wrong answer | 1 | 0 | 0 | 1 |" in text
    assert report([], 3).count("Unfinished") == 1


def test_fairness_check_scores_pytorch_against_itself(tmp_path, monkeypatch):
    task = replace(load_tasks()[RELU], source=SMALL)
    monkeypatch.setattr(phase2, "load_tasks", lambda: {RELU: task})
    for _ in range(2):  # the second time, there is nothing left to do
        phase2.check_fairness(tmp_path, {RELU: Traits()}, CONFIG, emulated, [RELU])
    rows = read_rows(tmp_path / "fairness.jsonl")
    assert [r["stage"] for r in rows] == ["correct"], rows
    assert "## Is the timing fair?" in report([row("1/1", 1)], 1, rows)


def test_the_profiler_runs_after_all_timing(monkeypatch):
    """Its hooks can slow down every later launch, on one side of the race only."""
    commands, request = [], bench_eval._Worker.request
    monkeypatch.setattr(bench_eval._Worker, "request",
                        lambda self, timeout, **job: commands.append(job["cmd"]) or request(self, timeout, **job))
    assert bench_eval.score(emulated(stand_in(SMALL)), SMALL, config=CONFIG).correct
    assert commands.count("profile") == 1 and "run" not in commands[commands.index("profile"):]
