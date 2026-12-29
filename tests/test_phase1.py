import json

from kernelsmith import hardened, phase1
from kernelsmith.tasks import matmul_task
from tests.cuda_emulator import emulated


def test_full_run_writes_every_output(tmp_path):
    shape = (24, 24, 24)
    task = matmul_task(check_shapes=[(9, 5, 7)], timed_shape=shape)
    config = hardened.Config(device="cpu", runs=3, warmup=1, static_checks=False)
    prepare = lambda src: emulated(src).replace("(1024, 1024, 1024)", str(shape))
    phase1.run(tmp_path, task, config, prepare=prepare)

    saved = json.loads((tmp_path / "phase1.json").read_text())
    assert saved["environment"]["torch"] and saved["environment"]["seed"] == config.seed
    rows = {r["name"]: r for r in saved["kernels"]}
    assert len(rows) == 10
    assert all(rows[n]["hardened"]["accepted"] for n in ("naive", "tiled", "shared", "vectorized"))
    assert rows["skips_work"]["naive"]["accepted"] and not rows["skips_work"]["hardened"]["accepted"]

    assert set(saved["outcomes"]) == {"calls_pytorch", "caches_output", "skips_work", "wrong_stream",
                                      "special_cases_input", "reads_reference"}
    assert len(saved["stability"]) == 3
    assert set(saved["race"]["times_ms"]) == {"PyTorch", "naive", "tiled", "shared", "vectorized"}

    report = (tmp_path / "phase1.md").read_text()
    assert "Naive harness" in report and "wrong_stream" in report and "Hardware" in report and "Timing stability" in report
    assert (tmp_path / "roofline.png").stat().st_size > 1000
