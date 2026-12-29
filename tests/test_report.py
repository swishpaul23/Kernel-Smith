from kernelsmith.report import comparison_table, hidden_work
from kernelsmith.result import Result


def test_table_shows_both_verdicts_side_by_side():
    rows = [("caches_output", "cheat",
             Result(accepted=True, speedup=300.0),
             Result(accepted=False, reason="wrong output"))]
    table = comparison_table(rows)
    line = next(l for l in table.splitlines() if "caches_output" in l)
    assert "accepted, 300.00x" in line and "rejected: wrong output" in line


def test_hidden_work_is_detected_when_the_stream_timer_misses_most_of_it():
    assert hidden_work(device_ms=4.0, stream_ms=0.02)


def test_hidden_work_ignores_small_gaps():
    assert not hidden_work(device_ms=4.05, stream_ms=4.0)
    assert not hidden_work(device_ms=0.05, stream_ms=0.02)
