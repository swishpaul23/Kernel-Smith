from kernelsmith.phase1 import stability_table
from kernelsmith.result import Result


def test_table_compares_spread_and_clocks():
    clock = lambda mhz: {"mhz": mhz, "temp_c": 70, "reasons": ["too hot"]}
    drifting = Result(True, ref_times_ms=[1.0, 1.0, 1.0], cand_times_ms=[4.0, 5.0, 6.0], clocks=[clock(900), clock(1500)])
    steady = Result(True, ref_times_ms=[1.0, 1.0], cand_times_ms=[5.0, 5.0], clocks=[None, clock(1500)])
    lines = stability_table({"off": drifting, "on": steady}).splitlines()
    assert "| off | 0% | 36% | 900 to 1500 | 70 | too hot |" in lines
    assert "| on | 0% | 0% | 1500 to 1500 | 70 | too hot |" in lines


def test_one_outlier_does_not_set_the_spread():
    r = Result(True, ref_times_ms=[1.0] * 50, cand_times_ms=[10.0] + [5.0] * 49, clocks=[])
    assert "| x | 0% | 0% |" in stability_table({"x": r})


def test_table_copes_with_missing_clocks_and_rejections():
    table = stability_table({"cpu": Result(True, ref_times_ms=[1.0], cand_times_ms=[1.0], clocks=[None]),
                             "bad": Result(False, reason="wrong output")})
    assert "n/a" in table and "rejected: wrong output" in table
