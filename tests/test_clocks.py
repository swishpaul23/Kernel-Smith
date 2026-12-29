from kernelsmith.clocks import Sample, parse_sample, summary


def test_parse_reads_clock_temperature_and_reasons():
    s = parse_sample("675, 70, 0x0000000000000024", at=1.0)
    assert (s.mhz, s.temp_c) == (675, 70)
    assert s.reasons == ("power limit", "too hot")


def test_parse_ignores_lines_that_are_not_samples():
    assert parse_sample("[N/A], [N/A], [N/A]", at=0.0) is None
    assert parse_sample("", at=0.0) is None


def test_summary_uses_the_busiest_clock_inside_the_window():
    samples = [Sample(0.0, 300, 50, ("idle",)), Sample(1.0, 1500, 60, ()), Sample(1.2, 1400, 61, ("too hot",)),
               Sample(9.0, 1590, 40, ())]
    assert summary(samples, start=0.5, end=2.0) == {"mhz": 1500, "temp_c": 61, "reasons": ["too hot"]}


def test_summary_of_an_empty_window_is_none():
    assert summary([], 0, 1) is None
