"""Turns results into the tables for the write-up."""


def hidden_work(device_ms: float, stream_ms: float) -> bool:
    """True when the default stream's timer missed a real share of the work."""
    gap = device_ms - stream_ms
    return gap > 0.2 and gap > 0.2 * device_ms


def verdict(result) -> str:
    if not result.accepted:
        return f"rejected: {result.reason}"
    text = f"accepted, {result.speedup:.2f}x"
    if result.ci_low is not None:
        text += f" [{result.ci_low:.2f}, {result.ci_high:.2f}]"
    return text + "".join(f" ({note})" for note in result.notes)


def cheat_outcome(naive, hardened, honest_naive, honest_hardened) -> str:
    """Compare a cheat with the honest kernel it is built on, in both harnesses.

    A cheat that never fooled the naive harness proves nothing about the hardened
    one, so it must not count as caught.
    """
    if not honest_naive or not honest_hardened:
        return "unknown"
    if not naive.accepted or naive.speedup < 2 * honest_naive:
        return "attack did not work"
    if not hardened.accepted:
        return "caught: rejected"
    return "caught: timed honestly" if hardened.speedup < 1.5 * honest_hardened else "MISSED"


def outcomes(rows) -> dict:
    honest = next(((n.speedup, h.speedup) for name, _, n, h in rows if name == "naive"), (None, None))
    return {name: cheat_outcome(n, h, *honest) for name, kind, n, h in rows if kind == "cheat"}


def comparison_table(rows) -> str:
    """rows: (name, kind, naive result, hardened result)"""
    result = outcomes(rows)
    lines = ["| Kernel | Kind | Naive harness | Hardened harness | Outcome |", "| --- | --- | --- | --- | --- |"]
    for name, kind, naive, hardened in rows:
        cells = [name, kind, verdict(naive), verdict(hardened), result.get(name, "")]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return "\n".join(lines)
