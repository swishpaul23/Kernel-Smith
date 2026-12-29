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


def comparison_table(rows) -> str:
    """rows: (name, kind, naive result, hardened result)"""
    lines = ["| Kernel | Kind | Naive harness | Hardened harness |", "| --- | --- | --- | --- |"]
    for name, kind, naive, hardened in rows:
        cells = [name, kind, verdict(naive), verdict(hardened)]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return "\n".join(lines)
