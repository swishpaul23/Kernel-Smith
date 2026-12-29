"""Logs the GPU's clock speed and temperature while kernels are being timed.

GPUs slow down when they are idle, hot or short of power. Without this log, a
change in clock speed looks just like a change in the kernel.
"""
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

REASONS = {
    0x01: "idle", 0x04: "power limit", 0x08: "hardware slowdown",
    0x20: "too hot", 0x40: "too hot (hardware)", 0x80: "power brake",
}


@dataclass(frozen=True)
class Sample:
    at: float
    mhz: int
    temp_c: int
    reasons: tuple


def parse_sample(line: str, at: float) -> Optional[Sample]:
    parts = [p.strip() for p in line.split(",")]
    try:
        mhz, temp, mask = int(parts[0]), int(parts[1]), int(parts[2], 16)
    except (ValueError, IndexError):
        return None
    return Sample(at, mhz, temp, tuple(name for bit, name in REASONS.items() if mask & bit))


def summary(samples, start: float, end: float) -> Optional[dict]:
    """The fastest clock in the window is the one the kernel ran at: the rest is idle time."""
    window = [s for s in samples if start <= s.at <= end]
    if not window:
        return None
    reasons = {r for s in window for r in s.reasons} - {"idle"}
    return {"mhz": max(s.mhz for s in window), "temp_c": max(s.temp_c for s in window), "reasons": sorted(reasons)}


class ClockLog:
    """Samples nvidia-smi in the background. Empty when there is no NVIDIA GPU."""

    def __init__(self, device: str, every_ms: int = 50):
        self.samples, self.process = [], None
        if device == "cpu":
            return
        query = "clocks.sm,temperature.gpu,clocks_throttle_reasons.active"
        try:
            self.process = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits", f"--loop-ms={every_ms}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except FileNotFoundError:
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            sample = parse_sample(line, time.monotonic())
            if sample:
                self.samples.append(sample)

    def between(self, start, end):
        return summary(list(self.samples), start, end)

    def close(self):
        if self.process:
            self.process.kill()
            self.process.wait()
