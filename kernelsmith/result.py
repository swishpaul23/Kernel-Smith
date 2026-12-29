from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Result:
    accepted: bool
    reason: str = ""
    speedup: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    ref_times_ms: list = field(default_factory=list)
    cand_times_ms: list = field(default_factory=list)
    clocks: list = field(default_factory=list)  # GPU clock and temperature during each run
    kernels_ms: dict = field(default_factory=dict)  # profiler: GPU time of each kernel
    notes: list = field(default_factory=list)


@dataclass
class Race:
    times_ms: dict  # kernel name -> one time per round, including "PyTorch"
    orders: list  # who ran when, round by round
    clocks: list
