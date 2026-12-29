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
    kernels_ms: dict = field(default_factory=dict)  # profiler: GPU time of each kernel
    notes: list = field(default_factory=list)
