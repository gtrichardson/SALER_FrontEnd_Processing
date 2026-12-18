"""A synthetic laser TTL for recordings that don't have one.

In the OptimumFilter work werebuilt the laser timing from the pulse train itself:

    t_k = t_ref + k * P + d(t_k)

with P the repetition period and d(t) a slow phase drift. Times are in seconds from the record's first
sample. ``LaserClock.from_json`` reads that project's ``clock_<ch>.json``.

This is another thing we will write more finalized once we get the laser TTL scheme setup
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class LaserClock:
    t_ref: float                                   # [s] slot k = 0
    period: float                                  # [s]
    block_t: np.ndarray = field(default_factory=lambda: np.zeros(0))      # [s] drift sample times
    block_drift: np.ndarray = field(default_factory=lambda: np.zeros(0))  # [s] drift at block_t

    @classmethod
    def periodic(cls, period: float, t_ref: float = 0.0) -> "LaserClock":
        return cls(t_ref=float(t_ref), period=float(period))

    @classmethod
    def from_json(cls, path: str | Path) -> "LaserClock":
        """Loads a clock saved by saler_of.laser_clock.LaserClock.to_dict (OptimumFilter's clock_<ch>.json)."""
        d = json.loads(Path(path).read_text())
        return cls(t_ref=float(d["t_ref"]), period=float(d["period"]),
                   block_t=np.asarray(d.get("block_t", []), float),
                   block_drift=np.asarray(d.get("block_drift", []), float))

    def drift(self, t: np.ndarray) -> np.ndarray:
        if self.block_t.size == 0:
            return np.zeros_like(t)
        return np.interp(t, self.block_t, self.block_drift)

    def slot_times(self, t_start: float, t_stop: float) -> np.ndarray:
        """Returns every slot time in [t_start, t_stop) [s]."""
        k0 = int(np.floor((t_start - self.t_ref) / self.period)) - 1
        k1 = int(np.ceil((t_stop - self.t_ref) / self.period)) + 1
        t = self.t_ref + np.arange(k0, k1 + 1) * self.period
        t = t + self.drift(t)
        return t[(t >= t_start) & (t < t_stop)]


def ttl_block(clock: LaserClock, i0: int, n: int, fs: float, lead_s: float = 0.0,
              width_s: float = 10e-6) -> np.ndarray:
    """Returns TTL samples i0 .. i0+n-1.

    Sample i covers time i / fs from the record start."""
    out = np.zeros(n, dtype=np.uint8)
    if n <= 0:
        return out
    w = max(1, int(round(width_s * fs)))
    t_lo = (i0 - w) / fs + lead_s          # pulses that start before the block might still be high in it
    t_hi = (i0 + n) / fs + lead_s
    # The first sample at or after each edge (with a small tolerance for rounding)
    starts = np.ceil((clock.slot_times(t_lo, t_hi) - lead_s) * fs - 1e-6).astype(np.int64) - i0
    for s in starts:
        out[max(s, 0):max(min(s + w, n), 0)] = 1
    return out
