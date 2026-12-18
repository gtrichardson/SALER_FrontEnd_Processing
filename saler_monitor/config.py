"""Configuration, which comes from TOML files layered on top of the packaged defaults."""
from __future__ import annotations

import copy
import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_DIR / "config" / "default.toml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(*paths: str | Path | None, overrides: dict | None = None) -> dict:
    with open(DEFAULT_CONFIG, "rb") as f:
        cfg = tomllib.load(f)
    for p in paths:
        if p:
            with open(p, "rb") as f:
                cfg = _merge(cfg, tomllib.load(f))
    if overrides:
        cfg = _merge(cfg, overrides)
    d = Path(cfg["daq"]["data_dir"]).expanduser()
    cfg["daq"]["data_dir"] = str(d if d.is_absolute() else (PROJECT_DIR / d))
    return cfg


@dataclass(frozen=True)
class SampleParams:
    """The processing parameters, converted to samples for a given sample rate."""
    fs: float
    trig_L: int
    trig_G: int
    trig_sigma: float
    noise_iters: int
    dead: int
    en_L: int
    en_G: int
    pre: int
    post: int
    default_tau: float
    laser_window: int
    mult_window: int
    mult_threshold: int

    @classmethod
    def from_config(cls, proc: dict, fs: float) -> "SampleParams":
        us = lambda key: max(1, int(round(proc[key] * 1e-6 * fs)))  # noqa: E731
        p = cls(fs=fs, trig_L=us("trigger_peaking_us"), trig_G=us("trigger_gap_us"),
                trig_sigma=float(proc["trigger_sigma"]), noise_iters=int(proc["noise_rms_iterations"]),
                dead=us("dead_time_us"), en_L=us("energy_peaking_us"), en_G=us("energy_gap_us"),
                pre=us("pre_trigger_us"), post=us("post_trigger_us"),
                default_tau=proc["default_decay_time_us"] * 1e-6 * fs,
                laser_window=us("laser_match_window_us"), mult_window=us("multiplicity_window_us"),
                mult_threshold=int(proc["high_multiplicity_threshold"]))
        if p.pre < 2 * p.en_L + p.en_G + 45:
            raise ValueError("pre_trigger_us is too short for the energy filter's baseline region")
        if p.post < p.trig_L + 2 * p.en_L + p.en_G + 10:
            raise ValueError("post_trigger_us is too short for the energy filter")
        return p

    @property
    def carry(self) -> int:
        """Number of samples carried over between blocks, so that every trigger gets its full pre/post window."""
        return self.pre + self.post + 2 * self.trig_L + self.trig_G
