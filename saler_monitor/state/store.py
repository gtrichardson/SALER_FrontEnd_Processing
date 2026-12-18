"""Thread-safe state that the processing engine and the GUI share."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict

import numpy as np

from ..processing.processor import CATEGORY_NAMES, TREND_KEYS, TrendPoint

N_CAT = len(CATEGORY_NAMES)


def _nice_ceil(x: float) -> float:
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(x))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * e >= x:
            return m * e
    return 10 * e


def _bulk_upper_edge(ph: np.ndarray, gap_dex: float = 0.5, q: float = 99.9) -> float:
    """Finds the upper edge of the main pulse-height population.

    The beam-implant pulses (MeV) sit orders of magnitude above the laser comb and the recoils
    (eV to keV). So we find the first empty gap above the
    90th percentile, drop everything above it, and return the q-th percentile of what's left."""
    lg = np.log10(ph)
    start = np.percentile(lg, 90)
    bins = np.arange(lg.min(), lg.max() + 0.05, 0.05)
    if bins.size < 3:
        return float(np.percentile(ph, q))
    h, e = np.histogram(lg, bins=bins)
    need = int(round(gap_dex / 0.05))
    run = 0
    cut = None
    for i in range(h.size):
        if e[i] < start:
            continue
        run = run + 1 if h[i] == 0 else 0
        if run >= need:
            cut = e[i + 1 - run]
            break
    keep = ph if cut is None else ph[lg < cut]
    return float(np.percentile(keep, q))


class MonitorStore:
    def __init__(self, n_channels: int, spectra_cfg: dict):
        self.nch = n_channels
        self.lock = threading.RLock()
        self.version = 0        # goes up on any change
        self.trend_version = 0  # goes up when a trend point is added
        self.spec_version = 0   # goes up when the spectra change
        self.wave_version = 0   # goes up when a newer tagged waveform arrives
        self.spectra_cfg = spectra_cfg
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self):
        with self.lock:
            self.t_origin = None
            self.trend_t: list[float] = []
            self.trend_beam_frac: list[float] = []
            self.trend: dict[str, list[np.ndarray]] = {k: [] for k in TREND_KEYS}
            rng = self.spectra_cfg.get("range_V", "auto")
            self.n_bins = int(self.spectra_cfg.get("n_bins", 1000))
            self.edges = None if rng == "auto" else np.linspace(float(rng[0]), float(rng[1]), self.n_bins + 1)
            self._pending: list[tuple] = []  # events are held here until the auto range is fixed
            self.cumulative = np.zeros((self.nch, N_CAT, self.n_bins), np.int64)
            self.overflow = np.zeros((self.nch, N_CAT), np.int64)
            self.buckets: OrderedDict[int, np.ndarray] = OrderedDict()           # bucket id -> (nch, N_CAT, n_bins)
            self.bucket_overflow: OrderedDict[int, np.ndarray] = OrderedDict()  # bucket id -> (nch, N_CAT)
            self.status = {"state": "waiting for data", "messages": []}
            self.last_wave: dict = {}  # category -> WaveSnapshot (the latest event in that category)
            self.version += 1
            self.wave_version += 1
            self.trend_version += 1
            self.spec_version += 1

    # ------------------------------------------------------------------ writers (engine thread)
    def set_status(self, **kw):
        with self.lock:
            self.status.update(kw)
            self.version += 1

    def log(self, msg: str):
        with self.lock:
            msgs = self.status.setdefault("messages", [])
            msgs.append(f"{time.strftime('%H:%M:%S')}  {msg}")
            del msgs[:-50]
            self.version += 1

    def add_trend_point(self, pt: TrendPoint):
        with self.lock:
            if self.t_origin is None:
                self.t_origin = pt.t_mid - pt.duration / 2
            self.trend_t.append(pt.t_mid)
            self.trend_beam_frac.append(pt.beam_on_fraction)
            for k in TREND_KEYS:
                self.trend[k].append(np.asarray(pt.values[k], float))
            if self.edges is None and len(self.trend_t) >= int(self.spectra_cfg.get("auto_range_intervals", 3)):
                self._fix_auto_range()
                self.spec_version += 1
            self.version += 1
            self.trend_version += 1

    def add_events(self, t: np.ndarray, ch: np.ndarray, ph: np.ndarray, cat: np.ndarray,
                   saturated: np.ndarray | None = None):
        if t.size == 0:
            return
        if saturated is not None and saturated.any():
            ph = np.where(saturated, np.inf, ph)  # a clipped waveform's height is meaningless, so count it as overflow
        with self.lock:
            if self.t_origin is None:
                self.t_origin = float(t.min())
            if self.edges is None:
                self._pending.append((t, ch, ph, cat))
                return
            self._bin(t, ch, ph, cat)
            self.version += 1
            self.spec_version += 1

    def add_waves(self, waves: dict):
        """Keeps the newest snapshot (processor.WaveSnapshot) for each category."""
        if not waves:
            return
        with self.lock:
            self.last_wave.update(waves)
            self.wave_version += 1

    def _fix_auto_range(self):
        if not self._pending:
            return
        t, ch, ph, cat = (np.concatenate(x) for x in zip(*self._pending))
        # The 99.8th percentile over all categories covers the laser comb and the recoil lines, but
        # the rare saturated implant pulses (and anything above them) go to the overflow counter
        fin = ph[np.isfinite(ph) & (ph > 0)]
        cands = [_bulk_upper_edge(fin)] if fin.size > 20 else [1.0]
        hi = _nice_ceil(1.2 * max(cands))
        self.edges = np.linspace(0.0, hi, self.n_bins + 1)
        self._pending = []
        self._bin(t, ch, ph, cat)

    def _bin(self, t, ch, ph, cat):
        lo, hi = self.edges[0], self.edges[-1]
        width = (hi - lo) / self.n_bins
        ch = ch.astype(np.int64)
        cat = cat.astype(np.int64)
        with np.errstate(invalid="ignore"):
            b = np.floor((ph - lo) / width)
        inr = np.isfinite(b) & (b >= 0) & (b < self.n_bins)
        over = ~inr & np.isfinite(ph) & (ph >= hi) | ~np.isfinite(ph)
        np.add.at(self.overflow, (ch[over], cat[over]), 1)
        flat_all = (ch * N_CAT + cat) * self.n_bins
        bs = float(self.spectra_cfg.get("bucket_seconds", 60.0))
        bucket_ids = np.floor((t - self.t_origin) / bs).astype(np.int64)
        size = self.nch * N_CAT * self.n_bins
        for bid in np.unique(bucket_ids[inr | over]):
            if bid not in self.buckets:
                self.buckets[bid] = np.zeros((self.nch, N_CAT, self.n_bins), np.int32)
                self.bucket_overflow[bid] = np.zeros((self.nch, N_CAT), np.int64)
            sel = inr & (bucket_ids == bid)
            if sel.any():
                counts = np.bincount(flat_all[sel] + b[sel].astype(np.int64), minlength=size)
                arr = counts.reshape(self.nch, N_CAT, self.n_bins)
                self.cumulative += arr
                self.buckets[bid] += arr.astype(np.int32)
            osel = over & (bucket_ids == bid)
            if osel.any():
                np.add.at(self.bucket_overflow[bid], (ch[osel], cat[osel]), 1)
        maxb = int(self.spectra_cfg.get("max_buckets", 120))
        while len(self.buckets) > maxb:
            self.buckets.popitem(last=False)
            self.bucket_overflow.popitem(last=False)

    # ------------------------------------------------------------------ readers (GUI thread)
    def trend_snapshot(self) -> dict:
        with self.lock:
            if not self.trend_t:
                return {"t": np.zeros(0), "beam_frac": np.zeros(0), **{k: np.zeros((0, self.nch)) for k in TREND_KEYS}}
            out = {"t": np.asarray(self.trend_t) - self.t_origin, "beam_frac": np.asarray(self.trend_beam_frac)}
            for k in TREND_KEYS:
                out[k] = np.vstack(self.trend[k])
            return out

    def latest(self, key: str, lookback: int = 0) -> np.ndarray:
        """Returns the latest value for each channel. With ``lookback`` > 0, a channel whose latest value is NaN
        (e.g. the beam rate during beam-off) takes its most recent finite value within that many points."""
        with self.lock:
            if not self.trend[key]:
                return np.full(self.nch, np.nan)
            out = self.trend[key][-1].copy()
            for row in reversed(self.trend[key][-1 - lookback:-1]):
                miss = ~np.isfinite(out)
                if not miss.any():
                    break
                out[miss] = row[miss]
            return out

    def spectrum(self, channels: list[int], last_seconds: float | None) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, float]:
        """Returns (bin edges, counts (N_CAT, n_bins), overflow (N_CAT,), seconds covered).

        The counts and overflow cover the same time span, either since the start or over the last N seconds."""
        with self.lock:
            if self.edges is None:
                return None, np.zeros((N_CAT, self.n_bins)), np.zeros(N_CAT), 0.0
            chs = np.asarray(channels, dtype=int)
            if last_seconds is None or not self.buckets:
                h = self.cumulative[chs].sum(axis=0)
                ov = self.overflow[chs].sum(axis=0)
                covered = (self.trend_t[-1] - self.t_origin) if self.trend_t else 0.0
            else:
                bs = float(self.spectra_cfg.get("bucket_seconds", 60.0))
                newest = max(self.buckets)
                n_b = max(1, int(np.ceil(last_seconds / bs)))
                ids = [b for b in self.buckets if b > newest - n_b]
                h = np.zeros((N_CAT, self.n_bins), np.int64)
                ov = np.zeros(N_CAT, np.int64)
                for b in ids:
                    h += self.buckets[b][chs].sum(axis=0)
                    ov += self.bucket_overflow[b][chs].sum(axis=0)
                covered = len(ids) * bs
            return self.edges.copy(), h, ov, covered

    def latest_wave(self, category: int):
        """Returns the newest WaveSnapshot in a category, or None. Snapshots are never modified once created."""
        with self.lock:
            return self.last_wave.get(category)

    def status_snapshot(self) -> dict:
        with self.lock:
            s = dict(self.status)
            s["messages"] = list(self.status.get("messages", []))
            s["n_points"] = len(self.trend_t)
            return s
