"""Turns the aligned raw blocks into per-channel metrics and classified events."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numba
import numpy as np

from ..config import SampleParams
from . import dsp
from .laser import largest_peak_fwhm
from .optimum_filter import OFKernels, of_heights

LASER, BEAM_ON, BEAM_OFF, HIGH_MULT = 0, 1, 2, 3
CATEGORY_NAMES = ["Laser", "Beam on", "Beam off (physics)", "High multiplicity"]


@dataclass
class Block:
    """An aligned chunk of raw data from one file set."""
    signals: np.ndarray            # (n_channels, n) raw ADC codes (int16 or int32). Rows no file fills are undefined
    laser: np.ndarray | None       # (n,) TTL or None
    beam: np.ndarray | None        # (n,) TTL or None
    start_index: int               # index of the first sample within its file set
    t0: float                      # time of the file set's sample 0 (epoch seconds)
    fs: float
    set_id: str
    active: np.ndarray             # (n_channels,) bool, True if the channel exists in the data
    saturation: tuple = (-32768.0, 32767.0)  # a sample at or beyond these raw codes counts as saturated
    # The array signals was read into, if it has spare columns in front (signals is then its last n columns).
    # The processor writes its carry into those columns.
    buffer: np.ndarray | None = None

    @property
    def n(self) -> int:
        return self.signals.shape[1]

    @property
    def start_time(self) -> float:
        return self.t0 + self.start_index / self.fs


@dataclass
class WaveSnapshot:
    """Holds all the channels around the onset of one tagged event, for the WVFMs tab."""
    category: int                  # LASER, BEAM_ON or BEAM_OFF
    t_epoch: float                 # onset time (epoch seconds)
    trigger_ch: int
    ph_V: float
    saturated: bool
    fs: float
    pre: int                       # samples before the onset (the onset is sample ``pre``)
    wave: np.ndarray               # (nch, pre+post) float32 volts, with each channel's pre-trigger mean removed
    active: np.ndarray             # (nch,) bool


WAVE_CATEGORIES = (LASER, BEAM_ON, BEAM_OFF)  # we don't snapshot high multiplicity


@dataclass
class BlockResult:
    t_start: float                 # epoch seconds
    duration: float                # seconds of new data
    beam_on_seconds: float
    threshold_V: np.ndarray
    baseline_V: np.ndarray
    baseline_std_V: np.ndarray
    ev_time: np.ndarray            # epoch seconds
    ev_channel: np.ndarray
    ev_ph_V: np.ndarray
    ev_category: np.ndarray
    ev_saturated: np.ndarray
    laser_wave_sum: np.ndarray     # (nch, pre+post)
    laser_wave_n: np.ndarray       # (nch,)
    active: np.ndarray | None = None  # (nch,) bool, True if the channel carried data in this block
    last_waves: dict = field(default_factory=dict)  # category -> WaveSnapshot of its last event in this block
    ev_of_flag: np.ndarray | None = None  # per event: dsp.OF_OK/OF_PILEUP/OF_EDGE/OF_NONE (None in trapezoid mode)
    ev_beam_on: np.ndarray | None = None  # per event: the beam TTL was on at its onset (laser events included)


class BlockProcessor:
    LASER_WAVES_PER_BLOCK = 24

    RATIO_WEIGHT = 0.1  # how fast the OF/trapezoid scale for piled-up events follows each block's median

    def __init__(self, params: SampleParams, n_channels: int, volts_per_count, volts_offset=0.0,
                 of: OFKernels | None = None):
        self.p = params
        self.nch = n_channels
        self.vpc = np.broadcast_to(np.asarray(volts_per_count, dtype=np.float64), (n_channels,)).copy()
        self.voff = np.broadcast_to(np.asarray(volts_offset, dtype=np.float64), (n_channels,)).copy()
        self.tau = np.full(n_channels, params.default_tau)
        # With the optimum filter, a trigger needs room for the (longer) OF window and its onset search
        self.of = of if of is not None and (of.chan_prod >= 0).any() else None
        if self.of is not None:
            self.acc_pre = max(params.pre, 2 * self.of.max_pre + self.of.lag_reach)
            self.acc_post = max(params.post, self.of.max_post + self.of.lag_reach)
        else:
            self.acc_pre, self.acc_post = params.pre, params.post
        self.carry = self.acc_pre + self.acc_post + 2 * params.trig_L + params.trig_G
        self.of_ratio = np.full(n_channels, np.nan)  # OF amplitude / trapezoid height, from clean events
        self.of_counts = np.zeros(4, dtype=np.int64)  # events per dsp.OF_* flag since we started
        self._scratch = None  # the DSP kernel's work arrays, kept between blocks (see _dsp_scratch)
        self.reset()

    def reset(self):
        self._carry = None
        self._carry_laser = None
        self._carry_beam = None
        self._set_id = None
        self._next_index = None
        self._processed_until = None
        self._last_onset_abs = np.full(self.nch, -10**12, dtype=np.int64)

    def _dsp_scratch(self, n_buf: int) -> tuple:
        """The work arrays for dsp.process_block, one row per numba thread. We only make new ones if the buffer
        got longer or there are more threads."""
        n_threads = int(numba.config.NUMBA_NUM_THREADS)
        s = self._scratch
        if s is None or s[0].shape[0] < n_threads or s[0].shape[1] < n_buf:
            s = self._scratch = dsp.process_channel_scratch(n_buf, self.p.pre, self.p.post, n_threads)
        return s

    def _join_carry(self, blk: Block) -> np.ndarray:
        """Returns the carry followed by the block's new samples, as one array.

        If the block was read with room for the carry in front (Block.buffer), we copy the carry there, which
        is a few hundred samples per channel. Otherwise we have to copy the carry and the whole block into a
        new array, which took about 5 ms for 64 channels."""
        carry, sig, full = self._carry, blk.signals, blk.buffer
        head = carry.shape[1]
        if (full is not None and full.dtype == carry.dtype and full.flags.c_contiguous
                and full.shape == (carry.shape[0], head + sig.shape[1])):
            tail = full[:, head:]
            # signals has to be exactly the part of the buffer behind the head (same memory, same layout)
            if (tail.dtype == sig.dtype and tail.strides == sig.strides
                    and tail.__array_interface__["data"][0] == sig.__array_interface__["data"][0]):
                full[:, :head] = carry
                return full
        return np.concatenate([carry, sig], axis=1)

    def process(self, blk: Block) -> BlockResult:
        p = self.p
        if blk.set_id != self._set_id or blk.start_index != self._next_index:
            self.reset()
            self._set_id = blk.set_id
        nch = self.nch
        sig = blk.signals
        n_new = blk.n
        laser = blk.laser if blk.laser is not None else np.zeros(n_new, np.int8)
        beam = blk.beam
        if self._carry is not None:
            buf = self._join_carry(blk)
            lbuf = np.concatenate([self._carry_laser, laser])
            bbuf = np.concatenate([self._carry_beam, beam]) if beam is not None and self._carry_beam is not None \
                else beam
        else:
            buf, lbuf, bbuf = sig, laser, beam
        carry_len = buf.shape[1] - n_new
        if bbuf is not None and bbuf.shape[0] != buf.shape[1]:
            bbuf = np.concatenate([np.zeros(buf.shape[1] - bbuf.shape[0], bbuf.dtype), bbuf])
        buf_abs0 = blk.start_index - carry_len
        n_buf = buf.shape[1]
        if self._processed_until is None:
            accept_lo = self.acc_pre
        else:
            accept_lo = max(self._processed_until - buf_abs0, self.acc_pre)
        accept_hi = n_buf - self.acc_post
        last_onset = self._last_onset_abs - buf_abs0
        max_trig = max(int(n_buf / max(p.dead, 1)) + 16, 16)

        buf = np.ascontiguousarray(buf)
        (n_trig, onsets, heights, sat, thr, _noise, bmean, bstd, _bfrac, _new_last, n_all, all_onsets) = \
            dsp.process_block(
                buf, accept_lo, max(accept_hi, accept_lo), carry_len, last_onset,
                blk.active, p.trig_L, p.trig_G, p.trig_sigma, p.noise_iters, p.dead, p.en_L, p.en_G,
                p.pre, p.post, self.tau, max_trig, float(blk.saturation[0]), float(blk.saturation[1]),
                self._dsp_scratch(n_buf))

        # Flatten the events
        chans = np.repeat(np.arange(nch), n_trig)
        mask = np.arange(max_trig)[None, :] < n_trig[:, None]
        ev_on = onsets[mask]
        ev_sat = sat[mask]
        ev_of_flag = None
        if self.of is None:
            ev_ph = heights[mask] * self.vpc[chans]
        else:
            o = self.of
            amps, flags = of_heights(o, buf, n_trig, onsets, n_all, all_onsets)
            ev_ph_counts = self._of_heights(chans, heights[mask], amps[mask], flags[mask], ev_sat)
            ev_ph = ev_ph_counts * self.vpc[chans]
            ev_of_flag = flags[mask]

        edges = dsp.rising_edges(lbuf)
        is_laser = dsp.nearest_distance(ev_on, edges) < p.laser_window
        if bbuf is not None:
            beam_on = bbuf[np.clip(ev_on, 0, n_buf - 1)] > 0
            beam_on_seconds = float(np.count_nonzero(bbuf[carry_len:] > 0)) / blk.fs
        else:
            beam_on = np.zeros(ev_on.shape, bool)
            beam_on_seconds = 0.0
        cat = np.where(is_laser, LASER, np.where(beam_on, BEAM_ON, BEAM_OFF)).astype(np.int8)
        nl = ~is_laser
        if np.count_nonzero(nl) > 1:
            order = np.argsort(ev_on[nl], kind="stable")
            t_nl = ev_on[nl][order]
            c_nl = chans[nl][order]
            mult = np.empty(t_nl.shape[0], np.int64)
            mult[order] = dsp.multiplicity(t_nl, c_nl, p.mult_window, nch)
            idx = np.nonzero(nl)[0]
            cat[idx[mult >= p.mult_threshold]] = HIGH_MULT

        # Keep a subset of the clean (unsaturated) laser waveforms, which we use to measure the decay time
        wsum = np.zeros((nch, p.pre + p.post))
        wn = np.zeros(nch, dtype=np.int64)
        lz = np.nonzero(is_laser & ~ev_sat)[0]
        if lz.size:
            for c in np.unique(chans[lz]):
                sel = lz[chans[lz] == c][: self.LASER_WAVES_PER_BLOCK]
                idx = ev_on[sel][:, None] + np.arange(-p.pre, p.post)[None, :]
                wsum[c] = buf[c][idx].astype(np.float64).sum(axis=0)
                wn[c] = sel.size

        # Grab the last event of each category in this block, on all channels, for the WVFMs tab.
        # Accepted onsets lie in [pre, n_buf - post), so the window always fits inside buf.
        t_ev = blk.t0 + (ev_on + buf_abs0) / blk.fs
        last_waves = {}
        nb = max(p.pre - max(p.pre // 8, 1), 1)  # baseline = pre-trigger samples clear of the rising edge
        for k in WAVE_CATEGORIES:
            idx = np.nonzero(cat == k)[0]
            if idx.size == 0:
                continue
            i = idx[np.argmax(ev_on[idx])]
            on = int(ev_on[i])
            seg = buf[:, on - p.pre:on + p.post].astype(np.float64)
            seg[~blk.active] = 0.0  # these rows may be uninitialised, and they aren't plotted anyway
            seg -= seg[:, :nb].mean(axis=1, keepdims=True)
            last_waves[k] = WaveSnapshot(
                category=k, t_epoch=float(t_ev[i]), trigger_ch=int(chans[i]), ph_V=float(ev_ph[i]),
                saturated=bool(ev_sat[i]), fs=float(blk.fs), pre=p.pre,
                wave=(seg * self.vpc[:, None]).astype(np.float32), active=blk.active.copy())

        # Bookkeeping for the next block
        keep = min(self.carry, n_buf)
        # We copy the tail (so the block itself can be freed) and zero this block's part of it for the inactive
        # rows, since those may be uninitialised. If such a row shows up later in the set, it starts from zeros.
        carry = buf[:, n_buf - keep:].copy()
        if not blk.active.all():
            carry[~blk.active, max(keep - n_new, 0):] = 0
        self._carry = carry
        self._carry_laser = lbuf[n_buf - keep:]
        self._carry_beam = bbuf[n_buf - keep:] if bbuf is not None else None
        self._processed_until = buf_abs0 + max(accept_hi, accept_lo)
        # The dead time carried into the next block starts at the last trigger before this block's acceptance
        # edge, so a pulse right at the edge isn't lost
        hi = max(accept_hi, accept_lo)
        k = np.arange(all_onsets.shape[1])[None, :]
        before = (k < n_all[:, None]) & (all_onsets < hi)
        has = before.any(axis=1)
        last_before = np.where(has, np.max(np.where(before, all_onsets, np.iinfo(np.int64).min), axis=1), last_onset)
        self._last_onset_abs = np.where(blk.active, last_before + buf_abs0, self._last_onset_abs)
        self._next_index = blk.start_index + n_new

        trig_V = thr / p.trig_L * self.vpc  # the pulse amplitude that sits right at threshold
        return BlockResult(
            t_start=blk.start_time, duration=n_new / blk.fs, beam_on_seconds=beam_on_seconds,
            threshold_V=trig_V, baseline_V=bmean * self.vpc + self.voff, baseline_std_V=bstd * self.vpc,
            ev_time=t_ev, ev_channel=chans.astype(np.int16), ev_ph_V=ev_ph, ev_category=cat,
            ev_saturated=ev_sat, laser_wave_sum=wsum, laser_wave_n=wn, active=blk.active.copy(),
            last_waves=last_waves, ev_of_flag=ev_of_flag, ev_beam_on=beam_on)

    def _of_heights(self, chans, trap, amp, flag, saturated) -> np.ndarray:
        """Pulse heights (raw counts) in optimum-filter mode.

        Clean events get the OF amplitude. Piled-up events get the trapezoid height times the channel's OF/trapezoid ratio, so that they land on
        the same scale.
        """
        ok = flag == dsp.OF_OK
        clean = ok & ~saturated & (trap > 0) & np.isfinite(amp)
        if clean.any():
            c_cl = chans[clean]
            r = amp[clean] / trap[clean]
            order = np.argsort(c_cl, kind="stable")
            c_cl, r = c_cl[order], r[order]
            bounds = np.searchsorted(c_cl, np.arange(self.nch + 1))
            for c in np.unique(c_cl):
                med = float(np.median(r[bounds[c]:bounds[c + 1]]))
                old = self.of_ratio[c]
                self.of_ratio[c] = med if not np.isfinite(old) else old + self.RATIO_WEIGHT * (med - old)
        out = np.where(ok, amp, trap)
        fb = (flag == dsp.OF_PILEUP) | (flag == dsp.OF_EDGE)
        ratio = self.of_ratio[chans]
        out = np.where(fb & np.isfinite(ratio), trap * ratio, out)
        out = np.where(fb & ~np.isfinite(ratio) & np.isfinite(amp), amp, out)
        self.of_counts += np.bincount(flag.astype(np.int64), minlength=4)[:4]
        return out


TREND_KEYS = ["fwhm_V", "trigger_V", "baseline_V", "baseline_std_V",
              "rate_laser_Hz", "rate_beam_Hz", "rate_physics_Hz", "rate_highmult_Hz", "decay_us"]


@dataclass
class TrendPoint:
    t_mid: float                      # epoch seconds
    duration: float
    beam_on_fraction: float
    values: dict = field(default_factory=dict)  # key -> (nch,) array


class IntervalAccumulator:
    """Collects the block results and emits one TrendPoint per trend interval (in DAQ time)."""

    def __init__(self, n_channels: int, interval_s: float, params: SampleParams, processor: BlockProcessor,
                 min_laser: int = 200):
        self.nch = n_channels
        self.interval = interval_s
        self.p = params
        self.proc = processor
        self.min_laser = min_laser
        self._reset()

    def _reset(self):
        self.t0 = None
        self.dur = 0.0
        self.beam_s = 0.0
        self.blocks_metrics = []
        self.counts = np.zeros((self.nch, 4), dtype=np.int64)
        self.laser_ph = [[] for _ in range(self.nch)]
        self.wsum = None
        self.wn = np.zeros(self.nch, dtype=np.int64)
        self.active = np.zeros(self.nch, dtype=bool)

    def add(self, r: BlockResult) -> TrendPoint | None:
        if self.t0 is None:
            self.t0 = r.t_start
        self.dur += r.duration
        self.beam_s += r.beam_on_seconds
        self.blocks_metrics.append((r.threshold_V, r.baseline_V, r.baseline_std_V))
        self.active |= r.active if r.active is not None else True
        np.add.at(self.counts, (r.ev_channel.astype(np.int64), r.ev_category.astype(np.int64)), 1)
        # The FWHM only uses laser pulses taken with the beam off, since with the beam on some ride on implant
        # tails. A trend interval that's all beam-on has no FWHM.
        lz = (r.ev_category == LASER) & ~r.ev_saturated
        if r.ev_beam_on is not None:
            lz &= ~r.ev_beam_on
        if lz.any():
            ch = r.ev_channel[lz]
            ph = r.ev_ph_V[lz]
            order = np.argsort(ch, kind="stable")
            ch, ph = ch[order], ph[order]
            bounds = np.searchsorted(ch, np.arange(self.nch + 1))
            for c in np.unique(ch):
                self.laser_ph[c].append(ph[bounds[c]:bounds[c + 1]])
        self.wsum = r.laser_wave_sum if self.wsum is None else self.wsum + r.laser_wave_sum
        self.wn += r.laser_wave_n
        if self.dur + 1e-9 >= self.interval:
            pt = self._emit()
            self._reset()
            return pt
        return None

    def flush(self) -> TrendPoint | None:
        if self.t0 is None or self.dur <= 0:
            return None
        pt = self._emit()
        self._reset()
        return pt

    def _emit(self) -> TrendPoint:
        nch = self.nch
        thr, base, bstd = (np.array(x) for x in zip(*self.blocks_metrics))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v = {"trigger_V": np.nanmean(thr, axis=0), "baseline_V": np.nanmean(base, axis=0),
                 "baseline_std_V": np.nanmean(bstd, axis=0)}
        # FWHM of the largest peak of each channel's laser spectrum (laser.largest_peak_fwhm)
        v["fwhm_V"] = np.full(nch, np.nan)
        for c in range(nch):
            if self.laser_ph[c]:
                fit = largest_peak_fwhm(np.concatenate(self.laser_ph[c]), self.min_laser)
                if fit.ok:
                    v["fwhm_V"][c] = fit.fwhm_V
        # Get the decay time from the averaged laser pulse and feed it back into the pole-zero correction
        tau_new = np.full(nch, np.nan)
        if self.wsum is not None:
            for c in range(nch):
                if self.wn[c] >= 20:
                    tau_new[c] = dsp.estimate_decay_time(self.wsum[c] / self.wn[c], self.p.pre)
        good = np.isfinite(tau_new) & (tau_new > 2) & (tau_new < 1e5)
        self.proc.tau[good] = tau_new[good]
        v["decay_us"] = self.proc.tau / self.p.fs * 1e6
        live = max(self.dur, 1e-12)
        off = max(self.dur - self.beam_s, 0.0)
        v["rate_laser_Hz"] = self.counts[:, LASER] / live
        v["rate_highmult_Hz"] = self.counts[:, HIGH_MULT] / live
        # Only report a beam-on/off rate if that state lasted >= 20% of the interval,
        # since otherwise it's dominated by shot noise
        min_s = 0.2 * self.dur
        v["rate_beam_Hz"] = self.counts[:, BEAM_ON] / self.beam_s if self.beam_s >= min_s else np.full(nch, np.nan)
        v["rate_physics_Hz"] = self.counts[:, BEAM_OFF] / off if off >= min_s else np.full(nch, np.nan)
        for k in v:  # we don't plot channels without data (an absent card or unconnected input)
            v[k] = np.where(self.active, v[k], np.nan)
        return TrendPoint(t_mid=self.t0 + self.dur / 2, duration=self.dur,
                          beam_on_fraction=self.beam_s / live, values=v)
