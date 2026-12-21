"""The background thread, which goes watch → read → process → store."""
from __future__ import annotations

import threading
import time
import traceback

import numpy as np

from ..acquisition.run_watcher import RunWatcher
from ..config import SampleParams
from ..state.store import MonitorStore
from . import dsp
from .optimum_filter import load_products
from .processor import BlockProcessor, IntervalAccumulator


class MonitorEngine(threading.Thread):
    def __init__(self, cfg: dict, store: MonitorStore):
        super().__init__(daemon=True, name="saler-monitor-engine")
        self.cfg = cfg
        self.store = store
        self.proc_cfg = cfg["processing"]
        self.watcher = RunWatcher(cfg)
        self._stop = threading.Event()
        self._reset_requested = threading.Event()
        self.processor: BlockProcessor | None = None
        self.acc: IntervalAccumulator | None = None
        self._fs = None
        self._vpc = None
        self._voff = None
        self._unsupported_fs = None  # a sample rate the configured filters can't run at (so that set is skipped)
        self.of_text = None          # what the optimum filter is doing, for the status line (None = trapezoid)
        self._last_set = None

    def stop(self):
        self._stop.set()

    def request_reset(self):
        self._reset_requested.set()

    def _build(self):
        fs, vpc, voff = self.watcher.fs, self.watcher.volts_per_count.copy(), self.watcher.volts_offset.copy()
        params = SampleParams.from_config(self.proc_cfg, fs)
        nch = self.watcher.n_channels
        old_tau = self.processor.tau if self.processor is not None and self._fs == fs else None
        of = None
        self.of_text = None
        if self.proc_cfg.get("pulse_height", "trapezoid") == "optimum_filter":
            of = load_products(self.cfg, fs, nch)
            for m in of.messages:
                self.store.log(m)
            self.of_text = "optimum filter: " + of.summary()
            self.store.log("Pulse heights from the " + self.of_text)
        self.processor = BlockProcessor(params, nch, vpc, voff, of=of)
        if old_tau is not None:
            self.processor.tau[:] = old_tau
        self.acc = IntervalAccumulator(nch, float(self.proc_cfg["trend_interval_seconds"]), params, self.processor,
                                       int(self.proc_cfg.get("min_laser_events_for_fit", 200)))
        self._fs, self._vpc, self._voff = fs, vpc, voff
        own = vpc[self.watcher.vpc_from_file] if self.watcher.vpc_from_file.any() else vpc
        lo, hi = np.min(own), np.max(own)
        vpc_txt = f"{np.median(own) * 1e6:.4g} µV/count" + (f" (range {lo * 1e6:.5g}–{hi * 1e6:.5g})" if hi > lo else "")
        self.store.log(f"Processing at fs = {fs / 1e6:.4g} MHz, {vpc_txt}, "
                       f"trigger L/G = {params.trig_L}/{params.trig_G}, energy L/G = {params.en_L}/{params.en_G} samples")

    def _of_status(self) -> dict:
        if self.of_text is None or self.processor is None:
            return {"pulse_height": "trapezoid"}
        n = self.processor.of_counts
        n_of = int(n[dsp.OF_OK] + n[dsp.OF_PILEUP] + n[dsp.OF_EDGE])
        return {"pulse_height": self.of_text,
                "of_fallback": float(n[dsp.OF_PILEUP] + n[dsp.OF_EDGE]) / n_of if n_of else None}

    def run(self):
        poll = float(self.proc_cfg.get("poll_seconds", 0.2))
        block_s = float(self.proc_cfg["block_seconds"])
        max_backlog_s = float(self.proc_cfg["max_backlog_seconds"])
        processed_s = 0.0
        skipped_s = 0.0
        busy = 0.0
        t_wall0 = time.time()
        t_checked = 0.0   # when we last counted the closed sets waiting behind the current one
        waiting = 0
        while not self._stop.is_set():
            try:
                if self._reset_requested.is_set():
                    self._reset_requested.clear()
                    self.store.reset()
                    if self.processor is not None:
                        self.processor.reset()
                        self._build()
                    processed_s = skipped_s = busy = 0.0
                    t_wall0 = time.time()
                    self.store.log("Statistics reset")
                for m in self.watcher.messages:
                    self.store.log(m)
                self.watcher.messages.clear()

                fs = self.watcher.fs
                # The block is read behind room for the processor's carry and into a reused array. We're done
                # with each block before we ask for the next, so that's safe here.
                head = self.processor.carry if self.processor is not None else 0
                blk = self.watcher.next_block(int(block_s * fs), head=head, reuse=True)
                if blk is None:
                    n_pend, wait_s = self.watcher.pending()
                    if self.watcher.current is None:
                        state = "waiting for closed files" if n_pend else "waiting for data"
                    else:
                        state = "live (idle)"
                    self.store.set_status(state=state,
                                          set_id=self.watcher.current.prefix if self.watcher.current else None,
                                          practice=self.watcher.practice, pending_sets=n_pend, pending_wait_s=wait_s,
                                          quiet_s=self.watcher.quiet_s)
                    time.sleep(poll)
                    continue
                if blk.set_id != self._last_set:
                    # A trend point shouldn't straddle two separate runs (there can be minutes between
                    # them). However, a file rollover within one continuous acquisition shouldn't split it.
                    acc = self.acc
                    if acc is not None and acc.t0 is not None and \
                            abs(blk.start_time - (acc.t0 + acc.dur)) > max(1.0, 0.1 * acc.interval):
                        pt = acc.flush()
                        if pt is not None:
                            self.store.add_trend_point(pt)
                    self._last_set = blk.set_id
                if blk.fs == self._unsupported_fs:
                    skipped_s += blk.n / blk.fs
                    continue
                if self.processor is None or blk.fs != self._fs or \
                        not np.array_equal(self.watcher.volts_per_count, self._vpc) or \
                        not np.array_equal(self.watcher.volts_offset, self._voff):
                    try:
                        SampleParams.from_config(self.proc_cfg, blk.fs)
                    except ValueError as exc:
                        self._unsupported_fs = blk.fs
                        self.store.log(f"Cannot process {blk.set_id} at fs = {blk.fs / 1e3:g} kHz ({exc}); "
                                       f"skipping it")
                        skipped_s += blk.n / blk.fs
                        continue
                    self._unsupported_fs = None
                    self._build()
                t_a = time.perf_counter()
                res = self.processor.process(blk)
                pt = self.acc.add(res)
                self.store.add_events(res.ev_time, res.ev_channel, res.ev_ph_V, res.ev_category, res.ev_saturated)
                self.store.add_waves(res.last_waves)
                if pt is not None:
                    self.store.add_trend_point(pt)
                busy += time.perf_counter() - t_a
                processed_s += blk.n / blk.fs

                backlog = self.watcher.backlog_samples() / fs
                if self.watcher.closed_only:
                    # A closed file arrives all at once (minutes of data), so its own backlog says nothing about
                    # keeping up. We only skip once two whole closed sets are already waiting behind this one,
                    # and then we drop the rest of this set rather than part of every file.
                    if time.time() - t_checked > 2.0:
                        waiting, t_checked = self.watcher.waiting_sets(), time.time()
                    if waiting >= 2:
                        name = self.watcher.current.prefix
                        n = self.watcher.skip_rest_of_set()
                        skipped_s += n / fs
                        waiting, t_checked = 0, 0.0
                        self.store.log(f"Fell behind by more than two closed file sets; skipped the last "
                                       f"{n / fs:.1f} s of {name} to catch up")
                elif backlog > max_backlog_s:
                    n = self.watcher.skip_to_latest(keep_samples=int(block_s * fs))
                    skipped_s += n / fs
                    self.store.log(f"Fell behind by {backlog:.1f} s of DAQ time; skipped {n / fs:.1f} s to stay live")
                cs = self.watcher.current
                self.store.set_status(
                    state="live", set_id=cs.prefix if cs else None, practice=self.watcher.practice,
                    daq_time=blk.start_time + blk.n / blk.fs, backlog_s=backlog,
                    processed_s=processed_s, skipped_s=skipped_s,
                    load=busy / max(time.time() - t_wall0, 1e-9),
                    tau_us=(self.processor.tau / fs * 1e6).tolist(), fs=fs, has_data=blk.active.tolist(),
                    pending_wait_s=None, **self._of_status())
            except Exception as exc:  # keep the monitor alive and report the problem
                self.store.log(f"ERROR: {exc!r}")
                self.store.set_status(state="error", last_error=traceback.format_exc(limit=4))
                time.sleep(1.0)
