"""Reduces SALER DAQ files (TDMS) to the data the online monitor displays, offline.

    python reduce_run.py --data-dir D:/SALER/data/run42 --out run42_reduced.npz
    python reduce_run.py --data-dir ... --config config/pxie4311.toml --pulse-height optimum_filter

This runs the same steps as the monitor's processing thread (saler_monitor/processing/engine.py),
but it goes through every closed file set in the folder once, oldest first, and then stops.
Everything the GUI draws ends up in one .npz file (see README.md for what's in it).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from saler_monitor.acquisition.run_watcher import RunWatcher
from saler_monitor.config import SampleParams, load_config
from saler_monitor.processing import dsp
from saler_monitor.processing.optimum_filter import load_products
from saler_monitor.processing.processor import CATEGORY_NAMES, BlockProcessor, IntervalAccumulator
from saler_monitor.state.store import MonitorStore


def reduce_run(cfg: dict, verbose: bool = True) -> dict:
    pc = cfg["processing"]
    watcher = RunWatcher(cfg)
    store = MonitorStore(int(cfg["daq"]["n_channels"]), cfg["spectra"])
    block_s = float(pc["block_seconds"])
    proc = acc = None
    key = None            # (fs, volts per count, offset) the processor was built for
    last_set = None
    events = {k: [] for k in ("t", "channel", "ph_V", "category", "saturated", "of_flag")}
    processed_s = 0.0
    idle = 0
    t0 = time.perf_counter()

    def log(msg):
        store.log(msg)
        if verbose:
            print(msg, flush=True)

    while True:
        for m in watcher.messages:
            log(m)
        watcher.messages.clear()
        # The block is read behind room for the processor's carry and into a reused array. We're done with
        # each block before we ask for the next, so that's safe here.
        blk = watcher.next_block(int(block_s * watcher.fs), head=proc.carry if proc is not None else 0,
                                 reuse=True)
        if blk is None:
            # Nothing to read right now. Offline that means we're done, unless a set is still waiting
            # out file_quiet_minutes (then the DAQ may still be writing it, so we wait too).
            n_pend, wait_s = watcher.pending()
            if n_pend == 0 and (idle := idle + 1) > 3:
                break
            time.sleep(0.05 if n_pend == 0 else max(0.5, min(wait_s or 1.0, 10.0)))
            continue
        idle = 0
        if blk.set_id != last_set:
            # A trend point shouldn't straddle two separate runs, but a file rollover within one
            # continuous acquisition shouldn't split one either (same rule as the monitor)
            if acc is not None and acc.t0 is not None and \
                    abs(blk.start_time - (acc.t0 + acc.dur)) > max(1.0, 0.1 * acc.interval):
                pt = acc.flush()
                if pt is not None:
                    store.add_trend_point(pt)
            last_set = blk.set_id
            log(f"Reading {blk.set_id}")
        new_key = (blk.fs, watcher.volts_per_count.tobytes(), watcher.volts_offset.tobytes())
        if proc is None or new_key != key:
            try:
                params = SampleParams.from_config(pc, blk.fs)
            except ValueError as exc:
                log(f"Cannot process {blk.set_id} at fs = {blk.fs / 1e3:g} kHz ({exc}), so skipping this block")
                continue
            of = None
            if pc.get("pulse_height", "trapezoid") == "optimum_filter":
                of = load_products(cfg, blk.fs, watcher.n_channels)
                for m in of.messages:
                    log(m)
                log("Pulse heights from the optimum filter: " + of.summary())
            old_tau = proc.tau.copy() if proc is not None and key[0] == blk.fs else None
            if acc is not None:
                pt = acc.flush()
                if pt is not None:
                    store.add_trend_point(pt)
            proc = BlockProcessor(params, watcher.n_channels, watcher.volts_per_count.copy(),
                                  watcher.volts_offset.copy(), of=of)
            if old_tau is not None:
                proc.tau[:] = old_tau
            acc = IntervalAccumulator(watcher.n_channels, float(pc["trend_interval_seconds"]), params, proc,
                                      int(pc.get("min_laser_events_for_fit", 200)))
            key = new_key
            log(f"Processing at fs = {blk.fs / 1e6:.4g} MHz, trigger L/G = {params.trig_L}/{params.trig_G}, "
                f"energy L/G = {params.en_L}/{params.en_G} samples")
        res = proc.process(blk)
        pt = acc.add(res)
        store.add_events(res.ev_time, res.ev_channel, res.ev_ph_V, res.ev_category, res.ev_saturated)
        if pt is not None:
            store.add_trend_point(pt)
        events["t"].append(res.ev_time)
        events["channel"].append(res.ev_channel)
        events["ph_V"].append(res.ev_ph_V)
        events["category"].append(res.ev_category)
        events["saturated"].append(res.ev_saturated)
        events["of_flag"].append(res.ev_of_flag if res.ev_of_flag is not None
                                 else np.full(res.ev_time.size, dsp.OF_NONE, np.int8))
        processed_s += blk.n / blk.fs
        if verbose and int(processed_s / 10) != int((processed_s - blk.n / blk.fs) / 10):
            print(f"  {processed_s:.0f} s of DAQ time done ({time.perf_counter() - t0:.0f} s wall)", flush=True)

    if acc is not None:
        pt = acc.flush()
        if pt is not None:
            store.add_trend_point(pt)
    with store.lock:
        store._fix_auto_range()  # a short run may never have fixed the spectrum binning
    log(f"Done: {processed_s:.1f} s of DAQ time in {time.perf_counter() - t0:.1f} s")

    out = {"events_" + k: (np.concatenate(v) if v else np.zeros(0)) for k, v in events.items()}
    for k, v in store.trend_snapshot().items():
        out["trend_" + k] = v
    out["trend_t0_epoch"] = np.float64(store.t_origin if store.t_origin is not None else np.nan)
    if store.edges is not None:
        out["spectrum_edges_V"] = store.edges
        out["spectrum_counts"] = store.cumulative          # (channel, category, bin)
        out["spectrum_overflow"] = store.overflow          # (channel, category)
    out["category_names"] = np.array(CATEGORY_NAMES)
    if proc is not None:
        out["tau_us"] = proc.tau / proc.p.fs * 1e6
        out["fs_Hz"] = np.float64(proc.p.fs)
        out["volts_per_count"] = proc.vpc
        if proc.of is not None:
            out["of_counts"] = proc.of_counts            # events per dsp.OF_* flag
            out["of_ratio"] = proc.of_ratio              # OF / trapezoid per channel (pile-up fallback)
    out["messages"] = np.array(store.status_snapshot().get("messages", []))
    out["config_json"] = np.array(json.dumps(cfg, default=str))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", required=True, help="folder with the DAQ's TDMS files")
    ap.add_argument("--out", required=True, help="output .npz file")
    ap.add_argument("--config", action="append", default=[],
                    help="TOML file(s) layered over config/default.toml (repeatable)")
    ap.add_argument("--pulse-height", choices=["trapezoid", "optimum_filter"])
    ap.add_argument("--trend-interval", type=float, help="seconds of DAQ time per trend point")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    over = {"daq": {"data_dir": a.data_dir},
            "processing": {"start_from": "beginning", "max_backlog_seconds": 1e12}}
    if a.pulse_height:
        over["processing"]["pulse_height"] = a.pulse_height
    if a.trend_interval:
        over["processing"]["trend_interval_seconds"] = a.trend_interval
    cfg = load_config(*a.config, overrides=over)
    out = reduce_run(cfg, verbose=not a.quiet)
    np.savez_compressed(a.out, **out)
    print(f"Wrote {a.out}: {out['events_t'].size} events, {out['trend_t'].size} trend points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
