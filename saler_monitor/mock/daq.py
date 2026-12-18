"""A placeholder DAQ emulator that writes TDMS files into a directory at a fixed DAQ interval.

The files follow what we think the real naming (``<YYYYmmdd-HHMMSS.ffffff>_Sig_A.tdms`` and so on)
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from ..acquisition.run_watcher import DEFAULT_FILE_PATTERN, parse_rate, scan_set_infos, scan_sets
from ..acquisition.tdms_format import DaqmxDigitalWriter, TdmsStreamWriter
from ..acquisition.tdms_stream import TdmsStreamReader
from .copy_replay import TdmsByteReplayer
from .laser_ttl import LaserClock, ttl_block
from .synth import SynthConfig, SyntheticSTJArray

VOLTS_PER_COUNT = 10.0 / 32768
DIO_DEVICE = "PXI1Slot7"      # the digital-input card. TODO: Need to finalize TTL scheme
DIO_TASK = "DI Task"
LASER_LINE, BEAM_LINE = 0, 1  # the lines that carry the laser TTL and the beam gate


class FileSetWriter:
    def __init__(self, out_dir: Path, start: dt.datetime, nch: int, per_file: int, fs: float,
                 practice: bool, segment_mode: str, with_beam: bool, ttl_format: str = "int8"):
        self.prefix = start.strftime("%Y%m%d-%H%M%S.%f")
        props = {"sample_rate_hz": fs, "adc_volts_per_count": VOLTS_PER_COUNT,
                 "created_by": "saler_monitor.mock.daq"}
        if practice:
            props["practice_data"] = "true"
            props["description"] = "PRACTICE DATA - synthetic SALER STJ waveforms, not a measurement"
        self.writers = []
        for k, start_ch in enumerate(range(0, nch, per_file)):
            role = f"Sig_{chr(ord('A') + k)}"
            chans = [f"Dev{k + 1}/ai{i}" for i in range(min(per_file, nch - start_ch))]
            self.writers.append(TdmsStreamWriter(out_dir / f"{self.prefix}_{role}.tdms", "Signals", chans, "int16",
                                                 file_properties=props, segment_mode=segment_mode))
        self.dio = self.laser = self.beam = None
        if ttl_format == "pxie6535":
            # One digital-input log, with the laser on line 0 and the beam gate on line 1
            self.dio = DaqmxDigitalWriter(out_dir / f"{self.prefix}_DIO_A.tdms", DIO_TASK, DIO_DEVICE,
                                          [LASER_LINE, BEAM_LINE] if with_beam else [LASER_LINE],
                                          file_properties=props)
        elif ttl_format == "int8":
            self.laser = TdmsStreamWriter(out_dir / f"{self.prefix}_Laser_A.tdms", "Laser", ["LaserTTL"], "int8",
                                          file_properties=props, segment_mode=segment_mode)
            self.beam = TdmsStreamWriter(out_dir / f"{self.prefix}_Beam_A.tdms", "Beam", ["BeamGate"], "int8",
                                         file_properties=props, segment_mode=segment_mode) if with_beam else None
        else:
            raise ValueError(f"unknown TTL format {ttl_format!r}")
        self.per_file = per_file
        self.paths = [w.path for w in self.writers] + [w.path for w in (self.dio, self.laser, self.beam) if w]

    def close(self):
        """Closes the growing segments."""
        for w in [*self.writers, self.dio, self.laser, self.beam]:
            if w is not None and hasattr(w, "close"):
                w.close()

    def write(self, sig, laser, beam):
        for k, w in enumerate(self.writers):
            w.write(sig[k * self.per_file:(k + 1) * self.per_file])
        if self.dio is not None:
            lines = [laser] + ([beam if beam is not None else np.zeros_like(laser)] if len(self.dio.lines) > 1 else [])
            self.dio.write(np.stack(lines))
            return
        self.laser.write(laser[None, :])
        if self.beam is not None and beam is not None:
            self.beam.write(beam[None, :])


class ReplaySource:
    """Re-streams an existing run directory, set by set and in order."""

    def __init__(self, source: Path, roles: list[str], laser_role="Laser_A", beam_role="Beam_A", loop=True):
        self.sets = scan_sets(source)
        if not self.sets:
            raise SystemExit(f"No TDMS file sets found in {source}")
        self.roles, self.laser_role, self.beam_role, self.loop = roles, laser_role, beam_role, loop
        self.keys = list(self.sets)
        self.i = -1
        self._next_set()

    def _next_set(self):
        self.i += 1
        if self.i >= len(self.keys):
            if not self.loop:
                raise StopIteration
            self.i = 0
        files = self.sets[self.keys[self.i]]
        self.sig = [TdmsStreamReader(files[r], "int16", 32) for r in self.roles]
        self.las = TdmsStreamReader(files[self.laser_role], "int8", 1) if self.laser_role in files else None
        self.beam = TdmsStreamReader(files[self.beam_role], "int8", 1) if self.beam_role in files else None
        self.sig[0].probe()
        props = self.sig[0].file_properties
        self.fs = float(props.get("sample_rate_hz", 1.25e6))
        self.practice = str(props.get("practice_data", "")).lower() == "true"

    def generate(self, n):
        sig = [r.read(n) for r in self.sig]
        if any(s is None for s in sig):
            self._next_set()
            return self.generate(n)
        m = min(s.shape[1] for s in sig)
        las = self.las.read(m) if self.las else None
        beam = self.beam.read(m) if self.beam else None
        m = min([m] + [x.shape[1] for x in (las, beam) if x is not None])
        sig = np.concatenate([s[:, :m] for s in sig], axis=0)
        return (sig, las[0, :m] if las is not None else np.zeros(m, np.int8),
                beam[0, :m] if beam is not None else None)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m saler_monitor.mock", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="practice_live_data", help="directory the 'DAQ' writes into")
    ap.add_argument("--mode", choices=["synthetic", "replay", "copy"], default="synthetic")
    ap.add_argument("--source", help="replay/copy: directory holding an existing TDMS run")
    ap.add_argument("--config", help="copy: monitor TOML whose [daq] file_pattern names the source files")
    ap.add_argument("--match", default="",
                    help="copy: only copy sets whose file names match this regular expression (e.g. '1mhz')")
    ap.add_argument("--max-seconds-per-set", type=float, default=0.0,
                    help="copy: truncate each copied set after N DAQ seconds (0 = whole files; spares disk)")
    ap.add_argument("--interval", type=float, default=0.5, help="wall-clock seconds between writes (DAQ interval)")
    ap.add_argument("--realtime-factor", type=float, default=0.1,
                    help="DAQ seconds written per wall second (1 = real time; <1 spares CPU and disk)")
    ap.add_argument("--rotate-seconds", type=float, default=10.0, help="start a new file set every N DAQ seconds")
    ap.add_argument("--keep-sets", type=int, default=3, help="delete older sets this session wrote (0 = keep all)")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N wall seconds (0 = run until Ctrl-C)")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--fs", type=float, default=1.25e6)
    ap.add_argument("--segment-mode", choices=["segments", "growing"], default="segments",
                    help="'segments' = one segment per write; 'growing' = one segment that grows, like the DAQ")
    ap.add_argument("--no-beam-gate", action="store_true", help="do not write the (assumed) Beam_A gate file")
    ap.add_argument("--ttl-format", choices=["int8", "pxie6535"], default="int8",
                    help="synthetic: TTLs as separate int8 Laser_A/Beam_A files, or as one digital-input log "
                         "<ts>_DIO_A.tdms (laser = port0/line0, beam gate = port0/line1); "
                         "read the latter with --config config/ttl_pxie6535.toml")
    ap.add_argument("--laser-clock",
                    help="copy: write a synthetic laser TTL beside each copied set, from a laser clock JSON "
                         "(OptimumFilter's outputs/<run>/<rate>/clock_<ch>.json), as a digital-input log")
    ap.add_argument("--ttl-role", default="dio",
                    help="copy: role written into the synthetic TTL file's name in place of the signal file's role")
    ap.add_argument("--ttl-lead-us", type=float, default=0.0, help="copy: TTL edge this long before each laser slot")
    ap.add_argument("--ttl-width-us", type=float, default=10.0, help="copy: TTL pulse width")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--min-free-gb", type=float, default=3.0, help="stop if free disk space falls below this")
    ap.add_argument("--clean", action="store_true", help="delete existing *.tdms in --out before starting")
    a = ap.parse_args(argv)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.clean:
        for p in out.glob("*.tdms"):
            p.unlink()

    if a.mode == "copy":
        if not a.source:
            ap.error("--source is required for copy mode")
        return copy_mode(a, out)
    if a.mode == "synthetic":
        src = SyntheticSTJArray(SynthConfig(n_channels=a.channels, fs=a.fs, seed=a.seed))
        fs, practice, with_beam = a.fs, True, not a.no_beam_gate
    else:
        if not a.source:
            ap.error("--source is required for replay mode")
        src = ReplaySource(Path(a.source), [f"Sig_{chr(ord('A') + k)}" for k in range(-(-a.channels // 32))])
        fs, practice, with_beam = src.fs, src.practice, (src.beam is not None) and not a.no_beam_gate

    n_per_write = max(1, int(round(a.interval * a.realtime_factor * fs)))
    rate_mb = a.channels * 2 * fs * a.realtime_factor / 1e6
    print(f"[mock DAQ] mode={a.mode} out={out}\n"
          f"[mock DAQ] writing {n_per_write} samples ({n_per_write / fs * 1e3:.0f} ms DAQ) every {a.interval} s "
          f"-> {rate_mb:.1f} MB/s on disk; new file set every {a.rotate_seconds} DAQ s; keeping {a.keep_sets}"
          + ("  [PRACTICE DATA]" if practice else ""), flush=True)

    daq_start = dt.datetime.now()
    written_sets: list[FileSetWriter] = []
    pending_delete: list[Path] = []
    cur = None
    samples_in_set = 0
    total = 0
    t_start = time.time()
    next_t = t_start
    try:
        while a.duration <= 0 or time.time() - t_start < a.duration:
            if shutil.disk_usage(out).free / 1e9 < a.min_free_gb:
                print(f"[mock DAQ] free disk below {a.min_free_gb} GB, stopping", flush=True)
                break
            if cur is None or samples_in_set >= a.rotate_seconds * fs:
                if cur is not None:
                    cur.close()
                start = daq_start + dt.timedelta(seconds=total / fs)
                cur = FileSetWriter(out, start, a.channels, 32, fs, practice, a.segment_mode, with_beam,
                                    ttl_format=a.ttl_format)
                written_sets.append(cur)
                samples_in_set = 0
                print(f"[mock DAQ] new file set {cur.prefix}", flush=True)
                if a.keep_sets > 0:
                    while len(written_sets) > a.keep_sets:
                        pending_delete += written_sets.pop(0).paths
            for p in list(pending_delete):  # on Windows a reader might hold the file briefly
                try:
                    p.unlink(missing_ok=True)
                    pending_delete.remove(p)
                except PermissionError:
                    pass
            try:
                sig, las, beam = src.generate(n_per_write)
            except StopIteration:
                print("[mock DAQ] replay source exhausted", flush=True)
                break
            cur.write(sig, las, beam)
            samples_in_set += sig.shape[1]
            total += sig.shape[1]
            next_t += a.interval
            delay = next_t - time.time()
            if delay > 0:
                time.sleep(delay)
            elif delay < -5 * a.interval:
                next_t = time.time()  # generation is slower than requested, so don't try to catch up
    except KeyboardInterrupt:
        pass
    if cur is not None:
        cur.close()
    print(f"[mock DAQ] stopped after {total / fs:.2f} s of DAQ time", flush=True)
    return 0


def copy_mode(a, out: Path) -> int:
    pattern = DEFAULT_FILE_PATTERN
    if a.config:
        from ..config import load_config
        pattern = load_config(a.config)["daq"].get("file_pattern") or DEFAULT_FILE_PATTERN
    sets = scan_set_infos(Path(a.source), pattern)
    if not sets:
        raise SystemExit(f"No TDMS file sets matching {pattern!r} in {a.source}")
    if a.match:
        sel = re.compile(a.match)
        sets = [s for s in sets if any(sel.search(p.name) for p in s.roles.values())]
        if not sets:
            raise SystemExit(f"No TDMS file set in {a.source} has a file name matching --match {a.match!r}")
    print(f"[mock DAQ] copy mode: {len(sets)} set(s) from {a.source} -> {out}: "
          + ", ".join(s.key for s in sets), flush=True)
    clock = LaserClock.from_json(a.laser_clock) if a.laser_clock else None
    if clock is not None:
        print(f"[mock DAQ] synthetic laser TTL from {a.laser_clock}: period {clock.period * 1e3:.6g} ms, "
              f"{a.ttl_width_us:g} us wide, {a.ttl_lead_us:g} us lead, as {DIO_DEVICE}/port0/line{LASER_LINE} "
              f"in '<set>' files with role '{a.ttl_role}'", flush=True)
    t_start = time.time()
    copied: list[list[Path]] = []
    for info in sets:
        if a.duration > 0 and time.time() - t_start >= a.duration:
            break
        reps = []
        fs = None
        for role, src in sorted(info.roles.items()):
            dst = out / src.name
            if dst.exists():
                dst.unlink()
            r = TdmsByteReplayer(src, dst)
            reps.append(r)
            rd = TdmsStreamReader(src)
            rd.probe()
            inc = next((c.properties.get("wf_increment") for c in (rd.layout.channels if rd.layout else [])
                        if c.properties.get("wf_increment")), None)
            fs = fs or (1.0 / float(inc) if inc else parse_rate(info.groups.get("rate")) or a.fs)
        max_rows = int(a.max_seconds_per_set * fs) if a.max_seconds_per_set > 0 else None
        for r in reps:
            r.max_rows = max_rows
        set_s = min(r.total_rows if max_rows is None else min(r.total_rows, max_rows) for r in reps) / fs
        if set_s < 1.0:
            print(f"[mock DAQ] note: set {info.key} holds only {set_s * 1e3:.3g} ms of data "
                  f"(use --match to pick the runs to replay)", flush=True)
        ttl, ttl_rows = None, 0
        if clock is not None:
            ttl_path = out / (info.key.replace("*", a.ttl_role, 1) + ".tdms")
            ttl_path.unlink(missing_ok=True)
            ttl = DaqmxDigitalWriter(ttl_path, DIO_TASK, DIO_DEVICE, [LASER_LINE],
                                     file_properties={"synthetic_laser_ttl": "true",
                                                      "description": f"Synthetic laser TTL from {Path(a.laser_clock).name}"})

        def sync_ttl():
            nonlocal ttl_rows
            if ttl is None:
                return
            done = min(r.rows_written for r in reps if r.row_bytes)
            if done > ttl_rows:
                ttl.write(ttl_block(clock, ttl_rows, done - ttl_rows, fs, a.ttl_lead_us * 1e-6, a.ttl_width_us * 1e-6))
                ttl_rows = done

        copied.append([r.dst for r in reps] + ([ttl.path] if ttl else []))
        n_per_write = max(1, int(round(a.interval * a.realtime_factor * fs)))
        row_mb = sum(r.row_bytes for r in reps) / 1e6
        print(f"[mock DAQ] set {info.key}: {len(reps)} file(s), fs = {fs:g} Hz, "
              f"{n_per_write} rows every {a.interval} s -> {n_per_write * row_mb / a.interval:.1f} MB/s", flush=True)
        if a.keep_sets > 0:
            while len(copied) > a.keep_sets:
                for p in copied.pop(0):
                    p.unlink(missing_ok=True)
        next_t = time.time()
        try:
            while not all(r.finished for r in reps):
                if shutil.disk_usage(out).free / 1e9 < a.min_free_gb:
                    print(f"[mock DAQ] free disk below {a.min_free_gb} GB, stopping", flush=True)
                    return 0
                if a.duration > 0 and time.time() - t_start >= a.duration:
                    for r in reps:  # close the files the same way the DAQ would, then stop
                        r.max_rows = r.rows_written
                        r.write_rows(0)
                    sync_ttl()
                    break
                for r in reps:
                    r.write_rows(n_per_write)
                sync_ttl()
                next_t += a.interval
                delay = next_t - time.time()
                if delay > 0:
                    time.sleep(delay)
        except KeyboardInterrupt:
            if ttl is not None:
                ttl.close()
            break
        if ttl is not None:
            sync_ttl()
            ttl.close()
        print(f"[mock DAQ] set {info.key} done: {reps[0].rows_written / fs:.2f} s of DAQ time", flush=True)
    print("[mock DAQ] copy finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
