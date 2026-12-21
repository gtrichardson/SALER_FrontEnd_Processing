"""Finds the DAQ's file sets in a directory and alligns the pieces.

Files whose stems are identical apart from the role belong to the same set. 

Sets are ordered by time. When the DAQ starts a new set, the
watcher drains the old set first and then moves on.

By default we only read files the DAQ has finished writing (``[daq] read_only_closed_files``). A set
counts as closed once none of its files has been modified for ``file_quiet_minutes``, which we check
from the file times alone, so a file the DAQ still has open is never opened by the monitor.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..processing.processor import Block
from .tdms_format import TDMS_EPOCH_OFFSET
from .tdms_stream import TdmsStreamReader

DEFAULT_FILE_PATTERN = r"^(?P<prefix>\d{8}-\d{6}(?:\.\d+)?)_(?P<role>.+)$"
RATE_RE = re.compile(r"^\s*(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>[kmg]?)\s*(?:hz|s/s|sps)?\s*$", re.IGNORECASE)
AI_INDEX_RE = re.compile(r"ai(\d+)$", re.IGNORECASE)
TRUTHY = {"1", "true", "yes", "y"}

# Placeholder rails
INT32_RAIL_COUNTS = 0.999 * 2**30

# Channel mapping based off Connor's revised V2 DAQ PCBs
INPUT_MAPS: dict[str, dict[int, tuple[int, int]] | None] = {
    "v2": None,
    "identity": None,
    "v1": {1: (7, -1), 2: (2, -1), 3: (5, -1), 5: (3, -1), 7: (1, -1),
           17: (23, -1), 18: (18, -1), 19: (21, -1), 21: (19, -1), 23: (17, -1),
           25: (30, 1), 27: (28, 1), 28: (27, 1), 29: (31, 1), 30: (25, 1), 31: (29, 1)},
}


def parse_input_map(raw: dict, n_channels: int, per_file: int) -> dict[int, tuple[int, int]]:
    """[daq] input_map: {"<ai index>": channel or [channel, sign]} -> {ai: (channel offset, sign)}.

    Inputs that aren't listed carry no detector channel, so we drop them.
    """
    out: dict[int, tuple[int, int]] = {}
    for key, val in raw.items():
        try:
            ai = int(key)
        except ValueError:
            raise ValueError(f"[daq] input_map: key {key!r} is not an input number") from None
        ch, sign = (val, 1) if isinstance(val, int) else (tuple(val) if len(val) == 2 else (None, None))
        if not isinstance(ch, int) or sign not in (1, -1):
            raise ValueError(f"[daq] input_map: ai{ai} -> {val!r}; give a channel or [channel, +1 or -1]")
        if not (0 <= ai < per_file) or not (0 <= ch < n_channels):
            raise ValueError(f"[daq] input_map: ai{ai} -> {ch} is out of range "
                             f"(inputs 0-{per_file - 1}, channels 0-{n_channels - 1})")
        out[ai] = (ch, sign)
    chans = [c for c, _ in out.values()]
    if len(set(chans)) != len(chans):
        raise ValueError(f"[daq] input_map sends two inputs to one channel: {raw!r}")
    return out


def parse_prefix_time(prefix: str) -> float | None:
    for fmt in ("%Y%m%d-%H%M%S.%f", "%Y%m%d-%H%M%S"):
        try:
            return dt.datetime.strptime(prefix, fmt).timestamp()
        except ValueError:
            pass
    return None


def parse_rate(text: str | None) -> float | None:
    """Trying to be smart and fun with how we do this, could delete this:
    '1mhz' -> 1e6, '100khz' -> 1e5, '4MHz' -> 4e6. Returns None if it can't parse the text."""
    m = RATE_RE.match(text or "")
    if not m:
        return None
    return float(m["num"]) * {"": 1.0, "k": 1e3, "m": 1e6, "g": 1e9}[m["unit"].lower()]


def creation_time(p: Path) -> float:
    """When the DAQ created the file, as well as the file system.

    We take the minimum of the creation and modification times. For a file being written that's the
    creation time.
    """
    st = p.stat()
    t = getattr(st, "st_birthtime", None)  # macOS, and Windows from Python 3.12
    if t is None:
        t = st.st_ctime if os.name == "nt" else st.st_mtime  # on Windows, ctime is the creation time
    return float(min(t, st.st_mtime))


@dataclass
class SetInfo:
    key: str                    # the file stem, with the role replaced by '*'
    roles: dict[str, Path]
    groups: dict                # regex groups of the first file (without 'role')
    sort_time: float            # time stamp in the name, or else the earliest file creation time
    name_time: float | None     # time stamp parsed from the name, if there is one

    @property
    def order(self) -> tuple[float, str]:
        return (self.sort_time, self.key)


def scan_set_infos(data_dir: Path, pattern: str = DEFAULT_FILE_PATTERN) -> list[SetInfo]:
    """All file sets in ``data_dir``, oldest first."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        return []
    rx = re.compile(pattern)
    found: dict[str, SetInfo] = {}
    for p in data_dir.glob("*.tdms"):
        m = rx.match(p.stem)
        if not m or m.groupdict().get("role") is None:
            continue
        key = p.stem[:m.start("role")] + "*" + p.stem[m.end("role"):]
        info = found.get(key)
        if info is None:
            groups = {k: v for k, v in m.groupdict().items() if k != "role" and v is not None}
            info = found[key] = SetInfo(key, {}, groups, 0.0, parse_prefix_time(groups.get("prefix", "")))
        info.roles[m["role"]] = p
    out = []
    for info in found.values():
        if info.name_time is not None:
            info.sort_time = info.name_time
        else:
            try:
                info.sort_time = min(creation_time(p) for p in info.roles.values())
            except FileNotFoundError:
                continue
        out.append(info)
    return sorted(out, key=lambda s: s.order)


def scan_sets(data_dir: Path, pattern: str = DEFAULT_FILE_PATTERN) -> dict[str, dict[str, Path]]:
    """{set key: {role: path}}, oldest set first."""
    return {s.key: s.roles for s in scan_set_infos(data_dir, pattern)}


@dataclass
class FileSet:
    info: SetInfo
    t0: float
    signal_readers: list[TdmsStreamReader | None]   # one per configured signal role (None if the file is missing)
    laser_reader: TdmsStreamReader | None
    beam_reader: TdmsStreamReader | None
    rows: list[np.ndarray] = field(default_factory=list)  # for each signal reader, each file channel's monitor channel
    index: int = 0                               # aligned samples we've already handed out
    props_complete: bool = False                 # we've read every signal file's metadata
    no_data: np.ndarray | None = None            # inputs found flat at the start of the set (None = not checked yet)

    @property
    def prefix(self) -> str:
        return self.info.key

    @property
    def readers(self) -> list[TdmsStreamReader]:
        return [r for r in [*self.signal_readers, self.laser_reader, self.beam_reader] if r is not None]

    @property
    def present_signal_readers(self) -> list[tuple[int, TdmsStreamReader]]:
        return [(k, r) for k, r in enumerate(self.signal_readers) if r is not None]


class RunWatcher:
    def __init__(self, cfg: dict):
        d = cfg["daq"]
        self.cfg = cfg
        self.data_dir = Path(d["data_dir"])
        self.pattern = d.get("file_pattern") or DEFAULT_FILE_PATTERN
        self.signal_roles = list(d["signal_files"])
        self.laser_role = d.get("laser_file") or None
        self.beam_role = d.get("beam_gate_file") or None
        # Which channel of a TTL file to use, given as a name suffix such as "port0/line0". "" means the first one.
        self.laser_line = str(d.get("laser_line", "") or "")
        self.beam_line = str(d.get("beam_gate_line", "") or "")
        self._warned_lines: set = set()
        self.n_channels = int(d["n_channels"])
        self.sig_dtype = d.get("signal_dtype", "int16")
        self.ttl_dtype = d.get("ttl_dtype", "int8")
        self.per_file = int(d.get("channels_per_signal_file", 32))
        self.saturation_cfg = d.get("adc_saturation_counts", "auto")
        self.drop_flat_inputs = bool(d.get("drop_flat_inputs", False))
        self.set_grace_s = float(d.get("set_complete_grace_s", 3.0))
        # Only read sets whose files have all been untouched for quiet_s (see the module docstring)
        self.closed_only = bool(d.get("read_only_closed_files", True))
        self.quiet_s = 60.0 * float(d.get("file_quiet_minutes", 1.0))
        self._held = False  # we're holding off on the current set because one of its files changed again
        self._block_buf = None  # the array of the last block read with reuse=True
        board = str(d.get("adapter_board", "v2")).lower()
        if board not in INPUT_MAPS:
            raise ValueError(f"[daq] adapter_board must be one of {sorted(INPUT_MAPS)}, not {board!r}")
        self.input_map = INPUT_MAPS[board]
        custom = d.get("input_map") or {}
        if custom:  # an explicit map (e.g. for a test cooldown wired ad hoc) replaces the adapter board's map
            self.input_map = parse_input_map(custom, self.n_channels, self.per_file)
        self.row_sign = np.ones(self.n_channels, dtype=np.int64)  # -1 means the input is wired with inverted polarity
        self.start_from = cfg["processing"].get("start_from", "latest")
        self.current: FileSet | None = None
        self.fs_default = float(d["sample_rate_hz"])
        self.fs = self.fs_default
        self.vpc_default = float(d["adc_volts_per_count"])
        self.volts_per_count = np.full(self.n_channels, self.vpc_default)
        self.volts_offset = np.zeros(self.n_channels)
        self.vpc_from_file = np.zeros(self.n_channels, dtype=bool)  # the scale came from the channel's properties
        self.practice = False
        self.messages: list[str] = []
        self._started = False

    # ---------------------------------------------------------------- set management
    def _open_set(self, info: SetInfo) -> FileSet | None:
        roles = info.roles
        if not any(r in roles for r in self.signal_roles):
            return None
        sig = [TdmsStreamReader(roles[r], self.sig_dtype, self.per_file) if r in roles else None
               for r in self.signal_roles]
        las = TdmsStreamReader(roles[self.laser_role], self.ttl_dtype, 1) if self.laser_role in roles else None
        beam = TdmsStreamReader(roles[self.beam_role], self.ttl_dtype, 1) if self.beam_role in roles else None
        fs = FileSet(info, info.sort_time, sig, las, beam)
        self._read_properties(fs)
        missing = [r for r in self.signal_roles if r not in roles]
        missing += [r for r, rd in ((self.laser_role, las), (self.beam_role, beam)) if r and rd is None]
        self.messages.append(f"Following file set {info.key}" + (f" (no {', '.join(missing)} file)" if missing else ""))
        return fs

    def _channel_rows(self, k: int, r: TdmsStreamReader) -> np.ndarray:
        """The monitor channel for each channel in signal file ``k``, from the input number in its name."""
        names = r.channel_names
        base = k * self.per_file
        idx = [AI_INDEX_RE.search(n) for n in names]
        if names and all(idx) and len({int(m[1]) for m in idx}) == len(idx) and all(int(m[1]) < self.per_file for m in idx):
            ai = [int(m[1]) for m in idx]
            if self.input_map is None:
                rows = np.array([base + a for a in ai])
            else:  # inputs the adapter doesn't wire as a complete pair carry no detector channel
                rows = np.array([base + self.input_map[a][0] if a in self.input_map else self.n_channels
                                 for a in ai])
                for a in ai:
                    if a in self.input_map and base + self.input_map[a][0] < self.n_channels:
                        self.row_sign[base + self.input_map[a][0]] = self.input_map[a][1]
        else:
            rows = base + np.arange(r.n_channels or self.per_file)
        return rows

    def _read_properties(self, fs: FileSet):
        """Reads the sample rate, start time, volts per count and practice flag from the files' properties."""
        props: dict = {}
        rates = []
        fs.rows = []
        fs.props_complete = all(r.probe() for _, r in fs.present_signal_readers)
        self.volts_per_count[:] = self.vpc_default  # don't carry scales over from the channels of an earlier set
        self.volts_offset[:] = 0.0
        self.vpc_from_file[:] = False
        for k, r in enumerate(fs.signal_readers):
            if r is None:
                fs.rows.append(np.zeros(0, int))
                continue
            rows = self._channel_rows(k, r) if r.layout else base_rows(k, self.per_file)
            fs.rows.append(rows)
            if not r.layout:
                continue
            for key, v in r.file_properties.items():
                props.setdefault(key, v)
            for row, ch in zip(rows, r.layout.channels):
                cp = ch.properties
                for key, v in cp.items():
                    props.setdefault(key, v)
                if row >= self.n_channels:
                    continue
                slope = cp.get("NI_Scale[1]_Linear_Slope")
                if (str(cp.get("NI_Scaling_Status", "")).lower() == "unscaled"
                        and str(cp.get("NI_Scale[1]_Scale_Type", "")).lower() == "linear" and slope):
                    self.volts_per_count[row] = float(slope)
                    self.volts_offset[row] = float(cp.get("NI_Scale[1]_Linear_Y_Intercept", 0.0))
                    self.vpc_from_file[row] = True
                elif "adc_volts_per_count" in r.file_properties:
                    self.volts_per_count[row] = float(r.file_properties["adc_volts_per_count"])
            inc = next((c.properties.get("wf_increment") for c in r.layout.channels
                        if c.properties.get("wf_increment")), None)
            if "sample_rate_hz" in r.file_properties:
                rates.append(float(r.file_properties["sample_rate_hz"]))
            elif inc:
                rates.append(1.0 / float(inc))
        name_rate = parse_rate(fs.info.groups.get("rate"))
        if rates:
            self.fs = rates[0]
            if max(rates) - min(rates) > 1e-6 * rates[0]:
                self.messages.append(f"WARNING: the signal files of {fs.prefix} have different sample rates "
                                     f"{sorted(set(rates))}; using {self.fs:g} Hz")
        elif name_rate:
            self.fs = name_rate
        else:
            self.fs = self.fs_default
        start = props.get("wf_start_time")
        if isinstance(start, (int, float)) and start > TDMS_EPOCH_OFFSET:
            fs.t0 = float(start) - TDMS_EPOCH_OFFSET
        if str(props.get("practice_data", "")).strip().lower() in TRUTHY:
            self.practice = True

    def saturation_counts(self, dtype) -> tuple[float, float]:
        """The (low, high) raw codes at or beyond which we count a sample as saturated."""
        c = self.saturation_cfg
        if isinstance(c, (list, tuple)) and len(c) == 2:
            return float(c[0]), float(c[1])
        if isinstance(c, (int, float)) and not isinstance(c, bool):
            return -float(c), float(c)
        dtype = np.dtype(dtype)
        if dtype.itemsize >= 4:
            return -INT32_RAIL_COUNTS, INT32_RAIL_COUNTS
        info = np.iinfo(dtype)
        return float(info.min), float(info.max)

    def last_modified(self, info: SetInfo) -> float | None:
        """The newest modification time of the set's files (None if one has disappeared)."""
        try:
            return max(p.stat().st_mtime for p in info.roles.values())
        except (FileNotFoundError, ValueError):
            return None

    def _quiet(self, info: SetInfo) -> bool:
        """Whether none of the set's files has been modified for quiet_s, i.e. the DAQ is done with them."""
        t = self.last_modified(info)
        return t is not None and time.time() - t >= self.quiet_s

    def pending(self) -> tuple[int, float | None]:
        """For closed-files mode: how many sets newer than the current one are still being written,
        and the seconds until the oldest of them is quiet long enough to read (None if there are none)."""
        if not self.closed_only:
            return 0, None
        cur = self.current.info if self.current else None
        waits = []
        for s in scan_set_infos(self.data_dir, self.pattern):
            if cur is not None and (s.order <= cur.order or s.key == cur.key):
                continue
            if not any(r in s.roles for r in self.signal_roles):
                continue
            t = self.last_modified(s)
            if t is not None and time.time() - t < self.quiet_s:
                waits.append(self.quiet_s - (time.time() - t))
        return len(waits), (min(waits) if waits else None)

    def waiting_sets(self) -> int:
        """How many closed (readable) sets are waiting behind the current one."""
        if self.current is None:
            return 0
        cur = self.current.info
        return sum(1 for s in scan_set_infos(self.data_dir, self.pattern)
                   if s.order > cur.order and s.key != cur.key and any(r in s.roles for r in self.signal_roles)
                   and self._set_ready(s))

    def _set_ready(self, info: SetInfo) -> bool:
        """Whether we can open a set yet. That's when all its configured files exist, or when it's old enough
        that the missing ones aren't coming. The DAQ creates a run's files
        one after another, so if we opened on the first one we'd lose the others once reading had started."""
        if self.closed_only:
            # Quiet for quiet_s also means any file that's still missing isn't coming (the DAQ creates
            # all of a run's files at its start), so this covers the grace time below too.
            return self._quiet(info)
        wanted = [*self.signal_roles, *(r for r in (self.laser_role, self.beam_role) if r)]
        if all(r in info.roles for r in wanted):
            return True
        try:
            first = min(creation_time(p) for p in info.roles.values())
        except FileNotFoundError:
            return False
        return time.time() - first >= self.set_grace_s

    def _maybe_switch(self, more_left: bool = False) -> bool:
        """Moves to the next set once the current one has nothing left and a newer set exists.

        ``more_left`` says that a file of the current set still holds more than a block of unread data.
        """
        sets = scan_set_infos(self.data_dir, self.pattern)
        sets = [s for s in sets if any(r in s.roles for r in self.signal_roles) and self._set_ready(s)]
        if self.current is None:
            if not sets:
                return False
            chosen = sets[-1] if self.start_from == "latest" else sets[0]
            self.current = self._open_set(chosen)
            # Live mode starts "now", at the end of the newest set. A closed set is already finished, so in
            # closed-files mode we read the newest one from its beginning instead.
            if self.current and self.start_from == "latest" and not self._started and not self.closed_only:
                self.skip_to_latest(keep_samples=0)
            return self.current is not None
        cur = self.current.info
        newer = [s for s in sets if s.order > cur.order and s.key != cur.key]
        if not newer:
            # Some files of a set (another card, or the laser/beam TTL) can show up a little after the first one
            if self.current.index == 0:
                now = next((s for s in sets if s.key == cur.key), None)
                if now is not None and set(now.roles) - set(cur.roles):
                    self.current = self._open_set(now)
            return False
        if more_left:
            return False
        opened = self._open_set(newer[0])
        if opened is None:
            return False
        self.current = opened
        return True

    def _newer_set_exists(self) -> bool:
        cur = self.current.info
        return any(s.order > cur.order and s.key != cur.key and any(r in s.roles for r in self.signal_roles)
                   and self._set_ready(s) for s in scan_set_infos(self.data_dir, self.pattern))

    # ---------------------------------------------------------------- data
    def _log_reader_errors(self, cs: FileSet):
        for r in cs.readers:
            if r.error:
                self.messages.append(r.error)
                r.error = None

    def _ttl(self, r: TdmsStreamReader | None, arr: np.ndarray | None, line: str, what: str) -> np.ndarray | None:
        """The configured line of a TTL file, or None (if there's no file, or the line isn't in it)."""
        if r is None:
            return None
        if not line:
            return arr[0]
        want = line.strip("/").lower()
        paths = [p.lower() for p in r.channel_paths]
        hit = [i for i, p in enumerate(paths) if p == want or p.endswith("/" + want)]
        if hit and hit[0] < arr.shape[0]:
            return arr[hit[0]]
        key = (str(r.path), line)
        if key not in self._warned_lines:
            self._warned_lines.add(key)
            self.messages.append(f"No channel '{line}' for the {what} in {Path(r.path).name} "
                                 f"(channels: {', '.join(r.channel_paths) or 'none'}); treating it as absent")
        return None

    def next_block(self, max_samples: int, min_samples: int | None = None, head: int = 0,
                   reuse: bool = False) -> Block | None:
        """Returns the next aligned block of up to max_samples samples, or None if there's nothing to read yet.

        head leaves that many spare columns in front of the samples (Block.buffer is then the whole array and
        Block.signals the part behind the head). The processor puts its carry there, so it doesn't have to copy
        the block to join the two.

        reuse=True reads every block into the same array, which saves touching 64 MB of new memory per block.
        A Block's signals are then only good until the next call (even one that returns None), so only a
        caller that's done with each block before asking for the next may set it."""
        if self.current is None and not self._maybe_switch():
            return None
        min_samples = max_samples // 4 if min_samples is None else min_samples
        if self.closed_only and not self._quiet(self.current.info):
            # A file of this set changed again after we took it as closed, so we hold off until it's quiet
            if not self._held:
                self._held = True
                self.messages.append(f"A file of {self.current.prefix} changed again; waiting until it has been "
                                     f"quiet for {self.quiet_s / 60:g} min")
            return None
        self._held = False
        cs = self.current
        # We count what each file has ready (only up to one sample past a block, which is all we need to know)
        # and read nothing yet, so that every file can then be read for exactly the same n samples.
        avail = [r.available(max_samples + 1) for r in cs.readers]
        self._log_reader_errors(cs)
        if not cs.props_complete and cs.index == 0:
            self._read_properties(cs)  # a file's metadata was still being written when we opened the set
        n_av = min(min(avail), max_samples)
        more_left = any(a > max_samples for a in avail)  # some file holds more than this block
        if n_av < min_samples:
            if n_av == 0:
                if self._maybe_switch(more_left):
                    return self.next_block(max_samples, min_samples, head, reuse)
                return None
            # A finished set ends with a remainder shorter than min_samples. We hand it out once a
            # newer set exists and nothing more is arriving, since otherwise the watcher would wait forever.
            # (A closed set won't grow any more, so there we hand it out straight away.)
            if not ((self.closed_only or self._newer_set_exists()) and not more_left):
                return None
        n = n_av
        present = cs.present_signal_readers
        maps = []
        for k, r in present:
            rows = cs.rows[k]
            if rows.shape[0] != r.n_channels:  # the layout showed up after we opened the set
                rows = cs.rows[k] = self._channel_rows(k, r)
            if rows.shape[0] != r.n_channels:
                for rd in cs.readers:  # we can't place this file's channels, so we move past the block and say so
                    rd.skip(n)
                cs.index += n
                raise ValueError(f"{r.path.name} has {r.n_channels} channels, but {rows.shape[0]} rows were mapped")
            maps.append(self._row_map(rows))
        dtype = np.result_type(*[r.sample_dtype for _, r in present])
        # Rows that no file fills are left uninitialised (active stays False for them), so nothing downstream
        # may read those.
        head = max(int(head), 0)
        shape = (self.n_channels, head + n)
        if not reuse:
            full = np.empty(shape, dtype=dtype)
        else:
            full = self._block_buf
            if full is None or full.shape != shape or full.dtype != dtype:
                full = self._block_buf = np.empty(shape, dtype=dtype)  # a new one, since a view can't be resized
        signals = full[:, head:] if head else full
        active = np.zeros(self.n_channels, dtype=bool)
        # Every file has to deliver all n samples, or the files would get out of step. If one comes up short
        # (it's locked, or it changed under us), we put all the readers back and try again on the next poll.
        states = [r.state() for r in cs.readers]
        whole = True
        for (k, r), (row_of, sign) in zip(present, maps):
            if r.read_into(full, row_of, sign, n, head) != n:
                whole = False
                break
            active[row_of[row_of >= 0]] = True
        ttl = {}
        for r in (cs.laser_reader, cs.beam_reader):
            if whole and r is not None:
                ttl[id(r)] = r.read_exact(n)
                whole = ttl[id(r)] is not None and ttl[id(r)].shape[1] == n
        self._log_reader_errors(cs)
        if not whole:
            for r, st in zip(cs.readers, states):
                r.restore(st)
            return None
        laser = self._ttl(cs.laser_reader, ttl.get(id(cs.laser_reader)), self.laser_line, "laser")
        beam = self._ttl(cs.beam_reader, ttl.get(id(cs.beam_reader)), self.beam_line, "beam gate")
        if self.drop_flat_inputs and cs.no_data is None and n >= 100:
            self._find_unconnected(cs, signals, active)
        if cs.no_data is not None:
            active &= ~cs.no_data
        blk = Block(signals=signals, laser=laser, beam=beam, start_index=cs.index, t0=cs.t0, fs=self.fs,
                    set_id=cs.prefix, active=active, saturation=self.saturation_counts(dtype),
                    buffer=full if head else None)
        cs.index += n
        self._started = True
        return blk

    def _row_map(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For the channels of one signal file: the monitor row each one goes to (-1 if it carries no detector
        channel) and its sign (-1 if the input is wired with + and - swapped)."""
        row_of = np.where(rows < self.n_channels, rows, -1).astype(np.int64)
        sign = np.where(row_of >= 0, self.row_sign[np.maximum(row_of, 0)], 1).astype(np.int64)
        return row_of, sign

    def _find_unconnected(self, cs: FileSet, signals: np.ndarray, active: np.ndarray):
        """Marks the inputs that carry no data in this set, using its first block.
        """
        flat = np.zeros(self.n_channels, dtype=bool)
        for row in np.flatnonzero(active):  # the other rows are uninitialised
            flat[row] = signals[row].max() == signals[row].min()
        cs.no_data = flat
        if flat.any():
            parts = []
            for k, role in enumerate(self.signal_roles):
                ins = [int(r - k * self.per_file) for r in np.flatnonzero(flat)
                       if k * self.per_file <= r < (k + 1) * self.per_file]
                if ins:
                    parts.append(f"{role} inputs {', '.join(map(str, ins))}")
            self.messages.append(f"No data (flat) on {'; '.join(parts)}: not plotted or analysed for this run")

    def backlog_samples(self) -> int:
        if self.current is None:
            return 0
        cs = self.current
        return min(r.available() for r in cs.readers)

    def skip_rest_of_set(self) -> int:
        """Drops everything left in the current set, and returns how many samples it skipped. 
        The next block then comes from the next set."""
        return self.skip_to_latest(keep_samples=0)

    def skip_to_latest(self, keep_samples: int) -> int:
        """Drops all but the newest ``keep_samples`` of the current set, and returns how many samples it skipped."""
        cs = self.current
        if cs is None:
            return 0
        n_skip = self.backlog_samples() - keep_samples
        if n_skip <= 0:
            return 0
        for r in cs.readers:
            r.skip(n_skip)
        cs.index += n_skip
        return n_skip


def base_rows(k: int, per_file: int) -> np.ndarray:
    return k * per_file + np.arange(per_file)
