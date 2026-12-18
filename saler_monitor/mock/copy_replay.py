"""A replay of a recorded TDMS run, for testing against real DAQ files.
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

from ..acquisition.tdms_format import (INCOMPLETE_SEGMENT, LEAD_IN_SIZE, SegmentLayout, parse_lead_in,
                                       parse_metadata)
from ..acquisition.tdms_stream import TdmsStreamReader


@dataclass
class _Segment:
    offset: int        # file offset of the lead-in
    lead: bytes
    meta: bytes
    raw_len: int
    row_bytes: int     # bytes per row of raw data (0 means no row structure, so copy it whole)
    next_offset: int   # the lead-in's next-segment offset


def _row_bytes(layout: SegmentLayout | None, interleaved: bool) -> int:
    if not layout or not layout.channels:
        return 0
    c0 = layout.channels[0]
    if c0.daqmx and c0.daqmx_raw_width:
        return c0.daqmx_raw_width
    if not interleaved and layout.n_channels > 1:
        return 0
    try:
        return layout.n_channels * layout.itemsize()
    except Exception:
        return 0


def read_segments(path: Path) -> list[_Segment]:
    out = []
    size = path.stat().st_size
    helper = TdmsStreamReader(path)  # we only use it for its metadata-merging rule
    layout = None
    with open(path, "rb") as f:
        pos = 0
        while pos + LEAD_IN_SIZE <= size:
            f.seek(pos)
            lead_b = f.read(LEAD_IN_SIZE)
            lead = parse_lead_in(lead_b)
            if lead.next_segment_offset == INCOMPLETE_SEGMENT:
                nxt = size - pos - LEAD_IN_SIZE
            else:
                nxt = lead.next_segment_offset
            meta = f.read(lead.raw_data_offset) if lead.has_metadata else b""
            if lead.has_metadata:
                helper._layout = layout
                layout = helper._apply_metadata(parse_metadata(meta, lead, layout))
            raw_len = nxt - lead.raw_data_offset if lead.has_raw else 0
            out.append(_Segment(pos, lead_b, meta, max(raw_len, 0), _row_bytes(layout, lead.interleaved), nxt))
            pos += LEAD_IN_SIZE + nxt
    return out


class TdmsByteReplayer:
    """Copies ``src`` to ``dst`` a few rows at a time, so ``dst`` stays a valid, growing TDMS file."""

    def __init__(self, src: Path, dst: Path, max_rows: int | None = None):
        self.src, self.dst = Path(src), Path(dst)
        self.segments = read_segments(self.src)
        if self.dst.exists():
            raise FileExistsError(self.dst)
        self.dst.touch()
        self.max_rows = max_rows
        self.rows_written = 0
        self._i = 0             # the segment being copied
        self._raw_done = 0      # raw bytes of that segment copied so far
        self._open = False      # True once its lead-in and metadata are on disk
        self._dst_seg_start = 0
        self.finished = False

    @property
    def row_bytes(self) -> int:
        return next((s.row_bytes for s in self.segments if s.row_bytes), 0)

    @property
    def total_rows(self) -> int:
        rb = self.row_bytes
        return sum(s.raw_len for s in self.segments) // rb if rb else 0

    def _start_segment(self, f, seg: _Segment, incomplete: bool):
        f.seek(0, os.SEEK_END)
        self._dst_seg_start = f.tell()
        lead = bytearray(seg.lead)
        if incomplete:
            lead[12:20] = struct.pack("<Q", INCOMPLETE_SEGMENT)
        f.write(bytes(lead) + seg.meta)
        self._open = True
        self._raw_done = 0

    def _close_segment(self, f, seg: _Segment):
        f.seek(self._dst_seg_start + 12)
        f.write(struct.pack("<Q", len(seg.meta) + self._raw_done))
        self._open = False
        self._i += 1

    def _truncated(self) -> bool:
        return self.max_rows is not None and self.rows_written >= self.max_rows

    def write_rows(self, n_rows: int) -> int:
        """Appends up to ``n_rows`` rows and returns the number of rows written."""
        if self.finished:
            return 0
        written = 0
        with open(self.dst, "r+b") as f, open(self.src, "rb") as src:
            while self._i < len(self.segments):
                seg = self.segments[self._i]
                if seg.raw_len == 0 or not seg.row_bytes:
                    # Metadata-only (or not row-structured), so copy it whole
                    if self._truncated() and seg.raw_len:
                        self._i += 1
                        continue
                    self._start_segment(f, seg, incomplete=False)
                    if seg.raw_len:
                        src.seek(seg.offset + LEAD_IN_SIZE + len(seg.meta))
                        f.seek(0, os.SEEK_END)
                        f.write(src.read(seg.raw_len))
                    self._open = False
                    self._i += 1
                    continue
                if not self._open:
                    if self._truncated():
                        self._i += 1
                        continue
                    self._start_segment(f, seg, incomplete=True)
                budget = n_rows - written
                if self.max_rows is not None:
                    budget = min(budget, self.max_rows - self.rows_written)
                rows_left = (seg.raw_len - self._raw_done) // seg.row_bytes
                k = min(budget, rows_left)
                if k > 0:
                    src.seek(seg.offset + LEAD_IN_SIZE + len(seg.meta) + self._raw_done)
                    f.seek(0, os.SEEK_END)
                    f.write(src.read(k * seg.row_bytes))
                    self._raw_done += k * seg.row_bytes
                    written += k
                    self.rows_written += k
                if self._raw_done + seg.row_bytes > seg.raw_len or self._truncated():
                    self._close_segment(f, seg)
                    continue
                break
            if self._i >= len(self.segments):
                self.finished = True
        return written
