"""Incremental reader for TDMS files that another process is still writing.

I think this is outdated at this point, but initially wanted the option to read while we 
write to help with time. Dropped this option for fear it would corrupt the data.
Technically I think it works, but PLEASE DO NOT TRY.

Plan to remove this in future versions

"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from numba import njit, prange

from .tdms_format import (INCOMPLETE_SEGMENT, LEAD_IN_SIZE, ChannelLayout, LeadIn, SegmentLayout,
                          TdmsFormatError, parse_lead_in, parse_metadata)


_CHANNEL_PATH_RE = re.compile(r"^/'((?:[^']|'')*)'/'((?:[^']|'')*)'$")


@njit(cache=True, nogil=True, parallel=True)
def _deinterleave_kernel(rows, out):
    n, nch = rows.shape
    tile = 2048  # a tile of rows stays in cache while we scatter it into the channels
    for t in prange((n + tile - 1) // tile):
        r0 = t * tile
        r1 = min(r0 + tile, n)
        for c in range(nch):
            for r in range(r0, r1):
                out[c, r] = rows[r, c]


def deinterleave(rows: np.ndarray) -> np.ndarray:
    """Returns rows.T as a new (nch, n) array, like ``rows.T.copy()`` but faster."""
    out = np.empty((rows.shape[1], rows.shape[0]), dtype=rows.dtype)
    if rows.size:
        _deinterleave_kernel(np.ascontiguousarray(rows), out)
    return out

class TdmsStreamReader:
    def __init__(self, path: str | os.PathLike, fallback_dtype="int16", fallback_channels: int | None = None):
        self.path = Path(path)
        self.fallback_dtype = np.dtype(fallback_dtype)
        self.fallback_channels = fallback_channels
        self._seg_start = 0          # file offset of the current segment's lead-in
        self._consumed = 0           # raw bytes of the current segment we've already returned or skipped
        self._layout: SegmentLayout | None = None      # layout from the latest metadata we parsed
        self._seg_layout_done = False  # we've applied the current segment's metadata
        self.samples_read = 0        # total samples per channel returned or skipped so far
        self.error: str | None = None

    # -- public ------------------------------------------------------------------------------
    @property
    def layout(self) -> SegmentLayout | None:
        return self._layout

    @property
    def file_properties(self) -> dict:
        return self._layout.file_properties if self._layout else {}

    @property
    def n_channels(self) -> int | None:
        if self._layout and self._layout.n_channels:
            return self._layout.n_channels
        return self.fallback_channels

    @property
    def channel_names(self) -> list[str]:
        if not self._layout:
            return []
        return [c.path.split("/")[-1].strip("'") for c in self._layout.channels]

    @property
    def channel_paths(self) -> list[str]:
        """Full channel names, e.g. '<card>/port0/line0'."""
        if not self._layout:
            return []
        out = []
        for c in self._layout.channels:
            m = _CHANNEL_PATH_RE.match(c.path)
            out.append(m[2].replace("''", "'") if m else c.path)
        return out

    def read(self, max_samples: int | None = None) -> np.ndarray | None:
        """Returns the new complete samples as an array of shape (n_channels, n), or None."""
        out = self._walk(max_samples, mode="read")
        if not out:
            return None
        return out[0] if len(out) == 1 else np.concatenate(out, axis=1)

    def skip(self, n_samples: int) -> int:
        """Moves past up to ``n_samples`` samples without decoding them, and returns how many it skipped."""
        return self._walk(n_samples, mode="skip")

    def available(self) -> int:
        """The number of complete samples per channel that are ready but haven't been read yet."""
        return self._walk(None, mode="count")

    def probe(self) -> bool:
        """Parses the first segment's metadata (if it's there) without consuming any data."""
        if self._layout is None:
            self._walk(None, mode="count")
        return self._layout is not None

    # -- internals ---------------------------------------------------------------------------
    def _frame_bytes(self, layout: SegmentLayout) -> tuple[int, np.dtype, int]:
        nch = layout.n_channels or self.fallback_channels
        if not nch:
            raise TdmsFormatError("unknown channel count")
        if layout.channels and layout.channels[0].daqmx and layout.channels[0].daqmx_raw_width:
            dt = layout.dtype(self.fallback_dtype)
            return layout.channels[0].daqmx_raw_width, dt, nch
        dt = layout.dtype(self.fallback_dtype)
        return nch * dt.itemsize, dt, nch

    def _walk(self, budget: int | None, mode: str):
        """Walks the file from the current position. ``mode`` is 'read', 'skip' or 'count'.

        'count' doesn't consume anything, since we restore the reader's state afterwards.
        """
        saved = (self._seg_start, self._consumed, self._layout, self._seg_layout_done, self.samples_read)
        chunks: list[np.ndarray] = []
        total = 0
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return chunks if mode == "read" else 0
        try:
            with open(self.path, "rb") as f:
                while budget is None or total < budget:
                    if self._seg_start + LEAD_IN_SIZE > size:
                        break
                    f.seek(self._seg_start)
                    lead = parse_lead_in(f.read(LEAD_IN_SIZE))
                    raw_start = self._seg_start + LEAD_IN_SIZE + lead.raw_data_offset
                    if lead.next_segment_offset == INCOMPLETE_SEGMENT:
                        seg_end, complete = size, False
                    else:
                        seg_end = self._seg_start + LEAD_IN_SIZE + lead.next_segment_offset
                        complete = seg_end <= size
                        seg_end = min(seg_end, size)
                    if not self._seg_layout_done:
                        if lead.has_metadata:
                            if raw_start > size:
                                break  # the metadata isn't fully written yet
                            f.seek(self._seg_start + LEAD_IN_SIZE)
                            meta = f.read(lead.raw_data_offset)
                            self._layout = self._apply_metadata(parse_metadata(meta, lead, self._layout))
                        self._seg_layout_done = True
                    if lead.has_raw:
                        layout = self._layout or SegmentLayout()
                        frame, dt, nch = self._frame_bytes(layout)
                        if lead.interleaved or nch <= 1 or layout.channels and layout.channels[0].daqmx:
                            unit, unit_samples = frame, 1
                        else:
                            # non-interleaved data comes in whole chunks only (each channel block-contiguous)
                            unit_samples = layout.channels[0].n_values
                            unit = frame * unit_samples
                        raw_len = max(seg_end - raw_start, 0)
                        n_units = (raw_len - self._consumed) // unit
                        if budget is not None:
                            n_units = min(n_units, -(-(budget - total) // unit_samples))
                        if n_units > 0:
                            nbytes = n_units * unit
                            if mode == "read":
                                f.seek(raw_start + self._consumed)
                                buf = f.read(nbytes)
                                if len(buf) < nbytes:
                                    break
                                chunks.append(self._decode(buf, layout, dt, nch, lead.interleaved, unit_samples))
                            self._consumed += nbytes
                            total += n_units * unit_samples
                        if not (complete and raw_len - self._consumed < unit):
                            break  # the segment is still growing, or the budget ran out inside it
                    elif not complete:
                        break
                    # Move on to the next segment
                    self._seg_start = self._seg_start + LEAD_IN_SIZE + lead.next_segment_offset
                    self._consumed = 0
                    self._seg_layout_done = False
        except TdmsFormatError as exc:
            self.error = f"{self.path.name}: {exc}"
        except (PermissionError, OSError) as exc:  # the file is being rotated or is locked
            self.error = f"{self.path.name}: {exc}"
        if mode == "count":
            layout_after = self._layout
            (self._seg_start, self._consumed, self._layout, self._seg_layout_done, self.samples_read) = saved
            if self._layout is None:
                self._layout = layout_after  # but keep what we learned about the layout
                self._seg_layout_done = False
            return total
        self.samples_read += total
        if mode == "skip":
            return total
        return chunks

    def _apply_metadata(self, new: SegmentLayout) -> SegmentLayout:
        """Keeps the raw-data layout across a segment that lists every channel as "no raw data".
        """
        old = self._layout
        if new.channels or old is None or not old.channels:
            return new
        chans = [ChannelLayout(**{**vars(c), "properties": {**c.properties, **new.object_properties.get(c.path, {})}})
                 for c in old.channels]
        return SegmentLayout(channels=chans, file_properties={**old.file_properties, **new.file_properties},
                             object_properties=new.object_properties)

    @staticmethod
    def _decode(buf: bytes, layout: SegmentLayout, dt: np.dtype, nch: int, interleaved: bool,
                unit_samples: int) -> np.ndarray:
        if layout.channels and layout.channels[0].daqmx and layout.channels[0].daqmx_raw_width:
            width = layout.channels[0].daqmx_raw_width
            offs = [c.daqmx_byte_offset for c in layout.channels]
            if any(c.daqmx_bit >= 0 for c in layout.channels):
                # for digital lines, each channel is one bit of the raw row
                rows = np.frombuffer(buf, dtype=np.uint8).reshape(-1, width)
                out = np.empty((nch, rows.shape[0]), dtype=np.uint8)
                for i, c in enumerate(layout.channels):
                    out[i] = (rows[:, c.daqmx_byte_offset] >> max(c.daqmx_bit, 0)) & 1
                return out
            if width == nch * dt.itemsize and offs == list(range(0, width, dt.itemsize)):
                # densely packed rows are just a plain interleaved array
                return deinterleave(np.frombuffer(buf, dtype=dt).reshape(-1, nch))
            rows = np.frombuffer(buf, dtype=np.uint8).reshape(-1, width)
            out = np.empty((nch, rows.shape[0]), dtype=dt)
            for i, off in enumerate(offs):
                out[i] = rows[:, off:off + dt.itemsize].copy().view(dt).ravel()
            return out
        arr = np.frombuffer(buf, dtype=dt)
        if interleaved or nch == 1:
            return deinterleave(arr.reshape(-1, nch))
        return arr.reshape(-1, nch, unit_samples).transpose(1, 0, 2).reshape(nch, -1).copy()
