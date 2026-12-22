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



@njit(cache=True, nogil=True, parallel=True)
def _scatter_kernel(rows, out, row_of, sign, col0):
    n, nch = rows.shape
    tile = 2048  # the threads share the data out in tiles of this many samples per channel
    for t in prange((n + tile - 1) // tile):
        r0 = t * tile
        r1 = min(r0 + tile, n)
        # We go through the file's data in the order it's stored (sample by sample, all channels of one sample
        # together). Going channel by channel within a tile instead read the same memory nch times over and was
        # 10 to 35% slower.
        for r in range(r0, r1):
            for c in range(nch):
                d = row_of[c]
                if d < 0:
                    continue
                out[d, col0 + r] = rows[r, c]
                if sign[c] < 0:
                    # The sample is stored first and then negated in out's dtype. Negating rows[r, c] directly
                    # would happen in the file's dtype, and then -32768 from an int16 file stays -32768 in an
                    # int32 block.
                    out[d, col0 + r] = -out[d, col0 + r]


def scatter(rows: np.ndarray, out: np.ndarray, row_of: np.ndarray, sign: np.ndarray, col0: int = 0):
    """Writes interleaved rows (n, nch) straight into their place in out: out[row_of[c], col0 + r] = rows[r, c].

    A channel with row_of[c] < 0 is dropped, and one with sign[c] < 0 is negated. So this does the
    deinterleave, the channel map and the polarity flip in a single pass over the data.
    """
    if rows.size:
        _scatter_kernel(rows, out, row_of, sign, col0)


def copy_rows(arr: np.ndarray, out: np.ndarray, row_of: np.ndarray, sign: np.ndarray, col0: int = 0):
    """The same as scatter(), but for data that's already one row per channel, arr (nch, n)."""
    n = arr.shape[1]
    for c, d in enumerate(row_of.tolist()):
        if d < 0:
            continue
        if sign[c] < 0:
            np.negative(arr[c], out=out[d, col0:col0 + n], dtype=out.dtype)
        else:
            out[d, col0:col0 + n] = arr[c]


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
        self._buf = bytearray()      # raw bytes of the latest read_into (reused, so we don't allocate per block)
        # Decoded samples (nch, m) that a read had to take but nobody asked for yet. This only happens with
        # non-interleaved data, which comes in whole chunks.
        self._pending: np.ndarray | None = None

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

    @property
    def sample_dtype(self) -> np.dtype:
        """The dtype read() returns for the data at the current position."""
        layout = self._layout or SegmentLayout()
        if layout.channels and layout.channels[0].daqmx and layout.channels[0].daqmx_raw_width \
                and any(c.daqmx_bit >= 0 for c in layout.channels):
            return np.dtype(np.uint8)  # digital lines come out as one 0/1 byte per sample
        return layout.dtype(self.fallback_dtype)

    def state(self) -> tuple:
        """Where the reader is in the file. Hand it to restore() to go back there."""
        return (self._seg_start, self._consumed, self._layout, self._seg_layout_done, self.samples_read, self._pending)

    def restore(self, state: tuple):
        (self._seg_start, self._consumed, self._layout, self._seg_layout_done, self.samples_read, self._pending) = state

    def read_into(self, out: np.ndarray, row_of: np.ndarray, sign: np.ndarray, n: int, col0: int = 0) -> int:
        """Reads up to ``n`` new samples straight into ``out``, and returns how many it wrote.

        Channel c of the file goes to out[row_of[c], col0:col0 + n] (negated if sign[c] < 0, dropped if
        row_of[c] < 0). The samples are the same ones read(n) would return, but they're written once, into
        their final place, instead of going through a bytes object and a per-file array first.
        """
        done = self._take_pending(n, out, row_of, sign, col0)
        if done < n:
            got = self._walk(n - done, mode="into", sink=(out, row_of, sign, col0 + done))
            done += min(got, n - done)
        return done

    def read_exact(self, n: int) -> np.ndarray | None:
        """Like read(n), but never returns more than ``n`` samples (read() can, for non-interleaved data)."""
        parts = []
        have = 0
        if self._pending is not None:
            parts.append(self._pending[:, :n])
            have = parts[0].shape[1]
            self._pending = self._pending[:, n:] if self._pending.shape[1] > n else None
        if have < n:
            a = self.read(n - have)
            if a is not None:
                if a.shape[1] > n - have:
                    a, self._pending = a[:, :n - have], a[:, n - have:]
                parts.append(a)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)

    def read(self, max_samples: int | None = None) -> np.ndarray | None:
        """Returns the new complete samples as an array of shape (n_channels, n), or None."""
        out = self._walk(max_samples, mode="read")
        if not out:
            return None
        return out[0] if len(out) == 1 else np.concatenate(out, axis=1)

    def skip(self, n_samples: int) -> int:
        """Moves past up to ``n_samples`` samples without decoding them, and returns how many it skipped."""
        done = 0
        if self._pending is not None:
            done = min(n_samples, self._pending.shape[1])
            self._pending = self._pending[:, done:] if self._pending.shape[1] > done else None
        if done < n_samples:
            done += self._walk(n_samples - done, mode="skip")
        return done

    def available(self, limit: int | None = None) -> int:
        """The number of complete samples per channel that are ready but haven't been read yet.

        With ``limit`` we stop counting once we've reached it, so the answer is only exact below the limit.
        That saves walking every remaining segment when all we need to know is whether a block is there.
        """
        held = self._pending.shape[1] if self._pending is not None else 0
        if limit is not None and held >= limit:
            return held
        return held + self._walk(None if limit is None else limit - held, mode="count")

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

    def _take_pending(self, n: int, out, row_of, sign, col0: int) -> int:
        if self._pending is None:
            return 0
        k = min(n, self._pending.shape[1])
        copy_rows(self._pending[:, :k], out, row_of, sign, col0)
        self._pending = self._pending[:, k:] if self._pending.shape[1] > k else None
        return k

    def _raw_into(self, f, nbytes: int, layout: SegmentLayout, dt: np.dtype, nch: int, interleaved: bool,
                  unit_samples: int, sink: tuple, done: int, want: int) -> bool:
        """Reads ``nbytes`` of raw data at the file position into the sink of read_into. False on a short read.

        ``done`` samples of this call are already in place, and ``want`` more are wanted.
        """
        out, row_of, sign, col0 = sink
        if row_of.shape[0] != nch:
            raise TdmsFormatError(f"the file has {nch} channels here, but {row_of.shape[0]} were expected")
        if len(self._buf) < nbytes:
            self._buf = bytearray(nbytes)  # a new one instead of a resize, which numpy views on the old one would block
        view = memoryview(self._buf)[:nbytes]
        if f.readinto(view) < nbytes:
            return False
        daqmx = bool(layout.channels and layout.channels[0].daqmx and layout.channels[0].daqmx_raw_width)
        if daqmx:
            width = layout.channels[0].daqmx_raw_width
            dense = (not any(c.daqmx_bit >= 0 for c in layout.channels) and width == nch * dt.itemsize
                     and [c.daqmx_byte_offset for c in layout.channels] == list(range(0, width, dt.itemsize)))
        else:
            dense = interleaved or nch == 1
        if dense:
            if not np.can_cast(dt, out.dtype, "safe"):
                raise TdmsFormatError(f"the data type changed to {dt} inside a block of {out.dtype}")
            scatter(np.frombuffer(view, dtype=dt).reshape(-1, nch), out, row_of, sign, col0 + done)
            return True
        # Everything else (digital lines, DAQmx rows with gaps, non-interleaved data) is decoded as before and
        # then copied row by row. Non-interleaved data comes in whole chunks, so we keep what wasn't asked for.
        arr = self._decode(bytes(view), layout, dt, nch, interleaved, unit_samples)
        if not np.can_cast(arr.dtype, out.dtype, "safe"):
            raise TdmsFormatError(f"the data type changed to {arr.dtype} inside a block of {out.dtype}")
        copy_rows(arr[:, :want], out, row_of, sign, col0 + done)
        if arr.shape[1] > want:
            self._pending = arr[:, want:]
        return True

    def _walk(self, budget: int | None, mode: str, sink: tuple | None = None):
        """Walks the file from the current position. ``mode`` is 'read', 'into', 'skip' or 'count'.

        'count' doesn't consume anything, since we restore the reader's state afterwards. 'into' is 'read'
        writing straight into the sink of read_into.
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
                            elif mode == "into":
                                f.seek(raw_start + self._consumed)
                                if not self._raw_into(f, nbytes, layout, dt, nch, lead.interleaved, unit_samples,
                                                      sink, total, budget - total):
                                    break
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
        if mode in ("skip", "into"):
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
