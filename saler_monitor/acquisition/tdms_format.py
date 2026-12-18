"""
Minimal support for the TDMS.
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LEAD_IN_SIZE = 28
TDMS_TAG = b"TDSm"
TDMS_VERSION = 4713

# Table-of-contents flags
TOC_METADATA = 1 << 1
TOC_NEW_OBJ_LIST = 1 << 2
TOC_RAW_DATA = 1 << 3
TOC_INTERLEAVED = 1 << 5
TOC_BIG_ENDIAN = 1 << 6
TOC_DAQMX_RAW = 1 << 7

INCOMPLETE_SEGMENT = 0xFFFFFFFFFFFFFFFF
NO_RAW_DATA = 0xFFFFFFFF
SAME_RAW_INDEX = 0x00000000
DAQMX_FORMAT_SCALER = 0x00001269  # NI documents this as "0x69120000" (bytes 69 12 00 00)
DAQMX_DIGITAL_SCALER = 0x0000126A

# tdsDataType codes -> numpy dtype (only the fixed-size types)
TDS_TYPES = {
    1: np.dtype("<i1"), 2: np.dtype("<i2"), 3: np.dtype("<i4"), 4: np.dtype("<i8"),
    5: np.dtype("<u1"), 6: np.dtype("<u2"), 7: np.dtype("<u4"), 8: np.dtype("<u8"),
    9: np.dtype("<f4"), 10: np.dtype("<f8"), 0x21: np.dtype("<u1"),
}
TDS_STRING = 0x20
TDS_BOOL = 0x21
TDS_TIMESTAMP = 0x44
TDS_DAQMX_RAW = 0xFFFFFFFF
TDMS_EPOCH_OFFSET = 2082844800  # seconds from 1904-01-01 (TDMS timestamps) to 1970-01-01 (Unix epoch)
NUMPY_TO_TDS = {v: k for k, v in TDS_TYPES.items() if k != 0x21}


class TdmsFormatError(RuntimeError):
    pass


@dataclass
class LeadIn:
    toc: int
    version: int
    next_segment_offset: int  # bytes after the lead-in to the next segment (INCOMPLETE_SEGMENT if unknown)
    raw_data_offset: int      # bytes after the lead-in to the start of raw data

    @property
    def has_metadata(self) -> bool:
        return bool(self.toc & TOC_METADATA)

    @property
    def has_raw(self) -> bool:
        return bool(self.toc & TOC_RAW_DATA)

    @property
    def interleaved(self) -> bool:
        return bool(self.toc & TOC_INTERLEAVED)


def parse_lead_in(buf: bytes) -> LeadIn:
    if len(buf) < LEAD_IN_SIZE:
        raise TdmsFormatError("short lead-in")
    if buf[:4] != TDMS_TAG:
        raise TdmsFormatError(f"bad segment tag {buf[:4]!r}")
    toc, version, nxt, raw = struct.unpack_from("<IIQQ", buf, 4)
    if toc & TOC_BIG_ENDIAN:
        raise TdmsFormatError("big-endian TDMS is not supported")
    return LeadIn(toc, version, nxt, raw)


@dataclass
class ChannelLayout:
    path: str
    dtype: np.dtype | None
    n_values: int
    daqmx: bool = False
    daqmx_raw_width: int = 0  # bytes per interleaved "row" of a raw buffer
    daqmx_byte_offset: int = 0
    daqmx_bit: int = -1       # for a digital-line scaler, the bit within the byte at daqmx_byte_offset (-1 = analog)
    properties: dict = field(default_factory=dict)


@dataclass
class SegmentLayout:
    """The raw-data channels of a segment, in on-disk order."""
    channels: list[ChannelLayout] = field(default_factory=list)
    file_properties: dict = field(default_factory=dict)
    object_properties: dict = field(default_factory=dict)  # path -> properties set in this segment

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    def itemsize(self, fallback: np.dtype | None = None) -> int:
        dts = {c.dtype for c in self.channels if c.dtype is not None}
        if len(dts) == 1:
            return dts.pop().itemsize
        if not dts and fallback is not None:
            return np.dtype(fallback).itemsize
        raise TdmsFormatError(f"mixed or unknown channel dtypes: {dts}")

    def dtype(self, fallback=None) -> np.dtype:
        dts = {c.dtype for c in self.channels if c.dtype is not None}
        if len(dts) == 1:
            return dts.pop()
        if fallback is not None:
            return np.dtype(fallback)
        raise TdmsFormatError("cannot determine data type")


class _Cursor:
    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0

    def take(self, fmt: str):
        vals = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += struct.calcsize(fmt)
        return vals if len(vals) > 1 else vals[0]

    def string(self) -> str:
        n = self.take("<I")
        s = self.buf[self.pos:self.pos + n].decode("utf-8", errors="replace")
        self.pos += n
        return s

    def value(self, tds_type: int):
        if tds_type == TDS_STRING:
            return self.string()
        if tds_type == TDS_TIMESTAMP:
            frac, secs = self.take("<Qq")
            return secs + frac / 2**64  # seconds since 1904-01-01 UTC
        if tds_type == TDS_BOOL:
            return bool(self.take("<B"))
        dt = TDS_TYPES.get(tds_type)
        if dt is None:
            raise TdmsFormatError(f"unsupported property type 0x{tds_type:x}")
        v = np.frombuffer(self.buf, dtype=dt, count=1, offset=self.pos)[0]
        self.pos += dt.itemsize
        return v.item()


def parse_metadata(buf: bytes, lead: LeadIn, previous: SegmentLayout | None) -> SegmentLayout:
    """Parses a segment's metadata block, given the layout of the previous segment."""
    prev_by_path = {c.path: c for c in previous.channels} if previous else {}
    if lead.toc & TOC_NEW_OBJ_LIST or previous is None:
        layout = SegmentLayout(channels=[], file_properties=dict(previous.file_properties) if previous else {})
    else:
        layout = SegmentLayout(channels=[ChannelLayout(**vars(c)) for c in previous.channels],
                               file_properties=dict(previous.file_properties))
    cur = _Cursor(buf)
    n_obj = cur.take("<I")
    for _ in range(n_obj):
        path = cur.string()
        idx_len = cur.take("<I")
        chan: ChannelLayout | None = None
        if idx_len == NO_RAW_DATA:
            pass
        elif idx_len == SAME_RAW_INDEX:
            old = prev_by_path.get(path)
            if old is None:
                raise TdmsFormatError(f"'same index' for unknown object {path}")
            chan = ChannelLayout(**vars(old))
        elif idx_len in (DAQMX_FORMAT_SCALER, DAQMX_DIGITAL_SCALER):
            _dtype, _dim, n_values = cur.take("<IIQ")
            n_scalers = cur.take("<I")
            byte_offset = 0
            bit = -1
            daqmx_type = None
            for i in range(n_scalers):
                if idx_len == DAQMX_DIGITAL_SCALER:
                    # a digital line scaler is 17 bytes, and its offset is in bits
                    daqmx_type, _buf_idx, bit_off, _bitmap, _scale_id = cur.take("<IIIBI")
                    off, b = bit_off // 8, bit_off % 8
                else:
                    daqmx_type, _buf_idx, off, _bitmap, _scale_id = cur.take("<IIIII")
                    b = -1
                if i == 0:
                    byte_offset, bit = off, b
            n_widths = cur.take("<I")
            widths = [cur.take("<I") for _ in range(n_widths)]
            # data type codes: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 u64, 7 i64
            dmap = {0: "<u1", 1: "<i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4", 6: "<u8", 7: "<i8"}
            dt = np.dtype(dmap[daqmx_type]) if daqmx_type in dmap else None
            chan = ChannelLayout(path, dt, n_values, daqmx=True,
                                 daqmx_raw_width=widths[0] if widths else 0, daqmx_byte_offset=byte_offset,
                                 daqmx_bit=bit)
        else:
            tds_type, _dim, n_values = cur.take("<IIQ")
            if tds_type == TDS_STRING:
                cur.take("<Q")  # total size in bytes
            chan = ChannelLayout(path, TDS_TYPES.get(tds_type), n_values)
        n_props = cur.take("<I")
        props = {}
        for _ in range(n_props):
            name = cur.string()
            ptype = cur.take("<I")
            props[name] = cur.value(ptype)
        if path == "/":
            layout.file_properties.update(props)
        if props:
            layout.object_properties.setdefault(path, {}).update(props)
        if chan is not None:
            old = prev_by_path.get(path)
            chan.properties = {**(old.properties if old else {}), **props}
            for i, c in enumerate(layout.channels):
                if c.path == path:
                    layout.channels[i] = chan
                    break
            else:
                layout.channels.append(chan)
        else:
            # The object is listed with no raw data in this segment, so we drop it from the raw layout
            layout.channels = [c for c in layout.channels if c.path != path]
    if any(c.daqmx for c in layout.channels):
        offs = [c.daqmx_byte_offset for c in layout.channels]
        layout.channels = [c for _, c in sorted(zip(offs, layout.channels), key=lambda t: t[0])]
    return layout


# --------------------------------------------------------------------------------------
# Writer (mock DAQ and tests)
# --------------------------------------------------------------------------------------

def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _pack_property(name: str, value) -> bytes:
    out = _pack_string(name)
    if isinstance(value, bool):
        return out + struct.pack("<IB", TDS_BOOL, int(value))
    if isinstance(value, (int, np.integer)):
        return out + struct.pack("<Iq", 4, int(value))
    if isinstance(value, (float, np.floating)):
        return out + struct.pack("<Id", 10, float(value))
    return out + struct.pack("<I", TDS_STRING) + _pack_string(str(value))


def _obj_path(group: str | None = None, channel: str | None = None) -> str:
    if group is None:
        return "/"
    g = "/'" + group.replace("'", "''") + "'"
    return g if channel is None else g + "/'" + channel.replace("'", "''") + "'"


class TdmsStreamWriter:
    """Append-only writer for one group of channels that all have the same type.
    We open and close the file on every call, so another process (the monitor)
    can read it between writes, and on Windows also rename or delete it.
    """

    def __init__(self, path: str | os.PathLike, group: str, channels: list[str], dtype,
                 interleaved: bool = True, file_properties: dict | None = None,
                 channel_properties: dict | None = None, segment_mode: str = "segments"):
        self.path = Path(path)
        self.group = group
        self.channels = list(channels)
        self.dtype = np.dtype(dtype).newbyteorder("<")
        if self.dtype not in NUMPY_TO_TDS:
            raise ValueError(f"unsupported dtype {dtype}")
        self.interleaved = interleaved
        self.file_properties = file_properties or {}
        self.channel_properties = channel_properties or {}
        if segment_mode not in ("segments", "growing"):
            raise ValueError(segment_mode)
        self.segment_mode = segment_mode
        self._first = True
        self._growing_seg_start = None
        self._growing_meta_len = 0
        self._growing_raw_bytes = 0
        if self.path.exists():
            raise FileExistsError(self.path)

    def _metadata(self, n_values: int, with_props: bool) -> bytes:
        objs = []
        tds = NUMPY_TO_TDS[self.dtype]
        if with_props:
            props = b"".join(_pack_property(k, v) for k, v in self.file_properties.items())
            objs.append(_pack_string("/") + struct.pack("<II", NO_RAW_DATA, len(self.file_properties)) + props)
            objs.append(_pack_string(_obj_path(self.group)) + struct.pack("<II", NO_RAW_DATA, 0))
        for ch in self.channels:
            p = self.channel_properties if with_props else {}
            body = _pack_string(_obj_path(self.group, ch))
            body += struct.pack("<IIIQ", 20, tds, 1, n_values)
            body += struct.pack("<I", len(p)) + b"".join(_pack_property(k, v) for k, v in p.items())
            objs.append(body)
        return struct.pack("<I", len(objs)) + b"".join(objs)

    def write(self, data: np.ndarray) -> None:
        data = np.asarray(data)
        if data.ndim == 1:
            data = data[None, :]
        if data.shape[0] != len(self.channels):
            raise ValueError(f"expected {len(self.channels)} channels, got {data.shape[0]}")
        data = data.astype(self.dtype, copy=False)
        n = data.shape[1]
        raw = (np.ascontiguousarray(data.T) if self.interleaved else np.ascontiguousarray(data)).tobytes()
        toc = TOC_METADATA | TOC_NEW_OBJ_LIST | TOC_RAW_DATA | (TOC_INTERLEAVED if self.interleaved else 0)

        if self.segment_mode == "segments":
            meta = self._metadata(n, self._first)
            lead = TDMS_TAG + struct.pack("<IIQQ", toc, TDMS_VERSION, len(meta) + len(raw), len(meta))
            with open(self.path, "ab") as f:
                f.write(lead + meta + raw)
            self._first = False
            return

        # Growing mode is a single segment whose length keeps increasing.
        if not self.interleaved:
            raise ValueError("growing mode requires interleaved data")
        if self._first:
            # n_values in the index is one row, and readers compute chunks = raw size / chunk size.
            meta = self._metadata(1, True)
            lead = TDMS_TAG + struct.pack("<IIQQ", toc, TDMS_VERSION, INCOMPLETE_SEGMENT, len(meta))
            with open(self.path, "ab") as f:
                self._growing_seg_start = f.tell()
                f.write(lead + meta + raw)
            self._growing_meta_len = len(meta)
            self._growing_raw_bytes = len(raw)
            self._first = False
            return
        with open(self.path, "ab") as f:
            f.write(raw)
        self._growing_raw_bytes += len(raw)

    def close(self) -> None:
        """In growing mode, writes the segment's real length."""
        if self.segment_mode == "growing" and self._growing_seg_start is not None:
            with open(self.path, "r+b") as f:
                f.seek(self._growing_seg_start + 12)
                f.write(struct.pack("<Q", self._growing_meta_len + self._growing_raw_bytes))
            self._growing_seg_start = None


class DaqmxDigitalWriter:
    """A growing DAQ digital-input log emulator.
    """

    def __init__(self, path: str | os.PathLike, task: str, device: str, lines: list[int],
                 width_bytes: int = 4, file_properties: dict | None = None):
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        if any(not 0 <= ln < 8 * width_bytes for ln in lines):
            raise ValueError(f"lines must lie in 0..{8 * width_bytes - 1}")
        self.task, self.device, self.lines = task, device, list(lines)
        self.width = int(width_bytes)
        self.file_properties = file_properties or {}
        self._seg_start = None
        self._meta_len = 0
        self._raw_bytes = 0

    def channel_name(self, line: int) -> str:
        return f"{self.device}/port0/line{line}"

    def _metadata(self) -> bytes:
        props = b"".join(_pack_property(k, v) for k, v in self.file_properties.items())
        objs = [_pack_string("/") + struct.pack("<II", NO_RAW_DATA, len(self.file_properties)) + props,
                _pack_string(_obj_path(self.task)) + struct.pack("<II", NO_RAW_DATA, 0)]
        for ln in self.lines:
            body = _pack_string(_obj_path(self.task, self.channel_name(ln)))
            # The raw index is type, dimension, chunk size (one row), one digital line scaler, raw widths
            body += struct.pack("<IIIQ", DAQMX_DIGITAL_SCALER, TDS_DAQMX_RAW, 1, 1)
            body += struct.pack("<I", 1) + struct.pack("<IIIBI", 0, 0, ln, 0, 0)  # u8, buffer 0, bit offset
            body += struct.pack("<II", 1, self.width)
            ch_props = {"NI_ChannelName": self.channel_name(ln)}
            body += struct.pack("<I", len(ch_props)) + b"".join(_pack_property(k, v) for k, v in ch_props.items())
            objs.append(body)
        return struct.pack("<I", len(objs)) + b"".join(objs)

    def pack(self, bits: np.ndarray) -> bytes:
        """Packs (n_lines, n) 0/1 values, in the order of ``lines``, into raw rows."""
        bits = np.asarray(bits)
        if bits.ndim == 1:
            bits = bits[None, :]
        if bits.shape[0] != len(self.lines):
            raise ValueError(f"expected {len(self.lines)} lines, got {bits.shape[0]}")
        rows = np.zeros((bits.shape[1], self.width), dtype=np.uint8)
        for ln, b in zip(self.lines, bits):
            rows[:, ln // 8] |= ((np.asarray(b) > 0).astype(np.uint8) << (ln % 8))
        return rows.tobytes()

    def write(self, bits: np.ndarray) -> None:
        raw = self.pack(bits)
        if self._seg_start is None:
            meta = self._metadata()
            # 0xAE, the same flags as the real DAQ logs
            toc = TOC_METADATA | TOC_NEW_OBJ_LIST | TOC_RAW_DATA | TOC_INTERLEAVED | TOC_DAQMX_RAW
            lead = TDMS_TAG + struct.pack("<IIQQ", toc, TDMS_VERSION, INCOMPLETE_SEGMENT, len(meta))
            with open(self.path, "ab") as f:
                self._seg_start = f.tell()
                f.write(lead + meta + raw)
            self._meta_len, self._raw_bytes = len(meta), len(raw)
            return
        with open(self.path, "ab") as f:
            f.write(raw)
        self._raw_bytes += len(raw)

    def close(self) -> None:
        """Writes the segment's real length."""
        if self._seg_start is not None:
            with open(self.path, "r+b") as f:
                f.seek(self._seg_start + 12)
                f.write(struct.pack("<Q", self._meta_len + self._raw_bytes))
            self._seg_start = None
