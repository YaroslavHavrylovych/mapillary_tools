# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

"""
Read the metadata trailer that Insta360 cameras append to their .insv files:
the camera model, when the recording started, the camera clock time of every
frame and the GPS log.
"""

from __future__ import annotations

import dataclasses
import os
import statistics
import struct
import typing as T
from pathlib import Path

TRAILER_MAGIC = b"8db42d694ccc418790edff439fe026bf"
_TRAILER_TAIL_SIZE = 72
_RECORD_HEADER = struct.Struct("<HI")
_INDEX_RECORD = 0x0
_INDEX_ENTRY = struct.Struct("<HII")
CAMERA_INFO_RECORD = 0x101
FRAME_TIME_RECORD = 0x600
GPS_RECORD = 0x700
_GPS_ENTRY = struct.Struct("<QHcdcdcddd")

_FIELD_SERIAL = 1
_FIELD_MODEL = 2
_FIELD_START_MS = 36
_FIELD_OFFSET_STATE = 68
_FIELD_CALIBRATION_V1 = 5
_FIELD_CALIBRATION_V3 = 54
_FIELD_CALIBRATION_V6 = 111
_V1_VALUES_PER_LENS = 6
_V3_VALUES_PER_LENS = 19
_V6_VALUES_PER_LENS = 27

ProtobufValue = T.Union[int, float, bytes]


class Insta360ParserError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class GPSFix:
    """
    A GPS fix: time in Unix seconds on the clock of the GPS log, speed in meters
    per second and track (the course over ground) in degrees
    """

    time: float
    lat: float
    lon: float
    alt: float
    speed: float
    track: float


@dataclasses.dataclass(frozen=True)
class CalibrationFormat:
    """
    The layout of the lens calibration that stitching reads
    """

    version: int
    size: int
    lens_type: int | None = None
    frame_size: tuple[int, int] | None = None

    def describe(self) -> str:
        """
        >>> CalibrationFormat(3, 40, 71, (11904, 5952)).describe()
        'a v3 lens calibration of lens type 71 for 11904x5952'
        >>> CalibrationFormat(3, 56).describe()
        'an unreadable v3 lens calibration of 56 values'
        """
        if self.lens_type is None or self.frame_size is None:
            return (
                f"an unreadable v{self.version} lens calibration of {self.size} values"
            )
        width, height = self.frame_size
        return f"a v{self.version} lens calibration of lens type {self.lens_type} for {width}x{height}"


@dataclasses.dataclass(frozen=True)
class Insta360Metadata:
    model: str
    serial: str | None
    start_time: float | None
    frame_ticks: list[int]
    gps: list[GPSFix]
    offset_state: int = 0
    calibration: CalibrationFormat | None = None


def has_metadata_trailer(path: Path) -> bool:
    """
    Whether a file ends with an Insta360 metadata trailer
    """
    with path.open("rb") as fp:
        size = fp.seek(0, os.SEEK_END)
        if size < _TRAILER_TAIL_SIZE:
            return False
        fp.seek(size - len(TRAILER_MAGIC))
        return fp.read(len(TRAILER_MAGIC)) == TRAILER_MAGIC


def read_trailer_records(fp: T.BinaryIO) -> dict[int, bytes]:
    """
    The payloads of the trailer records by record type
    """
    size = fp.seek(0, os.SEEK_END)
    if size < _TRAILER_TAIL_SIZE:
        raise Insta360ParserError("Too small for an Insta360 metadata trailer")
    fp.seek(size - _TRAILER_TAIL_SIZE)
    tail = fp.read(_TRAILER_TAIL_SIZE)
    if tail[-len(TRAILER_MAGIC) :] != TRAILER_MAGIC:
        raise Insta360ParserError("No Insta360 metadata trailer found")
    (trailer_size,) = struct.unpack_from("<I", tail, 32)
    if not _TRAILER_TAIL_SIZE <= trailer_size <= size:
        raise Insta360ParserError("Corrupt Insta360 metadata trailer")
    fp.seek(size - trailer_size)
    return parse_trailer(fp.read(trailer_size))


def parse_trailer(trailer: bytes) -> dict[int, bytes]:
    indexed = _indexed_records(trailer)
    if indexed is not None:
        return indexed
    records: dict[int, bytes] = {}
    end = len(trailer) - _TRAILER_TAIL_SIZE
    while end > _RECORD_HEADER.size:
        header = end - _RECORD_HEADER.size
        record_type, length = _RECORD_HEADER.unpack_from(trailer, header)
        start = header - length
        if length == 0 or start < 0:
            break
        records.setdefault(record_type, trailer[start:header])
        end = start
    return records


def _indexed_records(trailer: bytes) -> dict[int, bytes] | None:
    """
    The records of a trailer that ends with an index record, else None
    """
    header = len(trailer) - _TRAILER_TAIL_SIZE - _RECORD_HEADER.size
    if header < 0:
        return None
    record_type, length = _RECORD_HEADER.unpack_from(trailer, header)
    if record_type != _INDEX_RECORD or length == 0 or length % _INDEX_ENTRY.size:
        return None
    start = header - length
    if start < 0:
        return None
    records: dict[int, bytes] = {}
    for record_id, size, offset in _INDEX_ENTRY.iter_unpack(trailer[start:header]):
        if size == 0 or offset + size > start:
            continue
        record_type = record_id if record_id >= 0x100 else record_id << 8
        records.setdefault(record_type, trailer[offset : offset + size])
    return records


def decode_protobuf(message: bytes) -> dict[int, ProtobufValue]:
    """
    Decode a protobuf message without its schema, keeping the first value of
    every field. Length-delimited values are returned as bytes

    >>> decode_protobuf(bytes([0x08, 0x96, 0x01, 0x12, 0x02, 0x58, 0x33]))
    {1: 150, 2: b'X3'}
    """
    fields: dict[int, ProtobufValue] = {}
    pos = 0
    while pos < len(message):
        key, pos = _read_varint(message, pos)
        value, pos = _read_value(message, pos, key & 7)
        fields.setdefault(key >> 3, value)
    return fields


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise Insta360ParserError("Truncated protobuf varint")
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def _read_value(buf: bytes, pos: int, wire_type: int) -> tuple[ProtobufValue, int]:
    if wire_type == 0:
        return _read_varint(buf, pos)
    if wire_type in (1, 5):
        fmt = "<d" if wire_type == 1 else "<f"
        end = pos + struct.calcsize(fmt)
        if end > len(buf):
            raise Insta360ParserError("Truncated protobuf field")
        return struct.unpack_from(fmt, buf, pos)[0], end
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        if pos + length > len(buf):
            raise Insta360ParserError("Truncated protobuf field")
        return buf[pos : pos + length], pos + length
    raise Insta360ParserError(f"Unsupported protobuf wire type {wire_type}")


def parse_gps(record: bytes) -> list[GPSFix]:
    """
    The fixes in the GPS log of a recording, in time order
    """
    entries = _gps_entries(record)
    if not entries:
        return []
    times = _spread_within_seconds([entry.time for entry in entries])
    entries = [dataclasses.replace(e, time=t) for e, t in zip(entries, times)]
    starts = [
        i
        for i, entry in enumerate(entries)
        if i == 0 or (entry.lat, entry.lon) != (entries[i - 1].lat, entries[i - 1].lon)
    ]
    intervals = [entries[b].time - entries[a].time for a, b in zip(starts, starts[1:])]
    usual = statistics.median(intervals) if intervals else 0.0
    fixes = []
    for start, end in zip(starts, [*starts[1:], len(entries)]):
        fixes.append(entries[start])
        last = entries[end - 1]
        if end - 1 > start and last.time - entries[start].time > 3 * usual:
            fixes.append(last)
    return sorted(fixes, key=lambda fix: fix.time)


def _gps_entries(record: bytes) -> list[GPSFix]:
    """
    The valid entries of a GPS log, in log order
    """
    entries = []
    usable = len(record) // _GPS_ENTRY.size * _GPS_ENTRY.size
    for entry in _GPS_ENTRY.iter_unpack(record[:usable]):
        seconds, millis, status, lat, north, lon, east, speed, track, alt = entry
        if status != b"A" or north not in (b"N", b"S") or east not in (b"E", b"W"):
            continue
        if not (0.0 <= lat <= 90.0 and 0.0 <= lon <= 180.0) or lat == lon == 0.0:
            continue
        entries.append(
            GPSFix(
                time=seconds + millis / 1000.0,
                lat=lat if north == b"N" else -lat,
                lon=lon if east == b"E" else -lon,
                alt=alt,
                speed=speed,
                track=track,
            )
        )
    return entries


def _spread_within_seconds(times: list[float]) -> list[float]:
    """
    Times of entries logged several times a second under a time that steps by
    seconds, spread evenly within each second

    >>> _spread_within_seconds([10.0, 10.0, 11.0, 11.0, 12.0])
    [10.0, 10.5, 11.0, 11.5, 12.0]
    """
    runs: list[list[int]] = []
    for i, time in enumerate(times):
        if runs and times[runs[-1][0]] == time:
            runs[-1].append(i)
        else:
            runs.append([i])
    per_second = max(1, int(statistics.median([len(run) for run in runs])))
    spread = list(times)
    for run in runs:
        for k, i in enumerate(run):
            spread[i] = times[i] + min(k, per_second - 1) / per_second
    return spread


def parse_frame_ticks(record: bytes) -> list[int]:
    usable = len(record) // 8 * 8
    return [tick for (tick,) in struct.iter_unpack("<Q", record[:usable])]


def extract_metadata(fp: T.BinaryIO) -> Insta360Metadata:
    """
    Read the metadata of an Insta360 .insv file from its trailer
    """
    records = read_trailer_records(fp)
    info = records.get(CAMERA_INFO_RECORD)
    if info is None:
        raise Insta360ParserError("No camera info found in the metadata trailer")
    fields = decode_protobuf(info)
    start_ms = fields.get(_FIELD_START_MS)
    offset_state = fields.get(_FIELD_OFFSET_STATE)
    return Insta360Metadata(
        model=_text(fields, _FIELD_MODEL),
        serial=_text(fields, _FIELD_SERIAL) or None,
        start_time=(
            start_ms / 1000.0 if isinstance(start_ms, int) and start_ms > 0 else None
        ),
        frame_ticks=parse_frame_ticks(records.get(FRAME_TIME_RECORD, b"")),
        gps=parse_gps(records.get(GPS_RECORD, b"")),
        offset_state=offset_state if isinstance(offset_state, int) else 0,
        calibration=parse_calibration_format(fields),
    )


def parse_calibration_format(
    fields: dict[int, ProtobufValue],
) -> CalibrationFormat | None:
    """
    The format of the lens calibration that stitching reads: v3 if the camera
    records it, else v6, else v1, or None if it records none of them
    """
    for version, field, values_per_lens in [
        (3, _FIELD_CALIBRATION_V3, _V3_VALUES_PER_LENS),
        (6, _FIELD_CALIBRATION_V6, _V6_VALUES_PER_LENS),
    ]:
        text = _text(fields, field)
        if text:
            size = 1 + 2 * values_per_lens + 1
            lens_ends = [1 + values_per_lens, 1 + 2 * values_per_lens]
            break
    else:
        text = _text(fields, _FIELD_CALIBRATION_V1)
        if not text:
            return None
        version = 1
        size = 1 + 2 * _V1_VALUES_PER_LENS + 3
        lens_ends = [size]

    values = text.split("_")
    unreadable = CalibrationFormat(version, len(values))
    if values[0] != "2" or len(values) != size:
        return unreadable
    try:
        numbers = [float(value) for value in values]
    except ValueError:
        return unreadable
    tails = {tuple(numbers[end - 3 : end]) for end in lens_ends}
    if len(tails) != 1:
        return unreadable
    [(width, height, lens_type)] = tails
    if not all(
        value.is_integer() and 0 < value for value in (width, height, lens_type)
    ):
        return unreadable
    return CalibrationFormat(
        version, len(values), int(lens_type), (int(width), int(height))
    )


def _text(fields: dict[int, ProtobufValue], field: int) -> str:
    value = fields.get(field)
    return value.decode("utf-8", "replace").strip() if isinstance(value, bytes) else ""
