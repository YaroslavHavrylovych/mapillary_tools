# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

import io
import struct

import pytest
from mapillary_tools.insta360 import insta360_parser

from .insta360_fixtures import (
    camera_info,
    frame_ticks,
    gps_record,
    START_TIME,
    trailer,
    varint,
)


def _records() -> dict:
    return {
        insta360_parser.CAMERA_INFO_RECORD: camera_info("Insta360 X3"),
        insta360_parser.FRAME_TIME_RECORD: frame_ticks([10, 20, 30]),
        insta360_parser.GPS_RECORD: gps_record(
            [(START_TIME, 47.0, 8.5), (START_TIME + 1, 47.001, 8.5)]
        ),
    }


@pytest.mark.parametrize("indexed", [False, True])
def test_read_trailer_records(indexed: bool):
    records = _records()
    fp = io.BytesIO(b"video data" + trailer(records, indexed=indexed))
    assert insta360_parser.read_trailer_records(fp) == records


@pytest.mark.parametrize("indexed", [False, True])
def test_extract_metadata(indexed: bool):
    fp = io.BytesIO(b"video data" + trailer(_records(), indexed=indexed))

    metadata = insta360_parser.extract_metadata(fp)

    assert metadata.model == "Insta360 X3"
    assert metadata.serial == "IAQEB0000000001"
    assert metadata.start_time == START_TIME
    assert metadata.frame_ticks == [10, 20, 30]
    assert [(fix.time, fix.lat, fix.lon) for fix in metadata.gps] == [
        (START_TIME, 47.0, 8.5),
        (START_TIME + 1, 47.001, 8.5),
    ]


def test_extract_metadata_without_optional_records():
    records = {
        insta360_parser.CAMERA_INFO_RECORD: camera_info("Insta360 X3", start_ms=0)
    }
    metadata = insta360_parser.extract_metadata(io.BytesIO(trailer(records)))
    assert metadata.start_time is None
    assert metadata.frame_ticks == []
    assert metadata.gps == []
    assert metadata.offset_state == 0


def test_extract_offset_state():
    records = {
        insta360_parser.CAMERA_INFO_RECORD: camera_info("Insta360 X3", offset_state=6)
    }
    metadata = insta360_parser.extract_metadata(io.BytesIO(trailer(records)))
    assert metadata.offset_state == 6


def test_no_trailer():
    with pytest.raises(insta360_parser.Insta360ParserError):
        insta360_parser.read_trailer_records(io.BytesIO(bytes(100)))
    with pytest.raises(insta360_parser.Insta360ParserError):
        insta360_parser.read_trailer_records(io.BytesIO(b"tiny"))


def test_corrupt_trailer_length():
    data = bytearray(trailer(_records()))
    struct.pack_into("<I", data, len(data) - 40, len(data) + 1)
    with pytest.raises(insta360_parser.Insta360ParserError):
        insta360_parser.read_trailer_records(io.BytesIO(bytes(data)))


def test_no_camera_info():
    records = {insta360_parser.GPS_RECORD: b""}
    with pytest.raises(insta360_parser.Insta360ParserError):
        insta360_parser.extract_metadata(io.BytesIO(trailer(records)))


def test_has_metadata_trailer(tmp_path):
    with_trailer = tmp_path / "VID_00_001.insv"
    with_trailer.write_bytes(b"video" + trailer(_records()))
    without_trailer = tmp_path / "VID_10_001.insv"
    without_trailer.write_bytes(bytes(1000))
    tiny = tmp_path / "tiny.insv"
    tiny.write_bytes(b"x")

    assert insta360_parser.has_metadata_trailer(with_trailer)
    assert not insta360_parser.has_metadata_trailer(without_trailer)
    assert not insta360_parser.has_metadata_trailer(tiny)


def test_decode_protobuf():
    message = (
        varint(1 << 3)
        + varint(300)
        + varint(2 << 3 | 1)
        + struct.pack("<d", 1.5)
        + varint(3 << 3 | 5)
        + struct.pack("<f", 2.5)
        + varint(4 << 3 | 2)
        + varint(2)
        + b"X5"
        + varint(1 << 3)
        + varint(7)
    )
    assert insta360_parser.decode_protobuf(message) == {
        1: 300,
        2: 1.5,
        3: 2.5,
        4: b"X5",
    }


@pytest.mark.parametrize(
    "message",
    [
        bytes([0x08, 0x96]),
        varint(4 << 3 | 2) + varint(10) + b"X5",
        varint(2 << 3 | 1) + b"\x00",
        varint(1 << 3 | 3),
    ],
)
def test_decode_invalid_protobuf(message: bytes):
    with pytest.raises(insta360_parser.Insta360ParserError):
        insta360_parser.decode_protobuf(message)


def test_parse_gps_spreads_entries_within_their_second():
    fixes = [
        (START_TIME, 47.0, 8.5),
        (START_TIME, 47.0, 8.5),
        (START_TIME, 47.0001, 8.5),
        (START_TIME, 47.0001, 8.5),
        (START_TIME + 1, 47.0002, 8.5),
        (START_TIME + 1, 47.0002, 8.5),
        (START_TIME + 1, 47.0003, 8.5),
        (START_TIME + 1, 47.0003, 8.5),
    ]
    parsed = insta360_parser.parse_gps(gps_record(fixes))
    assert [(fix.time - START_TIME, fix.lat) for fix in parsed] == [
        (0.0, 47.0),
        (0.5, 47.0001),
        (1.0, 47.0002),
        (1.5, 47.0003),
    ]


def test_parse_gps_keeps_the_end_of_a_stop():
    fixes = [(START_TIME + i, 47.0 + 0.0001 * i, 8.5) for i in range(3)]
    fixes += [(START_TIME + 3 + i, 47.0003, 8.5) for i in range(10)]
    fixes += [(START_TIME + 13, 47.0004, 8.5)]
    parsed = insta360_parser.parse_gps(gps_record(fixes))
    assert [fix.time - START_TIME for fix in parsed] == [0, 1, 2, 3, 12, 13]


def test_parse_gps_skips_invalid_entries():
    valid = gps_record([(START_TIME, -33.9, -70.6)])
    no_fix = bytearray(gps_record([(START_TIME + 1, 1.0, 1.0)]))
    no_fix[10:11] = b"V"
    null_island = gps_record([(START_TIME + 2, 0.0, 0.0)])
    parsed = insta360_parser.parse_gps(valid + bytes(no_fix) + null_island + valid[:20])
    assert [(fix.lat, fix.lon) for fix in parsed] == [(-33.9, -70.6)]


def test_parse_frame_ticks():
    assert insta360_parser.parse_frame_ticks(frame_ticks([1, 2]) + b"\x00") == [1, 2]
