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


# Made-up calibrations in the layouts that an X5 (v6, v3 and v1), an X3 (v3)
# and a ONE X2 (v1) record
X5_V6 = "2_2.0_4300.0_4300.0_2700.0_2700.0_0.1_-0.1_90.0_0.0_0.0_0.0_0.2_1.3_0.5_-5.5_0.0_-0.0003_-0.0003_0.002_0.01_-0.001_-0.003_-0.007_-0.02_10752_5376_113_2.0_4300.0_4300.0_8050.0_2700.0_0.5_0.1_89.5_0.0004_0.0002_-0.03_0.2_1.4_0.1_-5.0_0.0_-0.001_-0.001_-0.007_0.009_0.003_-0.001_0.02_-0.03_10752_5376_113_394240"
X5_V3 = "2_2.0_4300.0_4300.0_2700.0_2700.0_0.1_-0.1_90.0_0.0_0.0_0.0_0.17_2.1_-3.4_-0.001_-0.0007_10752_5376_113_2.0_4300.0_4300.0_8050.0_2700.0_0.3_-0.05_89.5_0.0008_0.0002_-0.032_0.17_2.1_-3.3_-0.002_-0.0002_10752_5376_113_197632"
X5_V1 = "2_2650.0_2700.0_2700.0_0.1_-0.1_90.0_2650.0_8050.0_2700.0_0.3_-0.05_89.5_10752_5376_1137"
X3_V3 = "2_1.95_4600.0_4600.0_2980.0_2980.0_0.5_-0.5_90.5_0.0_0.0_0.0_0.4_1.2_-3.8_0.0001_0.0002_11904_5952_71_1.95_4600.0_4600.0_8930.0_2980.0_-0.3_-0.5_89.5_-0.0004_-0.0001_-0.027_0.4_1.2_-3.8_0.002_0.0002_11904_5952_71_199424"
ONE_X2_V1 = "2_1475.0_1520.0_1520.0_0.0_0.0_0.0_1485.0_4560.0_1520.0_0.05_-0.25_179.5_6080_3040_2323"


@pytest.mark.parametrize(
    "fields, expected",
    [
        (
            {5: X5_V1, 54: X5_V3, 111: X5_V6},
            insta360_parser.CalibrationFormat(3, 40, 113, (10752, 5376)),
        ),
        (
            {5: X5_V1, 111: X5_V6},
            insta360_parser.CalibrationFormat(6, 56, 113, (10752, 5376)),
        ),
        ({54: X3_V3}, insta360_parser.CalibrationFormat(3, 40, 71, (11904, 5952))),
        ({5: ONE_X2_V1}, insta360_parser.CalibrationFormat(1, 16, 2323, (6080, 3040))),
        ({}, None),
        ({54: X3_V3 + "_0.1"}, insta360_parser.CalibrationFormat(3, 41)),
        ({54: "3" + X3_V3[1:]}, insta360_parser.CalibrationFormat(3, 40)),
        ({111: X5_V6 + "_0.1"}, insta360_parser.CalibrationFormat(6, 57)),
        (
            {54: X3_V3.replace("_11904_5952_71_199424", "_11904_5952_72_199424")},
            insta360_parser.CalibrationFormat(3, 40),
        ),
        (
            {5: ONE_X2_V1.replace("1475.0", "x")},
            insta360_parser.CalibrationFormat(1, 16),
        ),
        (
            {5: ONE_X2_V1.replace("_2323", "_2323.5")},
            insta360_parser.CalibrationFormat(1, 16),
        ),
    ],
)
def test_parse_calibration_format(fields: dict, expected):
    fields = {field: text.encode() for field, text in fields.items()}
    assert insta360_parser.parse_calibration_format(fields) == expected


def test_extract_calibration_format():
    records = {
        insta360_parser.CAMERA_INFO_RECORD: camera_info(
            "Insta360 X3", calibration=(54, X3_V3)
        )
    }
    metadata = insta360_parser.extract_metadata(io.BytesIO(trailer(records)))
    assert metadata.calibration == insta360_parser.CalibrationFormat(
        3, 40, 71, (11904, 5952)
    )
