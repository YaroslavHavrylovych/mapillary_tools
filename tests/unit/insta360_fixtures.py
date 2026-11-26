# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

"""
Synthetic Insta360 .insv files: an MP4 container with the video tracks of the
lenses, but no samples, followed by a metadata trailer
"""

from __future__ import annotations

import dataclasses
import struct
import typing as T
from pathlib import Path

from mapillary_tools.insta360 import insta360_parser
from mapillary_tools.mp4 import construct_mp4_parser as cparser

START_TIME = 1_700_000_000.0

DEG_PER_M = 1 / 111_195


def varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.6f}"


def v3_calibration(lens_type: int, frame: tuple[int, int]) -> tuple[int, str]:
    """
    The v3 lens calibration (protobuf field 54) of a camera, as text
    """
    width, height = frame
    values: list[float] = []
    for cx in (width / 4, width * 3 / 4):
        values += [2.0, 4300.0, 4300.0, cx, height / 2, 0.1, -0.1, 90.0]
        values += [0.0, 0.0, 0.0, 0.2, 2.0, -3.5, -0.001, -0.001]
        values += [width, height, lens_type]
    return 54, "_".join(["2", *(_number(v) for v in values), "197632"])


def v6_calibration(lens_type: int, frame: tuple[int, int]) -> tuple[int, str]:
    """
    The v6 lens calibration (protobuf field 111) of a camera, as text
    """
    width, height = frame
    values: list[float] = []
    for cx in (width / 4, width * 3 / 4):
        values += [2.0, 4300.0, 4300.0, cx, height / 2, 0.1, -0.1, 90.0]
        values += [0.0, 0.0, 0.0, 0.2, 1.3, 0.5, -5.5, 0.0, -0.0003, -0.0003]
        values += [0.002, 0.01, -0.001, -0.003, -0.007, -0.02]
        values += [width, height, lens_type]
    return 111, "_".join(["2", *(_number(v) for v in values), "394240"])


def v1_calibration(lens_type: int, frame: tuple[int, int]) -> tuple[int, str]:
    """
    The v1 lens calibration (protobuf field 5) of a camera, as text
    """
    width, height = frame
    values: list[float] = []
    for cx in (width / 4, width * 3 / 4):
        values += [1500.0, cx, height / 2, 0.05, -0.25, 179.5]
    values += [width, height, lens_type]
    return 5, "_".join(["2", *(_number(v) for v in values)])


CALIBRATIONS = {
    "Insta360 X3": v3_calibration(71, (11904, 5952)),
    "Insta360 X5": v3_calibration(113, (10752, 5376)),
    "Insta360 One2": v1_calibration(2323, (6080, 3040)),
}


def camera_info(
    model: str,
    serial: str = "IAQEB0000000001",
    start_ms: int | None = None,
    offset_state: int | None = None,
    calibration: tuple[int, str] | None = None,
) -> bytes:
    if start_ms is None:
        start_ms = int(START_TIME * 1000)
    message = b""
    for field, text in [(1, serial), (2, model)]:
        data = text.encode("utf-8")
        message += varint(field << 3 | 2) + varint(len(data)) + data
    if start_ms:
        message += varint(36 << 3) + varint(start_ms)
    if offset_state is not None:
        message += varint(68 << 3) + varint(offset_state)
    if calibration is not None:
        field, text = calibration
        data = text.encode("utf-8")
        message += varint(field << 3 | 2) + varint(len(data)) + data
    return message


def gps_record(
    fixes: T.Sequence[tuple[float, float, float]],
    speed: float = 0.0,
    entries_per_second: int = 1,
) -> bytes:
    """
    The GPS log of fixes (Unix second, latitude, longitude), each logged as
    many times as the camera logs the last fix per second
    """
    record = b""
    for time, lat, lon in fixes:
        for _ in range(entries_per_second):
            record += struct.pack(
                "<QHcdcdcddd",
                int(time),
                0,
                b"A",
                abs(lat),
                b"N" if lat >= 0 else b"S",
                abs(lon),
                b"E" if lon >= 0 else b"W",
                speed,
                90.0,
                400.0,
            )
    return record


def frame_ticks(ticks: T.Sequence[int]) -> bytes:
    return b"".join(struct.pack("<Q", tick) for tick in ticks)


def trailer(records: dict[int, bytes], indexed: bool = False) -> bytes:
    if indexed:
        body = b""
        entries = b""
        for record_type, data in records.items():
            record_id = record_type >> 8 if record_type & 0xFF == 0 else record_type
            entries += struct.pack("<HII", record_id, len(data), len(body))
            body += data
        body += entries + struct.pack("<HI", 0, len(entries))
    else:
        body = b"".join(
            data + struct.pack("<HI", record_type, len(data))
            for record_type, data in records.items()
        )
    size = len(body) + 72
    return (
        body + bytes(32) + struct.pack("<II", size, 3) + insta360_parser.TRAILER_MAGIC
    )


def mp4(lens_sizes: T.Sequence[int], duration: float, timescale: int = 30000) -> bytes:
    traks: list[cparser.BoxDict] = []
    for idx, size in enumerate(lens_sizes):
        traks.append(
            {
                "type": b"trak",
                "data": [
                    {
                        "type": b"tkhd",
                        "data": {
                            "track_ID": idx + 1,
                            "width": size << 16,
                            "height": size << 16,
                        },
                    },
                    {
                        "type": b"mdia",
                        "data": [
                            {
                                "type": b"mdhd",
                                "data": {
                                    "creation_time": 0,
                                    "modification_time": 0,
                                    "timescale": timescale,
                                    "duration": int(duration * timescale),
                                    "language": 0,
                                },
                            },
                            {
                                "type": b"hdlr",
                                "data": {"handler_type": b"vide", "name": ""},
                            },
                        ],
                    },
                ],
            }
        )
    mvhd: cparser.BoxDict = {
        "type": b"mvhd",
        "data": {
            "creation_time": 0,
            "modification_time": 0,
            "timescale": timescale,
            "duration": int(duration * timescale),
        },
    }
    return cparser.MP4WithoutSTBLBuilderConstruct.build_boxlist(
        [
            {"type": b"ftyp", "data": b"isom"},
            {"type": b"moov", "data": [mvhd, *traks]},
        ]
    )


@dataclasses.dataclass
class Recording:
    model: str
    lens_size: int
    interval: float | None = None
    frame_rate: float = 30.0
    num_frames: int = 60
    single_file: bool = False
    tick_rate: int = 1_000_000
    gps_on_video_clock: bool = False
    speed: float = 5.0
    num_fixes: int = 20
    gps: bool = True
    indexed: bool = False
    offset_state: int | None = None
    calibration: tuple[int, str] | None = None
    without_calibration: bool = False

    @property
    def video_duration(self) -> float:
        return self.num_frames / self.frame_rate

    @property
    def real_interval(self) -> float:
        return 1 / self.frame_rate if self.interval is None else self.interval

    def fixes(self) -> list[tuple[float, float, float]]:
        factor = self.real_interval * self.frame_rate
        meters_per_fix = self.speed * (factor if self.gps_on_video_clock else 1)
        return [
            (START_TIME + i, 47.0 + i * meters_per_fix * DEG_PER_M, 8.5)
            for i in range(self.num_fixes)
        ]

    def records(self) -> dict[int, bytes]:
        calibration = None
        if not self.without_calibration:
            calibration = self.calibration or CALIBRATIONS.get(self.model)
        records = {
            insta360_parser.CAMERA_INFO_RECORD: camera_info(
                self.model, offset_state=self.offset_state, calibration=calibration
            )
        }
        if self.interval is not None:
            step = int(self.interval * self.tick_rate)
            records[insta360_parser.FRAME_TIME_RECORD] = frame_ticks(
                [1000 + i * step for i in range(self.num_frames)]
            )
        if self.gps:
            records[insta360_parser.GPS_RECORD] = gps_record(
                self.fixes(), speed=self.speed
            )
        return records

    def write(self, directory: Path, name: str = "VID_20240101_120000") -> list[Path]:
        """
        Write the files of the recording; the file with the metadata first
        """
        directory.mkdir(parents=True, exist_ok=True)
        first = directory / f"{name}_00_001.insv"
        container = mp4(
            [self.lens_size] * (2 if self.single_file else 1), self.video_duration
        )
        first.write_bytes(container + trailer(self.records(), indexed=self.indexed))
        if self.single_file:
            return [first]
        second = directory / f"{name}_10_001.insv"
        second.write_bytes(mp4([self.lens_size], self.video_duration))
        return [first, second]


X3_VIDEO = Recording("Insta360 X3", 2880, frame_rate=29.97)
X3_TIMELAPSE = Recording(
    "Insta360 X3", 3840, interval=0.5, frame_rate=25.0, gps_on_video_clock=True
)
X5_TIMELAPSE = Recording(
    "Insta360 X5", 3840, interval=1 / 3, single_file=True, indexed=True
)
ONE_X2_TIMELAPSE = Recording("Insta360 One2", 2880, interval=2.0, tick_rate=1000)
