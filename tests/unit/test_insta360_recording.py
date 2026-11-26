# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import pickle
from pathlib import Path

import pytest
from mapillary_tools import exceptions, geo, types
from mapillary_tools.insta360 import insta360_parser, insta360_recording

from .insta360_fixtures import (
    CALIBRATIONS,
    ONE_X2_TIMELAPSE,
    Recording,
    START_TIME,
    v1_calibration,
    v3_calibration,
    v6_calibration,
    X3_TIMELAPSE,
    X3_VIDEO,
    X5_TIMELAPSE,
)


@pytest.mark.parametrize(
    "recording, name",
    [
        (X3_VIDEO, "Insta360 X3 5.7K video"),
        (X3_TIMELAPSE, "Insta360 X3 8K timelapse"),
        (X5_TIMELAPSE, "Insta360 X5 8K timelapse"),
        (ONE_X2_TIMELAPSE, "Insta360 ONE X2 5.7K timelapse"),
    ],
)
def test_verified_formats(tmp_path: Path, recording: Recording, name: str):
    paths = recording.write(tmp_path)

    read = insta360_recording.read_recording(paths[0])

    assert read.paths == tuple(paths)
    assert read.format.describe() == name
    assert read.serial == "IAQEB0000000001"
    assert len(read.points) == recording.num_fixes
    assert read.untested is None


@pytest.mark.parametrize(
    "recording, name",
    [
        (dataclasses.replace(X3_VIDEO, interval=0.2), "Insta360 X3 5.7K timelapse"),
        (dataclasses.replace(X3_TIMELAPSE, interval=None), "Insta360 X3 8K video"),
        (dataclasses.replace(X5_TIMELAPSE, interval=None), "Insta360 X5 8K video"),
        (
            dataclasses.replace(ONE_X2_TIMELAPSE, interval=None),
            "Insta360 ONE X2 5.7K video",
        ),
        (
            dataclasses.replace(X3_VIDEO, lens_size=1920),
            "Insta360 X3 video with 1920x1920 lenses",
        ),
    ],
)
def test_untested_formats(tmp_path: Path, recording: Recording, name: str):
    paths = recording.write(tmp_path)

    read = insta360_recording.read_recording(paths[0])

    assert read.paths == tuple(paths)
    assert len(read.points) == recording.num_fixes
    warning = read.untested
    assert isinstance(warning, exceptions.MapillaryInsta360UntestedWarning)
    assert str(warning).startswith(
        f"{name} is not tested yet with Mapillary's stitching: it is uploaded"
    )
    for verified in insta360_recording.VERIFIED_FORMATS:
        assert verified.describe() in str(warning)
    assert vars(warning) == {
        "recording_format": name,
        "format_tested": False,
        "calibration": None,
    }


def test_untested_camera(tmp_path: Path):
    calibration = v6_calibration(120, (11904, 5952))
    paths = dataclasses.replace(
        X3_VIDEO, model="Insta360 X6", calibration=calibration
    ).write(tmp_path)

    warning = insta360_recording.read_recording(paths[0]).untested

    assert isinstance(warning, exceptions.MapillaryInsta360UntestedWarning)
    found = "a v6 lens calibration of lens type 120 for 11904x5952"
    assert str(warning).startswith(
        f"Insta360 X6 5.7K video with {found} is not tested yet"
    )
    assert vars(warning) == {
        "recording_format": "Insta360 X6 5.7K video",
        "format_tested": False,
        "calibration": found,
    }


def test_timelapse_logging_gps_on_the_video_clock(tmp_path: Path):
    paths = X3_TIMELAPSE.write(tmp_path)

    points = insta360_recording.read_recording(paths[0]).points

    assert points[1].time - points[0].time == pytest.approx(1.0)
    assert points[1].epoch_time - points[0].epoch_time == pytest.approx(12.5)
    assert points[0].epoch_time == pytest.approx(START_TIME)
    assert geo.avg_speed(points) == pytest.approx(X3_TIMELAPSE.speed, rel=0.01)


def test_timelapse_logging_gps_in_real_time(tmp_path: Path):
    paths = ONE_X2_TIMELAPSE.write(tmp_path)

    points = insta360_recording.read_recording(paths[0]).points

    assert points[1].epoch_time - points[0].epoch_time == pytest.approx(1.0)
    assert points[1].time - points[0].time == pytest.approx(1 / 60)
    assert geo.avg_speed(points) == pytest.approx(ONE_X2_TIMELAPSE.speed, rel=0.01)


def test_video(tmp_path: Path):
    paths = X3_VIDEO.write(tmp_path)

    points = insta360_recording.read_recording(paths[0]).points

    assert [p.time for p in points[:3]] == pytest.approx([0.0, 1.0, 2.0])
    assert [p.epoch_time for p in points[:3]] == pytest.approx(
        [START_TIME, START_TIME + 1, START_TIME + 2]
    )


def test_second_lens_file_missing(tmp_path: Path):
    first, second = X3_VIDEO.write(tmp_path)
    second.unlink()

    with pytest.raises(exceptions.MapillaryInsta360Error) as exc_info:
        insta360_recording.read_recording(first)
    assert "The file of the second lens" in str(exc_info.value)


def test_second_lens_file_of_another_size(tmp_path: Path):
    first, _ = X3_VIDEO.write(tmp_path)
    dataclasses.replace(X3_VIDEO, lens_size=3840).write(tmp_path / "other")
    (tmp_path / "other" / "VID_20240101_120000_10_001.insv").replace(
        tmp_path / "VID_20240101_120000_10_001.insv"
    )

    with pytest.raises(exceptions.MapillaryInsta360Error) as exc_info:
        insta360_recording.read_recording(first)
    assert "is not the file of the second lens" in str(exc_info.value)


def test_no_gps(tmp_path: Path):
    paths = dataclasses.replace(X3_VIDEO, gps=False).write(tmp_path)

    with pytest.raises(exceptions.MapillaryVideoGPSNotFoundError):
        insta360_recording.read_recording(paths[0])


def test_invalid_metadata(tmp_path: Path):
    path = tmp_path / "VID_20240101_120000_00_001.insv"
    path.write_bytes(bytes(100) + insta360_parser.TRAILER_MAGIC)

    with pytest.raises(exceptions.MapillaryInsta360Error):
        insta360_recording.read_recording(path)


class TestDescribeRecordings:
    def test_describe_verified_recordings(self, tmp_path: Path):
        x3 = X3_TIMELAPSE.write(tmp_path / "x3")
        x5 = X5_TIMELAPSE.write(tmp_path / "x5")

        metadatas = insta360_recording.describe_recordings([*x3, *x5])

        assert len(metadatas) == 2
        for metadata, paths, model in [
            (metadatas[0], x3, "X3"),
            (metadatas[1], x5, "X5"),
        ]:
            assert isinstance(metadata, types.VideoMetadata)
            assert metadata.filename == paths[0]
            assert metadata.filetype is types.FileType.INSTA360
            assert metadata.make == "Insta360"
            assert metadata.model == model
            assert metadata.filesize == sum(path.stat().st_size for path in paths)
            assert metadata.camera_uuid == "IAQEB0000000001"
            assert metadata.warnings == []

    def test_untested_recording_is_warned_of(self, tmp_path: Path):
        paths = dataclasses.replace(X3_VIDEO, interval=0.2).write(tmp_path)

        [metadata] = insta360_recording.describe_recordings(paths)

        assert isinstance(metadata, types.VideoMetadata)
        [warning] = metadata.warnings
        assert isinstance(warning, exceptions.MapillaryInsta360UntestedWarning)
        assert warning.recording_format == "Insta360 X3 5.7K timelapse"

    def test_unsupported_recording_is_failed(self, tmp_path: Path):
        paths = dataclasses.replace(X3_VIDEO, without_calibration=True).write(tmp_path)

        [metadata] = insta360_recording.describe_recordings(paths)

        assert isinstance(metadata, types.ErrorMetadata)
        assert metadata.filename == paths[0]
        assert metadata.filetype is types.FileType.INSTA360
        assert isinstance(metadata.error, exceptions.MapillaryUnsupportedInsta360Error)

    def test_second_lens_file_alone_is_failed(self, tmp_path: Path):
        _, second = X3_VIDEO.write(tmp_path)

        [metadata] = insta360_recording.describe_recordings([second])

        assert isinstance(metadata, types.ErrorMetadata)
        assert metadata.filename == second
        assert isinstance(metadata.error, exceptions.MapillaryInsta360Error)

    def test_first_lens_file_alone_finds_the_second(self, tmp_path: Path):
        first, second = X3_VIDEO.write(tmp_path)

        [metadata] = insta360_recording.describe_recordings([first])

        assert isinstance(metadata, types.VideoMetadata)
        assert metadata.filesize == first.stat().st_size + second.stat().st_size

    def test_not_an_insta360_recording(self, tmp_path: Path):
        path = tmp_path / "clip.insv"
        path.write_bytes(b"not a video")

        [metadata] = insta360_recording.describe_recordings([path])

        assert isinstance(metadata, types.ErrorMetadata)
        assert isinstance(metadata.error, exceptions.MapillaryInsta360Error)


def test_lens_file_names():
    first = Path("DCIM/Camera01/VID_20240101_120000_00_001.insv")
    second = Path("DCIM/Camera01/VID_20240101_120000_10_001.insv")
    assert insta360_recording.second_lens_path(first) == second
    assert insta360_recording.first_lens_path(second) == first
    assert insta360_recording.second_lens_path(second) is None
    assert insta360_recording.first_lens_path(first) is None
    assert insta360_recording.second_lens_path(Path("clip.insv")) is None


def test_capture_factor():
    assert insta360_recording.capture_factor([], 2.0) == 1.0
    assert insta360_recording.capture_factor([5], 2.0) == 1.0
    ticks = [i * 33_367 for i in range(60)]
    assert insta360_recording.capture_factor(ticks, 60 / 29.97) == pytest.approx(
        1.0, rel=1e-3
    )
    ticks = [i * 333_333 for i in range(60)]
    assert insta360_recording.capture_factor(ticks, 2.0) == pytest.approx(10.0)
    ticks = [i * 2000 for i in range(60)]
    assert insta360_recording.capture_factor(ticks, 2.0) == pytest.approx(60.0)
    assert insta360_recording.capture_factor([0, 1, 2], 2.0) == 1.0


def test_gps_on_video_clock():
    def fixes(meters_per_second: float, speed: float, count: int = 10):
        return [
            insta360_parser.GPSFix(
                time=START_TIME + i,
                lat=47.0 + i * meters_per_second / 111_195,
                lon=8.5,
                alt=400.0,
                speed=speed,
                track=0.0,
            )
            for i in range(count)
        ]

    assert insta360_recording.gps_on_video_clock(fixes(50.0, 5.0), 100.0, 10.0)
    assert not insta360_recording.gps_on_video_clock(fixes(5.0, 5.0), 100.0, 10.0)
    assert not insta360_recording.gps_on_video_clock(fixes(50.0, 5.0), 10.0, 10.0)
    assert insta360_recording.gps_on_video_clock(fixes(0.0, 0.0), 100.0, 9.0)
    assert not insta360_recording.gps_on_video_clock(fixes(0.0, 0.0), 10.0, 1.0)
    assert not insta360_recording.gps_on_video_clock(fixes(0.0, 0.0, 1), 100.0, 9.0)


class TestStitchedVideos:
    @staticmethod
    def _video(path: Path) -> types.VideoMetadata:
        return types.VideoMetadata(
            filename=path, filetype=types.FileType.GOPRO, points=[]
        )

    def test_recording_and_its_stitched_video_are_warned_of(self, tmp_path: Path):
        paths = X3_VIDEO.write(tmp_path)
        [recording] = insta360_recording.describe_recordings(paths)
        assert isinstance(recording, types.VideoMetadata)
        stitched = self._video(tmp_path / "stitched" / "VID_20240101_120000_00_001.mp4")
        other = self._video(tmp_path / "VID_20240101_120000_00_002.mp4")

        insta360_recording.warn_of_stitched_videos([recording, stitched, other])

        [recording_warning] = recording.warnings
        [stitched_warning] = stitched.warnings
        assert other.warnings == []
        for warning in [recording_warning, stitched_warning]:
            assert isinstance(warning, exceptions.MapillaryInsta360StitchedVideoWarning)
            assert warning.insta360_recording == str(paths[0].resolve())
            assert warning.stitched_video == str(stitched.filename.resolve())
        assert str(recording_warning).startswith(
            "VID_20240101_120000_00_001.mp4, the video stitched from this Insta360 recording"
        )
        assert str(stitched_warning).startswith(
            "VID_20240101_120000_00_001.insv, the Insta360 recording"
        )

    def test_failed_files_are_not_warned_of(self, tmp_path: Path):
        paths = dataclasses.replace(X3_VIDEO, without_calibration=True).write(tmp_path)
        [recording] = insta360_recording.describe_recordings(paths)
        assert isinstance(recording, types.ErrorMetadata)
        stitched = self._video(tmp_path / "VID_20240101_120000_00_001.mp4")

        insta360_recording.warn_of_stitched_videos([recording, stitched])

        assert stitched.warnings == []

    def test_warning_pickles(self):
        warning = exceptions.MapillaryInsta360StitchedVideoWarning(
            "message", insta360_recording="a.insv", stitched_video="a.mp4"
        )
        unpickled = pickle.loads(pickle.dumps(warning))
        assert str(unpickled) == "message"
        assert vars(unpickled) == vars(warning)


def test_untested_warning_pickles():
    warning = exceptions.MapillaryInsta360UntestedWarning(
        "message",
        recording_format="Insta360 X3 5.7K timelapse",
        format_tested=False,
        calibration=None,
    )
    unpickled = pickle.loads(pickle.dumps(warning))
    assert str(unpickled) == "message"
    assert vars(unpickled) == vars(warning)


@pytest.mark.parametrize(
    "name, stitched",
    [
        ("VID_20240101_120000_00_001.mp4", True),
        ("vid_20240101_120000_00_001 (1).MP4", True),
        ("VID_20240101_120000_00_001_stitched.mp4", True),
        ("VID_20240101_120000_10_001.mp4", True),
        ("VID_20240101_120000_00_0010.mp4", False),
        ("VID_20240101_120000_00_002.mp4", False),
        ("VID_20240101_120001_00_001.mp4", False),
    ],
)
def test_is_stitched_from(name: str, stitched: bool):
    recording = Path("DCIM/Camera01/VID_20240101_120000_00_001.insv")
    assert insta360_recording.is_stitched_from(Path(name), recording) is stitched


@pytest.mark.parametrize(
    "recording, accessory",
    [
        (dataclasses.replace(X5_TIMELAPSE, offset_state=5), "the premium lens guards"),
        (dataclasses.replace(X5_TIMELAPSE, offset_state=6), "accessory state 6"),
        (dataclasses.replace(X3_VIDEO, offset_state=2), "a dive case"),
        (dataclasses.replace(ONE_X2_TIMELAPSE, offset_state=7), "an ND16 filter"),
    ],
)
def test_unsupported_accessories(tmp_path: Path, recording: Recording, accessory: str):
    paths = recording.write(tmp_path)

    with pytest.raises(exceptions.MapillaryUnsupportedInsta360Error) as exc_info:
        insta360_recording.read_recording(paths[0])

    assert f"recorded with {accessory}" in str(exc_info.value)


@pytest.mark.parametrize(
    "recording",
    [
        dataclasses.replace(X3_TIMELAPSE, offset_state=6),
        dataclasses.replace(X3_VIDEO, offset_state=0),
        dataclasses.replace(X5_TIMELAPSE, offset_state=0),
    ],
)
def test_verified_accessory_states(tmp_path: Path, recording: Recording):
    paths = recording.write(tmp_path)
    assert insta360_recording.read_recording(paths[0]).paths == tuple(paths)


@pytest.mark.parametrize(
    "recording, name, found",
    [
        (
            dataclasses.replace(
                X5_TIMELAPSE, calibration=v3_calibration(115, (10752, 5376))
            ),
            "Insta360 X5 8K timelapse",
            "a v3 lens calibration of lens type 115 for 10752x5376",
        ),
        (
            dataclasses.replace(
                X5_TIMELAPSE, calibration=v6_calibration(113, (10752, 5376))
            ),
            "Insta360 X5 8K timelapse",
            "a v6 lens calibration of lens type 113 for 10752x5376",
        ),
        (
            dataclasses.replace(
                ONE_X2_TIMELAPSE, calibration=v3_calibration(2323, (6080, 3040))
            ),
            "Insta360 ONE X2 5.7K timelapse",
            "a v3 lens calibration of lens type 2323 for 6080x3040",
        ),
    ],
)
def test_untested_calibrations(
    tmp_path: Path, recording: Recording, name: str, found: str
):
    paths = recording.write(tmp_path)

    warning = insta360_recording.read_recording(paths[0]).untested

    assert isinstance(warning, exceptions.MapillaryInsta360UntestedWarning)
    assert str(warning).startswith(f"{name} with {found} is not tested yet")
    assert vars(warning) == {
        "recording_format": name,
        "format_tested": True,
        "calibration": found,
    }


@pytest.mark.parametrize(
    "recording, found",
    [
        (
            dataclasses.replace(
                X3_VIDEO, calibration=v1_calibration(2887, (11904, 5952))
            ),
            "a v1 lens calibration of lens type 2887 for 11904x5952",
        ),
        (
            dataclasses.replace(
                X3_TIMELAPSE, calibration=(54, CALIBRATIONS["Insta360 X3"][1] + "_0.1")
            ),
            "an unreadable v3 lens calibration of 41 values",
        ),
        (
            dataclasses.replace(X5_TIMELAPSE, without_calibration=True),
            "no lens calibration",
        ),
    ],
)
def test_calibrations_that_the_stitching_does_not_read(
    tmp_path: Path, recording: Recording, found: str
):
    paths = recording.write(tmp_path)

    with pytest.raises(exceptions.MapillaryUnsupportedInsta360Error) as exc_info:
        insta360_recording.read_recording(paths[0])

    message = str(exc_info.value)
    assert f" with {found} is not supported, as Mapillary's stitching" in message
