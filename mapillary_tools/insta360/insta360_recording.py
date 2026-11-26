# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

"""
Read Insta360 .insv files as recordings to upload as the camera wrote them,
for Mapillary to stitch.

A recording is the file with the metadata trailer and, for cameras that record
one file per lens (X3, ONE X2), the file of the second lens, named as the first
one with _10_ for _00_ (VID_20240101_120000_00_003.insv and
VID_20240101_120000_10_003.insv). The X5 records both lenses into one file.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import re
import statistics
import typing as T
from pathlib import Path

import construct as C

from .. import exceptions, geo, telemetry, types, utils
from ..mp4 import construct_mp4_parser as cparser, simple_mp4_parser as sparser
from . import insta360_parser

LOG = logging.getLogger(__name__)

MAKE = "Insta360"

_TIMELAPSE_FACTOR = 1.5

_MIN_SPEED_DISTANCE_M = 20.0

_FIRST_LENS_NAME = re.compile(r"^(?P<head>.+)_00_(?P<tail>[^_]+)$")
_SECOND_LENS_NAME = re.compile(r"^(?P<head>.+)_10_(?P<tail>[^_]+)$")


@dataclasses.dataclass(frozen=True)
class Insta360Format:
    model: str
    lens_size: int
    timelapse: bool

    def describe(self) -> str:
        """
        >>> Insta360Format("Insta360 X3", 3840, True).describe()
        'Insta360 X3 8K timelapse'
        >>> Insta360Format("Insta360 One2", 2880, False).describe()
        'Insta360 ONE X2 5.7K video'
        >>> Insta360Format("Insta360 X4", 2000, False).describe()
        'Insta360 X4 video with 2000x2000 lenses'
        """
        model = _MODEL_NAMES.get(self.model, self.model)
        kind = "timelapse" if self.timelapse else "video"
        resolution = _RESOLUTIONS.get(self.lens_size)
        if resolution is None:
            return f"{model} {kind} with {self.lens_size}x{self.lens_size} lenses"
        return f"{model} {resolution} {kind}"


_RESOLUTIONS = {2880: "5.7K", 3840: "8K"}

_MODEL_NAMES = {"Insta360 One2": "Insta360 ONE X2"}

VERIFIED_FORMATS: tuple[Insta360Format, ...] = (
    Insta360Format("Insta360 X3", 2880, False),
    Insta360Format("Insta360 X3", 3840, True),
    Insta360Format("Insta360 X5", 3840, True),
    Insta360Format("Insta360 One2", 2880, True),
)

VERIFIED_OFFSET_STATES: dict[str, frozenset[int]] = {
    "Insta360 X3": frozenset({0, 6}),
    "Insta360 X5": frozenset({0}),
    "Insta360 One2": frozenset({0}),
}

VERIFIED_CALIBRATIONS: dict[str, insta360_parser.CalibrationFormat] = {
    "Insta360 X3": insta360_parser.CalibrationFormat(3, 40, 71, (11904, 5952)),
    "Insta360 X5": insta360_parser.CalibrationFormat(3, 40, 113, (10752, 5376)),
    "Insta360 One2": insta360_parser.CalibrationFormat(1, 16, 2323, (6080, 3040)),
}

_V1_LENS_TYPES = frozenset({2323})

_ACCESSORIES = {
    1: "lens guards",
    2: "a dive case",
    3: "a dive case",
    4: "the standard lens guards",
    5: "the premium lens guards",
    7: "an ND16 filter",
    8: "an ND32 filter",
    9: "an ND64 filter",
    10: "a dive case",
    11: "a dive case",
    12: "an ND128 filter",
    14: "lens guards",
}


def describe_accessory(offset_state: int) -> str:
    """
    >>> describe_accessory(5)
    'the premium lens guards (accessory state 5)'
    >>> describe_accessory(6)
    'accessory state 6'
    """
    name = _ACCESSORIES.get(offset_state)
    if name is None:
        return f"accessory state {offset_state}"
    return f"{name} (accessory state {offset_state})"


@dataclasses.dataclass(frozen=True)
class Insta360Recording:
    """
    An Insta360 recording: its files, the file with the metadata trailer first,
    and the GPS track it recorded
    """

    paths: tuple[Path, ...]
    format: Insta360Format
    serial: str | None
    points: list[telemetry.GPSPoint]
    untested: exceptions.MapillaryInsta360UntestedWarning | None = None


def stitching_reads(calibration: insta360_parser.CalibrationFormat) -> bool:
    """
    Whether the stitching reads a lens calibration: a readable v3 or v6, or a
    readable v1 of a lens type that it has a profile of

    >>> stitching_reads(insta360_parser.CalibrationFormat(6, 56, 120, (11904, 5952)))
    True
    >>> stitching_reads(insta360_parser.CalibrationFormat(1, 16, 2887, (6080, 3040)))
    False
    >>> stitching_reads(insta360_parser.CalibrationFormat(3, 41))
    False
    """
    if calibration.lens_type is None:
        return False
    if calibration.version == 1:
        return calibration.lens_type in _V1_LENS_TYPES
    return calibration.version in (3, 6)


def untested_warning(
    recording_format: Insta360Format,
    calibration: insta360_parser.CalibrationFormat | None = None,
) -> exceptions.MapillaryInsta360UntestedWarning:
    """
    The warning of a recording whose format, or lens calibration if given, is
    not verified
    """
    subject = recording_format.describe()
    if calibration is not None:
        subject += f" with {calibration.describe()}"
    tested = ", ".join(verified.describe() for verified in VERIFIED_FORMATS)
    return exceptions.MapillaryInsta360UntestedWarning(
        f"{subject} is not tested yet with Mapillary's stitching: it is uploaded and stitched like the tested recordings, so the stitching may be off. Upload it to help test it. Tested: {tested}",
        recording_format=recording_format.describe(),
        format_tested=recording_format in VERIFIED_FORMATS,
        calibration=None if calibration is None else calibration.describe(),
    )


def second_lens_path(path: Path) -> Path | None:
    """
    The path of the file of the second lens of the recording whose first file
    is at the path, if it is named as such

    >>> second_lens_path(Path("DCIM/VID_20240101_120000_00_003.insv")).as_posix()
    'DCIM/VID_20240101_120000_10_003.insv'
    >>> second_lens_path(Path("VID_20240101_120000_10_003.insv")) is None
    True
    """
    match = _FIRST_LENS_NAME.match(path.stem)
    if match is None:
        return None
    return path.with_name(f"{match['head']}_10_{match['tail']}{path.suffix}")


def first_lens_path(path: Path) -> Path | None:
    """
    The path of the file of the first lens of the recording whose second file
    is at the path, if it is named as such

    >>> first_lens_path(Path("VID_20240101_120000_10_003.insv")).as_posix()
    'VID_20240101_120000_00_003.insv'
    """
    match = _SECOND_LENS_NAME.match(path.stem)
    if match is None:
        return None
    return path.with_name(f"{match['head']}_00_{match['tail']}{path.suffix}")


def read_recording(path: Path) -> Insta360Recording:
    """
    Read the recording whose metadata is in the file at the path, raising
    MapillaryUnsupportedInsta360Error if Mapillary cannot stitch it
    """
    try:
        with path.open("rb") as fp:
            metadata = insta360_parser.extract_metadata(fp)
    except insta360_parser.Insta360ParserError as ex:
        raise exceptions.MapillaryInsta360Error(
            f"Invalid Insta360 metadata: {ex}"
        ) from ex

    lens_sizes, video_duration = _read_video_tracks(path)
    if len(lens_sizes) == 2:
        paths: tuple[Path, ...] = (path,)
    elif len(lens_sizes) == 1:
        second = second_lens_path(path)
        if second is None or not second.is_file():
            raise exceptions.MapillaryInsta360Error(
                f"The file of the second lens of {path.name} is missing: keep the _00_ and _10_ files of a recording together. Recordings of one lens are not supported"
            )
        second_sizes, _ = _read_video_tracks(second)
        if len(second_sizes) != 1 or second_sizes[0] != lens_sizes[0]:
            raise exceptions.MapillaryInsta360Error(
                f"{second.name} is not the file of the second lens of {path.name}"
            )
        lens_sizes.append(second_sizes[0])
        paths = (path, second)
    else:
        raise exceptions.MapillaryInsta360Error(
            f"Expect the videos of 2 lenses but found {len(lens_sizes)}"
        )

    width, height = lens_sizes[0]
    if width != height or lens_sizes[1] != lens_sizes[0]:
        raise exceptions.MapillaryInsta360Error(
            f"Expect 2 square lens videos of the same size but found {lens_sizes}"
        )

    factor = capture_factor(metadata.frame_ticks, video_duration)
    recording_format = Insta360Format(
        model=metadata.model,
        lens_size=width,
        timelapse=_TIMELAPSE_FACTOR <= factor,
    )
    calibration = metadata.calibration
    if calibration is None or not stitching_reads(calibration):
        found = calibration.describe() if calibration else "no lens calibration"
        raise exceptions.MapillaryUnsupportedInsta360Error(
            f"{recording_format.describe()} with {found} is not supported, as Mapillary's stitching does not read it"
        )

    if metadata.offset_state not in VERIFIED_OFFSET_STATES.get(
        metadata.model, frozenset({0})
    ):
        raise exceptions.MapillaryUnsupportedInsta360Error(
            f"{recording_format.describe()} recorded with {describe_accessory(metadata.offset_state)} is not supported, as the camera calibrated the lenses for it"
        )

    if len(metadata.gps) < 2:
        raise exceptions.MapillaryVideoGPSNotFoundError(
            "No GPS track found: record with the camera connected to the Insta360 app or a GPS remote"
        )

    calibration_verified = calibration == VERIFIED_CALIBRATIONS.get(metadata.model)
    untested = None
    if recording_format not in VERIFIED_FORMATS or not calibration_verified:
        untested = untested_warning(
            recording_format, None if calibration_verified else calibration
        )

    return Insta360Recording(
        paths=paths,
        format=recording_format,
        serial=metadata.serial,
        points=track_points(
            metadata.gps,
            start_time=metadata.start_time,
            factor=factor,
            video_duration=video_duration,
        ),
        untested=untested,
    )


def describe_recordings(paths: T.Sequence[Path]) -> list[types.MetadataOrError]:
    """
    Describe the recordings of the Insta360 .insv files at the paths: one video
    metadata (of the file with the metadata trailer) or error per recording.
    The file of the second lens of a recording is described with the file of
    its first lens
    """
    resolved = {path.resolve() for path in paths}
    results: list[types.MetadataOrError] = []
    for path in sorted(paths):
        try:
            if insta360_parser.has_metadata_trailer(path):
                results.append(_describe_recording(read_recording(path)))
                continue
        except OSError as ex:
            results.append(
                types.describe_error_metadata(ex, path, types.FileType.INSTA360)
            )
            continue
        except exceptions.MapillaryDescriptionError as ex:
            results.append(
                types.describe_error_metadata(ex, path, types.FileType.INSTA360)
            )
            continue

        first = first_lens_path(path)
        if first is not None and first.resolve() in resolved:
            continue
        results.append(
            types.describe_error_metadata(
                exceptions.MapillaryInsta360Error(
                    "No Insta360 metadata found: if this is the file of the second lens of a recording (_10_), name it with the file of the first lens (_00_)"
                ),
                path,
                types.FileType.INSTA360,
            )
        )
    return results


def _describe_recording(recording: Insta360Recording) -> types.VideoMetadata:
    metadata = types.VideoMetadata(
        filename=recording.paths[0],
        filetype=types.FileType.INSTA360,
        points=T.cast(T.List[geo.Point], recording.points),
        make=MAKE,
        model=model_name(recording.format.model),
        filesize=sum(utils.get_file_size(path) for path in recording.paths),
        camera_uuid=utils.sanitize_serial(recording.serial),
    )
    if recording.untested is not None:
        LOG.warning("%s: %s", metadata.filename, recording.untested)
        metadata.warnings.append(recording.untested)
    return metadata


def is_stitched_from(video: Path, recording: Path) -> bool:
    """
    Whether a video is named after an Insta360 recording, maybe with a suffix

    >>> recording = Path("DCIM/VID_20240101_120000_00_001.insv")
    >>> is_stitched_from(Path("stitched/VID_20240101_120000_00_001.mp4"), recording)
    True
    >>> is_stitched_from(Path("VID_20240101_120000_00_001(1).MP4"), recording)
    True
    >>> is_stitched_from(Path("VID_20240101_120000_10_001.mp4"), recording)
    True
    >>> is_stitched_from(Path("VID_20240101_120000_00_0010.mp4"), recording)
    False
    >>> is_stitched_from(Path("VID_20240101_120000_00_002.mp4"), recording)
    False
    """
    names = [recording.stem]
    second = second_lens_path(recording)
    if second is not None:
        names.append(second.stem)
    stem = video.stem.lower()
    return any(
        re.match(re.escape(name.lower()) + r"(?![0-9a-z])", stem) for name in names
    )


def warn_of_stitched_videos(metadatas: T.Sequence[types.MetadataOrError]) -> None:
    """
    Warn of each Insta360 recording processed together with a video stitched
    from it, as both would be uploaded: the warning goes to both files
    """
    recordings: list[types.VideoMetadata] = []
    videos: list[types.VideoMetadata] = []
    for metadata in metadatas:
        if isinstance(metadata, types.VideoMetadata):
            if metadata.filetype is types.FileType.INSTA360:
                recordings.append(metadata)
            else:
                videos.append(metadata)

    for recording in recordings:
        for video in videos:
            if not is_stitched_from(video.filename, recording.filename):
                continue
            recording_path = str(recording.filename.resolve())
            video_path = str(video.filename.resolve())
            for metadata, message in [
                (
                    recording,
                    f"{video.filename.name}, the video stitched from this Insta360 recording, is processed too: upload only one of them, or the same capture is uploaded twice",
                ),
                (
                    video,
                    f"{recording.filename.name}, the Insta360 recording that this video is stitched from, is processed too: upload only one of them, or the same capture is uploaded twice",
                ),
            ]:
                LOG.warning("%s: %s", metadata.filename, message)
                metadata.warnings.append(
                    exceptions.MapillaryInsta360StitchedVideoWarning(
                        message,
                        insta360_recording=recording_path,
                        stitched_video=video_path,
                    )
                )


def model_name(model: str) -> str:
    """
    The model without the make

    >>> model_name("Insta360 X3")
    'X3'
    >>> model_name("Other")
    'Other'
    """
    if model.startswith(f"{MAKE} "):
        return model[len(MAKE) + 1 :].strip() or model
    return model


def _read_video_tracks(path: Path) -> tuple[list[tuple[int, int]], float]:
    """
    The sizes of the video tracks of the file, and the duration of its video
    in seconds
    """
    try:
        with path.open("rb") as fp:
            moov = sparser.parse_box_data_firstx(fp, [b"moov"])
        children = T.cast(
            T.Sequence[cparser.BoxDict],
            cparser.MOOVWithoutSTBLBuilderConstruct.BoxList.parse(moov),
        )
    except (sparser.ParsingError, cparser.BoxNotFoundError, C.ConstructError) as ex:
        raise exceptions.MapillaryInvalidVideoError(
            f"Invalid video {path.name}: {ex}"
        ) from ex

    mvhd = cparser.find_box_at_path(children, [b"mvhd"])
    if mvhd is None:
        raise exceptions.MapillaryInvalidVideoError(
            f"Invalid video {path.name}: no movie header found"
        )
    timescale = T.cast(dict, mvhd["data"])["timescale"]
    duration = T.cast(dict, mvhd["data"])["duration"] / timescale if timescale else 0.0

    sizes: list[tuple[int, int]] = []
    for box in children:
        if box["type"] != b"trak":
            continue
        trak = T.cast(T.Sequence[cparser.BoxDict], box["data"])
        hdlr = cparser.find_box_at_path(trak, [b"mdia", b"hdlr"])
        if hdlr is None or T.cast(dict, hdlr["data"])["handler_type"] != b"vide":
            continue
        tkhd = cparser.find_box_at_path(trak, [b"tkhd"])
        if tkhd is None:
            continue
        data = T.cast(dict, tkhd["data"])
        sizes.append((data["width"] >> 16, data["height"] >> 16))
    return sizes, duration


def capture_factor(frame_ticks: T.Sequence[int], video_duration: float) -> float:
    """
    How many times longer it took to capture the frames than to play them: 1
    for a video, the timelapse factor for a timelapse

    >>> capture_factor([0, 500_000, 1_000_000, 1_500_000], 4 / 25)
    12.5
    >>> round(capture_factor([0, 2002, 4004, 6006], 4 / 30), 2)
    60.06
    >>> round(capture_factor([0, 33_367, 66_734, 100_101], 4 / 29.97), 2)
    1.0
    >>> capture_factor([], 10.0)
    1.0
    """
    if len(frame_ticks) < 2 or video_duration <= 0:
        return 1.0
    frame_interval = video_duration / len(frame_ticks)
    step = statistics.median(b - a for a, b in zip(frame_ticks, frame_ticks[1:]))
    for unit in (1e-6, 1e-3):
        if 0.5 * frame_interval <= step * unit:
            return step * unit / frame_interval
    return 1.0


def gps_on_video_clock(
    fixes: T.Sequence[insta360_parser.GPSFix],
    real_duration: float,
    video_duration: float,
) -> bool:
    """
    Whether the GPS log of a timelapse is timed on the video clock, as some
    cameras log it (the X3), rather than in real time
    """
    if len(fixes) < 2 or video_duration <= 0.0:
        return False
    if real_duration < _TIMELAPSE_FACTOR * video_duration:
        return False
    pairs = list(zip(fixes, fixes[1:]))
    moved = sum(geo.gps_distance((a.lat, a.lon), (b.lat, b.lon)) for a, b in pairs)
    by_speed = sum(0.5 * (a.speed + b.speed) * (b.time - a.time) for a, b in pairs)
    if _MIN_SPEED_DISTANCE_M <= by_speed and 0.0 < moved:
        ratio = moved / by_speed
        factor = real_duration / video_duration
        return abs(math.log(ratio / factor)) < abs(math.log(ratio))
    span = fixes[-1].time - fixes[0].time
    return abs(span - video_duration) < abs(span - real_duration)


def track_points(
    fixes: T.Sequence[insta360_parser.GPSFix],
    start_time: float | None,
    factor: float,
    video_duration: float,
) -> list[telemetry.GPSPoint]:
    """
    The GPS fixes as points timed by the video and in Unix time
    """
    if not fixes:
        return []
    start = fixes[0].time if start_time is None else start_time
    video_clock = gps_on_video_clock(fixes, factor * video_duration, video_duration)
    points = []
    for fix in fixes:
        if video_clock:
            video_time = fix.time - start
            epoch_time = start + video_time * factor
        else:
            epoch_time = fix.time
            video_time = (fix.time - start) / factor
        points.append(
            telemetry.GPSPoint(
                time=video_time,
                lat=fix.lat,
                lon=fix.lon,
                alt=fix.alt,
                angle=None,
                epoch_time=epoch_time,
                fix=None,
                precision=None,
                ground_speed=fix.speed,
            )
        )
    return points
