# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import py.path
import pytest

from ..unit.insta360_fixtures import X3_VIDEO, X5_TIMELAPSE
from .fixtures import (
    run_command,
    run_process_and_upload_for_descs,
    run_process_for_descs,
    run_upload,
    setup_config,
    setup_data,
    setup_upload,
    USERNAME,
)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _uploaded_recordings(upload_dir: Path) -> list[list[str]]:
    """
    The checksums of the files of each recording uploaded, in the order that
    its manifest lists them
    """
    session_by_handle = {
        path.read_text(): path.name
        for path in upload_dir.joinpath("file_handles").iterdir()
    }
    recordings = []
    for manifest_path in upload_dir.glob("*.json"):
        manifest = json.loads(manifest_path.read_text())
        files = [
            upload_dir.joinpath(session_by_handle[handle])
            for handle in manifest["video_handles"]
        ]
        recordings.append([_md5(path) for path in files])
    return sorted(recordings)


@pytest.mark.usefixtures("setup_config")
def test_process_and_upload_recordings(
    tmpdir: py.path.local, setup_upload: py.path.local
):
    videos = Path(tmpdir.mkdir("videos"))
    x3 = X3_VIDEO.write(videos / "x3")
    x5 = X5_TIMELAPSE.write(videos / "x5")
    untested = dataclasses.replace(X3_VIDEO, interval=0.2).write(videos / "untested")
    dataclasses.replace(X3_VIDEO, without_calibration=True).write(
        videos / "unsupported"
    )

    descs = run_process_and_upload_for_descs([str(videos)])

    by_folder = {Path(desc["filename"]).parent.name: desc for desc in descs}
    assert sorted(by_folder) == ["unsupported", "untested", "x3", "x5"]
    for folder, path, model in [
        ("x3", x3[0], "X3"),
        ("x5", x5[0], "X5"),
        ("untested", untested[0], "X3"),
    ]:
        desc = by_folder[folder]
        assert desc["filename"] == str(path.resolve())
        assert desc["filetype"] == "insta360"
        assert desc["MAPDeviceMake"] == "Insta360"
        assert desc["MAPDeviceModel"] == model
        assert len(desc["MAPGPSTrack"]) == X3_VIDEO.num_fixes
    assert by_folder["unsupported"]["error"]["type"] == (
        "MapillaryUnsupportedInsta360Error"
    )

    assert _uploaded_recordings(Path(setup_upload)) == sorted(
        [[_md5(path) for path in paths] for paths in [x3, x5, untested]]
    )


@pytest.mark.usefixtures("setup_config")
def test_process_then_upload_by_the_description_file(
    tmpdir: py.path.local, setup_upload: py.path.local
):
    videos = Path(tmpdir.mkdir("videos"))
    x3 = X3_VIDEO.write(videos)
    desc_path = Path(tmpdir.join("description.json"))

    run_command(["--desc_path", str(desc_path), str(videos)], command="process")
    run_upload(["--desc_path", str(desc_path), str(videos)])

    assert _uploaded_recordings(Path(setup_upload)) == [[_md5(path) for path in x3]]


@pytest.mark.usefixtures("setup_config")
def test_recording_uploaded_once(tmpdir: py.path.local, setup_upload: py.path.local):
    videos = Path(tmpdir.mkdir("videos"))
    X3_VIDEO.write(videos)

    run_process_and_upload_for_descs([str(videos)])
    result = run_command(
        ["--dry_run", "--user_name", USERNAME, str(videos)],
        command="process_and_upload",
        capture_output=True,
        text=True,
    )

    assert "already uploaded" in result.stderr
    assert len(list(Path(setup_upload).glob("*.json"))) == 1


def test_process_unsupported_recording_fails(tmpdir: py.path.local):
    videos = Path(tmpdir.mkdir("videos"))
    dataclasses.replace(X3_VIDEO, without_calibration=True).write(videos)

    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        run_command(
            ["--desc_path", str(tmpdir.join("description.json")), str(videos)],
            command="process",
        )
    assert exc_info.value.returncode == 6


def test_process_recordings_of_the_file_types(tmpdir: py.path.local):
    videos = Path(tmpdir.mkdir("videos"))
    X3_VIDEO.write(videos)

    assert len(run_process_for_descs(["--filetypes=insta360", str(videos)])) == 1
    assert run_process_for_descs(["--filetypes=image", str(videos)]) == []


def test_process_report_warns_of_a_stitched_video(
    tmpdir: py.path.local, setup_data: py.path.local
):
    videos = Path(tmpdir.mkdir("videos"))
    first, _ = X3_VIDEO.write(videos)
    stitched = videos / "stitched" / "VID_20240101_120000_00_001.mp4"
    stitched.parent.mkdir()
    shutil.copy(str(setup_data.join("gopro_data", "max-360mode.mp4")), stitched)
    report_path = Path(tmpdir.join("report.json"))

    run_process_for_descs(["--process_report_path", str(report_path), str(videos)])

    report = json.loads(report_path.read_text())
    vars = {
        "insta360_recording": str(first.resolve()),
        "stitched_video": str(stitched.resolve()),
    }
    assert sorted(
        (warning["filename"], warning["type"], warning["vars"])
        for warning in report["warnings"]
    ) == sorted(
        [
            (str(first.resolve()), "MapillaryInsta360StitchedVideoWarning", vars),
            (str(stitched.resolve()), "MapillaryInsta360StitchedVideoWarning", vars),
        ]
    )


def test_process_report_warns_of_an_untested_recording(tmpdir: py.path.local):
    videos = Path(tmpdir.mkdir("videos"))
    first, _ = dataclasses.replace(X3_VIDEO, interval=0.2).write(videos)
    report_path = Path(tmpdir.join("report.json"))

    run_process_for_descs(["--process_report_path", str(report_path), str(videos)])

    [warning] = json.loads(report_path.read_text())["warnings"]
    assert warning["filename"] == str(first.resolve())
    assert warning["type"] == "MapillaryInsta360UntestedWarning"
    assert warning["vars"] == {
        "recording_format": "Insta360 X3 5.7K timelapse",
        "format_tested": False,
        "calibration": None,
    }
