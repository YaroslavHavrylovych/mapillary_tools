# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import dataclasses
import hashlib
import json
import typing as T
from pathlib import Path

import py.path
import pytest
from mapillary_tools import constants, fingerprint, history, types, upload, uploader
from mapillary_tools.insta360 import insta360_recording

from ..integration.fixtures import setup_upload
from .insta360_fixtures import X3_TIMELAPSE, X3_VIDEO, X5_TIMELAPSE

EVENTS: list[uploader.EventName] = [
    "upload_start",
    "upload_fetch_offset",
    "upload_progress",
    "upload_retrying",
    "upload_end",
    "upload_failed",
    "upload_finished",
]


def _uploader(
    emitter: uploader.EventEmitter | None = None, **kwargs
) -> uploader.Uploader:
    return uploader.Uploader(
        uploader.UploadOptions(
            {"user_upload_token": "YOUR_USER_ACCESS_TOKEN"},
            dry_run=True,
            chunk_size=1024,
            **kwargs,
        ),
        emitter=emitter,
    )


def _record_events(
    emitter: uploader.EventEmitter,
) -> list[tuple[str, dict[str, T.Any]]]:
    events: list[tuple[str, dict[str, T.Any]]] = []
    for name in EVENTS:
        emitter.on(name)(
            lambda payload, name=name: events.append((name, dict(payload)))
        )
    return events


def _describe(paths: list[Path]) -> types.VideoMetadata:
    [metadata] = insta360_recording.describe_recordings(paths)
    assert isinstance(metadata, types.VideoMetadata)
    return metadata


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _manifests(upload_dir: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in upload_dir.glob("uuid_*.json")]


def _file_handle(upload_dir: Path, session_key: str) -> str:
    return upload_dir.joinpath("file_handles", session_key).read_text()


@pytest.mark.parametrize("recording", [X3_VIDEO, X3_TIMELAPSE])
def test_upload_recording_of_two_files(
    tmp_path: Path, setup_upload: py.path.local, recording
):
    upload_dir = Path(setup_upload)
    paths = recording.write(tmp_path / "videos")
    metadata = _describe(paths)
    emitter = uploader.EventEmitter()
    events = _record_events(emitter)

    [(uploaded, result)] = list(
        uploader.Insta360Uploader.upload_recordings(_uploader(emitter), [metadata])
    )

    assert uploaded is metadata
    assert result.error is None
    assert result.result == "0"

    session_keys = [f"mly_tools_{_md5(path)}.insv" for path in paths]
    for path, session_key in zip(paths, session_keys):
        assert upload_dir.joinpath(session_key).read_bytes() == path.read_bytes()

    assert _manifests(upload_dir) == [
        {
            "upload_type": "insta360_video",
            "version": "1",
            "video_handles": [
                _file_handle(upload_dir, session_key) for session_key in session_keys
            ],
        }
    ]

    names = [name for name, _ in events]
    assert names[0] == "upload_start"
    assert names[-2:] == ["upload_end", "upload_finished"]
    assert names.count("upload_start") == 1
    assert "upload_failed" not in names
    entity_size = sum(path.stat().st_size for path in paths)
    offsets = [
        payload["offset"] for name, payload in events if name == "upload_progress"
    ]
    assert offsets == sorted(offsets)
    assert offsets[-1] == entity_size
    for _, payload in events:
        assert payload["file_type"] == "insta360"
        assert payload["import_path"] == str(paths[0])
        assert payload["recording_paths"] == [str(path) for path in paths]
        assert payload["entity_size"] == entity_size
        assert payload["sequence_md5sum"] == uploader.upload_key(paths)
    assert events[-1][1]["cluster_id"] == "0"


def test_upload_recording_of_one_file(tmp_path: Path, setup_upload: py.path.local):
    upload_dir = Path(setup_upload)
    [path] = X5_TIMELAPSE.write(tmp_path)

    [(_, result)] = list(
        uploader.Insta360Uploader.upload_recordings(_uploader(), [_describe([path])])
    )

    assert result.error is None
    session_key = f"mly_tools_{_md5(path)}.insv"
    assert upload_dir.joinpath(session_key).read_bytes() == path.read_bytes()
    [manifest] = _manifests(upload_dir)
    assert manifest["video_handles"] == [_file_handle(upload_dir, session_key)]


def test_unsupported_recording_is_not_uploaded(
    tmp_path: Path, setup_upload: py.path.local
):
    upload_dir = Path(setup_upload)
    paths = dataclasses.replace(X3_VIDEO, without_calibration=True).write(tmp_path)
    metadata = types.VideoMetadata(
        filename=paths[0], filetype=types.FileType.INSTA360, points=[]
    )

    [(_, result)] = list(
        uploader.Insta360Uploader.upload_recordings(_uploader(), [metadata])
    )

    assert isinstance(result.error, uploader.InvalidInsta360RecordingError)
    assert "is not supported" in str(result.error)
    assert list(upload_dir.iterdir()) == []


def test_recording_with_a_missing_file_is_not_uploaded(
    tmp_path: Path, setup_upload: py.path.local
):
    paths = X3_VIDEO.write(tmp_path)
    metadata = _describe(paths)
    paths[1].unlink()

    [(_, result)] = list(
        uploader.Insta360Uploader.upload_recordings(_uploader(), [metadata])
    )

    assert isinstance(result.error, uploader.InvalidInsta360RecordingError)


def test_resume_upload(tmp_path: Path, setup_upload: py.path.local):
    upload_dir = Path(setup_upload)
    paths = X3_VIDEO.write(tmp_path)
    first_size = paths[0].stat().st_size
    second = paths[1].read_bytes()
    upload_dir.joinpath(f"mly_tools_{_md5(paths[1])}.insv").write_bytes(
        second[: len(second) // 2]
    )
    emitter = uploader.EventEmitter()
    events = _record_events(emitter)

    [(_, result)] = list(
        uploader.Insta360Uploader.upload_recordings(
            _uploader(emitter), [_describe(paths)]
        )
    )

    assert result.error is None
    assert (
        upload_dir.joinpath(f"mly_tools_{_md5(paths[1])}.insv").read_bytes() == second
    )
    [fetch_offset] = [
        payload for name, payload in events if name == "upload_fetch_offset"
    ]
    assert fetch_offset["begin_offset"] == first_size + len(second) // 2


def test_upload_without_resuming(tmp_path: Path, setup_upload: py.path.local):
    upload_dir = Path(setup_upload)
    paths = X3_VIDEO.write(tmp_path)

    [(_, result)] = list(
        uploader.Insta360Uploader.upload_recordings(
            _uploader(noresume=True), [_describe(paths)]
        )
    )

    assert result.error is None
    uploaded = sorted(path.name for path in upload_dir.glob("*.insv"))
    assert len(uploaded) == 2
    assert all(name.startswith("mly_tools_uuid_") for name in uploaded)


class TestUpload:
    """
    The upload of the recordings that process describes, among other files
    """

    def test_upload_recordings_processed(
        self, tmp_path: Path, setup_upload: py.path.local
    ):
        upload_dir = Path(setup_upload)
        x3 = X3_VIDEO.write(tmp_path / "x3")
        x5 = X5_TIMELAPSE.write(tmp_path / "x5")
        metadatas = insta360_recording.describe_recordings([*x3, *x5])

        upload.upload(
            tmp_path,
            {"user_upload_token": "YOUR_USER_ACCESS_TOKEN"},
            num_upload_workers=1,
            _metadatas_from_process=metadatas,
            dry_run=True,
        )

        assert sorted(path.name for path in upload_dir.glob("*.insv")) == sorted(
            f"mly_tools_{_md5(path)}.insv" for path in [*x3, *x5]
        )
        assert len(_manifests(upload_dir)) == 2

    def test_recordings_outside_the_import_path_are_left_out(
        self, tmp_path: Path, setup_upload: py.path.local
    ):
        upload_dir = Path(setup_upload)
        x3 = X3_VIDEO.write(tmp_path / "x3")
        (tmp_path / "other").mkdir()

        upload.upload(
            tmp_path / "other",
            {"user_upload_token": "YOUR_USER_ACCESS_TOKEN"},
            num_upload_workers=1,
            _metadatas_from_process=insta360_recording.describe_recordings(x3),
            dry_run=True,
        )

        assert list(upload_dir.glob("*.insv")) == []


def _record_upload(*paths: Path) -> None:
    """Record the files as one upload, as upload does"""
    history.write_uploaded_files(
        [
            history.UploadedFile(
                path, path.stat().st_size, fingerprint.fingerprint_file(path)
            )
            for path in paths
        ],
        {"version": "test"},
        {"upload_end_time": 123.0},
    )


def test_check_upload_history(tmp_path: Path, monkeypatch):
    history_path = tmp_path / "history"
    monkeypatch.setattr(constants, "MAPILLARY_UPLOAD_HISTORY_PATH", str(history_path))
    paths = X3_VIDEO.write(tmp_path / "videos")
    metadatas = insta360_recording.describe_recordings(paths)

    def check() -> list[upload.UploadHistoryCheckResult]:
        return upload.check_upload_history(
            tmp_path / "videos", _metadatas_from_process=metadatas
        )

    def result(uploaded: list[Path]) -> upload.UploadHistoryCheckResult:
        return {
            "file_type": "insta360",
            "sequence_uuid": None,
            "sequence_md5sum": "",
            "filenames": [str(path) for path in paths],
            "already_uploaded_filenames": [str(path) for path in uploaded],
            "already_uploaded": uploaded == paths,
        }

    assert check() == [result([])]

    _record_upload(paths[0])
    assert check() == [result([paths[0]])]

    _record_upload(*paths)
    assert check() == [result(paths)]


def test_check_upload_history_skips_an_unreadable_recording(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        constants, "MAPILLARY_UPLOAD_HISTORY_PATH", str(tmp_path / "history")
    )
    paths = X3_VIDEO.write(tmp_path / "videos")
    metadatas = insta360_recording.describe_recordings(paths)
    paths[1].unlink()

    assert (
        upload.check_upload_history(
            tmp_path / "videos", _metadatas_from_process=metadatas
        )
        == []
    )


def test_upload_history_records_and_skips_a_recording(
    tmp_path: Path, setup_upload: py.path.local, monkeypatch
):
    upload_dir = Path(setup_upload)
    monkeypatch.setattr(
        constants, "MAPILLARY_UPLOAD_HISTORY_PATH", str(tmp_path / "history")
    )
    monkeypatch.setattr(constants, "MAPILLARY__ENABLE_UPLOAD_HISTORY_FOR_DRY_RUN", True)
    paths = X3_VIDEO.write(tmp_path / "videos")
    metadatas = insta360_recording.describe_recordings(paths)

    def upload_recording() -> None:
        upload.upload(
            tmp_path / "videos",
            {"user_upload_token": "YOUR_USER_ACCESS_TOKEN"},
            num_upload_workers=1,
            _metadatas_from_process=metadatas,
            dry_run=True,
        )

    upload_recording()
    [first] = _manifests(upload_dir)
    [result] = upload.check_upload_history(
        tmp_path / "videos", _metadatas_from_process=metadatas
    )
    assert result["already_uploaded_filenames"] == [str(path) for path in paths]

    for manifest in upload_dir.glob("uuid_*.json"):
        manifest.unlink()
    upload_recording()
    assert _manifests(upload_dir) == []
    assert first["video_handles"]
