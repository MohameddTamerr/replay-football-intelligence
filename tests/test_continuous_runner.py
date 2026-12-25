from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from replay.continuous.runner import ContinuousMatchRunner, ContinuousRunConfig


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _row(frame_id: int, *, shot_id: int = 0, ball: str = "OBSERVED") -> dict:
    ball_value = None
    if ball != "MISSING":
        ball_value = {
            "pitch_x": float(frame_id),
            "pitch_y": 0.0,
            "projection_status": "VALID_ON_PITCH",
            "is_predicted": ball == "INFERRED",
        }
    return {
        "frame_id": frame_id,
        "timestamp_ms": frame_id * 40,
        "shot_id": shot_id,
        "calibration_mode": "DIRECT",
        "homography_image_to_pitch": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "entities": [{
            "track_id": 7,
            "team_label": "TEAM_A",
            "is_predicted": False,
            "pitch_x": 0.0,
            "pitch_y": 0.0,
        }],
        "ball": ball_value,
    }


@pytest.fixture
def fake_probe(monkeypatch):
    monkeypatch.setattr(
        "replay.continuous.runner.probe_video_metadata",
        lambda path: SimpleNamespace(
            fps=25.0,
            duration_ms=1000,
            frame_count=25,
            source_hash="video-hash",
        ),
    )
    monkeypatch.setattr("replay.continuous.runner._gpu_memory_mb", lambda: (None, "unavailable in test"))


def test_chunking_preserves_global_frames_and_resumes(tmp_path: Path, fake_probe):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    source = tmp_path / "game_state.jsonl"
    _write_rows(source, [_row(frame) for frame in range(6)])
    output = tmp_path / "run"
    config = ContinuousRunConfig(video, source, output, chunk_seconds=0.08)

    first = ContinuousMatchRunner(config).run()
    assert first["frame_count"] == 6
    assert [chunk["frame_count"] for chunk in first["chunks"]] == [2, 2, 2]
    assert first["integrity"]["global_frame_ids_contiguous"] is True
    assert first["integrity"]["synthetic_frames_added"] == 0

    second = ContinuousMatchRunner(config).run()
    assert second["performance"]["resumed_chunks"] == 3
    rows = [json.loads(line) for line in (output / "continuous_game_state.jsonl").read_text().splitlines()]
    assert [row["frame_id"] for row in rows] == list(range(6))
    assert [row["continuous"]["global_frame_index"] for row in rows] == list(range(6))
    identities = json.loads((output / "identity_continuity.json").read_text())
    assert len(identities["chunk_boundaries"]) == 2
    assert all(boundary["global_frame_contiguous"] for boundary in identities["chunk_boundaries"])
    assert all(7 in boundary["shared_tracker_ids"] for boundary in identities["chunk_boundaries"])


def test_calibration_mode_without_serialized_matrix_is_not_reported_unavailable(tmp_path: Path, fake_probe):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    source = tmp_path / "game_state.jsonl"
    row = _row(0)
    row.pop("homography_image_to_pitch")
    row["calibration_status"] = "VALID"
    row["calibration_mode"] = "INTERPOLATED"
    _write_rows(source, [row])
    result = ContinuousMatchRunner(ContinuousRunConfig(video, source, tmp_path / "run")).run()
    assert result["calibration_states"] == {"INTERPOLATED": 1}
    assert result["calibration_matrix_embedded"] == {"NOT_EMBEDDED": 1}
    timeline = json.loads((tmp_path / "run" / "calibration_timeline.json").read_text())
    assert timeline["counts"] == {"INTERPOLATED": 1}
    assert "not evidence of a missing calibration" in timeline["semantics"]


def test_cut_requires_observed_ball_reacquisition(tmp_path: Path, fake_probe):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    source = tmp_path / "game_state.jsonl"
    _write_rows(source, [
        _row(0, shot_id=0, ball="OBSERVED"),
        _row(1, shot_id=0, ball="INFERRED"),
        _row(2, shot_id=1, ball="INFERRED"),
        _row(3, shot_id=1, ball="OBSERVED"),
        _row(4, shot_id=1, ball="INFERRED"),
    ])
    output = tmp_path / "run"
    result = ContinuousMatchRunner(ContinuousRunConfig(video, source, output, chunk_seconds=1)).run()
    assert result["camera_cut_count"] == 1
    rows = [json.loads(line) for line in (output / "continuous_game_state.jsonl").read_text().splitlines()]
    assert rows[2]["ball"] is None
    assert rows[2]["continuous"]["ball_observation_state"] == "UNKNOWN"
    assert rows[2]["continuous"]["ball_withheld_reason"]
    assert rows[4]["continuous"]["ball_observation_state"] == "INFERRED"


def test_non_contiguous_input_is_rejected(tmp_path: Path, fake_probe):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    source = tmp_path / "game_state.jsonl"
    _write_rows(source, [_row(0), _row(2)])
    with pytest.raises(ValueError, match="non-contiguous global frame index"):
        ContinuousMatchRunner(ContinuousRunConfig(video, source, tmp_path / "run")).run()


def test_off_pitch_ball_is_rejected_and_not_exported(tmp_path: Path, fake_probe):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    source = tmp_path / "game_state.jsonl"
    row = _row(0)
    row["ball"]["pitch_x"] = 80.0
    _write_rows(source, [row, _row(1)])
    output = tmp_path / "run"
    result = ContinuousMatchRunner(ContinuousRunConfig(video, source, output)).run()
    assert result["ball_states"]["REJECTED"] == 1
    exported = [json.loads(line) for line in (output / "continuous_game_state.jsonl").read_text().splitlines()]
    assert exported[0]["ball"] is None
    assert exported[0]["continuous"]["ball_observation_state"] == "REJECTED"


def test_identity_provenance_is_preserved_without_merging(tmp_path: Path, fake_probe):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    source = tmp_path / "game_state.jsonl"
    _write_rows(source, [_row(0), _row(1)])
    identity = tmp_path / "identities.json"
    identity.write_text(json.dumps({"tracks": [{"track_id": 7, "player_id": "P007", "team": {"label": "TEAM_A"}}]}))
    output = tmp_path / "run"
    ContinuousMatchRunner(ContinuousRunConfig(video, source, output, identity_map=identity)).run()
    diagnostics = json.loads((output / "identity_continuity.json").read_text())
    tracked = diagnostics["identities"][0]
    assert tracked["tracker_id"] == 7
    assert tracked["proposed_identity"]["proposed_player_id"] == "P007"
    assert tracked["identity_status"] == "PROPOSED_UNVERIFIED"
    assert tracked["physical_identity_status"] == "UNKNOWN"
    assert "no proximity-only merge" in tracked["chunk_boundary_policy"]


def test_broadcast_exclusions_preserve_source_time_and_withhold_tracking(tmp_path: Path, fake_probe):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    source = tmp_path / "game_state.jsonl"
    _write_rows(source, [_row(frame) for frame in range(6)])
    segments = tmp_path / "broadcast_segments.jsonl"
    _write_rows(segments, [
        {"segment_id": "live-a", "start_frame": 0, "end_frame": 1, "scene_category": "LIVE_WIDE_PLAY", "tracking_suitability": "TRACKABLE_LIVE", "source_video_sha256": "video-hash"},
        {"segment_id": "replay", "start_frame": 2, "end_frame": 3, "scene_category": "REPLAY", "tracking_suitability": "NON_LIVE_REPLAY", "source_video_sha256": "video-hash"},
        {"segment_id": "live-b", "start_frame": 4, "end_frame": 5, "scene_category": "LIVE_PARTIAL_PITCH", "tracking_suitability": "PARTIALLY_TRACKABLE_LIVE", "source_video_sha256": "video-hash"},
    ])
    output = tmp_path / "run"
    result = ContinuousMatchRunner(ContinuousRunConfig(
        video, source, output, chunk_seconds=1, broadcast_segments=segments,
    )).run()
    rows = [json.loads(line) for line in (output / "continuous_game_state.jsonl").read_text().splitlines()]

    assert [row["frame_id"] for row in rows] == list(range(6))
    assert [row["timestamp_ms"] for row in rows] == [0, 40, 80, 120, 160, 200]
    assert rows[2]["entities"] == rows[3]["entities"] == []
    assert rows[2]["ball"] is rows[3]["ball"] is None
    assert rows[2]["continuous"]["tracking_excluded"] is True
    assert rows[2]["continuous"]["withheld_entities"][0]["track_id"] == 7
    assert rows[4]["continuous"]["tracking_boundary_before"] is True
    assert rows[4]["continuous"]["ball_observation_state"] == "OBSERVED"
    assert result["integrity"]["global_frame_ids_contiguous"] is True
    assert result["broadcast_manifest_applied"] is True
    assert result["broadcast_tracking_suitability_frames"]["NON_LIVE_REPLAY"] == 2


def test_broadcast_manifest_from_another_video_is_rejected(tmp_path: Path, fake_probe):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    source = tmp_path / "game_state.jsonl"
    _write_rows(source, [_row(0)])
    segments = tmp_path / "broadcast_segments.jsonl"
    _write_rows(segments, [{
        "segment_id": "wrong-source", "start_frame": 0, "end_frame": 0,
        "scene_category": "LIVE_WIDE_PLAY", "tracking_suitability": "TRACKABLE_LIVE",
        "source_video_sha256": "different-video-hash",
    }])
    with pytest.raises(ValueError, match="source hash"):
        ContinuousMatchRunner(ContinuousRunConfig(
            video, source, tmp_path / "run", broadcast_segments=segments,
        )).run()
