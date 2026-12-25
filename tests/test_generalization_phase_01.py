"""Phase 1 operational video-agnostic regression tests."""

from __future__ import annotations

import json

import pytest

from replay.data.video_timing import resolve_video_timing
from replay.decision.actual_action import resolve_actual_action
from replay.decision.runner import load_operational_accept_events
from replay.decision.timing import estimate_decision_timing
from replay.decision.schemas import ResolutionStatus


@pytest.mark.parametrize("frame_count,fps", [(100, 25.0), (300, 30.0), (1000, 50.0), (1, 25.0)])
def test_video_timing_uses_metadata_for_arbitrary_lengths(frame_count, fps, tmp_path):
    metadata = tmp_path / "video_metadata.json"
    metadata.write_text(json.dumps({"frame_count": frame_count, "fps": fps, "duration_ms": round(frame_count * 1000 / fps), "width": 1280, "height": 720}), encoding="utf-8")
    timing = resolve_video_timing(metadata, [])
    assert timing.frame_count == frame_count
    assert timing.fps == fps
    assert timing.last_frame_id == max(0, frame_count - 1)
    assert timing.timestamp_ms(timing.last_frame_id) <= timing.duration_seconds * 1000 + 1


@pytest.mark.parametrize("fps", [24.0, 25.0, 30.0, 50.0, 60.0])
def test_timing_window_is_semantically_half_second_across_fps(fps):
    event = int(round(fps))
    frames = {f: {"entities": [{"track_id": 1, "pitch_x": 0.0, "pitch_y": 0.0}]} for f in range(event * 2 + 1)}
    ball = {f: {"x": 0.0, "y": 0.0} for f in frames}
    _, _, _, _, evidence = estimate_decision_timing("e", event, "PASS", 1, frames, {}, ball, pre_window_s=0.5, post_window_s=0.2, fps=fps, frame_count=len(frames))
    # Earliest inspected frame is bounded by the semantic 0.5 second window.
    assert event - max(1, round(0.5 * fps)) >= 0
    assert evidence["min_dist_frame"] >= event - round(0.5 * fps)


def test_event_discovery_accepts_zero_one_and_many_events(tmp_path):
    path = tmp_path / "operational.jsonl"
    path.write_text("", encoding="utf-8")
    assert load_operational_accept_events(path) == []
    path.write_text(json.dumps({"event_id": "one", "frame_id": 0, "operational_status": "ACCEPT"}), encoding="utf-8")
    assert [event["event_id"] for event in load_operational_accept_events(path)] == ["one"]
    rows = [
        {"event_id": "review", "frame_id": 9, "operational_status": "REVIEW"},
        {"event_id": "late", "frame_id": 99, "operational_status": "ACCEPT"},
        {"event_id": "early", "frame_id": 0, "operational_status": "ACCEPT"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert [event["event_id"] for event in load_operational_accept_events(path)] == ["early", "late"]


def test_action_resolution_clips_at_final_frame_without_fabricating_future():
    gamestate = {0: {"entities": [{"track_id": 1, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0}]}}
    result = resolve_actual_action("last", 0, 0, 0, "DRIVE", 1, "TEAM_A", gamestate, {}, {}, fps=50.0, frame_count=1)
    assert result.resolution_status in (ResolutionStatus.APPROXIMATE, ResolutionStatus.PROBABLE)
    assert result.actual_endpoint_x is None


@pytest.mark.parametrize("fps", [24.0, 25.0, 30.0, 50.0, 60.0])
@pytest.mark.parametrize("frame_count", [1, 100, 300, 1000])
def test_variable_length_and_fps_matrix(fps, frame_count, tmp_path):
    from replay.possession.runner import compute_possession_descriptive_metrics
    from replay.schemas.possession import PossessionState, PossessionStateType

    # 1. Video timing verification
    metadata = tmp_path / f"meta_{int(fps)}_{frame_count}.json"
    metadata.write_text(json.dumps({"frame_count": frame_count, "fps": fps, "duration_ms": round(frame_count * 1000 / fps), "width": 1280, "height": 720}), encoding="utf-8")
    timing = resolve_video_timing(metadata, [])
    assert timing.frame_count == frame_count
    assert timing.fps == fps
    assert timing.last_frame_id == max(0, frame_count - 1)

    # 2. Possession metrics with dynamic fps and frame count
    states = [
        PossessionState(
            frame_id=f,
            timestamp_ms=round(f * 1000.0 / fps),
            state_type=PossessionStateType.PLAYER_CONTROLLED if f % 2 == 0 else PossessionStateType.LOOSE_BALL,
            team_label="TEAM_A" if f % 2 == 0 else None,
            player_track_id=1 if f % 2 == 0 else None,
            ball_observed=True,
            ball_predicted=False,
        )
        for f in range(frame_count)
    ]
    metrics = compute_possession_descriptive_metrics(states, [], fps=fps)
    assert metrics["total_frames"] == frame_count
    assert metrics["total_duration_s"] == pytest.approx(frame_count / fps, abs=0.05)


@pytest.mark.parametrize("boundary_case", ["frame_0", "final_frame", "both_boundaries"])
def test_events_at_boundary_frames(boundary_case, tmp_path):
    total_frames = 100
    if boundary_case == "frame_0":
        rows = [{"event_id": "ev_0", "frame_id": 0, "operational_status": "ACCEPT"}]
    elif boundary_case == "final_frame":
        rows = [{"event_id": "ev_last", "frame_id": total_frames - 1, "operational_status": "ACCEPT"}]
    else:
        rows = [
            {"event_id": "ev_0", "frame_id": 0, "operational_status": "ACCEPT"},
            {"event_id": "ev_mid", "frame_id": total_frames // 2, "operational_status": "ACCEPT"},
            {"event_id": "ev_last", "frame_id": total_frames - 1, "operational_status": "ACCEPT"},
        ]

    path = tmp_path / "boundary_actions.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    discovered = load_operational_accept_events(path)
    assert len(discovered) == len(rows)
    discovered_frames = [e["frame_id"] for e in discovered]
    if "frame_0" in boundary_case or boundary_case == "both_boundaries":
        assert 0 in discovered_frames
    if "final_frame" in boundary_case or boundary_case == "both_boundaries":
        assert (total_frames - 1) in discovered_frames

