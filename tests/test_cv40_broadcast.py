from __future__ import annotations

from copy import deepcopy

import pytest

from replay.cv40.broadcast import build_cv40_segment_manifest


def _segment(segment_id: str, start: int, end: int, **values):
    return {
        "segment_id": segment_id,
        "start_frame": start,
        "end_frame": end,
        "start_time_seconds": start / 25,
        "end_time_seconds": (end + 1) / 25,
        "duration_seconds": (end - start + 1) / 25,
        "segment_type": "LIVE_PLAY",
        "camera_scale": "WIDE",
        "pitch_visibility_score": 0.7,
        "analysis_eligible": True,
        **values,
    }


def test_sidecar_adds_separate_scene_and_suitability_without_mutation():
    source = _segment("live", 0, 24)
    original = deepcopy(source)
    result = build_cv40_segment_manifest([source], source_video_id="m:abc", source_video_sha256="abc")
    assert source == original
    assert result[0]["scene_category"] == "LIVE_WIDE_PLAY"
    assert result[0]["tracking_suitability"] == "TRACKABLE_LIVE"
    assert result[0]["source_video_id"] == "m:abc"
    assert result[0]["scene_review_status"] == "UNREVIEWED"


def test_replay_is_separately_nontrackable_and_source_timestamps_remain():
    replay = _segment("replay", 100, 124, segment_type="REPLAY", analysis_eligible=False)
    result = build_cv40_segment_manifest([replay], source_video_id="m:abc", source_video_sha256="abc")[0]
    assert result["scene_category"] == "REPLAY"
    assert result["tracking_suitability"] == "NON_LIVE_REPLAY"
    assert result["start_frame"] == 100 and result["end_frame"] == 124
    assert result["start_time_seconds"] == 4.0 and result["end_time_seconds"] == 5.0


def test_ambiguous_nonplay_is_not_claimed_as_crowd_or_ad():
    segment = _segment("cutaway", 20, 30, segment_type="NON_PLAY", camera_scale="CLOSE_UP", analysis_eligible=False)
    result = build_cv40_segment_manifest([segment], source_video_id="m:abc", source_video_sha256="abc")[0]
    assert result["scene_category"] == "UNKNOWN"
    assert result["tracking_suitability"] == "UNKNOWN"
    assert result["scene_review_status"] == "UNREVIEWED"


def test_overlapping_segments_are_rejected():
    with pytest.raises(ValueError, match="overlap"):
        build_cv40_segment_manifest(
            [_segment("a", 0, 10), _segment("b", 10, 20)],
            source_video_id="m:abc",
            source_video_sha256="abc",
        )
