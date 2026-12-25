"""Integration and end-to-end tests for Broadcast Segment Filter V1."""

import cv2
import numpy as np
import pytest
from pathlib import Path

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.runner import run_broadcast_segment_filter
from replay.broadcast.schemas import BroadcastSegment, BroadcastSegmentType, CameraScale
from replay.broadcast.segment_classifier import classify_broadcast_segment
from replay.broadcast.segment_features import sample_representative_frames


def test_time_based_frame_sampling():
    """Test representative frame sampling across variable durations and framerates."""
    # 2-second segment at 25 FPS = 50 frames
    sampled = sample_representative_frames(0, 49, fps=25.0, min_samples=3, max_samples=8, interval_seconds=1.0)
    assert len(sampled) == 3
    assert sampled[0] == 0
    assert sampled[-1] == 49

    # 10-second segment at 30 FPS = 300 frames (bounded by max_samples=8)
    sampled_long = sample_representative_frames(0, 299, fps=30.0, min_samples=3, max_samples=8, interval_seconds=1.0)
    assert len(sampled_long) == 8
    assert sampled_long[0] == 0
    assert sampled_long[-1] == 299

    # 1-frame segment
    sampled_one = sample_representative_frames(10, 10, fps=25.0)
    assert sampled_one == [10]


def test_live_play_classification():
    """Test wide tactical pitch view with players classifies as LIVE_PLAY (eligible)."""
    seg = BroadcastSegment(
        segment_id="seg_live",
        start_frame=0,
        end_frame=100,
        start_time_seconds=0.0,
        end_time_seconds=4.0,
        duration_seconds=4.0,
        segment_type=BroadcastSegmentType.UNKNOWN,
        classification_confidence=0.0,
        analysis_eligible=False,
        pitch_visibility_score=0.65,
        player_count_summary={"mean_players": 14.0, "max_players": 18, "min_players": 10},
        camera_scale=CameraScale.WIDE,
    )
    classified = classify_broadcast_segment(seg)
    assert classified.segment_type == BroadcastSegmentType.LIVE_PLAY
    assert classified.analysis_eligible is True
    assert classified.classification_confidence >= 0.70


def test_non_play_classification_low_pitch():
    """Test low pitch coverage (< 15%) classifies as NON_PLAY (ineligible)."""
    seg = BroadcastSegment(
        segment_id="seg_crowd",
        start_frame=0,
        end_frame=100,
        start_time_seconds=0.0,
        end_time_seconds=4.0,
        duration_seconds=4.0,
        segment_type=BroadcastSegmentType.UNKNOWN,
        classification_confidence=0.0,
        analysis_eligible=False,
        pitch_visibility_score=0.05,
        player_count_summary={"mean_players": 0.0, "max_players": 0},
        camera_scale=CameraScale.UNKNOWN,
    )
    classified = classify_broadcast_segment(seg)
    assert classified.segment_type == BroadcastSegmentType.NON_PLAY
    assert classified.analysis_eligible is False
    assert classified.non_play_reason == "LOW_PITCH_COVERAGE"


def test_non_play_classification_close_up():
    """Test single-player close-up framing classifies as NON_PLAY."""
    seg = BroadcastSegment(
        segment_id="seg_player_closeup",
        start_frame=0,
        end_frame=50,
        start_time_seconds=0.0,
        end_time_seconds=2.0,
        duration_seconds=2.0,
        segment_type=BroadcastSegmentType.UNKNOWN,
        classification_confidence=0.0,
        analysis_eligible=False,
        pitch_visibility_score=0.25,
        player_count_summary={"mean_players": 1.0, "max_players": 1},
        camera_scale=CameraScale.CLOSE_UP,
    )
    classified = classify_broadcast_segment(seg)
    assert classified.segment_type == BroadcastSegmentType.NON_PLAY
    assert classified.analysis_eligible is False
    assert classified.non_play_reason == "CLOSE_UP"


def test_unknown_classification_preserves_uncertainty():
    """Test conflicting or borderline evidence emits UNKNOWN without forcing boolean decision."""
    seg = BroadcastSegment(
        segment_id="seg_ambiguous",
        start_frame=0,
        end_frame=50,
        start_time_seconds=0.0,
        end_time_seconds=2.0,
        duration_seconds=2.0,
        segment_type=BroadcastSegmentType.UNKNOWN,
        classification_confidence=0.0,
        analysis_eligible=False,
        pitch_visibility_score=0.28,  # between 15% and 35%
        player_count_summary={"mean_players": 1.0, "max_players": 1},
        camera_scale=CameraScale.MEDIUM,
    )
    classified = classify_broadcast_segment(seg)
    assert classified.segment_type == BroadcastSegmentType.UNKNOWN
    assert classified.analysis_eligible is False


def test_end_to_end_pipeline_synthetic_multishot_video(tmp_path):
    """Test end-to-end broadcast filter on multi-shot video generating all artifacts."""
    vid_file = tmp_path / "broadcast_demo.mp4"
    out_dir = tmp_path / "broadcast_out"

    # Create synthetic video with 2 shots: Shot 1 (Green pitch-like) -> Cut -> Shot 2 (Blue crowd/graphic)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(vid_file), fourcc, 25.0, (320, 180))

    # Shot 1: 50 frames green pitch
    pitch_frame = np.full((180, 320, 3), (35, 140, 45), dtype=np.uint8)
    for _ in range(50):
        out.write(pitch_frame)

    # Shot 2: 50 frames non-pitch blue
    non_pitch_frame = np.full((180, 320, 3), (180, 50, 40), dtype=np.uint8)
    for _ in range(50):
        out.write(non_pitch_frame)

    out.release()

    segments, cuts, replay_links, meta = run_broadcast_segment_filter(
        video_path=vid_file,
        output_dir=out_dir,
        config=BroadcastConfig(cut_threshold=20.0, min_scene_len_frames=10),
        mock_embeddings=True,
    )

    assert len(cuts) == 1
    assert len(segments) == 2
    assert meta.number_of_cuts == 1
    assert meta.number_of_segments == 2
    assert meta.frame_count == 100

    # Segment 1 should be LIVE-like pitch
    assert segments[0].start_frame == 0
    assert segments[0].end_frame == 49
    assert segments[0].pitch_visibility_score > 0.50

    # Segment 2 should be NON_PLAY
    assert segments[1].start_frame == 50
    assert segments[1].end_frame == 99
    assert segments[1].pitch_visibility_score < 0.15
    assert segments[1].segment_type == BroadcastSegmentType.NON_PLAY
    assert segments[1].analysis_eligible is False

    # Check that canonical artifacts exist on disk
    assert (out_dir / "broadcast_segments.jsonl").exists()
    assert (out_dir / "camera_cuts.jsonl").exists()
    assert (out_dir / "replay_links.jsonl").exists()
    assert (out_dir / "broadcast_run.json").exists()
