"""Unit tests for camera cut and shot transition detection in broadcast footage."""

import cv2
import numpy as np
import pytest
from pathlib import Path

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.shot_detector import detect_camera_cuts
from replay.broadcast.schemas import BroadcastSegmentType


def _create_synthetic_video_with_cuts(
    video_path: Path,
    shot_lengths: list[int],
    colors: list[tuple[int, int, int]],
    fps: float = 30.0,
    width: int = 320,
    height: int = 180,
) -> int:
    """Helper to generate a synthetic video file containing specified hard cuts."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    total_frames = sum(shot_lengths)

    for length, color in zip(shot_lengths, colors):
        frame = np.full((height, width, 3), color, dtype=np.uint8)
        for _ in range(length):
            out.write(frame)

    out.release()
    return total_frames


def test_detect_no_cuts_continuous_shot(tmp_path):
    """Test video with no camera cuts produces exactly one segment with 0 cuts."""
    vid_file = tmp_path / "continuous.mp4"
    _create_synthetic_video_with_cuts(
        vid_file,
        shot_lengths=[60],
        colors=[(0, 180, 0)],
        fps=30.0,
    )

    cuts, segments, total_frames, fps, (w, h) = detect_camera_cuts(vid_file)
    assert len(cuts) == 0
    assert len(segments) == 1
    assert total_frames == 60
    assert fps == 30.0
    seg = segments[0]
    assert seg.segment_id == "seg_000"
    assert seg.start_frame == 0
    assert seg.end_frame == 59
    assert seg.camera_cut_before is False
    assert seg.camera_cut_after is False
    assert seg.duration_seconds == pytest.approx(2.0, abs=0.05)


def test_detect_multiple_hard_cuts_and_boundary_semantics(tmp_path):
    """Test hard cuts trigger segment boundaries with tracking and recalibration resets."""
    vid_file = tmp_path / "multi_cut.mp4"
    # 3 distinct shots: Green -> Red -> Blue (40 frames each)
    _create_synthetic_video_with_cuts(
        vid_file,
        shot_lengths=[40, 40, 40],
        colors=[(0, 200, 0), (0, 0, 200), (200, 0, 0)],
        fps=25.0,
    )

    cfg = BroadcastConfig(cut_threshold=20.0, min_scene_len_frames=10)
    cuts, segments, total_frames, fps, _ = detect_camera_cuts(vid_file, config=cfg)

    assert len(cuts) == 2
    assert cuts[0].frame_id == 40
    assert cuts[1].frame_id == 80
    assert len(segments) == 3

    # Segment 0 (frames 0 to 39)
    assert segments[0].start_frame == 0
    assert segments[0].end_frame == 39
    assert segments[0].camera_cut_before is False
    assert segments[0].camera_cut_after is True

    # Segment 1 (frames 40 to 79) - Cut before must set resets to True
    assert segments[1].start_frame == 40
    assert segments[1].end_frame == 79
    assert segments[1].camera_cut_before is True
    assert segments[1].camera_cut_after is True
    assert segments[1].requires_recalibration is True
    assert segments[1].local_tracking_boundary is True

    # Segment 2 (frames 80 to 119)
    assert segments[2].start_frame == 80
    assert segments[2].end_frame == 119
    assert segments[2].camera_cut_before is True
    assert segments[2].camera_cut_after is False
    assert segments[2].requires_recalibration is True
    assert segments[2].local_tracking_boundary is True


def test_short_and_single_frame_segments(tmp_path):
    """Test short segments and boundary clipping without crashing."""
    vid_file = tmp_path / "short_segments.mp4"
    _create_synthetic_video_with_cuts(
        vid_file,
        shot_lengths=[20, 20],
        colors=[(10, 10, 10), (240, 240, 240)],
        fps=50.0,
    )

    cuts, segments, total_frames, fps, _ = detect_camera_cuts(vid_file)
    assert total_frames == 40
    assert fps == 50.0
    for s in segments:
        assert s.duration_seconds > 0.0
        assert s.start_frame <= s.end_frame


def test_empty_or_invalid_video_handling(tmp_path):
    """Test invalid video path raises FileNotFoundError gracefully."""
    with pytest.raises(FileNotFoundError):
        detect_camera_cuts(tmp_path / "non_existent.mp4")
