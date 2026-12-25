"""Pytest fixtures and synthetic test video generation."""

from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pytest


def create_synthetic_test_video(
    output_path: Path,
    num_frames: int = 50,
    fps: float = 25.0,
    width: int = 160,
    height: int = 120,
) -> Path:
    """Generate a tiny, deterministic test video with visibly labeled frame numbers.
    
    Generates an MP4 file with colored background and text 'Frame 000', 'Frame 001', etc.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    for i in range(num_frames):
        # Deterministic background color changing across frames
        r = int((i * 5) % 255)
        g = int((i * 10) % 255)
        b = int(128 + (i * 2) % 127)
        frame = np.full((height, width, 3), (b, g, r), dtype=np.uint8)

        # Draw frame number
        text = f"F:{i:03d}"
        cv2.putText(
            frame,
            text,
            (10, height // 2 + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

    writer.release()
    return output_path


@pytest.fixture(scope="session")
def synthetic_video_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped synthetic 2-second video (50 frames @ 25 fps)."""
    tmp_dir = tmp_path_factory.mktemp("video_fixtures")
    video_file = tmp_dir / "synthetic_test.mp4"
    return create_synthetic_test_video(video_file, num_frames=50, fps=25.0, width=160, height=120)


@pytest.fixture(scope="session")
def synthetic_10s_video_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped synthetic 10-second video (250 frames @ 25 fps)."""
    tmp_dir = tmp_path_factory.mktemp("video_fixtures_10s")
    video_file = tmp_dir / "synthetic_10s_test.mp4"
    return create_synthetic_test_video(video_file, num_frames=250, fps=25.0, width=160, height=120)

