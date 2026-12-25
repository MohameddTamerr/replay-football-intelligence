"""Unit tests for VideoReader sequential iteration, seeking, and frame extraction."""

from pathlib import Path
import pytest
from replay.data.frame import VideoFrame
from replay.data.video_reader import VideoReader


class TestVideoReader:
    def test_context_manager_and_properties(self, synthetic_video_path: Path):
        with VideoReader(synthetic_video_path) as reader:
            assert reader.width == 160
            assert reader.height == 120
            assert reader.fps == 25.0
            assert reader.frame_count == 50
            assert reader.duration_ms == 2000

    def test_get_frame_by_index_deterministic(self, synthetic_video_path: Path):
        with VideoReader(synthetic_video_path) as reader:
            frame0 = reader.get_frame_by_index(0)
            assert isinstance(frame0, VideoFrame)
            assert frame0.frame_id == 0
            assert frame0.timestamp_ms == 0
            assert frame0.shape == (120, 160, 3)

            frame25 = reader.get_frame_by_index(25)
            assert frame25.frame_id == 25
            assert frame25.timestamp_ms == 1000

            # Repeated seek gives identical timestamp
            frame25_again = reader.get_frame_by_index(25)
            assert frame25_again.frame_id == 25
            assert frame25_again.timestamp_ms == 1000

    def test_get_frame_by_index_out_of_bounds(self, synthetic_video_path: Path):
        with VideoReader(synthetic_video_path) as reader:
            with pytest.raises(ValueError):
                reader.get_frame_by_index(-1)

            with pytest.raises(IndexError):
                reader.get_frame_by_index(9999)

    def test_get_frame_by_timestamp(self, synthetic_video_path: Path):
        with VideoReader(synthetic_video_path) as reader:
            frame_mid = reader.get_frame_by_timestamp(1000)
            assert frame_mid.frame_id == 25
            assert frame_mid.timestamp_ms == 1000

    def test_iter_frames_sequential(self, synthetic_video_path: Path):
        with VideoReader(synthetic_video_path) as reader:
            frames = list(reader.iter_frames())
            assert len(frames) == 50
            for i, f in enumerate(frames):
                assert f.frame_id == i
                assert f.timestamp_ms == int(round((i * 1000.0) / 25.0))

    def test_iter_frames_with_step(self, synthetic_video_path: Path):
        with VideoReader(synthetic_video_path) as reader:
            # Step every 5 frames: 0, 5, 10, ..., 45 (10 frames)
            sampled = list(reader.iter_frames(step=5))
            assert len(sampled) == 10
            assert [f.frame_id for f in sampled] == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]

    def test_iter_frames_with_sample_fps(self, synthetic_video_path: Path):
        with VideoReader(synthetic_video_path) as reader:
            # Video is 25 fps, sample at 5.0 fps -> step = 5
            sampled = list(reader.iter_frames(sample_fps=5.0))
            assert len(sampled) == 10

    def test_extract_frame_to_disk(self, synthetic_video_path: Path, tmp_path: Path):
        out_img = tmp_path / "extracted_frame_10.jpg"
        with VideoReader(synthetic_video_path) as reader:
            saved = reader.extract_frame(frame_id=10, output_path=out_img)
            assert saved.exists()
            assert saved.stat().st_size > 0
            assert saved.name == "extracted_frame_10.jpg"
