"""Unit tests for video metadata extraction, match IDs, and fingerprints."""

from pathlib import Path
import pytest
from replay.core.exceptions import ReplayError
from replay.data.metadata_extractor import (
    compute_video_fingerprint,
    generate_match_id,
    probe_video_metadata,
)
from replay.schemas.video import VideoMetadata


class TestVideoMetadata:
    def test_probe_synthetic_video_metadata(self, synthetic_video_path: Path):
        meta = probe_video_metadata(synthetic_video_path)
        assert isinstance(meta, VideoMetadata)
        assert meta.width == 160
        assert meta.height == 120
        assert meta.fps == 25.0
        assert meta.frame_count == 50
        assert meta.duration_ms == 2000
        assert meta.duration_seconds == 2.0
        assert meta.resolution_str == "160x120"
        assert meta.file_name == synthetic_video_path.name
        assert meta.file_size_bytes > 0
        assert meta.source_hash is not None
        assert "synthetic_test" in meta.match_id

    def test_fingerprint_deterministic(self, synthetic_video_path: Path):
        h1 = compute_video_fingerprint(synthetic_video_path)
        h2 = compute_video_fingerprint(synthetic_video_path)
        assert h1 == h2
        assert len(h1) >= 16

    def test_match_id_generation(self, synthetic_video_path: Path):
        match_id = generate_match_id(synthetic_video_path, "a1b2c3d4e5f6")
        assert match_id == "synthetic_test_a1b2c3d4"

    def test_nonexistent_file_raises(self, tmp_path: Path):
        missing = tmp_path / "does_not_exist.mp4"
        with pytest.raises(FileNotFoundError):
            probe_video_metadata(missing)

    def test_invalid_non_video_file_raises(self, tmp_path: Path):
        text_file = tmp_path / "fake_video.mp4"
        text_file.write_text("This is not a video file", encoding="utf-8")
        with pytest.raises(ReplayError):
            probe_video_metadata(text_file)
