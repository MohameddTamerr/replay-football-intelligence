"""Unit tests for sub-clip extraction."""

from pathlib import Path
import pytest
from replay.data.clip_extractor import extract_clip
from replay.data.metadata_extractor import probe_video_metadata


class TestClipExtractor:
    def test_extract_clip_accurate(self, synthetic_video_path: Path, tmp_path: Path):
        clip_out = tmp_path / "subclip_accurate.mp4"
        # Extract 500ms to 1500ms (1 second clip)
        saved = extract_clip(
            synthetic_video_path,
            start_ms=500,
            end_ms=1500,
            output_path=clip_out,
            mode="accurate",
        )
        assert saved.exists()
        assert saved.stat().st_size > 0

        # Probe extracted clip to verify duration is ~1s
        meta = probe_video_metadata(saved)
        assert meta.duration_ms > 0
        assert abs(meta.duration_ms - 1000) <= 200

    def test_extract_clip_fast(self, synthetic_video_path: Path, tmp_path: Path):
        clip_out = tmp_path / "subclip_fast.mp4"
        saved = extract_clip(
            synthetic_video_path,
            start_ms=200,
            end_ms=1200,
            output_path=clip_out,
            mode="fast",
        )
        assert saved.exists()
        assert saved.stat().st_size > 0

    def test_invalid_clip_boundaries_raise(self, synthetic_video_path: Path, tmp_path: Path):
        out = tmp_path / "invalid.mp4"
        with pytest.raises(ValueError):
            extract_clip(synthetic_video_path, start_ms=-100, end_ms=500, output_path=out)

        with pytest.raises(ValueError):
            extract_clip(synthetic_video_path, start_ms=1000, end_ms=500, output_path=out)
