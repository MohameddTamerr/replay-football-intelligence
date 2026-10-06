"""Unit tests for visual contact sheet generation and percentage sampling regression tests."""

from pathlib import Path
import pytest
from replay.data.contact_sheet import (
    generate_contact_sheet,
    sample_contact_sheet_frames,
)
from replay.data.video_reader import VideoReader


class TestContactSheet:
    def test_generate_contact_sheet(self, synthetic_video_path: Path, tmp_path: Path):
        cs_out = tmp_path / "contact_sheet.jpg"
        with VideoReader(synthetic_video_path) as reader:
            saved = generate_contact_sheet(reader, output_path=cs_out, target_width_per_tile=160)
            assert saved.exists()
            assert saved.stat().st_size > 0
            assert saved.name == "contact_sheet.jpg"

    def test_percentage_sampling_across_full_duration(self, synthetic_10s_video_path: Path):
        """Verify sampling across entire 10-second video duration (not just the beginning).
        
        Expected targets for 10.0s / 250 frames @ 25fps:
            0%  -> 0.0s  (0ms, frame 0)
            25% -> 2.5s  (2500ms, frame 63)
            50% -> 5.0s  (5000ms, frame 125)
            75% -> 7.5s  (7500ms, frame 188)
            95% -> 9.5s  (9500ms, frame 238)
        """
        with VideoReader(synthetic_10s_video_path) as reader:
            assert reader.duration_ms == 10000
            assert reader.fps == 25.0
            assert reader.frame_count == 250

            sampled = sample_contact_sheet_frames(reader)
            assert len(sampled) == 5

            # 0%
            frac_0, vf_0 = sampled[0]
            assert frac_0 == 0.0
            assert vf_0.frame_id == 0
            assert vf_0.timestamp_ms == 0

            # 25% (approx 2.5s)
            frac_25, vf_25 = sampled[1]
            assert frac_25 == 0.25
            assert abs(vf_25.timestamp_ms - 2500) <= 80
            assert abs(vf_25.frame_id - 63) <= 1

            # 50% (approx 5.0s)
            frac_50, vf_50 = sampled[2]
            assert frac_50 == 0.50
            assert abs(vf_50.timestamp_ms - 5000) <= 80
            assert abs(vf_50.frame_id - 125) <= 1

            # 75% (approx 7.5s)
            frac_75, vf_75 = sampled[3]
            assert frac_75 == 0.75
            assert abs(vf_75.timestamp_ms - 7500) <= 80
            assert abs(vf_75.frame_id - 188) <= 1

            # 95% (approx 9.5s)
            frac_95, vf_95 = sampled[4]
            assert frac_95 == 0.95
            assert abs(vf_95.timestamp_ms - 9500) <= 80
            assert abs(vf_95.frame_id - 238) <= 1

            # Regression assertion: MUST NOT sample only the beginning (< 2.0s)
            assert vf_75.timestamp_ms > 2000, "75% sample must not be confined to beginning of video"
            assert vf_95.timestamp_ms > 5000, "95% sample must not be confined to beginning of video"

    def test_generate_contact_sheet_10s_artifact(self, synthetic_10s_video_path: Path, tmp_path: Path):
        """Verify that the generated contact sheet image contains tiles for all sample positions."""
        import cv2

        cs_out = tmp_path / "contact_sheet_10s.jpg"
        with VideoReader(synthetic_10s_video_path) as reader:
            saved = generate_contact_sheet(reader, output_path=cs_out, target_width_per_tile=160)
            assert saved.exists()
            assert saved.stat().st_size > 0

            img = cv2.imread(str(saved))
            assert img is not None
            # 5 tiles of width 160 + 4 separators of width 4 = 816 width
            expected_width = 5 * 160 + 4 * 4
            assert img.shape[1] == expected_width
