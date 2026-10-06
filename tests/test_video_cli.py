"""Unit tests for video CLI commands and demo stage-1."""

from pathlib import Path
import pytest
from replay.cli import main, run_demo_stage1, run_video_clip, run_video_frame, run_video_info


class TestVideoCLI:
    def test_video_info_command(self, synthetic_video_path: Path):
        code = run_video_info(str(synthetic_video_path))
        assert code == 0

    def test_video_frame_command(self, synthetic_video_path: Path, tmp_path: Path):
        out_f = tmp_path / "cli_frame.jpg"
        code = run_video_frame(str(synthetic_video_path), time_ms=500, out_path_str=str(out_f))
        assert code == 0
        assert out_f.exists()

    def test_video_clip_command(self, synthetic_video_path: Path, tmp_path: Path):
        out_c = tmp_path / "cli_clip.mp4"
        code = run_video_clip(str(synthetic_video_path), start_ms=200, end_ms=1000, out_path_str=str(out_c))
        assert code == 0
        assert out_c.exists()

    def test_demo_stage1_missing_video_exits_gracefully(self, tmp_path: Path):
        fake_path = tmp_path / "non_existent.mp4"
        code = run_demo_stage1(video_path_str=str(fake_path), output_dir=tmp_path / "stage_01_fake")
        assert code == 1

    def test_demo_stage1_with_synthetic_video(self, synthetic_video_path: Path, tmp_path: Path):
        out_dir = tmp_path / "stage_01"
        code = run_demo_stage1(video_path_str=str(synthetic_video_path), output_dir=out_dir)
        assert code == 0
        assert (out_dir / "contact_sheet.jpg").exists()
        assert (out_dir / "frame_25pct.jpg").exists()
        assert (out_dir / "frame_75pct.jpg").exists()
        assert (out_dir / "validation.json").exists()

    def test_cli_dispatch_video_info(self, synthetic_video_path: Path):
        code = main(["video", "info", str(synthetic_video_path)])
        assert code == 0
