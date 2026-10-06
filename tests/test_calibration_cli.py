"""Unit tests for calibration CLI commands and options."""

from pathlib import Path
import pytest
from replay.cli import main


class TestCalibrationCLI:
    def test_calibration_info_command(self, capsys):
        code = main(["calibration", "info"])
        assert code == 0
        captured = capsys.readouterr()
        assert "RE:PLAY Camera Calibration Backends" in captured.out
        assert "replay_pitch_line_baseline" in captured.out
        assert "opencv_homography" in captured.out
        assert "soccernet" in captured.out

    def test_calibrate_missing_file_fails(self, capsys):
        code = main(["calibrate", "non_existent_file.mp4"])
        assert code == 1
        captured = capsys.readouterr()
        assert "does not exist" in captured.out

    def test_calibrate_unknown_backend_fails(self, tmp_path: Path, capsys):
        # Create a dummy file
        dummy = tmp_path / "dummy.mp4"
        dummy.write_text("test")
        code = main(["calibrate", str(dummy), "--backend", "unknown_backend"])
        assert code == 1
        captured = capsys.readouterr()
        assert "Unknown calibration backend" in captured.out

    def test_demo_stage2_custom_output_dir(self, tmp_path: Path):
        # Run demo stage-2 with a non-existent video to test graceful handling
        fake_video = tmp_path / "fake.mp4"
        code = main(["demo", "stage-2", "--video", str(fake_video), "--out", str(tmp_path / "out")])
        assert code == 1
