"""Unit tests for CalibrationSequenceRunner, metrics computation, and artifact serialization."""

import csv
import json
from pathlib import Path
import pytest
import numpy as np
from replay.calibration.backends.opencv_homography import OpenCVHomographyCalibrator
from replay.calibration.sequence_runner import CalibrationSequenceRunner
from replay.schemas.calibration import CalibrationResult


class TestCalibrationSequenceRunner:
    def _create_sample_results(self):
        # 10 frames with mixed success and 1 small gap
        results = []
        valid_H_p2i = [
            [15.0, 0.0, 960.0],
            [0.0, -10.0, 540.0],
            [0.0, -0.001, 1.0],
        ]
        valid_H_i2p = np.linalg.inv(np.array(valid_H_p2i)).tolist()

        for fid in range(10):
            # Let frame 4 and 5 fail (a gap of 2 frames)
            if fid in (4, 5):
                results.append(CalibrationResult(
                    frame_id=fid * 10,
                    timestamp_ms=fid * 400,
                    backend="test_backend",
                    success=False,
                    failure_reason="test_simulated_failure",
                    correspondence_count=0,
                ))
            else:
                results.append(CalibrationResult(
                    frame_id=fid * 10,
                    timestamp_ms=fid * 400,
                    backend="test_backend",
                    success=True,
                    homography_image_to_pitch=valid_H_i2p,
                    homography_pitch_to_image=valid_H_p2i,
                    confidence=0.85,
                    reprojection_error_px=3.5,
                    correspondence_count=12,
                    visible_pitch_fraction=0.6,
                    metadata={
                        "independent_line_marking_overlap_ratio": 0.35,
                        "independent_line_alignment_distance_px": 8.5,
                    },
                ))
        return results

    def test_sequence_metrics_calculation(self):
        calibrator = OpenCVHomographyCalibrator()
        runner = CalibrationSequenceRunner(calibrator=calibrator)
        results = self._create_sample_results()

        metrics = runner.compute_sequence_metrics(results, total_runtime_s=2.5, target_fps=2.0)
        assert metrics["total_sampled_frames"] == 10
        assert metrics["successful_frames"] == 8
        assert metrics["failed_frames"] == 2
        assert metrics["solution_coverage_percent"] == 80.0
        assert metrics["median_correspondence_count"] == 12
        assert metrics["median_fitted_correspondence_residual_px"] == 3.5
        assert metrics["median_independent_line_marking_overlap_ratio"] == 0.35
        assert metrics["median_independent_line_alignment_distance_px"] == 8.5
        assert metrics["longest_failure_streak"] == 2
        assert metrics["total_runtime_seconds"] == 2.5
        assert "metric_semantics_notes" in metrics

    def test_interpolation_gaps(self):
        calibrator = OpenCVHomographyCalibrator()
        runner = CalibrationSequenceRunner(calibrator=calibrator)
        results = self._create_sample_results()

        interpolated = runner._interpolate_gaps(results, max_gap=3)
        assert len(interpolated) == 10
        # Frame 4 and 5 should now be successful with is_interpolated=True
        assert interpolated[4].success is True
        assert interpolated[4].is_interpolated is True
        assert interpolated[5].success is True
        assert interpolated[5].is_interpolated is True

        # Frame 3 was raw
        assert interpolated[3].success is True
        assert interpolated[3].is_interpolated is False

    def test_save_samples_csv(self, tmp_path: Path):
        results = self._create_sample_results()
        csv_path = tmp_path / "calibration_samples.csv"
        out = CalibrationSequenceRunner.save_samples_csv(results, csv_path)
        assert out.exists()

        rows = []
        with open(out, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 10
        assert "frame_id" in rows[0]
        assert "success" in rows[0]
        assert "confidence" in rows[0]
        assert "is_interpolated" in rows[0]
        assert "fitted_correspondence_residual_px" in rows[0]
        assert "independent_line_overlap_ratio" in rows[0]
        assert rows[0]["frame_id"] == "0"
        assert rows[9]["frame_id"] == "90"

    def test_save_to_parquet(self, tmp_path: Path):
        results = self._create_sample_results()
        parquet_path = tmp_path / "calibration.parquet"
        out = CalibrationSequenceRunner.save_to_parquet(results, parquet_path)
        assert out.exists()

        # out is either .parquet (if pandas installed) or .json fallback
        if out.suffix == ".json":
            with open(out, "r", encoding="utf-8") as f:
                data = json.load(f)
            assert len(data) == 10
            assert "schema_version" in data[0]
        else:
            try:
                import pandas as pd
                df = pd.read_parquet(out)
                assert len(df) == 10
                assert "schema_version" in df.columns
            except ImportError:
                pass
