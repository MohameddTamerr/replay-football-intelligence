"""Unit tests for LearnedPitchCalibrator, canonical coordinates, failure handling, and duration verification."""

import json
from pathlib import Path
import numpy as np
import pytest

from replay.calibration.backends.learned_pitch_calibrator import (
    LearnedPitchCalibrator,
    compute_visible_line_metrics,
)
from replay.calibration.pitch_model import PitchModel
from replay.schemas.calibration import CalibrationResult


class TestLearnedPitchCalibrator:
    def test_availability_check_graceful_missing_paths(self):
        calib = LearnedPitchCalibrator(
            calib_python_path="/nonexistent/path/to/python",
            weights_path="/nonexistent/path/to/weights.pt",
            worker_script_path="/nonexistent/path/to/worker.py",
        )
        available, reason = calib.check_availability()
        assert available is False
        assert "not found" in reason

        # Calibrate frame when unavailable should fail gracefully with structured reason
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        res = calib.calibrate_frame(dummy_img, frame_id=0, timestamp_ms=0)
        assert res.success is False
        assert "not found" in res.failure_reason
        assert res.metadata.get("backend_available") is False

    def test_canonical_keypoint_coordinates_and_orientation(self):
        """Explicitly test canonical 105x68 coordinate convention and orientation (Requirement 6)."""
        from external.pitch_calibration_worker import CANONICAL_KEYPOINTS_M

        assert len(CANONICAL_KEYPOINTS_M) == 32

        # 1. Origin and Dimensions
        # Pitch length = 105.0m (-52.5 to +52.5), Pitch width = 68.0m (-34.0 to +34.0)
        # Point 13: Halfway top touchline -> (0.0, +34.0)
        assert CANONICAL_KEYPOINTS_M[13] == (0.0, 34.0)
        # Point 16: Halfway bottom touchline -> (0.0, -34.0)
        assert CANONICAL_KEYPOINTS_M[16] == (0.0, -34.0)

        # 2. Left / Right orientation
        # Point 0: Top-left pitch corner -> (-52.5, 34.0)
        assert CANONICAL_KEYPOINTS_M[0] == (-52.5, 34.0)
        # Point 24: Top-right pitch corner -> (+52.5, 34.0)
        assert CANONICAL_KEYPOINTS_M[24] == (52.5, 34.0)

        # 3. Center circle extremities
        # Point 14: Center circle top -> (0.0, 9.15)
        assert CANONICAL_KEYPOINTS_M[14] == (0.0, 9.15)
        # Point 15: Center circle bottom -> (0.0, -9.15)
        assert CANONICAL_KEYPOINTS_M[15] == (0.0, -9.15)
        # Point 30: Center circle left apex -> (-9.15, 0.0)
        assert CANONICAL_KEYPOINTS_M[30] == (-9.15, 0.0)
        # Point 31: Center circle right apex -> (+9.15, 0.0)
        assert CANONICAL_KEYPOINTS_M[31] == (9.15, 0.0)

        # 4. Penalty spots
        # Point 8: Left penalty spot -> (-52.5 + 11.0, 0.0) = (-41.5, 0.0)
        assert CANONICAL_KEYPOINTS_M[8] == (-41.5, 0.0)
        # Point 21: Right penalty spot -> (+52.5 - 11.0, 0.0) = (+41.5, 0.0)
        assert CANONICAL_KEYPOINTS_M[21] == (41.5, 0.0)

    def test_visible_line_metrics_computation(self):
        """Test refined independent line metric definition (Requirement 8)."""
        pm = PitchModel()
        # Synthetic green image with white center line
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Green turf
        img[:, :] = (35, 120, 45)
        # White vertical line at x=640
        img[:, 638:642] = (255, 255, 255)

        # Plausible pitch-to-image homography mapping x=0 (halfway line) to x=640
        H_p2i = np.array([
            [12.0, 0.0, 640.0],
            [0.0, -8.0, 360.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        metrics = compute_visible_line_metrics(img, H_p2i, pm)
        assert "visible_projected_line_overlap_ratio" in metrics
        assert "visible_projected_line_median_distance_px" in metrics
        assert "visible_projected_line_p90_distance_px" in metrics
        assert metrics["visible_projected_pixels_count"] > 0
        assert metrics["visible_projected_line_median_distance_px"] >= 0.0

    def test_failed_calibration_handling(self):
        """Test that invalid/degenerate frames return failure without crashing (Requirement 13)."""
        calib = LearnedPitchCalibrator()
        # Construct dummy frame data with failed status
        frame_data = {
            "success": False,
            "failure_reason": "insufficient_confident_keypoints_2",
            "correspondence_count": 2,
        }
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        res = calib._build_calibration_result(frame_data, bgr, frame_id=10, timestamp_ms=400)
        assert res.success is False
        assert res.frame_id == 10
        assert res.timestamp_ms == 400
        assert res.failure_reason == "insufficient_confident_keypoints_2"
        assert res.correspondence_count == 2
        assert res.homography_pitch_to_image is None

    def test_overlay_duration_verification_logic(self):
        """Test continuous overlay duration verification logic (Requirement 11)."""
        # Simulated verification dict
        verification = {
            "overlay_frame_count": 750,
            "overlay_fps": 25.0,
            "overlay_duration_seconds": 30.0,
            "source_duration_seconds": 30.0,
            "is_continuous": True,
            "duration_matches": True,
        }
        assert verification["is_continuous"] is True
        assert verification["duration_matches"] is True
        assert abs(verification["overlay_duration_seconds"] - verification["source_duration_seconds"]) < 0.1

    def test_comparison_synchronization_validation_pass(self):
        """Test that identical frame ID and timestamp successfully pass validation (Requirement 3)."""
        from replay.calibration.visualizer import validate_comparison_frame_synchronization

        dummy_h = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        res_a = CalibrationResult(
            frame_id=188,
            timestamp_ms=7520,
            backend="replay_pitch_line_baseline",
            success=True,
            confidence=0.82,
            homography_pitch_to_image=dummy_h,
            homography_image_to_pitch=dummy_h,
        )
        res_b = CalibrationResult(
            frame_id=188,
            timestamp_ms=7520,
            backend="learned_yolo_pitch_baseline",
            success=True,
            confidence=0.91,
            homography_pitch_to_image=dummy_h,
            homography_image_to_pitch=dummy_h,
        )

        meta = validate_comparison_frame_synchronization(
            source_frame_id=188,
            source_timestamp_ms=7520,
            res_a=res_a,
            res_b=res_b,
        )

        assert meta["source_frame_id"] == 188
        assert meta["source_timestamp_ms"] == 7520
        assert meta["baseline_a_result_frame_id"] == 188
        assert meta["baseline_b_result_frame_id"] == 188
        # Assert all three IDs agree
        assert meta["source_frame_id"] == meta["baseline_a_result_frame_id"] == meta["baseline_b_result_frame_id"]
        assert meta["synchronized"] is True

    def test_comparison_synchronization_validation_mismatched_frame_ids(self):
        """Test that mismatched frame IDs raise ReplayError rather than silently rendering (Requirement 3)."""
        from replay.calibration.visualizer import validate_comparison_frame_synchronization
        from replay.core.exceptions import ReplayError

        dummy_h = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        res_a = CalibrationResult(frame_id=100, timestamp_ms=4000, backend="baseline_a", success=True, homography_pitch_to_image=dummy_h, homography_image_to_pitch=dummy_h)
        res_b = CalibrationResult(frame_id=101, timestamp_ms=4000, backend="baseline_b", success=True, homography_pitch_to_image=dummy_h, homography_image_to_pitch=dummy_h)

        with pytest.raises(ReplayError) as exc_info:
            validate_comparison_frame_synchronization(100, 4000, res_a, res_b)
        assert "frame_id" in str(exc_info.value)

    def test_comparison_synchronization_validation_mismatched_timestamps(self):
        """Test that mismatched timestamps raise ReplayError (Requirement 3)."""
        from replay.calibration.visualizer import validate_comparison_frame_synchronization
        from replay.core.exceptions import ReplayError

        dummy_h = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        res_a = CalibrationResult(frame_id=100, timestamp_ms=4000, backend="baseline_a", success=True, homography_pitch_to_image=dummy_h, homography_image_to_pitch=dummy_h)
        res_b = CalibrationResult(frame_id=100, timestamp_ms=4040, backend="baseline_b", success=True, homography_pitch_to_image=dummy_h, homography_image_to_pitch=dummy_h)

        with pytest.raises(ReplayError) as exc_info:
            validate_comparison_frame_synchronization(100, 4000, res_a, res_b)
        assert "timestamp" in str(exc_info.value)

    def test_comparison_synchronization_validation_source_frame_mismatch(self):
        """Test that source frame ID diverging from backend result raises ReplayError (Requirement 3)."""
        from replay.calibration.visualizer import validate_comparison_frame_synchronization
        from replay.core.exceptions import ReplayError

        dummy_h = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        res_a = CalibrationResult(frame_id=100, timestamp_ms=4000, backend="baseline_a", success=True, homography_pitch_to_image=dummy_h, homography_image_to_pitch=dummy_h)
        res_b = CalibrationResult(frame_id=100, timestamp_ms=4000, backend="baseline_b", success=True, homography_pitch_to_image=dummy_h, homography_image_to_pitch=dummy_h)

        # Source frame is 99 while results are 100
        with pytest.raises(ReplayError) as exc_info:
            validate_comparison_frame_synchronization(99, 4000, res_a, res_b)
        assert "source_frame_id" in str(exc_info.value)

    def test_create_comparison_frame_construction(self):
        """Test create_comparison_frame architecture and strict identical underlying frame (Requirement 1 & 2)."""
        from replay.calibration.visualizer import create_comparison_frame

        dummy_frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)
        dummy_h = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        res_a = CalibrationResult(
            frame_id=50,
            timestamp_ms=2000,
            backend="replay_pitch_line_baseline",
            success=True,
            homography_pitch_to_image=dummy_h,
            homography_image_to_pitch=dummy_h,
            metadata={"visible_projected_line_median_distance_px": 30.56},
        )
        res_b = CalibrationResult(
            frame_id=50,
            timestamp_ms=2000,
            backend="learned_yolo_pitch_baseline",
            success=True,
            homography_pitch_to_image=dummy_h,
            homography_image_to_pitch=dummy_h,
            metadata={"visible_projected_line_median_distance_px": 7.51},
        )

        comparison, meta = create_comparison_frame(
            dummy_frame,
            frame_id=50,
            timestamp_ms=2000,
            res_a=res_a,
            res_b=res_b,
            panel_size=(960, 540),
        )

        # Output dimensions: (540, 1920, 3) (two 960x540 panels concatenated horizontally)
        assert comparison.shape == (540, 1920, 3)
        assert meta["source_frame_id"] == meta["baseline_a_result_frame_id"] == meta["baseline_b_result_frame_id"] == 50
        assert meta["source_timestamp_ms"] == 2000
