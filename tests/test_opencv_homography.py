"""Unit tests for OpenCV homography calibrator using synthetic correspondences."""

import pytest
import numpy as np
from replay.calibration.backends.opencv_homography import OpenCVHomographyCalibrator
from replay.calibration.pitch_model import PitchModel


class TestOpenCVHomographyCalibrator:
    def test_synthetic_exact_homography(self):
        calibrator = OpenCVHomographyCalibrator()

        # Known ground truth pitch points: center, halfway extremities, penalty spots
        pitch_pts = np.array([
            [0.0, 0.0],
            [0.0, 30.0],
            [0.0, -30.0],
            [-40.0, 0.0],
            [40.0, 0.0],
            [-30.0, 20.0],
            [30.0, -20.0],
            [20.0, 25.0],
        ], dtype=np.float64)

        # Ground truth homography mapping pitch -> image
        # Near touchline is bottom of image (y=-30 -> v ~ 840)
        # Far touchline is top of image (y=30 -> v ~ 240)
        H_true = np.array([
            [16.0, 0.5, 960.0],
            [0.2, -10.0, 540.0],
            [0.0001, -0.0005, 1.0],
        ], dtype=np.float64)

        # Project pitch points to image space
        homog = np.hstack([pitch_pts, np.ones((len(pitch_pts), 1))])
        proj = (H_true @ homog.T).T
        img_pts = proj[:, :2] / proj[:, 2:3]

        res = calibrator.calibrate_from_correspondences(
            image_points=img_pts,
            pitch_points=pitch_pts,
            frame_id=10,
            timestamp_ms=400,
        )

        assert res.success is True
        assert res.backend == "opencv_homography"
        assert res.frame_id == 10
        assert res.timestamp_ms == 400
        assert res.correspondence_count == len(pitch_pts)
        assert res.reprojection_error_px is not None
        assert res.reprojection_error_px < 1.0  # Exact points should have sub-pixel error
        assert res.confidence > 0.8
        assert res.homography_pitch_to_image is not None
        assert res.homography_image_to_pitch is not None

        # Check reconstructed H matches H_true up to scale
        H_est = np.array(res.homography_pitch_to_image)
        H_est_norm = H_est / H_est[2, 2]
        H_true_norm = H_true / H_true[2, 2]
        assert np.allclose(H_est_norm, H_true_norm, atol=1e-3)

    def test_noisy_correspondences_ransac(self):
        calibrator = OpenCVHomographyCalibrator(ransac_reproj_threshold=3.0)

        # 12 points
        pitch_pts = np.array([
            [0.0, 0.0], [0.0, 25.0], [0.0, -25.0],
            [-35.0, 0.0], [35.0, 0.0], [-25.0, 15.0],
            [25.0, -15.0], [15.0, 20.0], [-15.0, -20.0],
            [-40.0, 20.0], [40.0, -20.0], [20.0, 0.0],
        ], dtype=np.float64)

        H_true = np.array([
            [15.0, 0.0, 960.0],
            [0.0, -9.0, 540.0],
            [0.0, -0.0008, 1.0],
        ])

        homog = np.hstack([pitch_pts, np.ones((len(pitch_pts), 1))])
        proj = (H_true @ homog.T).T
        img_pts = proj[:, :2] / proj[:, 2:3]

        # Add Gaussian noise (sigma = 0.5 px)
        np.random.seed(42)
        noise = np.random.normal(0.0, 0.5, size=img_pts.shape)
        noisy_img_pts = img_pts + noise

        # Add 2 gross outliers
        noisy_img_pts[0] += [100.0, -150.0]
        noisy_img_pts[1] += [-80.0, 120.0]

        res = calibrator.calibrate_from_correspondences(
            image_points=noisy_img_pts,
            pitch_points=pitch_pts,
        )

        assert res.success is True
        assert res.reprojection_error_px is not None
        assert res.reprojection_error_px < 20.0

    def test_insufficient_correspondences(self):
        calibrator = OpenCVHomographyCalibrator()
        # Only 3 points (minimum 4 required for homography)
        img_pts = np.array([[100, 100], [200, 200], [300, 300]])
        pitch_pts = np.array([[0, 0], [10, 10], [20, 20]])

        res = calibrator.calibrate_from_correspondences(img_pts, pitch_pts)
        assert res.success is False
        assert "insufficient_correspondences" in res.failure_reason

    def test_length_mismatch(self):
        calibrator = OpenCVHomographyCalibrator()
        img_pts = np.array([[100, 100], [200, 200], [300, 300], [400, 400]])
        pitch_pts = np.array([[0, 0], [10, 10], [20, 20], [30, 30], [40, 40]])

        res = calibrator.calibrate_from_correspondences(img_pts, pitch_pts)
        assert res.success is False
        assert "mismatch" in res.failure_reason

    def test_calibrate_frame_dict_dispatch(self):
        calibrator = OpenCVHomographyCalibrator()
        # When passed empty frame or frame without correspondences, returns graceful failure
        res = calibrator.calibrate_frame(np.zeros((100, 100, 3), dtype=np.uint8), frame_id=5)
        assert res.success is False
        assert res.failure_reason == "no_correspondences_provided_for_opencv_backend"
