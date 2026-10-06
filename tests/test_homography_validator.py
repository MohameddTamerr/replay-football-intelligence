"""Unit tests for homography validation and sanity checking."""

import pytest
import numpy as np
from replay.calibration.homography_validator import validate_homography
from replay.calibration.pitch_model import PitchModel


class TestHomographyValidator:
    def test_reject_none(self):
        res = validate_homography(None)
        assert not res.is_valid
        assert res.failure_reason == "homography_matrix_none"

    def test_reject_wrong_shape(self):
        res = validate_homography(np.eye(4))
        assert not res.is_valid
        assert "invalid_shape" in res.failure_reason

    def test_reject_nan_and_inf(self):
        H = np.eye(3)
        H[0, 0] = np.nan
        res = validate_homography(H)
        assert not res.is_valid
        assert res.failure_reason == "non_finite_matrix_elements"

        H[0, 0] = np.inf
        res2 = validate_homography(H)
        assert not res2.is_valid
        assert res2.failure_reason == "non_finite_matrix_elements"

    def test_reject_identity_fallback(self):
        # The validator must never accept identity matrix as a valid pitch calibration
        H = np.eye(3)
        res = validate_homography(H)
        assert not res.is_valid
        assert res.failure_reason == "identity_homography_rejected"

    def test_reject_singular_matrix(self):
        H = np.array([
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [0.0, 0.0, 1.0],
        ])
        res = validate_homography(H)
        assert not res.is_valid
        assert "singular_matrix" in res.failure_reason

    def test_reject_insufficient_correspondences(self):
        H = np.array([
            [15.0, 0.0, 960.0],
            [0.0, -10.0, 540.0],
            [0.0, 0.0, 1.0],
        ])
        res = validate_homography(H, correspondence_count=3, min_correspondences=4)
        assert not res.is_valid
        assert "insufficient_correspondences" in res.failure_reason

    def test_reject_large_reprojection_error(self):
        H = np.array([
            [15.0, 0.0, 960.0],
            [0.0, -10.0, 540.0],
            [0.0, 0.0, 1.0],
        ])
        res = validate_homography(H, reprojection_error_px=35.0, max_reprojection_error_px=25.0)
        assert not res.is_valid
        assert "reprojection_error_too_large" in res.failure_reason

    def test_reject_points_behind_camera(self):
        # Denominator w <= 0 for center
        H = np.array([
            [15.0, 0.0, 960.0],
            [0.0, -10.0, 540.0],
            [0.0, 0.0, -1.0],  # Negative depth
        ])
        res = validate_homography(H)
        assert not res.is_valid
        assert res.failure_reason == "pitch_center_behind_camera"

    def test_reject_inverted_vertical_axis(self):
        # Halfway line top has higher y in pixels (lower in image) than halfway bottom
        # This corresponds to a flipped vertical axis
        H = np.array([
            [15.0, 0.0, 960.0],
            [0.0, 10.0, 540.0],  # Positive sy makes top y > bottom y in pixel space
            [0.0, 0.0, 1.0],
        ])
        res = validate_homography(H)
        assert not res.is_valid
        assert res.failure_reason == "inverted_pitch_vertical_axis"

    def test_accept_plausible_broadcast_homography(self):
        # Typical broadcast homography:
        # Origin (0, 0) maps to center of image (960, 540)
        # Near touchline (y=-34) maps to bottom of screen (y ~ 900)
        # Far touchline (y=+34) maps to upper part of screen (y ~ 200)
        # sy < 0 (broadcast perspective: near pitch is bottom of image)
        H = np.array([
            [15.0, 0.0, 960.0],
            [0.0, -10.0, 540.0],
            [0.0, -0.001, 1.0],
        ])
        res = validate_homography(H, correspondence_count=8, reprojection_error_px=4.2)
        assert res.is_valid
        assert res.failure_reason is None
        assert res.visible_pitch_fraction > 0.05
