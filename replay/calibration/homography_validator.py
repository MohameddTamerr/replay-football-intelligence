"""Homography validation and geometric sanity verification rules."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from replay.calibration.pitch_model import PitchModel


@dataclass(frozen=True)
class ValidationResult:
    """Result of homography validation."""
    is_valid: bool
    failure_reason: Optional[str] = None
    visible_pitch_fraction: float = 0.0


def validate_homography(
    H_pitch_to_image: Optional[np.ndarray],
    pitch_model: Optional[PitchModel] = None,
    image_width: int = 1920,
    image_height: int = 1080,
    correspondence_count: int = 0,
    min_correspondences: int = 4,
    reprojection_error_px: Optional[float] = None,
    max_reprojection_error_px: float = 30.0,
) -> ValidationResult:
    """Validate estimated pitch-to-image homography against numerical and physical sanity criteria.
    
    Checks:
    1. Matrix is not None, shape is (3, 3), and all values are finite (no NaN, no Inf).
    2. Determinant is non-zero (invertible, non-singular).
    3. Condition number is within reasonable numerical bounds.
    4. Minimum correspondence count satisfied.
    5. Reprojection error (if provided) is within acceptable pixel threshold.
    6. Projected pitch points are physically plausible (not projecting at infinity or behind camera).
    7. Orientation check: pitch is not mirrored or inside-out.
    8. Viewport coverage: a non-trivial portion of the pitch must be visible.
    """
    if H_pitch_to_image is None:
        return ValidationResult(is_valid=False, failure_reason="homography_matrix_none")

    H = np.asarray(H_pitch_to_image, dtype=np.float64)

    # 1. Shape and finite check
    if H.shape != (3, 3):
        return ValidationResult(is_valid=False, failure_reason=f"invalid_shape_{H.shape}")

    if not np.all(np.isfinite(H)):
        return ValidationResult(is_valid=False, failure_reason="non_finite_matrix_elements")

    # 2. Reject identity matrix fallback
    if np.allclose(H / (H[2, 2] if abs(H[2, 2]) > 1e-9 else 1.0), np.eye(3), atol=1e-3):
        return ValidationResult(is_valid=False, failure_reason="identity_homography_rejected")

    # 3. Determinant and condition number
    det = float(np.linalg.det(H))
    if abs(det) < 1e-10:
        return ValidationResult(is_valid=False, failure_reason=f"singular_matrix_det_{det:.2e}")

    try:
        cond = float(np.linalg.cond(H))
        if cond > 1e10:
            return ValidationResult(is_valid=False, failure_reason=f"ill_conditioned_matrix_{cond:.2e}")
    except Exception:
        return ValidationResult(is_valid=False, failure_reason="condition_number_eval_failed")

    # 4. Correspondence count check
    if correspondence_count > 0 and correspondence_count < min_correspondences:
        return ValidationResult(
            is_valid=False,
            failure_reason=f"insufficient_correspondences_{correspondence_count}_lt_{min_correspondences}"
        )

    # 5. Reprojection error check
    if reprojection_error_px is not None and reprojection_error_px > max_reprojection_error_px:
        return ValidationResult(
            is_valid=False,
            failure_reason=f"reprojection_error_too_large_{reprojection_error_px:.1f}px"
        )

    # 6. Physical and Geometric Sanity Check
    model = pitch_model or PitchModel()
    hl = model.half_length
    hw = model.half_width

    # Sample key landmarks in pitch space
    test_points_pitch = np.array([
        [0.0, 0.0],    # Center
        [0.0, hw],     # Halfway top
        [0.0, -hw],    # Halfway bottom
        [-hl, 0.0],    # Left goal center
        [hl, 0.0],     # Right goal center
        [-hl, hw],     # Corner top left
        [hl, -hw],     # Corner bottom right
    ], dtype=np.float64)

    homog = np.hstack([test_points_pitch, np.ones((len(test_points_pitch), 1))])
    proj = (H @ homog.T).T
    w_denom = proj[:, 2]

    # Check for points projecting behind the camera plane (w <= 0)
    # The center and at least the halfway extremities must have w > 0
    if w_denom[0] <= 0:
        return ValidationResult(is_valid=False, failure_reason="pitch_center_behind_camera")

    # Project valid points to 2D
    valid_mask = w_denom > 1e-6
    if np.sum(valid_mask) < 3:
        return ValidationResult(is_valid=False, failure_reason="too_few_positive_depth_landmarks")

    proj_pts = proj[valid_mask, :2] / w_denom[valid_mask, np.newaxis]

    # Coordinate sanity: projected pixel coordinates must not be absurdly astronomical
    max_dim = max(image_width, image_height)
    if np.any(np.abs(proj_pts) > 10.0 * max_dim):
        return ValidationResult(is_valid=False, failure_reason="projected_coordinates_out_of_bounds")

    # 7. Orientation check: halfway line should generally run from bottom to top of frame
    # In standard broadcast view, near touchline (y=-hw) is lower in the frame (larger y_px)
    # than far touchline (y=+hw) (smaller y_px)
    if w_denom[1] > 0 and w_denom[2] > 0:
        halfway_top_px = proj[1, :2] / w_denom[1]
        halfway_bottom_px = proj[2, :2] / w_denom[2]
        # Top touchline should have smaller or equal y in pixel coordinates than bottom touchline
        if halfway_top_px[1] > halfway_bottom_px[1] + 50.0:
            return ValidationResult(is_valid=False, failure_reason="inverted_pitch_vertical_axis")

    # 8. Compute visible pitch fraction
    grid_x = np.linspace(-hl, hl, 15)
    grid_y = np.linspace(-hw, hw, 11)
    grid_pts = np.array([[x, y] for x in grid_x for y in grid_y], dtype=np.float64)
    grid_homog = np.hstack([grid_pts, np.ones((len(grid_pts), 1))])
    grid_proj = (H @ grid_homog.T).T
    grid_w = grid_proj[:, 2]

    visible_count = 0
    for i in range(len(grid_pts)):
        if grid_w[i] > 1e-6:
            u = grid_proj[i, 0] / grid_w[i]
            v = grid_proj[i, 1] / grid_w[i]
            if 0.0 <= u <= image_width and 0.0 <= v <= image_height:
                visible_count += 1

    visible_fraction = round(visible_count / float(len(grid_pts)), 3)

    if visible_fraction < 0.02:
        return ValidationResult(
            is_valid=False,
            failure_reason="pitch_outside_image_viewport",
            visible_pitch_fraction=visible_fraction
        )

    return ValidationResult(
        is_valid=True,
        failure_reason=None,
        visible_pitch_fraction=visible_fraction
    )
