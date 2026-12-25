"""Pitch coordinate system conventions, homography projection, and spatial boundary semantics."""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from replay.schemas.gamestate import ProjectionStatus

logger = logging.getLogger(__name__)

# Standard IFAB football pitch dimensions in meters (RE:PLAY canonical coordinate system)
PITCH_LENGTH_METERS = 105.0
PITCH_WIDTH_METERS = 68.0

# Center-origin bounds: [-52.5, +52.5] along length (X), [-34.0, +34.0] along width (Y)
PITCH_X_MIN = -PITCH_LENGTH_METERS / 2.0  # -52.5 m
PITCH_X_MAX = PITCH_LENGTH_METERS / 2.0   # +52.5 m
PITCH_Y_MIN = -PITCH_WIDTH_METERS / 2.0   # -34.0 m
PITCH_Y_MAX = PITCH_WIDTH_METERS / 2.0    # +34.0 m

# Off-pitch valid run-off margins (assistant referees, benches, technical areas, corners)
RUNOFF_MARGIN_X = 7.5   # Up to 60.0 m
RUNOFF_MARGIN_Y = 8.0   # Up to 42.0 m

VALID_OFF_PITCH_X_MAX = PITCH_X_MAX + RUNOFF_MARGIN_X  # 60.0 m
VALID_OFF_PITCH_Y_MAX = PITCH_Y_MAX + RUNOFF_MARGIN_Y  # 42.0 m

# Maximum feasible human sprint speed for diagnostic warning (15.0 m/s ~ 54 km/h)
MAX_HUMAN_SPRINT_SPEED_MPS = 15.0


def compute_human_bottom_center_anchor(bbox_dict_or_obj: Any) -> Tuple[float, float]:
    """Compute the ground-plane contact point anchor for human entities.
    
    Formula:
        u = (x1 + x2) / 2.0
        v = y2
        
    This approximates the ground-contact location (feet) on the turf plane.
    Do NOT use bbox center for human pitch projection.
    """
    if hasattr(bbox_dict_or_obj, "x1"):
        x1 = float(bbox_dict_or_obj.x1)
        x2 = float(bbox_dict_or_obj.x2)
        y2 = float(bbox_dict_or_obj.y2)
    elif isinstance(bbox_dict_or_obj, dict):
        x1 = float(bbox_dict_or_obj["x1"])
        x2 = float(bbox_dict_or_obj["x2"])
        y2 = float(bbox_dict_or_obj["y2"])
    else:
        raise ValueError(f"Unsupported bbox type: {type(bbox_dict_or_obj)}")

    u = (x1 + x2) / 2.0
    v = y2
    return (float(round(u, 2)), float(round(v, 2)))


def compute_ball_center_anchor(bbox_dict_or_obj: Any) -> Tuple[float, float]:
    """Compute image center anchor for match ball entity."""
    if hasattr(bbox_dict_or_obj, "x1"):
        x1 = float(bbox_dict_or_obj.x1)
        y1 = float(bbox_dict_or_obj.y1)
        x2 = float(bbox_dict_or_obj.x2)
        y2 = float(bbox_dict_or_obj.y2)
    elif isinstance(bbox_dict_or_obj, dict):
        x1 = float(bbox_dict_or_obj["x1"])
        y1 = float(bbox_dict_or_obj["y1"])
        x2 = float(bbox_dict_or_obj["x2"])
        y2 = float(bbox_dict_or_obj["y2"])
    else:
        raise ValueError(f"Unsupported bbox type: {type(bbox_dict_or_obj)}")

    u = (x1 + x2) / 2.0
    v = (y1 + y2) / 2.0
    return (float(round(u, 2)), float(round(v, 2)))


def validate_homography_matrix(homography: Optional[np.ndarray]) -> Tuple[bool, Optional[str]]:
    """Validate numerical and geometric integrity of a 3x3 homography matrix."""
    if homography is None:
        return False, "Homography matrix is None"

    if not isinstance(homography, np.ndarray):
        try:
            homography = np.array(homography, dtype=np.float64)
        except Exception as e:
            return False, f"Cannot convert to numpy array: {e}"

    if homography.shape != (3, 3):
        return False, f"Invalid homography shape: expected (3, 3), got {homography.shape}"

    if not np.all(np.isfinite(homography)):
        return False, "Homography contains NaN or infinite values"

    det = float(np.linalg.det(homography))
    if abs(det) < 1e-12:
        return False, f"Singular homography matrix (det={det})"

    try:
        cond = float(np.linalg.cond(homography))
        if cond > 1e10:
            return False, f"Ill-conditioned homography matrix (cond={cond})"
    except Exception:
        pass

    return True, None


def project_image_point_to_pitch(
    anchor_uv: Tuple[float, float],
    homography_i2p: Optional[np.ndarray],
) -> Tuple[Optional[float], Optional[float], ProjectionStatus]:
    """Project image pixel coordinate (u, v) to metric canonical pitch coordinates (X, Y) in meters.
    
    IMPORTANT CONSTRAINTS:
    - Never silently clamp projected coordinates to pitch boundaries.
    - Raw coordinates are preserved even when off-pitch.
    - If homography is invalid or projection singular, return (None, None, status).
    """
    is_valid, reason = validate_homography_matrix(homography_i2p)
    if not is_valid:
        return None, None, ProjectionStatus.INVALID_HOMOGRAPHY

    u, v = anchor_uv
    pt_img = np.array([u, v, 1.0], dtype=np.float64)
    pt_proj = homography_i2p @ pt_img

    w = float(pt_proj[2])
    if abs(w) < 1e-9 or not np.isfinite(w):
        return None, None, ProjectionStatus.INVALID_HOMOGRAPHY

    x = float(pt_proj[0] / w)
    y = float(pt_proj[1] / w)

    if not (np.isfinite(x) and np.isfinite(y)):
        return None, None, ProjectionStatus.INVALID_HOMOGRAPHY

    # Determine boundary status without clamping
    if abs(x) <= PITCH_X_MAX and abs(y) <= PITCH_Y_MAX:
        status = ProjectionStatus.VALID_ON_PITCH
    elif abs(x) <= VALID_OFF_PITCH_X_MAX and abs(y) <= VALID_OFF_PITCH_Y_MAX:
        status = ProjectionStatus.VALID_OFF_PITCH
    else:
        status = ProjectionStatus.OUTLIER

    return round(x, 2), round(y, 2), status


def compute_instantaneous_speed(
    p1: Optional[Tuple[float, float]],
    p2: Optional[Tuple[float, float]],
    delta_t_seconds: float,
) -> Tuple[Optional[float], bool]:
    """Compute instantaneous speed in m/s between two pitch points over delta_t.
    
    Returns:
        (speed_mps, is_speed_outlier)
    """
    if p1 is None or p2 is None or delta_t_seconds <= 0:
        return None, False

    dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    speed = dist / delta_t_seconds
    is_outlier = speed > MAX_HUMAN_SPRINT_SPEED_MPS
    return round(speed, 2), is_outlier
