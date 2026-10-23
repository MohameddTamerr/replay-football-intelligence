"""Biomechanical metrics from RTMPose COCO-17 keypoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np

from replay.talent_id.player_window import PlayerWindow, PoseFrame


NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

KPT_THRESH = 0.30


@dataclass
class PoseMetrics:
    """Biomechanical metrics for one player and time window."""

    body_orientation_consistency: float
    balance_score: float
    movement_efficiency: float
    stride_symmetry: float
    upper_body_stability: float
    hip_rotation_avg_deg: float
    reaction_movement_score: float
    confidence: float


def compute_pose_features(window: PlayerWindow) -> PoseMetrics:
    """Compute biomechanical metrics from sufficiently detected pose frames."""
    frames = [frame for frame in window.pose_frames if _sufficient_keypoints(frame)]
    if len(frames) < 5:
        return _empty()

    balance = _available(_balance(frame) for frame in frames)
    orientation = _available(_orientation(frame) for frame in frames)
    stride = _available(_stride_symmetry(frame) for frame in frames)
    upper_stability = _available(_upper_stability(frame) for frame in frames)
    hip_rotation = _available(_hip_rotation(frame) for frame in frames)

    orientation_consistency = (
        1.0 / (1.0 + np.std(orientation)) if orientation else 0.0
    )
    reaction = _reaction_score(orientation, window.fps)
    movement_efficiency = float(np.mean(balance)) if balance else 0.0
    confidence = min(1.0, len(frames) / 20.0)

    return PoseMetrics(
        body_orientation_consistency=float(
            np.clip(orientation_consistency, 0.0, 1.0)
        ),
        balance_score=float(np.mean(balance)) if balance else 0.0,
        movement_efficiency=movement_efficiency,
        stride_symmetry=float(np.mean(stride)) if stride else 0.0,
        upper_body_stability=(
            float(np.mean(upper_stability)) if upper_stability else 0.0
        ),
        hip_rotation_avg_deg=(
            float(np.mean(np.abs(hip_rotation))) if hip_rotation else 0.0
        ),
        reaction_movement_score=float(reaction),
        confidence=float(confidence),
    )


def _available(values: Iterable[Optional[float]]) -> List[float]:
    """Materialize non-None values from a metric generator."""
    return [value for value in values if value is not None]


def _sufficient_keypoints(frame: PoseFrame, min_count: int = 10) -> bool:
    return int((frame.scores > KPT_THRESH).sum()) >= min_count


def _kp(frame: PoseFrame, index: int) -> Optional[np.ndarray]:
    """Return a keypoint if its confidence is above the configured threshold."""
    return frame.keypoints[index] if frame.scores[index] > KPT_THRESH else None


def _balance(frame: PoseFrame) -> Optional[float]:
    """Estimate balance from the mid-hip to mid-ankle lateral offset."""
    left_hip, right_hip = _kp(frame, L_HIP), _kp(frame, R_HIP)
    left_ankle, right_ankle = _kp(frame, L_ANKLE), _kp(frame, R_ANKLE)
    left_shoulder, right_shoulder = _kp(frame, L_SHOULDER), _kp(frame, R_SHOULDER)

    if (
        left_hip is None
        or right_hip is None
        or left_ankle is None
        or right_ankle is None
    ):
        return None

    hip_mid_x = (left_hip[0] + right_hip[0]) / 2
    ankle_mid_x = (left_ankle[0] + right_ankle[0]) / 2
    shoulder_width = (
        abs(left_shoulder[0] - right_shoulder[0]) + 1e-6
        if left_shoulder is not None and right_shoulder is not None
        else 50.0
    )
    offset = abs(hip_mid_x - ankle_mid_x) / shoulder_width
    return float(max(0.0, 1.0 - offset))


def _orientation(frame: PoseFrame) -> Optional[float]:
    """Return the shoulder-line angle in degrees."""
    left, right = _kp(frame, L_SHOULDER), _kp(frame, R_SHOULDER)
    if left is None or right is None:
        return None
    return float(np.degrees(np.arctan2(right[1] - left[1], right[0] - left[0])))


def _stride_symmetry(frame: PoseFrame) -> Optional[float]:
    """Compare left and right knee angles as a stride-efficiency proxy."""

    def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[float]:
        first, second = a - b, c - b
        first_norm, second_norm = np.linalg.norm(first), np.linalg.norm(second)
        if first_norm < 1e-6 or second_norm < 1e-6:
            return None
        cosine = np.dot(first, second) / (first_norm * second_norm)
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    points = [
        _kp(frame, index)
        for index in [L_HIP, L_KNEE, L_ANKLE, R_HIP, R_KNEE, R_ANKLE]
    ]
    if any(point is None for point in points):
        return None
    left_hip, left_knee, left_ankle = points[0], points[1], points[2]
    right_hip, right_knee, right_ankle = points[3], points[4], points[5]
    if (
        left_hip is None
        or left_knee is None
        or left_ankle is None
        or right_hip is None
        or right_knee is None
        or right_ankle is None
    ):
        return None
    left_angle = angle(left_hip, left_knee, left_ankle)
    right_angle = angle(right_hip, right_knee, right_ankle)
    if left_angle is None or right_angle is None:
        return None
    return float(max(0.0, 1.0 - abs(left_angle - right_angle) / 90.0))


def _upper_stability(frame: PoseFrame) -> Optional[float]:
    """Estimate upper-body stability from shoulder-line tilt."""
    left, right = _kp(frame, L_SHOULDER), _kp(frame, R_SHOULDER)
    if left is None or right is None:
        return None
    tilt = abs(left[1] - right[1]) / (abs(left[0] - right[0]) + 1e-6)
    return float(max(0.0, 1.0 - min(tilt, 1.0)))


def _hip_rotation(frame: PoseFrame) -> Optional[float]:
    """Return the hip-axis angle relative to horizontal in degrees."""
    left, right = _kp(frame, L_HIP), _kp(frame, R_HIP)
    if left is None or right is None:
        return None
    return float(np.degrees(np.arctan2(right[1] - left[1], right[0] - left[0])))


def _reaction_score(orientations: List[float], fps: float) -> float:
    """Score fast body reorientation, normalized to approximately 30 deg/s."""
    if len(orientations) < 2:
        return 0.0
    differences = np.abs(np.diff(orientations))
    differences = np.where(differences > 180, 360 - differences, differences)
    effective_fps = fps / 5.0
    rate_deg_sec = float(np.mean(differences)) * effective_fps
    return float(min(1.0, rate_deg_sec / 30.0))


def _empty() -> PoseMetrics:
    """Return zero-valued metrics for an insufficient pose window."""
    return PoseMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
