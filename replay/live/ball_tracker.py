"""High-Precision Live Ball Tracker for Real-Time Football Intelligence.

Ensures continuous, jitter-free ball tracking with physical speed gating,
parabolic physics extrapolation, and anti-ghost decay to eliminate runaway drift.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class BallObservation:
    """Single-frame ball tracking record."""
    frame_id: int
    x: float
    y: float
    confidence: float
    is_interpolated: bool = False
    speed_px_per_frame: float = 0.0
    speed_kmh: Optional[float] = None
    pitch_x: Optional[float] = None
    pitch_y: Optional[float] = None


class HighPrecisionLiveBallTracker:
    """Real-time ball tracker maintaining unbroken trajectory continuity without runaway ghosts."""

    def __init__(
        self,
        max_interpolation_frames: int = 8,
        gate_radius_px: float = 38.0,
        max_speed_px: float = 42.0,
        min_init_conf: float = 0.28,
        min_track_conf: float = 0.16,
        drag_coefficient: float = 0.88,
    ):
        self.max_interpolation_frames = max_interpolation_frames
        self.gate_radius_px = gate_radius_px
        self.max_speed_px = max_speed_px
        self.min_init_conf = min_init_conf
        self.min_track_conf = min_track_conf
        self.drag_coefficient = drag_coefficient

        # State vector: [x, y, vx, vy]
        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.confidence: float = 0.0
        self.smoothed_speed_kmh: Optional[float] = None

        self.frames_since_detection: int = 0
        self.history: List[BallObservation] = []
        self.max_history_len: int = 24

    @property
    def is_active(self) -> bool:
        """True if ball position is currently established or validly extrapolated."""
        return self.x is not None and self.frames_since_detection <= self.max_interpolation_frames

    def update(
        self,
        frame_id: int,
        candidates: List[Dict[str, Any]],
        fps: float = 25.0,
        homography: Optional[np.ndarray] = None,
    ) -> Optional[BallObservation]:
        """Update ball state with raw frame candidate detections or extrapolate via physics."""
        best_candidate: Optional[Dict[str, Any]] = None
        best_dist = float("inf")

        # Filter out candidates in stands/ad-boards
        filtered_candidates: List[Dict[str, Any]] = []
        for c in candidates:
            cy = (float(c["y1"]) + float(c["y2"])) / 2.0
            cx = (float(c["x1"]) + float(c["x2"])) / 2.0
            if cy < 280:
                continue
            if homography is not None:
                try:
                    pt = np.array([[[cx, cy]]], dtype=np.float32)
                    proj = cv2_perspective_transform(pt, homography)
                    px = float(proj[0, 0, 0])
                    py = float(proj[0, 0, 1])
                    if abs(px) > 54.0 or abs(py) > 35.5:
                        continue
                except Exception:
                    pass
            filtered_candidates.append(c)

        # 1. Candidate Association with Strict Physical Speed Limits
        if filtered_candidates:
            if not self.is_active or self.x is None or self.y is None:
                # Initialization: choose highest confidence candidate above min_init_conf
                valid_inits = [c for c in filtered_candidates if float(c.get("confidence", 0.0)) >= self.min_init_conf]
                if valid_inits:
                    best_candidate = max(valid_inits, key=lambda c: float(c.get("confidence", 0.0)))
            else:
                # Kinematic gating: search within radius of predicted location
                pred_x = self.x + self.vx
                pred_y = self.y + self.vy
                speed = math.hypot(self.vx, self.vy)
                effective_gate = min(self.max_speed_px, max(self.gate_radius_px, speed * 1.6))

                for c in filtered_candidates:
                    conf = float(c.get("confidence", 0.0))
                    if conf < self.min_track_conf:
                        continue
                    cx = (float(c["x1"]) + float(c["x2"])) / 2.0
                    cy = (float(c["y1"]) + float(c["y2"])) / 2.0
                    dist = math.hypot(cx - pred_x, cy - pred_y)

                    # Reject physical impossibilities (jumping further than max speed)
                    if dist <= effective_gate and dist < best_dist:
                        best_dist = dist
                        best_candidate = c

        # 2. State Update
        is_interpolated = False
        if best_candidate is not None:
            cx = (float(best_candidate["x1"]) + float(best_candidate["x2"])) / 2.0
            cy = (float(best_candidate["y1"]) + float(best_candidate["y2"])) / 2.0
            conf = float(best_candidate.get("confidence", 0.5))

            if self.x is not None and self.frames_since_detection <= self.max_interpolation_frames:
                # Adaptive velocity smoothing with velocity clamping
                measured_vx = cx - self.x
                measured_vy = cy - self.y
                measured_speed = math.hypot(measured_vx, measured_vy)

                if measured_speed > self.max_speed_px:
                    scale = self.max_speed_px / max(1e-4, measured_speed)
                    measured_vx *= scale
                    measured_vy *= scale

                alpha = 0.70
                self.vx = alpha * measured_vx + (1.0 - alpha) * self.vx
                self.vy = alpha * measured_vy + (1.0 - alpha) * self.vy
            else:
                self.vx = 0.0
                self.vy = 0.0

            self.x = cx
            self.y = cy
            self.confidence = conf
            self.frames_since_detection = 0
            is_interpolated = False

        elif self.is_active and self.x is not None and self.y is not None:
            # Extrapolate for at most max_interpolation_frames with rapid drag decay
            self.frames_since_detection += 1
            if self.frames_since_detection > self.max_interpolation_frames:
                self.x = None
                self.y = None
                self.confidence = 0.0
                return None

            self.x = self.x + self.vx
            self.y = self.y + self.vy
            self.vx *= self.drag_coefficient
            self.vy *= self.drag_coefficient
            self.confidence = max(0.10, self.confidence * 0.75)
            is_interpolated = True

        else:
            # Ball lost beyond recovery window
            self.x = None
            self.y = None
            self.confidence = 0.0
            return None

        # 3. Velocity & Realistic Speed Estimation
        speed_px = math.hypot(self.vx, self.vy)
        speed_kmh: Optional[float] = None
        pitch_x: Optional[float] = None
        pitch_y: Optional[float] = None

        if homography is not None and self.x is not None and self.y is not None:
            try:
                pt = np.array([[[self.x, self.y]]], dtype=np.float32)
                proj = cv2_perspective_transform(pt, homography)
                pitch_x = float(proj[0, 0, 0])
                pitch_y = float(proj[0, 0, 1])

                # Pitch-space speed estimation
                if len(self.history) >= 2 and self.history[-1].pitch_x is not None:
                    prev = self.history[-1]
                    dx_m = pitch_x - prev.pitch_x
                    dy_m = pitch_y - prev.pitch_y
                    dt = max(1, frame_id - prev.frame_id) / fps
                    m_per_s = math.hypot(dx_m, dy_m) / dt
                    raw_kmh = m_per_s * 3.6
                    # Plausible soccer ball speed range: [0, 125 km/h]
                    if 0.0 <= raw_kmh <= 125.0:
                        if self.smoothed_speed_kmh is None:
                            self.smoothed_speed_kmh = raw_kmh
                        else:
                            self.smoothed_speed_kmh = 0.20 * raw_kmh + 0.80 * self.smoothed_speed_kmh
                        if self.smoothed_speed_kmh >= 12.0:
                            speed_kmh = round(self.smoothed_speed_kmh, 1)
                        else:
                            speed_kmh = None
            except Exception:
                pass

        obs = BallObservation(
            frame_id=frame_id,
            x=self.x,
            y=self.y,
            confidence=self.confidence,
            is_interpolated=is_interpolated,
            speed_px_per_frame=speed_px,
            speed_kmh=speed_kmh,
            pitch_x=pitch_x,
            pitch_y=pitch_y,
        )

        self.history.append(obs)
        if len(self.history) > self.max_history_len:
            self.history.pop(0)

        return obs

    def get_trajectory_points(self, max_points: int = 8) -> List[Tuple[int, int, bool, float]]:
        """Return list of (x, y, is_interpolated, alpha_weight) points for sleek comet trail."""
        pts = []
        if not self.is_active or not self.history:
            return pts

        recent = self.history[-max_points:]
        n = len(recent)
        for i, o in enumerate(recent):
            alpha = (i + 1) / n
            pts.append((int(round(o.x)), int(round(o.y)), o.is_interpolated, alpha))
        return pts


def cv2_perspective_transform(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Safe pure NumPy perspective transformation."""
    num_pts = pts.shape[0] * pts.shape[1]
    flat = pts.reshape(-1, 2)
    homogeneous = np.hstack([flat, np.ones((num_pts, 1), dtype=np.float32)])
    projected = homogeneous @ H.T
    norm_w = projected[:, 2:3]
    norm_w = np.where(np.abs(norm_w) < 1e-6, 1e-6, norm_w)
    res = projected[:, :2] / norm_w
    return res.reshape(pts.shape)
