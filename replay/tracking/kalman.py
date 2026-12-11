"""Kalman filter for bounding box tracking in image coordinate space.

Standard 8-dimensional state space:
[cx, cy, a, h, vx, vy, va, vh]
where (cx, cy) is box center, a is aspect ratio (w/h), h is height,
and (vx, vy, va, vh) are their respective velocities.
"""

from __future__ import annotations
from typing import Tuple
import numpy as np


class KalmanBoxTracker:
    """Kalman filter tracking a single bounding box state."""

    count = 0

    def __init__(
        self,
        bbox: list[float] | tuple[float, float, float, float],
        pos_process_noise: float = 1.0,
        vel_process_noise: float = 1.0,
    ):
        """Initialize filter with initial bounding box [x1, y1, x2, y2]."""
        # 8-state vector, 4-measurement vector
        self._dim_x = 8
        self._dim_z = 4

        # State transition matrix F
        self.F = np.eye(self._dim_x, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        # Measurement matrix H
        self.H = np.eye(self._dim_z, self._dim_x, dtype=np.float32)

        # Measurement noise R
        self.R = np.eye(self._dim_z, dtype=np.float32)
        self.R[0, 0] = 1.0
        self.R[1, 1] = 1.0
        self.R[2, 2] = 10.0
        self.R[3, 3] = 1.0

        # Process covariance Q - responsive velocity noise prevents inertia lag during fast accelerations
        self.Q = np.eye(self._dim_x, dtype=np.float32)
        for i in range(4):
            self.Q[i, i] = float(pos_process_noise)
            self.Q[i + 4, i + 4] = float(vel_process_noise)

        # Error covariance P
        self.P = np.eye(self._dim_x, dtype=np.float32) * 10.0
        for i in range(4, 8):
            self.P[i, i] = 1000.0

        # Initial state x
        self.x = np.zeros((self._dim_x, 1), dtype=np.float32)
        z = self._bbox_to_z(bbox)
        self.x[:4] = z

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history: list[np.ndarray] = []
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

    @staticmethod
    def _bbox_to_z(bbox: list[float] | tuple[float, float, float, float]) -> np.ndarray:
        """Convert [x1, y1, x2, y2] to measurement [cx, cy, a, h]^T."""
        w = max(1e-4, bbox[2] - bbox[0])
        h = max(1e-4, bbox[3] - bbox[1])
        cx = bbox[0] + w / 2.0
        cy = bbox[1] + h / 2.0
        a = w / float(h)
        return np.array([[cx], [cy], [a], [h]], dtype=np.float32)

    @staticmethod
    def _x_to_bbox(x: np.ndarray) -> list[float]:
        """Convert state [cx, cy, a, h]^T to [x1, y1, x2, y2]."""
        cx = float(x[0, 0])
        cy = float(x[1, 0])
        a = max(1e-4, float(x[2, 0]))
        h = max(1e-4, float(x[3, 0]))
        w = a * h
        return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]

    def predict(self) -> list[float]:
        """Advance state vector by one time step."""
        if (self.x[6, 0] + self.x[2, 0]) <= 0:
            self.x[6, 0] = 0.0

        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self._x_to_bbox(self.x))
        return self.history[-1]

    def update(self, bbox: list[float] | tuple[float, float, float, float]) -> None:
        """Update state vector with new measurement bbox [x1, y1, x2, y2]."""
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1

        z = self._bbox_to_z(bbox)
        y = z - np.dot(self.H, self.x)
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        self.x = self.x + np.dot(K, y)
        I = np.eye(self._dim_x, dtype=np.float32)
        self.P = np.dot(I - np.dot(K, self.H), self.P)

    def apply_camera_motion(self, M: np.ndarray) -> None:
        """Compensate state vector and covariance for camera motion using 2x3 affine matrix M.

        Transforms [cx, cy] by M:
            cx' = M[0,0]*cx + M[0,1]*cy + M[0,2]
            cy' = M[1,0]*cx + M[1,1]*cy + M[1,2]
        Scales height h by scale factor:
            s = sqrt(M[0,0]^2 + M[0,1]^2)
            h' = h * s
        Rotates/scales velocities [vx, vy]:
            vx' = M[0,0]*vx + M[0,1]*vy
            vy' = M[1,0]*vx + M[1,1]*vy
            vh' = vh * s
        """
        if M is None or M.shape != (2, 3):
            return

        cx = float(self.x[0, 0])
        cy = float(self.x[1, 0])
        h = float(self.x[3, 0])
        vx = float(self.x[4, 0])
        vy = float(self.x[5, 0])
        vh = float(self.x[7, 0])

        new_cx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
        new_cy = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]

        scale = float(np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2))
        if scale <= 1e-4:
            scale = 1.0

        new_h = h * scale
        new_vx = M[0, 0] * vx + M[0, 1] * vy
        new_vy = M[1, 0] * vx + M[1, 1] * vy
        new_vh = vh * scale

        self.x[0, 0] = new_cx
        self.x[1, 0] = new_cy
        self.x[3, 0] = new_h
        self.x[4, 0] = new_vx
        self.x[5, 0] = new_vy
        self.x[7, 0] = new_vh

        # Transform 2D position and velocity covariance
        R_rot = M[:2, :2]
        self.P[:2, :2] = np.dot(np.dot(R_rot, self.P[:2, :2]), R_rot.T)
        self.P[4:6, 4:6] = np.dot(np.dot(R_rot, self.P[4:6, 4:6]), R_rot.T)

    def get_state(self) -> list[float]:
        """Return current bounding box estimate [x1, y1, x2, y2]."""
        return self._x_to_bbox(self.x)

