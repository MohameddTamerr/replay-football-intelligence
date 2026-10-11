"""Pitch-only LK feature tracking with forward/backward consistency checks."""

from __future__ import annotations

import cv2
import numpy as np


class PitchFeatureTracker:
    def __init__(self) -> None:
        self.prev_gray: np.ndarray | None = None
        self.points: np.ndarray | None = None

    @staticmethod
    def turf_mask(frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, np.array((30, 25, 25)), np.array((95, 255, 255)))

    def seed(self, frame_bgr: np.ndarray, projected_points: np.ndarray) -> int:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        pts = np.asarray(projected_points, dtype=np.float32).reshape(-1, 2)
        valid = (pts[:, 0] >= 2) & (pts[:, 0] < w - 2) & (pts[:, 1] >= 2) & (pts[:, 1] < h - 2)
        # Points are semantic pitch geometry; turf filtering excludes crowd/graphics.
        mask = self.turf_mask(frame_bgr)
        pts = pts[valid]
        pts = np.array([p for p in pts if mask[int(p[1]), int(p[0])] > 0], dtype=np.float32)
        self.prev_gray = gray
        self.points = pts.reshape(-1, 1, 2) if len(pts) else None
        return len(pts)

    def track(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None or self.points is None or len(self.points) < 4:
            self.prev_gray = gray
            return None, None, 0.0
        next_pts, status_f, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.points, None, winSize=(21, 21), maxLevel=3)
        if next_pts is None or status_f is None:
            self.prev_gray = gray
            self.points = None
            return None, None, 0.0
        back_pts, status_b, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, next_pts, None, winSize=(21, 21), maxLevel=3)
        fb = np.linalg.norm(self.points.reshape(-1, 2) - back_pts.reshape(-1, 2), axis=1)
        good = (status_f.ravel() > 0) & (status_b.ravel() > 0) & (fb < 1.5)
        old = self.points.reshape(-1, 2)[good]
        new = next_pts.reshape(-1, 2)[good]
        mask = self.turf_mask(frame_bgr)
        if len(new):
            keep = np.array([0 <= int(p[0]) < mask.shape[1] and 0 <= int(p[1]) < mask.shape[0] and mask[int(p[1]), int(p[0])] > 0 for p in new])
            old, new = old[keep], new[keep]
        self.prev_gray = gray
        self.points = new.reshape(-1, 1, 2).astype(np.float32) if len(new) else None
        agreement = float(len(new) / max(1, len(good)))
        return old.astype(np.float32), new.astype(np.float32), agreement
