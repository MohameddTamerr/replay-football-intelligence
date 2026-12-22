"""Camera Motion Compensation (CMC) for football broadcast sequences.

Compensates tracking Kalman filter states and trajectories for camera panning,
tilting, and zooming between consecutive video frames.
Supports:
1. Stage 2 calibration homography transformation (M = H_t^-1 @ H_{t-1})
2. Sparse background feature matching via cv2.estimateAffinePartial2D with RANSAC
"""

from __future__ import annotations
import logging
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraMotionCompensator:
    """Computes rigid/affine 2D transformation between consecutive frames."""

    def __init__(
        self,
        max_features: int = 400,
        quality_level: float = 0.01,
        min_distance: float = 12.0,
        ransac_thresh: float = 3.0,
    ):
        self.max_features = max_features
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.ransac_thresh = ransac_thresh

        self.prev_gray: Optional[np.ndarray] = None
        self.prev_h_i2p: Optional[np.ndarray] = None
        self.last_transform: np.ndarray = np.eye(2, 3, dtype=np.float32)

    def reset(self) -> None:
        """Reset internal frame cache."""
        self.prev_gray = None
        self.prev_h_i2p = None
        self.last_transform = np.eye(2, 3, dtype=np.float32)

    def compute_motion(
        self,
        curr_frame: Optional[np.ndarray] = None,
        h_i2p_curr: Optional[np.ndarray] = None,
        h_i2p_prev: Optional[np.ndarray] = None,
        exclude_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> np.ndarray:
        """Compute 2x3 affine transformation matrix M mapping coords from previous frame to current frame.
        
        pt_curr = M @ [pt_prev_x, pt_prev_y, 1]^T
        """
        # Strategy 1: If homographies are available for both frames, compute projective displacement
        prev_h = h_i2p_prev if h_i2p_prev is not None else self.prev_h_i2p

        if prev_h is not None and h_i2p_curr is not None:
            try:
                # M_rel maps image_{t-1} -> pitch -> image_t
                # pt_pitch = H_{t-1} @ pt_{t-1}
                # pt_t = H_t^-1 @ pt_pitch = (H_t^-1 @ H_{t-1}) @ pt_{t-1}
                H_curr_p2i = np.linalg.inv(h_i2p_curr)
                H_rel = H_curr_p2i @ prev_h
                if abs(H_rel[2, 2]) > 1e-9:
                    H_rel /= H_rel[2, 2]

                # Convert local 3x3 projective transformation into affine approximation around image center
                # Sample 4 reference points across pitch viewing area (1920x1080)
                src_pts = np.array([
                    [480.0, 270.0],
                    [1440.0, 270.0],
                    [480.0, 810.0],
                    [1440.0, 810.0],
                ], dtype=np.float32)
                src_homo = np.hstack([src_pts, np.ones((4, 1), dtype=np.float32)])
                dst_homo = (H_rel @ src_homo.T).T
                dst_pts = (dst_homo[:, :2] / dst_homo[:, 2:3]).astype(np.float32)

                M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts)
                if M is not None and not np.isnan(M).any():
                    # Sanity check: displacement should not exceed 150 px between adjacent frames
                    dx = abs(M[0, 2])
                    dy = abs(M[1, 2])
                    if dx < 150.0 and dy < 150.0:
                        self.prev_h_i2p = h_i2p_curr.copy() if h_i2p_curr is not None else None
                        self.last_transform = M.astype(np.float32)
                        return self.last_transform
            except Exception as e:
                logger.debug("Homography relative transform fallback: %s", e)

        # Strategy 2: Sparse optical flow on non-player turf features (2x downsampled for high performance)
        gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY) if (curr_frame is not None and len(curr_frame.shape) == 3) else curr_frame
        if gray is not None and self.prev_gray is not None:
            try:
                scale = 0.5
                small_prev = cv2.resize(self.prev_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                small_curr = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

                # Mask out player boxes so optical flow only tracks stationary turf/stadium
                mask = np.ones(small_prev.shape, dtype=np.uint8) * 255
                if exclude_boxes:
                    for b in exclude_boxes:
                        x1 = max(0, int(b[0] * scale) - 3)
                        y1 = max(0, int(b[1] * scale) - 3)
                        x2 = min(mask.shape[1], int(b[2] * scale) + 3)
                        y2 = min(mask.shape[0], int(b[3] * scale) + 3)
                        mask[y1:y2, x1:x2] = 0

                pts_prev = cv2.goodFeaturesToTrack(
                    small_prev,
                    maxCorners=self.max_features,
                    qualityLevel=self.quality_level,
                    minDistance=max(4.0, self.min_distance * scale),
                    mask=mask,
                )

                if pts_prev is not None and len(pts_prev) >= 10:
                    pts_curr, status, err = cv2.calcOpticalFlowPyrLK(
                        small_prev,
                        small_curr,
                        pts_prev,
                        None,
                        winSize=(15, 15),
                        maxLevel=2,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
                    )

                    valid = (status == 1).reshape(-1)
                    p0 = pts_prev[valid]
                    p1 = pts_curr[valid]

                    if len(p0) >= 8:
                        M_small, inliers = cv2.estimateAffinePartial2D(
                            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_thresh * scale
                        )
                        if M_small is not None and not np.isnan(M_small).any():
                            # Rescale translation to original full image coordinates
                            M = M_small.copy().astype(np.float32)
                            M[0, 2] /= scale
                            M[1, 2] /= scale

                            # Check plausible camera pan displacement
                            dx = abs(M[0, 2])
                            dy = abs(M[1, 2])
                            if dx < 120.0 and dy < 80.0:
                                self.prev_gray = gray.copy()
                                if h_i2p_curr is not None:
                                    self.prev_h_i2p = h_i2p_curr.copy()
                                self.last_transform = M.astype(np.float32)
                                return self.last_transform
            except Exception as e:
                logger.debug("Optical flow CMC fallback: %s", e)

        # Fallback: Identity transform (no compensation)
        if gray is not None:
            self.prev_gray = gray.copy()
        if h_i2p_curr is not None:
            self.prev_h_i2p = h_i2p_curr.copy()
        self.last_transform = np.eye(2, 3, dtype=np.float32)
        return self.last_transform

    @staticmethod
    def apply_transform_to_box(bbox: Sequence[float], M: np.ndarray) -> list[float]:
        """Apply 2x3 affine matrix to bounding box [x1, y1, x2, y2]."""
        if M is None or np.allclose(M, np.eye(2, 3)):
            return list(bbox)

        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
        pts = np.array([
            [x1, y1, 1.0],
            [x2, y1, 1.0],
            [x2, y2, 1.0],
            [x1, y2, 1.0],
        ], dtype=np.float32).T

        transformed = M @ pts  # shape: (2, 4)
        new_x1 = float(np.min(transformed[0]))
        new_y1 = float(np.min(transformed[1]))
        new_x2 = float(np.max(transformed[0]))
        new_y2 = float(np.max(transformed[1]))

        # Safeguard dimensions
        w = max(2.0, new_x2 - new_x1)
        h = max(2.0, new_y2 - new_y1)
        return [new_x1, new_y1, new_x1 + w, new_y1 + h]
