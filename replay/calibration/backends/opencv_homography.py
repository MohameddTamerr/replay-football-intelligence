"""OpenCV-based homography calibration from point correspondences."""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from replay.calibration.base import BaseCalibrator
from replay.calibration.homography_validator import validate_homography
from replay.calibration.pitch_model import PitchModel
from replay.schemas.calibration import CalibrationResult


class OpenCVHomographyCalibrator(BaseCalibrator):
    """Direct homography calibrator using OpenCV RANSAC / LMEDS.
    
    Used for:
    - Synthetic calibration tests and benchmarks
    - Point-correspondence ground-truth evaluation
    - Lightweight unit tests without deep learning dependencies
    """

    def __init__(
        self,
        pitch_model: Optional[PitchModel] = None,
        method: int = cv2.RANSAC,
        ransac_reproj_threshold: float = 5.0,
        max_reprojection_error_px: float = 25.0,
    ):
        super().__init__(backend_name="opencv_homography", pitch_model=pitch_model)
        self.method = method
        self.ransac_reproj_threshold = ransac_reproj_threshold
        self.max_reprojection_error_px = max_reprojection_error_px
        self.is_loaded = True

    def load_model(self, weights_path: Optional[str] = None, device: str = "cpu") -> None:
        self.is_loaded = True

    def unload_model(self) -> None:
        self.is_loaded = True

    def calibrate_from_correspondences(
        self,
        image_points: np.ndarray,
        pitch_points: np.ndarray,
        frame_id: int = 0,
        timestamp_ms: int = 0,
        image_width: int = 1920,
        image_height: int = 1080,
    ) -> CalibrationResult:
        """Estimate homography directly from explicit 2D-to-2D correspondences.
        
        Args:
            image_points: Nx2 pixel coordinates [[u1, v1], ...]
            pitch_points: Nx2 canonical RE:PLAY pitch coordinates [[X1, Y1], ...]
        """
        img_pts = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        pt_pts = np.asarray(pitch_points, dtype=np.float64).reshape(-1, 2)

        if len(img_pts) < 4 or len(pt_pts) < 4:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason=f"insufficient_correspondences_{len(img_pts)}_lt_4",
                correspondence_count=len(img_pts),
            )

        if len(img_pts) != len(pt_pts):
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason="correspondence_array_length_mismatch",
                correspondence_count=min(len(img_pts), len(pt_pts)),
            )

        # Estimate H mapping pitch (X, Y) -> image (u, v)
        try:
            H_p2i, inlier_mask = cv2.findHomography(
                pt_pts,
                img_pts,
                method=self.method,
                ransacReprojThreshold=self.ransac_reproj_threshold,
            )
        except cv2.error as e:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason=f"opencv_find_homography_error_{e}",
                correspondence_count=len(img_pts),
            )

        if H_p2i is None or not np.all(np.isfinite(H_p2i)):
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason="homography_computation_failed",
                correspondence_count=len(img_pts),
            )

        # Normalize matrix so H[2, 2] == 1.0
        if abs(H_p2i[2, 2]) > 1e-9:
            H_p2i = H_p2i / H_p2i[2, 2]

        # Invert to get H_image_to_pitch
        det = np.linalg.det(H_p2i)
        if abs(det) < 1e-12:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason="singular_homography_matrix",
                correspondence_count=len(img_pts),
            )

        H_i2p = np.linalg.inv(H_p2i)
        if abs(H_i2p[2, 2]) > 1e-9:
            H_i2p = H_i2p / H_i2p[2, 2]

        # Calculate mean reprojection error in pixels
        homog_pitch = np.hstack([pt_pts, np.ones((len(pt_pts), 1))])
        proj = (H_p2i @ homog_pitch.T).T
        valid = np.abs(proj[:, 2]) > 1e-8
        if np.sum(valid) < 4:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason="projected_denominators_zero_or_negative",
                correspondence_count=len(img_pts),
            )

        proj_uv = proj[valid, :2] / proj[valid, 2:3]
        errors = np.linalg.norm(proj_uv - img_pts[valid], axis=1)

        # In RANSAC, evaluate reprojection error over identified inliers
        if inlier_mask is not None and np.sum(inlier_mask.ravel()) >= 4:
            inlier_bool = inlier_mask.ravel()[valid].astype(bool)
            if np.any(inlier_bool):
                mean_reproj_err = float(np.mean(errors[inlier_bool]))
            else:
                mean_reproj_err = float(np.mean(errors))
        else:
            mean_reproj_err = float(np.mean(errors))

        # Validate with homography validator
        val_res = validate_homography(
            H_p2i,
            pitch_model=self.pitch_model,
            image_width=image_width,
            image_height=image_height,
            correspondence_count=len(img_pts),
            reprojection_error_px=mean_reproj_err,
            max_reprojection_error_px=self.max_reprojection_error_px,
        )

        if not val_res.is_valid:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason=val_res.failure_reason,
                reprojection_error_px=round(mean_reproj_err, 2),
                correspondence_count=len(img_pts),
                visible_pitch_fraction=val_res.visible_pitch_fraction,
            )

        inlier_count = int(np.sum(inlier_mask)) if inlier_mask is not None else len(img_pts)
        confidence = min(1.0, max(0.1, (inlier_count / max(1, len(img_pts))) * max(0.1, 1.0 - mean_reproj_err / 30.0)))

        return CalibrationResult(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            backend=self.backend_name,
            success=True,
            homography_image_to_pitch=H_i2p.tolist(),
            homography_pitch_to_image=H_p2i.tolist(),
            confidence=round(confidence, 3),
            reprojection_error_px=round(mean_reproj_err, 2),
            correspondence_count=len(img_pts),
            visible_pitch_fraction=val_res.visible_pitch_fraction,
            is_interpolated=False,
            metadata={
                "inlier_count": inlier_count,
                "inlier_ratio": round(inlier_count / max(1, len(img_pts)), 3),
            },
        )

    def calibrate_frame(
        self,
        frame: Any,
        frame_id: int = 0,
        timestamp_ms: int = 0,
    ) -> CalibrationResult:
        """Calibrate frame if correspondences are provided via metadata attribute or dict."""
        if isinstance(frame, dict) and "image_points" in frame and "pitch_points" in frame:
            return self.calibrate_from_correspondences(
                frame["image_points"],
                frame["pitch_points"],
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
            )

        return CalibrationResult(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            backend=self.backend_name,
            success=False,
            failure_reason="no_correspondences_provided_for_opencv_backend",
            correspondence_count=0,
        )
