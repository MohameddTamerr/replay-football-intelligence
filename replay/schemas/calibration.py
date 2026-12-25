"""Canonical calibration result schema defining the multi-backend contract."""

from __future__ import annotations
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class CalibrationResult(BaseModel):
    """Authoritative calibration result contract for a single video frame.
    
    Guarantees:
    - Never exposes backend-specific internal structures.
    - All pitch coordinates are in the canonical RE:PLAY pitch frame (meters, origin at center spot).
    - Contains both image-to-pitch and pitch-to-image 3x3 homographies when successful.
    - Distinctly tags interpolated/smoothed results with is_interpolated=True.
    - Explicitly details failure reasons on unsuccessful calibrations.
    """
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field("1.0.0", description="Contract schema version")
    frame_id: int = Field(..., ge=0, description="0-indexed frame number in source video")
    timestamp_ms: int = Field(..., ge=0, description="Frame presentation timestamp in milliseconds")
    backend: str = Field(..., description="Calibration backend identifier (e.g. pitch_line, soccernet, opencv)")
    success: bool = Field(..., description="True if valid homography was successfully estimated")

    homography_image_to_pitch: Optional[List[List[float]]] = Field(
        None,
        description="3x3 projective homography mapping image pixels (u, v, 1) -> pitch meters (X, Y, 1)"
    )
    homography_pitch_to_image: Optional[List[List[float]]] = Field(
        None,
        description="3x3 projective homography mapping pitch meters (X, Y, 1) -> image pixels (u, v, 1)"
    )

    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Calibration confidence score in [0.0, 1.0]")
    reprojection_error_px: Optional[float] = Field(
        None,
        ge=0.0,
        description="Mean reprojection error in image pixels across detected correspondences"
    )
    correspondence_count: int = Field(0, ge=0, description="Number of pitch/image correspondences used")
    visible_pitch_fraction: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Estimated fraction of canonical pitch visible within image viewport"
    )
    is_interpolated: bool = Field(
        False,
        description="True if this result was generated via temporal smoothing or interpolation"
    )
    failure_reason: Optional[str] = Field(
        None,
        description="Diagnostic failure code or message if success=False (e.g. insufficient_pitch_features)"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible backend diagnostics (e.g. line segments, vanishing points)"
    )

    @model_validator(mode="after")
    def validate_homography_contract(self) -> CalibrationResult:
        if self.success:
            if self.homography_image_to_pitch is None or self.homography_pitch_to_image is None:
                raise ValueError("Both homography_image_to_pitch and homography_pitch_to_image must be provided when success=True")
            for h, name in [
                (self.homography_image_to_pitch, "homography_image_to_pitch"),
                (self.homography_pitch_to_image, "homography_pitch_to_image"),
            ]:
                if len(h) != 3 or any(len(row) != 3 for row in h):
                    raise ValueError(f"{name} must be a 3x3 matrix")
        else:
            if not self.failure_reason:
                # Provide default failure reason if omitted
                object.__setattr__(self, "failure_reason", "unspecified_calibration_failure")
        return self

    def to_h_image_to_pitch_matrix(self) -> Optional[np.ndarray]:
        """Convert homography_image_to_pitch to 3x3 float64 numpy array."""
        if self.homography_image_to_pitch is None:
            return None
        return np.array(self.homography_image_to_pitch, dtype=np.float64)

    def to_h_pitch_to_image_matrix(self) -> Optional[np.ndarray]:
        """Convert homography_pitch_to_image to 3x3 float64 numpy array."""
        if self.homography_pitch_to_image is None:
            return None
        return np.array(self.homography_pitch_to_image, dtype=np.float64)

    def project_pitch_to_image(self, points_pitch: np.ndarray) -> np.ndarray:
        """Project Nx2 pitch coordinates (meters) to Nx2 image coordinates (pixels)."""
        H = self.to_h_pitch_to_image_matrix()
        if H is None:
            raise ValueError("Cannot project points: calibration was unsuccessful")
        pts = np.asarray(points_pitch, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        homog = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
        proj = (H @ homog.T).T
        w = proj[:, 2:3]
        valid = np.abs(w) > 1e-8
        proj_pts = np.zeros((len(pts), 2), dtype=np.float64)
        proj_pts[valid.squeeze()] = proj[valid.squeeze(), :2] / w[valid.squeeze()]
        return proj_pts

    def project_image_to_pitch(self, points_image: np.ndarray) -> np.ndarray:
        """Project Nx2 image coordinates (pixels) to Nx2 canonical pitch coordinates (meters)."""
        H = self.to_h_image_to_pitch_matrix()
        if H is None:
            raise ValueError("Cannot project points: calibration was unsuccessful")
        pts = np.asarray(points_image, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        homog = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
        proj = (H @ homog.T).T
        w = proj[:, 2:3]
        valid = np.abs(w) > 1e-8
        proj_pts = np.zeros((len(pts), 2), dtype=np.float64)
        proj_pts[valid.squeeze()] = proj[valid.squeeze(), :2] / w[valid.squeeze()]
        return proj_pts
