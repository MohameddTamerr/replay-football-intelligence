"""Abstract interface for camera calibration and homography estimation backends."""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np
from replay.calibration.pitch_model import PitchModel
from replay.schemas.calibration import CalibrationResult
from replay.schemas.perception import CameraParameters


class BaseCalibrator(ABC):
    """Abstract interface contract for multi-backend camera calibration.
    
    All calibration backends (e.g. OpenCV, PitchLine, SoccerNet, TVCalib, PnLCalib)
    must implement this abstraction boundary and return standardized CalibrationResult
    objects in canonical RE:PLAY pitch coordinates.
    """

    def __init__(
        self,
        backend_name: str = "base",
        pitch_model: Optional[PitchModel] = None,
    ):
        self.backend_name = backend_name
        self.pitch_model = pitch_model or PitchModel()
        self.is_loaded: bool = False

    @abstractmethod
    def load_model(self, weights_path: Optional[str] = None, device: str = "cpu") -> None:
        """Load calibration models or prepare backend resources."""
        pass

    @abstractmethod
    def calibrate_frame(
        self,
        frame: Any,
        frame_id: int = 0,
        timestamp_ms: int = 0,
    ) -> CalibrationResult:
        """Perform camera calibration on a single frame.
        
        Returns:
            Canonical CalibrationResult containing both homographies, confidence,
            reprojection residuals, and failure details if unsuccessful.
        """
        pass

    def estimate_homography(self, frame: Any, frame_id: int = 0) -> CameraParameters:
        """Legacy adapter method returning CameraParameters schema for backwards compatibility."""
        res = self.calibrate_frame(frame, frame_id=frame_id, timestamp_ms=0)
        return CameraParameters(
            is_calibrated=res.success,
            backend=res.backend,
            homography=res.homography_image_to_pitch,
            confidence=res.confidence,
            reprojection_error=res.reprojection_error_px,
            field_lines_detected=res.correspondence_count,
            metadata=res.metadata,
        )

    def benchmark_metrics(self) -> Dict[str, Any]:
        """Return diagnostic metrics such as mean reprojection error or inference latency."""
        return {
            "backend": self.backend_name,
            "is_loaded": self.is_loaded,
        }

    @abstractmethod
    def unload_model(self) -> None:
        """Release calibration model weights and free device/GPU memory."""
        pass
