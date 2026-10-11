"""Schemas for the experimental temporal calibration candidate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Optional


class CalibrationState(str, Enum):
    UNINITIALIZED = "UNINITIALIZED"
    SEARCHING = "SEARCHING"
    LOCKED = "LOCKED"
    TRACKING = "TRACKING"
    UPDATE_CANDIDATE = "UPDATE_CANDIDATE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    HOLD = "HOLD"
    REACQUIRE = "REACQUIRE"
    UNKNOWN = "UNKNOWN"


class SourceType(str, Enum):
    DETECTOR_UPDATE = "DETECTOR_UPDATE"
    TRACKED = "TRACKED"
    PREDICTED = "PREDICTED"
    HELD = "HELD"
    REACQUIRED = "REACQUIRED"
    UNKNOWN = "UNKNOWN"


@dataclass
class TemporalCalibrationRecord:
    frame_id: int
    timestamp_ms: int
    state: str
    source_type: str
    confidence: float
    homography_pitch_to_image: Optional[list[list[float]]]
    homography_image_to_pitch: Optional[list[list[float]]]
    correspondence_count: int = 0
    tracked_feature_count: int = 0
    inlier_count: int = 0
    reprojection_error_px: Optional[float] = None
    line_alignment_error_px: Optional[float] = None
    optical_flow_agreement: Optional[float] = None
    innovation_score: Optional[float] = None
    camera_motion_class: str = "UNKNOWN"
    rejection_reason: Optional[str] = None
    cut_reset: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
