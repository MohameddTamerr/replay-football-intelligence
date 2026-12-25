"""Schemas for Pre-Stage-10 Ball Track Reliability & Field-Marking False Positive Guard."""

from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class BallReliabilityStatus(str, Enum):
    OBSERVED_VALIDATED = "OBSERVED_VALIDATED"
    PREDICTED = "PREDICTED"
    TEMPORARILY_LOST = "TEMPORARILY_LOST"
    UNKNOWN = "UNKNOWN"


class CandidateValidationDecision(str, Enum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    SUSPICIOUS = "SUSPICIOUS"


class RejectionReason(str, Enum):
    IMPLAUSIBLE_JUMP = "IMPLAUSIBLE_JUMP"
    IMPLAUSIBLE_SPEED = "IMPLAUSIBLE_SPEED"
    IMPLAUSIBLE_ACCELERATION = "IMPLAUSIBLE_ACCELERATION"
    TEMPORAL_INCONSISTENCY = "TEMPORAL_INCONSISTENCY"
    FIELD_MARKING_SUSPECT = "FIELD_MARKING_SUSPECT"
    PENALTY_SPOT_SUSPECT = "PENALTY_SPOT_SUSPECT"
    CENTER_SPOT_SUSPECT = "CENTER_SPOT_SUSPECT"
    MULTIPLE_CANDIDATES = "MULTIPLE_CANDIDATES"
    PROJECTION_DISCONTINUITY = "PROJECTION_DISCONTINUITY"
    CALIBRATION_UNCERTAINTY = "CALIBRATION_UNCERTAINTY"
    NO_TEMPORAL_SUPPORT = "NO_TEMPORAL_SUPPORT"


class FilterResetCause(str, Enum):
    TRUE_BALL_REACQUISITION = "TRUE_BALL_REACQUISITION"
    TRUE_BALL_CONTINUITY_AFTER_REACQUISITION = "TRUE_BALL_CONTINUITY_AFTER_REACQUISITION"
    STAGE8_RESET_ON_TRUE_BALL_BRANCH = "STAGE8_RESET_ON_TRUE_BALL_BRANCH"
    FIELD_MARKING_FALSE_POSITIVE = "FIELD_MARKING_FALSE_POSITIVE"
    PENALTY_SPOT_FALSE_POSITIVE = "PENALTY_SPOT_FALSE_POSITIVE"
    DETECTION_IDENTITY_SWITCH = "DETECTION_IDENTITY_SWITCH"
    CALIBRATION_DISCONTINUITY = "CALIBRATION_DISCONTINUITY"
    TRACKING_DISCONTINUITY = "TRACKING_DISCONTINUITY"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    OTHER = "OTHER"


class RawBallCandidate(BaseModel):
    """Raw detector candidate evaluated during reliability audit."""
    candidate_id: str
    frame_id: int
    timestamp_ms: int
    detector_confidence: float
    image_bbox: Dict[str, float]
    image_center: List[float]
    pitch_x: Optional[float] = None
    pitch_y: Optional[float] = None
    projection_status: str = "VALID_ON_PITCH"
    distance_to_predicted: Optional[float] = None
    distance_to_previous_trusted: Optional[float] = None
    implied_displacement: Optional[float] = None
    implied_speed: Optional[float] = None
    nearest_field_marking: Optional[str] = None
    field_marking_distance: Optional[float] = None
    player_context_evidence: Dict[str, Any] = Field(default_factory=dict)
    validation_decision: CandidateValidationDecision = CandidateValidationDecision.REJECTED
    rejection_reasons: List[str] = Field(default_factory=list)


class ValidatedBallRecord(BaseModel):
    """Frame-level validated ball track record."""
    frame_id: int
    timestamp_ms: int
    final_status: BallReliabilityStatus
    x: Optional[float] = None
    y: Optional[float] = None
    observed: bool = False
    predicted: bool = False
    selected_candidate_id: Optional[str] = None
    raw_candidate_count: int = 0
    confidence: float = 0.0
    prediction_age_frames: int = 0
    distance_from_prediction_m: Optional[float] = None
    implied_speed_mps: Optional[float] = None
    nearest_field_marking: Optional[str] = None
    distance_to_field_marking_m: Optional[float] = None
    field_marking_suspect: bool = False
    rejection_reasons: List[str] = Field(default_factory=list)
    source_provenance: Dict[str, Any] = Field(default_factory=dict)


class BallReliabilityEvent(BaseModel):
    """Significant reliability event (e.g. rejection, suspect flag, state transition)."""
    event_id: str
    frame_id: int
    timestamp_ms: int
    event_type: str
    candidate_id: Optional[str] = None
    pitch_x: Optional[float] = None
    pitch_y: Optional[float] = None
    primary_reason: str
    supporting_reasons: List[str] = Field(default_factory=list)
    nearest_marking: Optional[str] = None
    distance_to_marking_m: Optional[float] = None
    displacement_m: Optional[float] = None
    speed_mps: Optional[float] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class BallReliabilityRunSummary(BaseModel):
    """Run summary and metadata for ball reliability patch."""
    schema_version: str = "1.0.0"
    patch_name: str = "PRE_STAGE_10_BALL_TRACK_RELIABILITY_PATCH"
    execution_timestamp: str
    total_frames: int = 0
    raw_candidate_count: int = 0
    validated_observed_count: int = 0
    predicted_count: int = 0
    temporarily_lost_count: int = 0
    unknown_count: int = 0
    rejected_candidate_count: int = 0
    field_marking_suspect_count: int = 0
    penalty_spot_suspect_count: int = 0
    center_spot_suspect_count: int = 0
    frozen_stage8_observed_rejected_count: int = 0
    frozen_stage8_observed_rejected_frames: List[int] = Field(default_factory=list)
    affected_stage7_accept_events: List[str] = Field(default_factory=list)
    affected_stage9_confirmed_actor_events: List[str] = Field(default_factory=list)
    f742_audit: Dict[str, Any] = Field(default_factory=dict)
    filter_resets_audit: List[Dict[str, Any]] = Field(default_factory=list)
    sensitivity_analysis: Dict[str, Any] = Field(default_factory=dict)
    deterministic_validation: bool = True
