"""Canonical Pydantic v2 schemas for Stage 8 — Ball Possession & Trajectory."""

from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class PossessionStateType(str, Enum):
    """Canonical classification of possession control state for a single frame."""
    PLAYER_CONTROLLED = "PLAYER_CONTROLLED"
    TEAM_CONTROLLED_UNRESOLVED_PLAYER = "TEAM_CONTROLLED_UNRESOLVED_PLAYER"
    LOOSE_BALL = "LOOSE_BALL"
    IN_FLIGHT = "IN_FLIGHT"
    OUT_OF_PLAY = "OUT_OF_PLAY"
    UNKNOWN = "UNKNOWN"


class TransitionType(str, Enum):
    """Classification of state transition between consecutive frames or segments."""
    SAME_PLAYER_CONTINUES = "SAME_PLAYER_CONTINUES"
    SAME_TEAM_NEW_PLAYER = "SAME_TEAM_NEW_PLAYER"
    TEAM_TURNOVER = "TEAM_TURNOVER"
    CONTROL_TO_LOOSE = "CONTROL_TO_LOOSE"
    LOOSE_TO_CONTROL = "LOOSE_TO_CONTROL"
    CONTROL_TO_IN_FLIGHT = "CONTROL_TO_IN_FLIGHT"
    IN_FLIGHT_TO_CONTROL = "IN_FLIGHT_TO_CONTROL"
    OUT_OF_PLAY = "OUT_OF_PLAY"
    UNKNOWN_TRANSITION = "UNKNOWN_TRANSITION"


class TrajectoryQuality(str, Enum):
    """Temporal and spatial reliability tier of the reconstructed ball trajectory."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNAVAILABLE = "UNAVAILABLE"


class DistanceZone(str, Enum):
    """Metric distance band from candidate player to the ball ground projection."""
    VERY_CLOSE = "VERY_CLOSE"  # <= 1.0m
    CLOSE = "CLOSE"            # 1.0 - 2.0m
    NEAR = "NEAR"              # 2.0 - 3.0m
    FAR = "FAR"                # > 3.0m


class UncertaintyReason(str, Enum):
    """Auditable reasons for possession or trajectory uncertainty."""
    BALL_PREDICTED = "BALL_PREDICTED"
    BALL_PROJECTION_LOW_QUALITY = "BALL_PROJECTION_LOW_QUALITY"
    NO_NEARBY_PLAYER = "NO_NEARBY_PLAYER"
    MULTIPLE_CLOSE_PLAYERS = "MULTIPLE_CLOSE_PLAYERS"
    TEAM_CONFLICT = "TEAM_CONFLICT"
    PLAYER_ID_UNSTABLE = "PLAYER_ID_UNSTABLE"
    TRACK_GAP = "TRACK_GAP"
    RECENT_REAPPEARANCE = "RECENT_REAPPEARANCE"
    ACTION_SUPPORT_CONFLICT = "ACTION_SUPPORT_CONFLICT"
    CALIBRATION_UNCERTAINTY = "CALIBRATION_UNCERTAINTY"
    FAST_BALL_SEPARATION = "FAST_BALL_SEPARATION"
    LONG_PREDICTION_RUN = "LONG_PREDICTION_RUN"
    OFF_PITCH = "OFF_PITCH"


class PossessionEvidence(BaseModel):
    """Decomposable multi-signal evidence supporting instantaneous possession inference."""
    model_config = ConfigDict(extra="allow")

    distance_m: Optional[float] = Field(None, description="Distance from candidate controller to ball in meters")
    distance_zone: Optional[DistanceZone] = Field(None, description="Categorical distance band")
    relative_speed_mps: Optional[float] = Field(None, description="Relative speed between candidate player and ball")
    ball_speed_mps: Optional[float] = Field(None, description="Instantaneous filtered ball speed")
    approach_trend: Optional[str] = Field(None, description="'APPROACHING', 'SEPARATING', 'COHERENT', 'STATIONARY'")
    temporal_persistence_frames: int = Field(0, description="Consecutive frames candidate has maintained control evidence")
    action_support: Optional[str] = Field(None, description="Supporting Stage 7 event ID if aligned")
    ball_state_quality: str = Field("OBSERVED", description="'OBSERVED', 'PREDICTED_SHORT_GAP', 'PREDICTED_STALE'")
    candidate_control_score: Optional[float] = Field(None, description="Calculated composite control score [0.0, 1.0]")
    second_candidate_control_score: Optional[float] = Field(None, description="Next highest control score among candidates")
    lead_margin: Optional[float] = Field(None, description="Difference between top candidate score and runner up")
    relative_motion_valid: bool = Field(True, description="Whether relative motion between candidate player and ball is physically valid")
    relative_motion_invalid_reason: Optional[str] = Field(None, description="Reason if relative motion is invalid, e.g. TRACK_GAP, IMPLAUSIBLE_PLAYER_SPEED, PROJECTION_DISCONTINUITY, INSUFFICIENT_HISTORY")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional diagnostic component scores")


class PossessionState(BaseModel):
    """Canonical frame-level possession state schema."""
    model_config = ConfigDict(extra="allow")

    frame_id: int = Field(..., ge=0, description="Video frame index (0-indexed)")
    timestamp_ms: int = Field(..., ge=0, description="Video presentation timestamp in milliseconds")

    state_type: PossessionStateType = Field(..., description="Canonical possession category")

    team_label: Optional[str] = Field(None, description="Attributed team: 'TEAM_A', 'TEAM_B', or None")
    team_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of team-level possession")

    player_track_id: Optional[int] = Field(None, description="Attributed player Track ID only when strong, else None")
    player_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of player-level possession")

    ball_observed: bool = Field(..., description="True if ball was directly observed in this frame")
    ball_predicted: bool = Field(..., description="True if ball was a temporal tracking prediction")

    ball_pitch_x: Optional[float] = Field(None, description="Metric pitch length X ground-plane approximation (meters)")
    ball_pitch_y: Optional[float] = Field(None, description="Metric pitch width Y ground-plane approximation (meters)")

    nearest_player_track_id: Optional[int] = Field(None, description="Track ID of the nearest tactical human")
    nearest_player_distance_m: Optional[float] = Field(None, description="Distance to nearest tactical human in meters")

    control_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Uncalibrated composite control score")
    possession_segment_id: Optional[int] = Field(None, description="Index of associated contiguous possession segment")

    evidence: PossessionEvidence = Field(default_factory=PossessionEvidence, description="Decomposed multi-signal evidence")
    transition_type: Optional[TransitionType] = Field(None, description="Transition classification relative to previous frame")

    uncertainty_reasons: List[str] = Field(default_factory=list, description="Explicit uncertainty flags")
    in_flight_inferred: bool = Field(False, description="True if in-flight state is inferred from kinematic/action signals")

    metadata: Dict[str, Any] = Field(default_factory=dict, description="Frame diagnostic metadata")


class PossessionSegment(BaseModel):
    """Contiguous temporal interval of stable possession state."""
    model_config = ConfigDict(extra="allow")

    segment_id: int = Field(..., ge=0, description="Unique segment identifier")
    start_frame: int = Field(..., ge=0, description="Start video frame index")
    end_frame: int = Field(..., ge=0, description="End video frame index (inclusive)")
    start_timestamp_ms: int = Field(..., ge=0, description="Start timestamp in milliseconds")
    end_timestamp_ms: int = Field(..., ge=0, description="End timestamp in milliseconds")
    duration_ms: int = Field(..., ge=0, description="Duration of segment in milliseconds")

    state_type: PossessionStateType = Field(..., description="Possession state across this segment")
    team_label: Optional[str] = Field(None, description="Possessing team if attributed")
    player_track_id: Optional[int] = Field(None, description="Possessing player if attributed at player level")

    mean_confidence: float = Field(..., ge=0.0, le=1.0, description="Mean possession confidence across frames")
    min_confidence: float = Field(..., ge=0.0, le=1.0, description="Minimum possession confidence across frames")

    transition_in: Optional[TransitionType] = Field(None, description="Transition entering this segment")
    transition_out: Optional[TransitionType] = Field(None, description="Transition exiting this segment")

    supporting_action_ids: List[str] = Field(default_factory=list, description="Stage 7 action events occurring in segment")
    uncertainty_summary: List[str] = Field(default_factory=list, description="Aggregate uncertainty flags occurring in segment")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Segment descriptive summary")


class BallTrajectoryPoint(BaseModel):
    """Reconstructed pitch-plane ball trajectory point for a single frame."""
    model_config = ConfigDict(extra="allow")

    frame_id: int = Field(..., ge=0, description="Video frame index")
    timestamp_ms: int = Field(..., ge=0, description="Video timestamp in milliseconds")

    x_raw: Optional[float] = Field(None, description="Raw Stage 6 ground-plane projection X (meters)")
    y_raw: Optional[float] = Field(None, description="Raw Stage 6 ground-plane projection Y (meters)")

    x_filtered: Optional[float] = Field(None, description="Stage 8 temporally filtered trajectory X (meters)")
    y_filtered: Optional[float] = Field(None, description="Stage 8 temporally filtered trajectory Y (meters)")

    is_observed: bool = Field(..., description="True if ball directly observed, False if predicted/missing")
    is_predicted: bool = Field(..., description="True if position is tracking prediction")

    velocity_x: Optional[float] = Field(None, description="Metric planar velocity X in m/s")
    velocity_y: Optional[float] = Field(None, description="Metric planar velocity Y in m/s")
    speed_mps: Optional[float] = Field(None, description="Planar scalar speed in m/s")
    acceleration_mps2: Optional[float] = Field(None, description="Planar scalar acceleration in m/s^2")

    trajectory_quality: TrajectoryQuality = Field(..., description="Reliability tier of trajectory at this frame")
    calibration_mode: str = Field(..., description="Camera calibration mode (DIRECT, INTERPOLATED, HELD, UNAVAILABLE)")

    flags: List[str] = Field(default_factory=list, description="Diagnostic flags (e.g., SPEED_SPIKE_IMPLAUSIBLE, FILTER_RESET)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional provenance metadata")
