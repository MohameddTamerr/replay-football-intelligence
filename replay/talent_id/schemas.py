"""Schemas for RE:PLAY Talent ID — pre-recorded match player assessment."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class PlayingPosition(str, Enum):
    """Assigned tactical position used for role-weighted scoring."""

    GK = "GK"
    CB = "CB"
    FB = "FB"
    WB = "WB"
    DM = "DM"
    CM = "CM"
    AM = "AM"
    WM = "WM"
    RW = "RW"
    LW = "LW"
    ST = "ST"
    UNKNOWN = "UNKNOWN"


class TalentDimension(str, Enum):
    TECHNICAL = "technical"
    TACTICAL = "tactical"
    PHYSICAL = "physical"
    DECISION_MAKING = "decision_making"
    MOVEMENT_MECHANICS = "movement_mechanics"
    DEFENSIVE_AWARENESS = "defensive_awareness"
    POTENTIAL = "potential"


# Canonical feature keys produced by the match feature aggregator.
FEATURE_KEYS: List[str] = [
    "max_speed",
    "acceleration",
    "deceleration",
    "sprint_count",
    "change_of_direction",
    "pass_accuracy",
    "pass_speed",
    "first_touch_error",
    "ball_control_score",
    "dribble_success",
    "weak_foot_usage",
    "shot_accuracy",
    "pressure_success",
    "decision_quality",
    "passing_lane_usage",
    "support_positioning",
    "off_ball_movement",
    "space_creation",
    "defensive_positioning",
    "reaction_time",
    "body_orientation",
    "balance_score",
    "movement_efficiency",
]


class PlayerFeatureVector(BaseModel):
    """Structured numerical features for one player in a recorded match."""

    player_id: str
    track_id: Optional[int] = None
    jersey_number: Optional[int] = None
    display_name: Optional[str] = None
    position: PlayingPosition = PlayingPosition.UNKNOWN
    team_label: Optional[str] = None

    features: Dict[str, Optional[float]] = Field(default_factory=dict)
    feature_confidence: Dict[str, float] = Field(default_factory=dict)
    sample_frames: int = 0
    sample_seconds: float = 0.0
    updated_at_ms: int = 0
    provenance: Dict[str, Any] = Field(default_factory=dict)


class DimensionScore(BaseModel):
    """One Talent ID dimension score (0–100)."""

    dimension: TalentDimension
    score: float = Field(..., ge=0.0, le=100.0)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    contributing_features: List[str] = Field(default_factory=list)


class TalentRecommendation(BaseModel):
    """Coach-facing improvement or role-change suggestion."""

    kind: str = Field(..., description="improvement | role_change | drill")
    title: str
    detail: str
    related_weak_spots: List[str] = Field(default_factory=list)
    suggested_position: Optional[PlayingPosition] = None
    priority: int = Field(1, ge=1, le=5)


class PlayerTalentCard(BaseModel):
    """Talent ID card for one player from a pre-recorded match."""

    player_id: str
    track_id: Optional[int] = None
    jersey_number: Optional[int] = None
    display_name: Optional[str] = None
    position: PlayingPosition = PlayingPosition.UNKNOWN
    team_label: Optional[str] = None

    overall_score: float = Field(..., ge=0.0, le=100.0)
    dimensions: List[DimensionScore] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    weak_spots: List[str] = Field(default_factory=list)
    recommendations: List[TalentRecommendation] = Field(default_factory=list)

    features: Dict[str, Optional[float]] = Field(default_factory=dict)
    sample_frames: int = 0
    sample_seconds: float = 0.0
    updated_at_ms: int = 0
    scoring_mode: str = "rule_weighted"
    model_version: str = "talent_id_v0"


# Back-compat alias (older live naming).
LivePlayerCard = PlayerTalentCard


class MatchTalentReport(BaseModel):
    """Full-match Talent ID report (or intermediate progress snapshot)."""

    match_id: str = ""
    session_id: str = ""
    frame_id: int
    timestamp_ms: int
    players: List[PlayerTalentCard] = Field(default_factory=list)
    active_player_count: int = 0
    notes: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def sync_match_and_session_ids(self) -> "MatchTalentReport":
        """Keep batch ``match_id`` and live ``session_id`` names compatible."""
        if not self.match_id and self.session_id:
            self.match_id = self.session_id
        elif not self.session_id and self.match_id:
            self.session_id = self.match_id
        elif not self.match_id and not self.session_id:
            raise ValueError("Either match_id or session_id must be provided")
        return self


# Back-compat alias.
LiveSessionSnapshot = MatchTalentReport


class PoseFrameFeatures(BaseModel):
    """Pose-derived mechanics features for one player in one frame (RTMPose)."""

    track_id: int
    frame_id: int
    timestamp_ms: int
    body_orientation_deg: Optional[float] = None
    balance_score: Optional[float] = None
    hip_knee_symmetry: Optional[float] = None
    stride_efficiency: Optional[float] = None
    kicking_posture_score: Optional[float] = None
    change_of_direction_flag: bool = False
    reaction_latency_ms: Optional[float] = None
    keypoints_available: bool = False
    confidence: float = 0.0
