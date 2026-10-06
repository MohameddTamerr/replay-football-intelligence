"""Canonical Action Spotting schema for RE:PLAY v2 (Stage 7).

Defines the data contract for Team Ball Action Spotting:
- 12-class official SoccerNet Ball Action taxonomy
- Strict rejection of legacy 17-class taxonomy
- Canonical ActionSpot and RawActionCandidate schemas
- Event-local team mapping semantics (MAPPED, AMBIGUOUS, etc.)
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class TaskFamily(str, Enum):
    """Task family identifier."""
    TEAM_BALL_ACTION_SPOTTING = "TEAM_BALL_ACTION_SPOTTING"


class ActionClass(str, Enum):
    """Official 12 dense ball action classes for SoccerNet Team Ball Action Spotting."""
    PASS = "PASS"
    DRIVE = "DRIVE"
    HEADER = "HEADER"
    HIGH_PASS = "HIGH_PASS"
    OUT = "OUT"
    CROSS = "CROSS"
    THROW_IN = "THROW_IN"
    SHOT = "SHOT"
    BALL_PLAYER_BLOCK = "BALL_PLAYER_BLOCK"
    PLAYER_SUCCESSFUL_TACKLE = "PLAYER_SUCCESSFUL_TACKLE"
    FREE_KICK = "FREE_KICK"
    GOAL = "GOAL"


# Mapping from official SoccerNet raw names to canonical ActionClass
OFFICIAL_RAW_CLASS_NAMES = [
    "PASS",
    "DRIVE",
    "HEADER",
    "HIGH PASS",
    "OUT",
    "CROSS",
    "THROW IN",
    "SHOT",
    "BALL PLAYER BLOCK",
    "PLAYER SUCCESSFUL TACKLE",
    "FREE KICK",
    "GOAL",
]

RAW_TO_CANONICAL_ACTION: Dict[str, ActionClass] = {
    "PASS": ActionClass.PASS,
    "DRIVE": ActionClass.DRIVE,
    "HEADER": ActionClass.HEADER,
    "HIGH PASS": ActionClass.HIGH_PASS,
    "HIGH_PASS": ActionClass.HIGH_PASS,
    "OUT": ActionClass.OUT,
    "CROSS": ActionClass.CROSS,
    "THROW IN": ActionClass.THROW_IN,
    "THROW_IN": ActionClass.THROW_IN,
    "SHOT": ActionClass.SHOT,
    "BALL PLAYER BLOCK": ActionClass.BALL_PLAYER_BLOCK,
    "BALL_PLAYER_BLOCK": ActionClass.BALL_PLAYER_BLOCK,
    "PLAYER SUCCESSFUL TACKLE": ActionClass.PLAYER_SUCCESSFUL_TACKLE,
    "PLAYER_SUCCESSFUL_TACKLE": ActionClass.PLAYER_SUCCESSFUL_TACKLE,
    "FREE KICK": ActionClass.FREE_KICK,
    "FREE_KICK": ActionClass.FREE_KICK,
    "GOAL": ActionClass.GOAL,
}

# Forbidden legacy 17-class taxonomy names that must be explicitly rejected
FORBIDDEN_LEGACY_17_CLASSES = {
    "penalty",
    "kick-off",
    "kickoff",
    "substitution",
    "offside",
    "shots on target",
    "shots off target",
    "clearance",
    "ball out of play",
    "throw-in",  # lowercase legacy variant
    "foul",
    "indirect free-kick",
    "direct free-kick",
    "corner",
    "yellow card",
    "red card",
    "yellow->red card",
}


def normalize_action_class(raw_name: str) -> ActionClass:
    """Normalize raw model class string into canonical ActionClass enum.

    Raises ValueError if class belongs to legacy 17-class or is unknown.
    """
    clean_lower = raw_name.strip().lower()
    if clean_lower in FORBIDDEN_LEGACY_17_CLASSES:
        raise ValueError(
            f"Taxonomy violation: '{raw_name}' belongs to the legacy 17-class SoccerNet taxonomy. "
            f"Stage 7 strictly requires the 12-class TEAM_BALL_ACTION_SPOTTING taxonomy."
        )

    clean_upper = raw_name.strip().upper()
    if clean_upper in RAW_TO_CANONICAL_ACTION:
        return RAW_TO_CANONICAL_ACTION[clean_upper]

    # Try matching with underscores
    normalized_name = clean_upper.replace(" ", "_").replace("-", "_")
    if normalized_name in RAW_TO_CANONICAL_ACTION:
        return RAW_TO_CANONICAL_ACTION[normalized_name]

    raise ValueError(
        f"Unknown action class '{raw_name}'. Must be one of 12 official SoccerNet ball action classes."
    )


class TeamSide(str, Enum):
    """Raw model team-side output relative to broadcast camera."""
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UNKNOWN = "UNKNOWN"


class TeamMappingStatus(str, Enum):
    """Reconciliation status between raw model team side and RE:PLAY persistent team labels."""
    MAPPED = "MAPPED"
    AMBIGUOUS = "AMBIGUOUS"
    NO_GAMESTATE_SUPPORT = "NO_GAMESTATE_SUPPORT"
    NO_TEAM_OUTPUT = "NO_TEAM_OUTPUT"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"


class SuppressionStatus(str, Enum):
    """Temporal NMS duplicate suppression status."""
    SELECTED = "SELECTED"
    SUPPRESSED = "SUPPRESSED"
    RAW_BELOW_THRESHOLD = "RAW_BELOW_THRESHOLD"


class ConfidenceTier(str, Enum):
    """Provisional confidence triage band for manual review."""
    HIGH = "HIGH"       # score >= 0.25
    REVIEW = "REVIEW"   # 0.15 <= score < 0.25
    LOW = "LOW"         # score < 0.15


class KinematicSupportStatus(str, Enum):
    """Local kinematic support status from Stage 6 short-term context."""
    CONSISTENT = "CONSISTENT"
    CONFLICT = "CONFLICT"
    UNAVAILABLE = "UNAVAILABLE"


class BallEvidenceStatus(str, Enum):
    """Observation status of ball around the event."""
    OBSERVED = "OBSERVED"
    PARTIALLY_PREDICTED = "PARTIALLY_PREDICTED"
    PREDICTED_AT_PEAK = "PREDICTED_AT_PEAK"


class OperationalStatus(str, Enum):
    """Operational gate status for downstream analysis."""
    ACCEPT = "ACCEPT"
    REVIEW = "REVIEW"
    REJECTED_BY_POLICY = "REJECTED_BY_POLICY"


class TeamMappingEvidenceQuality(str, Enum):
    """Quality of local ball evidence used for team mapping."""
    OBSERVED_BALL_SUPPORT = "OBSERVED_BALL_SUPPORT"
    PREDICTED_BALL_SUPPORT = "PREDICTED_BALL_SUPPORT"
    NO_LOCAL_BALL_SUPPORT = "NO_LOCAL_BALL_SUPPORT"


class RawActionCandidate(BaseModel):
    """Raw candidate prediction produced by the temporal action model before NMS/filtering."""
    candidate_id: str = Field(..., description="Unique raw candidate identifier")
    model_time_s: float = Field(..., description="Time in seconds from model temporal domain")
    original_frame_id: int = Field(..., ge=0, description="Video frame index (25 FPS)")
    original_timestamp_ms: int = Field(..., ge=0, description="Video timestamp in milliseconds")
    raw_action_class: str = Field(..., description="Raw action class name from model output")
    canonical_action_class: ActionClass = Field(..., description="Normalized canonical action class")
    action_score: float = Field(..., ge=0.0, le=1.0, description="Action probability score [0, 1]")
    raw_team_side: TeamSide = Field(default=TeamSide.UNKNOWN, description="Raw model team side prediction")
    raw_team_score: float = Field(..., ge=0.0, le=1.0, description="Raw model team confidence [0, 1]")
    backend: str = Field(..., description="Model backend name (e.g. T-DEED)")
    checkpoint_hash: str = Field(..., description="SHA-256 hash of checkpoint weights")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional provenance metadata")


class ActionSpot(BaseModel):
    """Canonical ActionSpot event representing a spotted ball action with team attribution."""
    event_id: str = Field(..., description="Canonical event identifier (e.g. act_0001)")
    frame_id: int = Field(..., ge=0, description="Original video frame ID at event peak (25 FPS)")
    timestamp_ms: int = Field(..., ge=0, description="Original video timestamp in milliseconds")

    action_class: ActionClass = Field(..., description="Canonical action class")
    action_confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence of action spot [0, 1]")

    raw_model_action_class: str = Field(..., description="Raw action string from model")
    raw_model_action_score: float = Field(..., ge=0.0, le=1.0, description="Raw score from model")

    model_team_side: TeamSide = Field(..., description="Raw model team side (LEFT / RIGHT / UNKNOWN)")
    model_team_confidence: float = Field(..., ge=0.0, le=1.0, description="Raw model team confidence")

    team_label: Optional[str] = Field(None, description="Persistent RE:PLAY team label (TEAM_A / TEAM_B / None)")
    team_mapping_status: TeamMappingStatus = Field(..., description="Status of team reconciliation")
    team_mapping_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of team reconciliation")

    temporal_window_start_ms: int = Field(..., ge=0, description="Start timestamp of event window (ms)")
    temporal_window_end_ms: int = Field(..., ge=0, description="End timestamp of event window (ms)")

    suppression_status: SuppressionStatus = Field(default=SuppressionStatus.SELECTED, description="NMS suppression status")
    suppression_parent_id: Optional[str] = Field(None, description="Event ID of winning peak if suppressed")
    suppressed_duplicates_count: int = Field(0, ge=0, description="Number of nearby duplicate candidates suppressed")

    source_backend: str = Field(..., description="Backend model architecture")
    source_checkpoint: str = Field(..., description="Source checkpoint name or path")

    manual_validation_status: Optional[str] = Field(None, description="Manual audit status if verified")
    confidence_tier: Optional[ConfidenceTier] = Field(None, description="Provisional confidence triage band (HIGH / REVIEW / LOW)")
    kinematic_support_status: Optional[KinematicSupportStatus] = Field(None, description="Local kinematic consistency status (CONSISTENT / CONFLICT / UNAVAILABLE)")
    ball_evidence_status: Optional[BallEvidenceStatus] = Field(None, description="Ball observation status around event (OBSERVED / PARTIALLY_PREDICTED / PREDICTED_AT_PEAK)")
    operational_status: Optional[OperationalStatus] = Field(None, description="Operational gate status for downstream analysis (ACCEPT / REVIEW / REJECTED_BY_POLICY)")
    team_mapping_evidence_quality: Optional[TeamMappingEvidenceQuality] = Field(None, description="Quality of local ball evidence used for team reconciliation")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Audit and provenance metadata")

    @field_validator("action_class", mode="before")
    @classmethod
    def validate_action_class(cls, v: Any) -> ActionClass:
        if isinstance(v, ActionClass):
            return v
        if isinstance(v, str):
            return normalize_action_class(v)
        raise ValueError(f"Invalid action class format: {v}")

    @field_validator("temporal_window_end_ms")
    @classmethod
    def validate_window(cls, v: int, info: Any) -> int:
        start = info.data.get("temporal_window_start_ms")
        if start is not None and v < start:
            raise ValueError(f"Window end ({v} ms) cannot precede start ({start} ms)")
        return v
