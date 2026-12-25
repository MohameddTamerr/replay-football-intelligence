"""Tactical features and spatial metrics canonical schemas (Stage 9)."""

from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field


class PressureQuality(str, Enum):
    """Quality rating for pressure feature extraction."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNAVAILABLE = "UNAVAILABLE"


class PressureIntensity(str, Enum):
    """Intensity magnitude of tactical pressure on a player."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class PassingLaneQuality(str, Enum):
    """Quality rating for passing lane evaluation."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNAVAILABLE = "UNAVAILABLE"


class CoverageQuality(str, Enum):
    """Camera field-of-view tactical player coverage quality."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class AttackDirection(str, Enum):
    """Team attacking progression direction along pitch X axis."""
    POSITIVE_X = "POSITIVE_X"
    NEGATIVE_X = "NEGATIVE_X"
    UNKNOWN = "UNKNOWN"


class ActorAttributionStatus(str, Enum):
    """Confidence level in action actor attribution."""
    CONFIRMED = "CONFIRMED"
    PROBABLE = "PROBABLE"
    TEAM_ONLY = "TEAM_ONLY"
    UNRESOLVED = "UNRESOLVED"


class PersistentIdentityStatus(str, Enum):
    """Confidence level in persistent player identity linking."""
    CONFIRMED = "CONFIRMED"
    PROBABLE = "PROBABLE"
    UNRESOLVED = "UNRESOLVED"


class TacticalUncertaintyReason(str, Enum):
    """Explicit uncertainty reasons for tactical features."""
    LOW_VISIBLE_PLAYER_COVERAGE = "LOW_VISIBLE_PLAYER_COVERAGE"
    ATTACK_DIRECTION_UNKNOWN = "ATTACK_DIRECTION_UNKNOWN"
    PLAYER_ID_UNSTABLE = "PLAYER_ID_UNSTABLE"
    BALL_PREDICTED = "BALL_PREDICTED"
    BALL_PROJECTION_DISCONTINUITY = "BALL_PROJECTION_DISCONTINUITY"
    ROSTER_COUNT_IMPLAUSIBLE = "ROSTER_COUNT_IMPLAUSIBLE"
    CALIBRATION_LOW_QUALITY = "CALIBRATION_LOW_QUALITY"
    TRACK_GAP = "TRACK_GAP"
    MULTIPLE_ACTOR_CANDIDATES = "MULTIPLE_ACTOR_CANDIDATES"
    TEAM_ONLY_POSSESSION = "TEAM_ONLY_POSSESSION"
    PASSING_LANE_PARTIAL_COVERAGE = "PASSING_LANE_PARTIAL_COVERAGE"
    OFF_PITCH_PROJECTION = "OFF_PITCH_PROJECTION"
    NO_LOCAL_BALL_SUPPORT = "NO_LOCAL_BALL_SUPPORT"
    INFERRED_LOCAL_TEAM_CONTEXT = "INFERRED_LOCAL_TEAM_CONTEXT"


class AttackDirectionInfo(BaseModel):
    """Direction of team attack along pitch length."""
    model_config = ConfigDict(extra="forbid")

    team_a_direction: AttackDirection = AttackDirection.UNKNOWN
    team_b_direction: AttackDirection = AttackDirection.UNKNOWN
    direction_confidence: float = Field(0.0, ge=0.0, le=1.0)
    direction_evidence: str = Field("UNRESOLVED")


class PlayerTacticalFeatures(BaseModel):
    """Per-player spatial context, spacing, and local tactical metrics."""
    model_config = ConfigDict(extra="forbid")

    track_id: int
    team_label: Optional[str] = None
    x: float
    y: float
    speed_mps: Optional[float] = None
    movement_direction_deg: Optional[float] = None
    distance_to_ball: Optional[float] = None

    nearest_teammate_distance: Optional[float] = None
    nearest_opponent_distance: Optional[float] = None

    opponents_within_2m: int = 0
    opponents_within_3m: int = 0
    opponents_within_5m: int = 0

    teammates_within_3m: int = 0
    teammates_within_5m: int = 0
    teammates_within_10m: int = 0

    local_team_advantage: int = 0  # teammates - opponents within 5m

    forward_space_m: Optional[float] = None
    backward_space_m: Optional[float] = None
    lateral_space_m: Optional[float] = None

    touchline_distance_m: float
    goal_distance_m: Optional[float] = None
    goal_angle_deg: Optional[float] = None
    centrality: float = 0.0
    pitch_zone: str = "MIDDLE_THIRD"

    x_attacking_normalized: Optional[float] = None
    local_space_area_m2: Optional[float] = None
    forward_space_area_m2: Optional[float] = None
    pressure: Optional[PressureFeatures] = None


class PressureFeatures(BaseModel):
    """Decomposed multi-signal spatial pressure representation."""
    model_config = ConfigDict(extra="forbid")

    pressure_score: float = Field(0.0, ge=0.0, le=1.0)
    nearest_opponent_distance: Optional[float] = None
    pressure_count_2m: int = 0
    pressure_count_3m: int = 0
    pressure_count_5m: int = 0
    closing_opponent_count: int = 0
    closing_speed_mps: Optional[float] = None
    escape_angle_deg: Optional[float] = None
    pressure_quality: PressureQuality = PressureQuality.UNAVAILABLE
    pressure_intensity: PressureIntensity = PressureIntensity.LOW
    details: Dict[str, Any] = Field(default_factory=dict)


class PassingLaneFeatures(BaseModel):
    """Evaluated geometric passing option between controller and teammate."""
    model_config = ConfigDict(extra="forbid")

    receiver_track_id: int
    receiver_team_label: str
    pass_distance_m: float
    forward_progress_m: Optional[float] = None
    lateral_displacement_m: float
    goal_progress_m: Optional[float] = None
    passing_angle_deg: float
    lane_width_estimate: float
    nearest_interceptor_distance_to_lane: float
    opponents_near_lane: int = 0
    receiver_pressure: float = 0.0
    receiver_space: float = 0.0
    line_blocked: bool = False
    lane_quality: PassingLaneQuality = PassingLaneQuality.UNAVAILABLE


class TeamShapeFeatures(BaseModel):
    """Spatial metrics and compactness of outfield players on a team."""
    model_config = ConfigDict(extra="forbid")

    team_label: str
    centroid_x: float
    centroid_y: float
    width_m: float
    depth_m: float
    convex_hull_area_m2: float
    compactness: float  # mean distance to team centroid
    convex_hull_per_player: float
    team_length: float
    team_width: float
    defensive_line_x: Optional[float] = None
    last_defender_x: Optional[float] = None
    number_of_players_behind_ball: int = 0
    number_of_players_ahead_of_ball: int = 0
    visible_player_count: int
    raw_track_count: int = 0
    physical_entity_count: int = 0
    duplicate_suppressed_count: int = 0
    coverage_quality: CoverageQuality = CoverageQuality.LOW


class GlobalTacticalFeatures(BaseModel):
    """Global frame-level tactical state and pitch context."""
    model_config = ConfigDict(extra="forbid")

    possessing_team: Optional[str] = None
    visible_TEAM_A_count: int = 0
    visible_TEAM_B_count: int = 0
    team_a_centroid: Optional[List[float]] = None
    team_b_centroid: Optional[List[float]] = None
    distance_between_team_centroids: Optional[float] = None
    ball_zone: str = "MIDDLE_THIRD"
    possession_zone: Optional[str] = None
    numerical_balance_near_ball: int = 0  # TEAM_A - TEAM_B within 5m
    coverage_quality: CoverageQuality = CoverageQuality.LOW


class TacticalFrame(BaseModel):
    """Canonical frame-level tactical representation combining all features."""
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field("2.0.0", description="Schema specification version")
    frame_id: int
    timestamp_ms: int

    ball_state: Dict[str, Any]
    ball_x: Optional[float] = None
    ball_y: Optional[float] = None
    ball_quality: str = "UNAVAILABLE"

    possession_state: str
    possessing_team: Optional[str] = None
    possessing_player_track_id: Optional[int] = None

    attack_directions: AttackDirectionInfo
    team_a_shape: Optional[TeamShapeFeatures] = None
    team_b_shape: Optional[TeamShapeFeatures] = None

    per_player_features: Dict[int, PlayerTacticalFeatures] = Field(default_factory=dict)
    controller_pressure: Optional[PressureFeatures] = None
    candidate_passing_lanes: List[PassingLaneFeatures] = Field(default_factory=list)

    global_features: GlobalTacticalFeatures
    uncertainty: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ActionActorAttribution(BaseModel):
    """Action actor assignment linked to Stage 7 operational action spots."""
    model_config = ConfigDict(extra="forbid")

    event_id: str
    frame_id: int
    timestamp_ms: int
    action_class: str
    team_label: Optional[str] = None  # Authoritative event team from Stage 7; never overwritten
    stage7_team_label: Optional[str] = None
    stage7_team_mapping_status: Optional[str] = None
    local_context_team: Optional[str] = None
    local_context_team_confidence: Optional[float] = None
    local_context_team_evidence: Optional[str] = None
    actor_track_id: Optional[int] = None
    actor_confidence: float = Field(0.0, ge=0.0, le=1.0)
    attribution_status: ActorAttributionStatus
    evidence: Dict[str, Any] = Field(default_factory=dict)
    uncertainty_reasons: List[str] = Field(default_factory=list)


class PersistentPlayerIdentity(BaseModel):
    """Persistent player identity linking tracks across re-acquisitions."""
    model_config = ConfigDict(extra="forbid")

    persistent_player_id: str
    track_ids: List[int]
    team_label: str
    jersey_number: Optional[int] = None
    jersey_confidence: Optional[float] = None
    identity_confidence: float = Field(0.0, ge=0.0, le=1.0)
    evidence: Dict[str, Any] = Field(default_factory=dict)
    status: PersistentIdentityStatus


class PlayerIdentityMap(BaseModel):
    """Canonical mapping of track IDs to persistent player identities."""
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field("2.0.0", description="Schema specification version")
    match_id: str
    total_tracks: int
    total_persistent_identities: int
    confirmed_merges_count: int = 0
    probable_merges_count: int = 0
    unresolved_count: int = 0
    identities: List[PersistentPlayerIdentity] = Field(default_factory=list)

    @property
    def persistent_players(self) -> List[PersistentPlayerIdentity]:
        return self.identities



class EventTacticalSnapshot(BaseModel):
    """Contextual multi-timestamp snapshot around a tactical action event."""
    model_config = ConfigDict(extra="forbid")

    event_id: str
    action_class: str
    event_frame: int
    event_timestamp_ms: int
    operational_status: str
    stage7_team_label: Optional[str] = None
    stage7_team_mapping_status: Optional[str] = None
    local_context_team: Optional[str] = None
    actor_attribution: ActionActorAttribution
    snapshot_offsets_s: List[float]
    snapshots: List[Dict[str, Any]]


# Legacy Stage 0 schema definitions for backwards compatibility
from replay.schemas.common import TeamSide

class PassingLane(BaseModel):
    source_track_id: int
    target_track_id: int
    openness: float
    interception_risk: float
    projected_xt_gain: Optional[float] = None

class TeamShape(BaseModel):
    centroid_x: float
    centroid_y: float
    width: float
    length: float
    defensive_line_height: float
    compactness: float

class TacticalState(BaseModel):
    match_id: str
    frame_id: int
    timestamp_ms: int
    possession_team: Optional[TeamSide] = None
    pressure_on_ball_carrier: Optional[float] = None
    passing_lanes: List[PassingLane] = Field(default_factory=list)
    home_shape: Optional[TeamShape] = None
    away_shape: Optional[TeamShape] = None

