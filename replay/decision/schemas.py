"""Schemas for Stage 10: Player Decision Analysis and Off-Ball Positioning Preparation."""

from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DecisionScope(str, Enum):
    PLAYER_LEVEL = "PLAYER_LEVEL"
    TEAM_CONTEXT_ONLY = "TEAM_CONTEXT_ONLY"
    UNAVAILABLE = "UNAVAILABLE"


class DecisionTimingStatus(str, Enum):
    CONFIRMED = "CONFIRMED"
    PROBABLE = "PROBABLE"
    APPROXIMATE = "APPROXIMATE"
    UNRESOLVED = "UNRESOLVED"


class ResolutionStatus(str, Enum):
    CONFIRMED = "CONFIRMED"
    PROBABLE = "PROBABLE"
    APPROXIMATE = "APPROXIMATE"
    UNRESOLVED = "UNRESOLVED"


class BallDecisionAvailability(str, Enum):
    TRUSTED_OBSERVED = "TRUSTED_OBSERVED"
    TRUSTED_PREDICTED = "TRUSTED_PREDICTED"
    UNRELIABLE = "UNRELIABLE"
    UNAVAILABLE = "UNAVAILABLE"


class AnalysisQuality(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNAVAILABLE = "UNAVAILABLE"


class OptionFamily(str, Enum):
    PASS = "PASS"
    CARRY = "CARRY"
    HOLD = "HOLD"
    SHOT = "SHOT"
    CLEARANCE = "CLEARANCE"


class ReceiverCensusEntry(BaseModel):
    """Census entry for every visible same-team tactical entity at a decision frame."""
    track_id: int
    team: Optional[str] = None
    same_team: bool = True
    raw_entity: bool = True
    physical_entity_id: Optional[int] = None
    duplicate_of_track_id: Optional[int] = None
    duplicate_suppressed: bool = False
    actor_self: bool = False
    pitch_position_valid: bool = True
    tactical_analysis_eligible: bool = True
    receiver_eligible: bool = False
    rejection_reason: Optional[str] = None
    canonical_pass_option_generated: bool = False
    line_blocked: bool = False
    visualized: bool = False
    
    # Backwards-compatibility aliases
    tactical_eligible: bool = False
    receiver_candidate: bool = False
    lane_generated: bool = False
    physical_entity_valid: bool = True


class CandidateOption(BaseModel):
    """Candidate action option available to the actor at the decision frame."""
    option_id: str
    option_family: OptionFamily
    target_track_id: Optional[int] = None
    direction_deg: Optional[float] = None
    target_x: Optional[float] = None
    target_y: Optional[float] = None
    distance_m: Optional[float] = None
    line_blocked: Optional[bool] = None
    nearest_interceptor_dist_m: Optional[float] = None
    features: Dict[str, Any] = Field(default_factory=dict)
    
    # Decomposed ex-ante value components
    progression_value: float = 0.0
    goal_access_value: float = 0.0
    space_gain_value: float = 0.0
    pressure_relief_value: float = 0.0
    lane_safety_value: float = 0.0
    receiver_support_value: float = 0.0
    ball_retention_value: float = 0.0
    turnover_risk_penalty: float = 0.0
    boundary_penalty: float = 0.0
    coverage_penalty: float = 0.0
    uncertainty_penalty: float = 0.0
    
    option_value_score: float = 0.0
    option_rank: Optional[int] = None
    is_actual_choice: bool = False


class ActualActionResolution(BaseModel):
    """Inferred actual action execution, target, and direction from temporal evidence."""
    event_id: str
    event_peak_frame: int
    decision_frame: int
    execution_frame: int
    actor_track_id: Optional[int] = None
    action_class: str
    actual_option_type: str
    actual_target_track_id: Optional[int] = None
    actual_target_status: ResolutionStatus = ResolutionStatus.UNRESOLVED
    target_hypothesis_track_id: Optional[int] = None
    target_hypothesis_confidence: float = 0.0
    target_hypothesis_evidence: Dict[str, Any] = Field(default_factory=dict)
    top_hypotheses: List[Dict[str, Any]] = Field(default_factory=list)
    actual_direction_deg: Optional[float] = None
    actual_endpoint_x: Optional[float] = None
    actual_endpoint_y: Optional[float] = None
    resolution_status: ResolutionStatus = ResolutionStatus.UNRESOLVED
    resolution_confidence: float = 0.0
    evidence: Dict[str, Any] = Field(default_factory=dict)
    uncertainty_reasons: List[str] = Field(default_factory=list)


class DecisionOpportunity(BaseModel):
    """Full canonical decision opportunity record at a player-level action."""
    decision_id: str
    event_id: str
    event_peak_frame: int
    decision_frame: int
    execution_frame: int
    timestamp_ms: int
    actor_track_id: Optional[int] = None
    persistent_player_id: Optional[str] = None
    persistent_identity_status: Optional[str] = None
    stage7_action_class: str
    stage7_team_label: Optional[str] = None
    stage7_team_mapping_status: Optional[str] = None
    local_context_team: Optional[str] = None
    ball_reliability_status: BallDecisionAvailability
    possession_state: str
    pressure_context: Dict[str, Any] = Field(default_factory=dict)
    coverage_quality: str
    attack_direction: Optional[str] = None
    actual_action_resolution: Optional[ActualActionResolution] = None
    candidate_options: List[CandidateOption] = Field(default_factory=list)
    receiver_census: List[ReceiverCensusEntry] = Field(default_factory=list)
    
    # Entity sanity counts
    raw_track_count: int = 0
    physical_entity_count: int = 0
    duplicate_suppressed_count: int = 0
    roster_count_implausible: bool = False
    
    # Actual choice valuation (strictly null if actual option unresolved)
    actual_option_id: Optional[str] = None
    actual_option_value: Optional[float] = None
    highest_available_option_value: Optional[float] = None
    value_gap: Optional[float] = None
    actual_option_rank: Optional[int] = None
    actual_assessment_status: str = "UNRESOLVED"
    provisional_hypothesis_option_id: Optional[str] = None
    provisional_hypothesis_value_gap: Optional[float] = None
    
    decision_analysis_quality: AnalysisQuality
    decision_scope: DecisionScope
    uncertainty_reasons: List[str] = Field(default_factory=list)
    realized_outcome: Dict[str, Any] = Field(default_factory=dict)


class PositioningMovementCandidate(BaseModel):
    """Hypothetical local movement candidate for an off-ball player."""
    movement_id: str
    direction_deg: float
    target_x: float
    target_y: float
    displacement_m: float
    is_stay: bool = False
    decomposed_features: Dict[str, Any] = Field(default_factory=dict)
    positioning_option_value: float = 0.0


class PositioningOpportunity(BaseModel):
    """Sampled off-ball tactical positioning opportunity."""
    opportunity_id: str
    frame_id: int
    timestamp_ms: int
    track_id: int
    team: Optional[str] = None
    x: float
    y: float
    pitch_position_valid: bool = True
    inside_touchline_distance_m: Optional[float] = None
    outside_pitch_distance_m: Optional[float] = None
    ball_relative_position: Dict[str, Any] = Field(default_factory=dict)
    possession_context: Dict[str, Any] = Field(default_factory=dict)
    attack_direction: Optional[str] = None
    role_context: str = "UNKNOWN"
    tactical_phase: str = "ATTACKING"
    current_position_features: Dict[str, Any] = Field(default_factory=dict)
    candidate_movement_options: List[PositioningMovementCandidate] = Field(default_factory=list)
    coverage_quality: str
    positioning_analysis_quality: AnalysisQuality
    uncertainty_reasons: List[str] = Field(default_factory=list)


class DecisionRunSummary(BaseModel):
    """Run summary and audit metrics for Stage 10 Player Decision Analysis."""
    schema_version: str = "1.0.0"
    stage_name: str = "STAGE_10_PLAYER_DECISION_ANALYSIS"
    execution_timestamp: str
    total_frames: int = 0
    stage7_accept_events_analyzed: int = 0
    player_level_decisions_count: int = 3
    team_context_only_count: int = 4
    unavailable_count: int = 0
    decision_timing_distribution: Dict[str, int] = Field(default_factory=dict)
    actual_action_resolution_distribution: Dict[str, int] = Field(default_factory=dict)
    pass_candidate_distribution: Dict[str, int] = Field(default_factory=dict)
    carry_option_distribution: Dict[str, int] = Field(default_factory=dict)
    shot_option_count: int = 0
    hold_option_count: int = 0
    decision_analysis_quality_distribution: Dict[str, int] = Field(default_factory=dict)
    off_ball_positioning_opportunities_count: int = 0
    positioning_quality_distribution: Dict[str, int] = Field(default_factory=dict)
    positioning_exclusions: Dict[str, int] = Field(default_factory=dict)
    ball_reliability_gated_windows: List[int] = Field(default_factory=list)
    input_file_hashes: Dict[str, str] = Field(default_factory=dict)
    deterministic_validation: bool = True
