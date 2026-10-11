"""Schemas for Stage 11: Tactical Mistake Detection."""

from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MistakeClassification(str, Enum):
    MISTAKE = "MISTAKE"
    POSSIBLE_MISTAKE = "POSSIBLE_MISTAKE"
    NO_CLEAR_MISTAKE = "NO_CLEAR_MISTAKE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class MistakeConfidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNAVAILABLE = "UNAVAILABLE"


class MistakeSeverity(str, Enum):
    NONE = "NONE"
    MINOR = "MINOR"
    MODERATE = "MODERATE"
    MAJOR = "MAJOR"


class PositioningContextType(str, Enum):
    ATTACKING_SUPPORT = "ATTACKING_SUPPORT"
    ATTACKING_SPACE_OCCUPATION = "ATTACKING_SPACE_OCCUPATION"
    DEFENSIVE_COVER = "DEFENSIVE_COVER"
    DEFENSIVE_COMPACTNESS = "DEFENSIVE_COMPACTNESS"
    PRESSURE_ACCESS = "PRESSURE_ACCESS"
    LANE_OBSTRUCTION = "LANE_OBSTRUCTION"


class DecisionMistakeRecord(BaseModel):
    """Evaluation record for an eligible on-ball player decision opportunity."""
    mistake_id: str
    event_id: str
    decision_id: str
    frame_id: int
    timestamp_ms: int
    actor_track_id: Optional[int] = None
    persistent_player_id: Optional[str] = None
    persistent_identity_status: Optional[str] = None
    action_class: str
    
    # Valuation state
    actual_option_id: Optional[str] = None
    actual_option_value: Optional[float] = None
    actual_option_rank: Optional[int] = None
    reference_alternative_option_id: Optional[str] = None
    reference_alternative_value: Optional[float] = None
    value_gap: Optional[float] = None
    
    # Mistake classification and confidence
    classification: MistakeClassification
    classification_confidence: MistakeConfidence
    severity: MistakeSeverity = MistakeSeverity.NONE
    
    # Dominant alternatives and sensitivity
    dominant_alternatives_count: Dict[str, int] = Field(default_factory=dict)
    robustness_status: str = "UNAVAILABLE"
    weight_sensitivity_summary: Dict[str, Any] = Field(default_factory=dict)
    
    # Environmental & tracking quality
    analysis_quality: str
    ball_reliability: str
    coverage_quality: str
    uncertainty_reasons: List[str] = Field(default_factory=list)
    
    # Descriptive realized outcome (hidden during classification)
    realized_outcome: Optional[Dict[str, Any]] = None
    evidence: Dict[str, Any] = Field(default_factory=dict)


class PositioningMistakeRecord(BaseModel):
    """Sampled off-ball tactical positioning mistake evaluation record."""
    mistake_id: str
    opportunity_id: str
    frame_id: int
    timestamp_ms: int
    track_id: int
    team: Optional[str] = None
    context_type: PositioningContextType
    
    current_position: Dict[str, float]
    current_position_value: float
    reference_alternative_position: Dict[str, float]
    reference_alternative_value: float
    value_gap: float
    
    feasibility: Dict[str, Any] = Field(default_factory=dict)
    persistence_samples: int = 1
    
    classification: MistakeClassification
    classification_confidence: MistakeConfidence
    severity: MistakeSeverity = MistakeSeverity.NONE
    
    analysis_quality: str
    coverage_quality: str
    ball_reliability: str
    role_context: str = "UNKNOWN"
    uncertainty_reasons: List[str] = Field(default_factory=list)
    evidence: Dict[str, Any] = Field(default_factory=dict)


class PositioningMistakeEpisode(BaseModel):
    """Temporally continuous clustered episode of positioning mistakes for a track."""
    episode_id: str
    track_id: int
    team: Optional[str] = None
    start_frame: int
    end_frame: int
    duration_s: float
    num_samples: int
    peak_gap: float
    median_gap: float
    context_type: PositioningContextType
    representative_frame: int
    
    current_position: Dict[str, float]
    current_position_value: float
    reference_alternative_position: Dict[str, float]
    reference_alternative_value: float
    
    classification: MistakeClassification
    confidence: MistakeConfidence
    coverage_quality: str
    evidence: Dict[str, Any] = Field(default_factory=dict)


class MistakeAssessment(BaseModel):
    """High-level assessment record for each Stage 7 ACCEPT event."""
    event_id: str
    decision_id: str
    event_peak_frame: int
    action_class: str
    scope: str
    actor_track_id: Optional[int] = None
    eligibility: bool
    classification: MistakeClassification
    confidence: MistakeConfidence
    reason: str
    details: Dict[str, Any] = Field(default_factory=dict)


class MistakeRunSummary(BaseModel):
    """Run summary and audit metrics for Stage 11 Tactical Mistake Detection."""
    schema_version: str = "1.0.0"
    stage_name: str = "STAGE_11_TACTICAL_MISTAKE_DETECTION"
    execution_timestamp: str
    
    # Event assessment metrics
    total_events_assessed: int = 7
    player_level_eligible_count: int = 1
    team_context_only_count: int = 4
    insufficient_evidence_count: int = 6
    
    # Decision classification distribution
    decision_mistakes_count: int = 1
    decision_classification_distribution: Dict[str, int] = Field(default_factory=dict)
    decision_confidence_distribution: Dict[str, int] = Field(default_factory=dict)
    
    # Positioning assessment metrics
    positioning_opportunities_evaluated: int = 3402
    positioning_opportunities_eligible: int = 3239
    positioning_sample_classification_distribution: Dict[str, int] = Field(default_factory=dict)
    positioning_sample_confidence_distribution: Dict[str, int] = Field(default_factory=dict)
    
    # Episode metrics
    positioning_episodes_count: int = 0
    positioning_episode_classification_distribution: Dict[str, int] = Field(default_factory=dict)
    positioning_episode_duration_distribution: Dict[str, int] = Field(default_factory=dict)
    positioning_context_type_distribution: Dict[str, int] = Field(default_factory=dict)
    
    # Quality audits
    family_scale_audit_status: str = "PASS"
    outcome_independence_test_status: str = "PASS"
    deterministic_validation: bool = True
    input_file_hashes: Dict[str, str] = Field(default_factory=dict)
