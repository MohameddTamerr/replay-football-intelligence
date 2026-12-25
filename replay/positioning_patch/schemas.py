"""Data schemas for Pre-Stage-11 Positioning Value Comparability Patch."""

from __future__ import annotations
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class PositioningContext(str, Enum):
    ATTACKING_SUPPORT = "ATTACKING_SUPPORT"
    ATTACKING_SPACE_OCCUPATION = "ATTACKING_SPACE_OCCUPATION"
    DEFENSIVE_COVER = "DEFENSIVE_COVER"
    DEFENSIVE_COMPACTNESS = "DEFENSIVE_COMPACTNESS"
    PRESSURE_ACCESS = "PRESSURE_ACCESS"
    LANE_OBSTRUCTION = "LANE_OBSTRUCTION"


@dataclass
class FeasibleCandidateValuation:
    movement_id: str
    direction_deg: float
    target_x: float
    target_y: float
    movement_distance_m: float
    assumed_horizon_s: float
    required_speed_mps: float
    feasible: bool
    positioning_option_value: float
    decomposed_components: Dict[str, float]
    delta_vs_current: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OpportunityValueAssessment:
    opportunity_id: str
    frame_id: int
    timestamp_ms: int
    track_id: int
    team: Optional[str]
    context_type: str
    analysis_quality: str
    coverage_quality: str
    ball_reliability: str
    role_context: str
    current_position: Dict[str, float]
    current_position_value: float
    current_position_components: Dict[str, float]
    movement_candidates: List[FeasibleCandidateValuation]
    reference_alternative_movement: FeasibleCandidateValuation
    alternative_delta: float
    sensitivity_summary: Dict[str, Any]
    same_evaluator_verified: bool = True
    uncertainty_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["movement_candidates"] = [c.to_dict() if hasattr(c, "to_dict") else c for c in self.movement_candidates]
        res["reference_alternative_movement"] = (
            self.reference_alternative_movement.to_dict()
            if hasattr(self.reference_alternative_movement, "to_dict")
            else self.reference_alternative_movement
        )
        return res
