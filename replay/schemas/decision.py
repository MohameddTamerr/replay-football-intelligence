"""DecisionAssessment and AlternativeDecision canonical schemas."""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class AlternativeDecision(BaseModel):
    """A synthesized, high-value alternative decision that was available to the player."""
    model_config = ConfigDict(extra="forbid")

    action_type: str = Field(..., description="Type of counterfactual action: progressive_pass, switch_play, dribble_into_space")
    target_player_track_id: Optional[int] = Field(None, description="Track ID of targeted teammate if a pass")
    target_x: Optional[float] = Field(None, description="Target X coordinate on pitch in meters")
    target_y: Optional[float] = Field(None, description="Target Y coordinate on pitch in meters")
    projected_success_probability: Optional[float] = Field(None, ge=0.0, le=1.0, description="Estimated completion rate")
    projected_xt_gain: Optional[float] = Field(None, description="Expected Threat (xT) increase of alternative")
    rationale: Optional[str] = Field(None, description="Tactical coaching rationale for why this option is superior")


class DecisionAssessment(BaseModel):
    """Evaluation of an observed on-pitch decision against tactical landscape."""
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field("2.0.0", description="Schema specification version")
    assessment_id: str = Field(..., description="Unique assessment identifier (e.g. 'assess_match1_004520')")
    match_id: str = Field(..., description="Match identifier")
    timestamp_ms: int = Field(..., ge=0, description="Video timestamp in milliseconds where decision occurred")
    actor_track_id: int = Field(..., description="Track ID of the player whose decision is assessed")
    observed_action: str = Field(..., description="Action actually executed: backward_pass, forced_dribble, turnover")
    is_mistake: bool = Field(False, description="True if the action was deemed a tactical mistake")
    mistake_score: float = Field(0.0, ge=0.0, le=1.0, description="Quantified mistake index [0.0 = optimal, 1.0 = catastrophic]")
    mistake_severity: str = Field("none", description="Severity category: none, minor, moderate, critical")
    category: Optional[str] = Field(None, description="Mistake category: missed_open_runner, closed_passing_lane, broken_offside_line")
    explanation: str = Field("", description="Human-readable coaching explanation of the situation")
    alternatives: List[AlternativeDecision] = Field(default_factory=list, description="Ranked alternative options")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Confidence of the assessment")
    metadata: Dict[str, Any] = Field(default_factory=dict)
