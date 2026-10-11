"""Configuration parameters for Stage 11 Tactical Mistake Detection."""

from __future__ import annotations
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class MistakeConfig(BaseModel):
    """Configuration thresholds and policies for Stage 11."""
    
    # On-ball decision mistake classification thresholds
    min_decision_mistake_gap: float = 0.25
    min_decision_possible_gap: float = 0.15
    min_decision_dominant_alternatives: int = 1
    weight_perturbation_pcts: List[float] = Field(default_factory=lambda: [0.10, 0.20])
    margin_thresholds: Dict[str, float] = Field(
        default_factory=lambda: {"margin_0_10": 0.10, "margin_0_20": 0.20, "margin_0_35": 0.35}
    )
    
    # Off-ball positioning mistake classification thresholds
    min_positioning_mistake_gap: float = 0.20
    min_positioning_possible_gap: float = 0.12
    min_episode_samples: int = 2
    min_mistake_episode_samples: int = 3
    min_mistake_episode_duration_s: float = 0.4
    max_episode_gap_frames: int = 10
    max_movement_speed_mps: float = 6.0
    movement_time_horizon_s: float = 1.0
    video_metadata_path: Optional[str] = Field(None, description="Authoritative Stage-1 video_metadata.json artifact.")
    
    # File paths
    decision_opportunities_path: str = "outputs/sample_match/decisions/decision_opportunities.jsonl"
    positioning_opportunities_path: str = "outputs/sample_match/decisions/positioning_opportunities.jsonl"
    decision_run_path: str = "outputs/sample_match/decisions/decision_run.json"
    output_dir: str = "outputs/sample_match/mistakes"
    validation_dir: str = "outputs/validation/stage_11"
