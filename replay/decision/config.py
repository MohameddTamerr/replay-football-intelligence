"""Configuration for Stage 10: Player Decision Analysis."""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class DecisionConfig(BaseModel):
    """Configuration parameters for Stage 10 Decision and Positioning analysis.
    
    CRITICAL CONSTRAINTS:
    - Weights are ex-ante baseline weights and NOT tuned to post-action outcome.
    - All weights and geometric parameters are configurable and interpretable.
    """
    # Decision timing window
    decision_window_pre_s: float = Field(0.50, description="Pre-event window duration in seconds for decision frame detection.")
    decision_window_post_s: float = Field(0.20, description="Post-event window duration in seconds for execution/release detection.")
    video_metadata_path: Optional[str] = Field(None, description="Authoritative Stage-1 video_metadata.json artifact.")
    
    # Candidate option generation
    carry_sector_count: int = Field(8, description="Number of directional sectors for carry options (e.g. 8 or 16).")
    carry_horizon_distance_m: float = Field(10.0, description="Max physical distance evaluated along carry sector.")
    shot_max_distance_m: float = Field(35.0, description="Maximum distance to goal for shot option eligibility.")
    corridor_half_width_m: float = Field(1.0, description="Passing lane corridor radius/half-width in meters.")
    
    # Ex-ante option value component weights
    weight_progression: float = Field(0.25, description="Weight for downfield metric progression towards opponent goal.")
    weight_goal_access: float = Field(0.20, description="Weight for reducing distance/angle to opponent goal center.")
    weight_space_gain: float = Field(0.15, description="Weight for open space gain at target destination.")
    weight_pressure_relief: float = Field(0.15, description="Weight for reducing immediate pressure on the ball.")
    weight_lane_safety: float = Field(0.15, description="Weight for passing lane clearance from nearest defender.")
    weight_receiver_support: float = Field(0.10, description="Weight for receiver body orientation and teammate support.")
    
    # Penalties
    penalty_turnover_risk: float = Field(0.20, description="Penalty for interceptor proximity or high congestion.")
    penalty_boundary: float = Field(0.15, description="Penalty for trajectories heading towards touchlines or corners.")
    penalty_coverage: float = Field(0.10, description="Penalty for low camera coverage / occluded destination.")
    penalty_uncertainty: float = Field(0.10, description="Penalty for tracking/ball uncertainty in local window.")
    
    # Off-ball positioning sampling
    positioning_sample_hz: float = Field(5.0, description="Sampling rate for off-ball positioning opportunities (5 Hz = every 5 frames).")
    positioning_displacements_m: List[float] = Field(default_factory=lambda: [2.0, 4.0], description="Local displacement distances evaluated.")
    
    # Pitch bounds (canonical 105m x 68m center origin)
    pitch_x_min: float = -52.5
    pitch_x_max: float = 52.5
    pitch_y_min: float = -34.0
    pitch_y_max: float = 34.0
