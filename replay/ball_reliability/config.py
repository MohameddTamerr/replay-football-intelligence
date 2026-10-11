"""Configuration for Pre-Stage-10 Ball Track Reliability & Field-Marking False Positive Guard."""

from __future__ import annotations
from typing import Dict, Tuple
from pydantic import BaseModel, Field


class BallReliabilityConfig(BaseModel):
    """Configuration parameters for candidate validation and kinematic prediction.
    
    NOTE ON HARD PLAUSIBILITY SAFEGUARD:
    max_speed_guard_mps and max_acceleration_guard_mps2 are conservative hard
    physical sanity boundaries designed to catch absurd non-physical transitions
    (e.g., jumping tens of meters across the pitch in a single 40ms frame).
    They are hard plausibility safeguards, NOT calibrated football-action models.
    """
    # Hard physical sanity guard
    max_speed_guard_mps: float = Field(
        default=40.0,
        description="Maximum plausible ball speed in meters/second (approx 144 km/h). Conservatively bounds single-frame jumps."
    )
    max_acceleration_guard_mps2: float = Field(
        default=250.0,
        description="Maximum plausible ball acceleration in meters/second^2."
    )
    
    # Static pitch markings (center-origin canonical pitch 105m x 68m)
    field_markings: Dict[str, Tuple[float, float]] = Field(
        default_factory=lambda: {
            "penalty_spot_left": (-41.5, 0.0),
            "penalty_spot_right": (41.5, 0.0),
            "center_spot": (0.0, 0.0),
        },
        description="Canonical coordinates of static white pitch markings prone to false-positive reacquisition."
    )
    field_marking_suspect_radius_m: float = Field(
        default=2.5,
        description="Distance radius (meters) within which a candidate is flagged as potentially a field marking."
    )

    # Kinematic prediction
    prediction_horizon_frames: int = Field(
        default=10,
        description="Maximum consecutive frames to maintain PREDICTED state before transitioning to TEMPORARILY_LOST (0.4s at 25 fps)."
    )
    temporarily_lost_horizon_frames: int = Field(
        default=40,
        description="Consecutive frames of TEMPORARILY_LOST before degrading to UNKNOWN (1.6s at 25 fps)."
    )
    prediction_damping: float = Field(
        default=0.98,
        description="Kinematic damping factor applied per frame during prediction."
    )

    # Multi-candidate selection weights
    weight_prediction_distance: float = 1.0
    weight_speed_consistency: float = 0.5
    weight_confidence: float = 0.3
    weight_field_marking_penalty: float = 2.0
    weight_player_proximity_bonus: float = 0.5

    # Player proximity bonus radius
    player_proximity_radius_m: float = 2.0
    
    # Minimum detector confidence to be considered a candidate
    min_detector_confidence: float = 0.10
