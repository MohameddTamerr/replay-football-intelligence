"""Stage 8 Configuration dataclass."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class PossessionConfig:
    """Explicit parameters governing ball trajectory reconstruction and possession inference."""

    # Distance bands (meters)
    very_close_dist_m: float = 1.0
    close_dist_m: float = 2.0
    near_dist_m: float = 3.0
    max_candidate_dist_m: float = 3.5

    # Control score weights and gating
    player_control_threshold: float = 0.58
    team_control_threshold: float = 0.40
    player_lead_margin: float = 0.12
    team_conflict_margin: float = 0.10
    loose_ball_separation_speed_mps: float = 8.0
    stationary_ball_max_speed_mps: float = 1.5

    # Temporal persistence and hysteresis
    hysteresis_window_frames: int = 4
    max_prediction_gap_bridge: int = 3
    min_segment_duration_frames: int = 3

    # Separated controller and ball-state hysteresis
    controller_enter_frames: int = 1
    controller_exit_frames: int = 3
    in_flight_enter_frames: int = 3
    in_flight_exit_frames: int = 2
    loose_enter_frames: int = 2
    player_identity_confirmation_frames: int = 3

    # Trajectory smoothing and filtering
    ema_alpha: float = 0.45
    max_implausible_speed_mps: float = 45.0
    reacquisition_jump_threshold_m: float = 8.0
    long_observation_gap_frames: int = 10

    # Action support temporal alignment (ms)
    action_support_window_ms: int = 400

    # Pitch boundary thresholds (meters)
    pitch_half_length_m: float = 52.5
    pitch_half_width_m: float = 34.0
    pitch_boundary_margin_m: float = 2.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert config parameters to dictionary for serialization and logging."""
        return {
            "distance_zones": {
                "very_close_dist_m": self.very_close_dist_m,
                "close_dist_m": self.close_dist_m,
                "near_dist_m": self.near_dist_m,
                "max_candidate_dist_m": self.max_candidate_dist_m,
            },
            "control_score_thresholds": {
                "player_control_threshold": self.player_control_threshold,
                "team_control_threshold": self.team_control_threshold,
                "player_lead_margin": self.player_lead_margin,
                "team_conflict_margin": self.team_conflict_margin,
                "loose_ball_separation_speed_mps": self.loose_ball_separation_speed_mps,
                "stationary_ball_max_speed_mps": self.stationary_ball_max_speed_mps,
            },
            "temporal_hysteresis": {
                "hysteresis_window_frames": self.hysteresis_window_frames,
                "max_prediction_gap_bridge": self.max_prediction_gap_bridge,
                "min_segment_duration_frames": self.min_segment_duration_frames,
                "controller_enter_frames": self.controller_enter_frames,
                "controller_exit_frames": self.controller_exit_frames,
                "in_flight_enter_frames": self.in_flight_enter_frames,
                "in_flight_exit_frames": self.in_flight_exit_frames,
                "loose_enter_frames": self.loose_enter_frames,
                "player_identity_confirmation_frames": self.player_identity_confirmation_frames,
            },
            "trajectory_filtering": {
                "ema_alpha": self.ema_alpha,
                "max_implausible_speed_mps": self.max_implausible_speed_mps,
                "reacquisition_jump_threshold_m": self.reacquisition_jump_threshold_m,
                "long_observation_gap_frames": self.long_observation_gap_frames,
            },
            "action_support": {
                "action_support_window_ms": self.action_support_window_ms,
            },
            "pitch_bounds": {
                "pitch_half_length_m": self.pitch_half_length_m,
                "pitch_half_width_m": self.pitch_half_width_m,
                "pitch_boundary_margin_m": self.pitch_boundary_margin_m,
            },
        }
