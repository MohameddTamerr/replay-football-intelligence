"""Configuration parameters for Stage 9 Tactical Feature Extraction."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class TacticsConfig:
    """Configurable parameters for tactical geometry, pressure, passing, shape, and attribution."""

    # Pitch Dimensions (Meters, center at (0, 0))
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    pitch_half_length_m: float = 52.5
    pitch_half_width_m: float = 34.0
    pitch_boundary_margin_m: float = 2.0

    # Pressure Model Parameters
    pressure_radius_2m: float = 2.0
    pressure_radius_3m: float = 3.0
    pressure_radius_5m: float = 5.0
    pressure_radius_8m: float = 8.0
    closing_speed_min_mps: float = 0.5
    escape_angle_gap_dist_m: float = 4.0
    touchline_restriction_dist_m: float = 2.5
    pressure_dist_weight: float = 0.5
    pressure_density_weight: float = 0.3
    pressure_closing_weight: float = 0.2

    # Passing Lane Geometry
    corridor_width_m: float = 1.0  # Default corridor radius in meters
    diagnostic_corridor_widths: List[float] = field(default_factory=lambda: [0.75, 1.0, 1.5])
    min_pass_distance_m: float = 2.0
    max_pass_distance_m: float = 50.0
    interceptor_near_dist_m: float = 1.5

    # Local Numerical Superiority Radii
    superiority_radii: List[float] = field(default_factory=lambda: [3.0, 5.0, 8.0, 10.0])
    default_superiority_radius_m: float = 5.0

    # Visibility & Coverage Quality Thresholds
    min_players_high_coverage: int = 9
    min_players_medium_coverage: int = 5

    # Carry Space Slices (Angular sectors around player)
    carry_sectors_count: int = 8

    # Action Actor Attribution
    max_actor_ball_distance_m: float = 2.0
    actor_pre_action_window_frames: int = 5
    actor_separation_window_frames: int = 5
    actor_ball_separation_delta_m: float = 0.4

    # Persistent Identity Bridge
    reid_merge_similarity_threshold: float = 0.70
    max_merge_frame_gap: int = 60
    jersey_ocr_confidence_min: float = 0.60
    max_handoff_implied_speed_mps: float = 5.0

    # Event Tactical Snapshot Offsets
    snapshot_offsets_s: List[float] = field(default_factory=lambda: [-1.0, -0.5, 0.0, 0.5])

    def model_dump(self) -> Dict[str, Any]:
        """Alias for Pydantic compatibility."""
        return self.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        return {
            "pitch_dimensions": {
                "length_m": self.pitch_length_m,
                "width_m": self.pitch_width_m,
                "half_length_m": self.pitch_half_length_m,
                "half_width_m": self.pitch_half_width_m,
                "margin_m": self.pitch_boundary_margin_m,
            },
            "pressure": {
                "radius_2m": self.pressure_radius_2m,
                "radius_3m": self.pressure_radius_3m,
                "radius_5m": self.pressure_radius_5m,
                "radius_8m": self.pressure_radius_8m,
                "closing_speed_min_mps": self.closing_speed_min_mps,
                "escape_angle_gap_dist_m": self.escape_angle_gap_dist_m,
                "touchline_restriction_dist_m": self.touchline_restriction_dist_m,
                "weights": {
                    "distance": self.pressure_dist_weight,
                    "density": self.pressure_density_weight,
                    "closing": self.pressure_closing_weight,
                },
            },
            "passing_lanes": {
                "default_corridor_width_m": self.corridor_width_m,
                "diagnostic_corridor_widths": self.diagnostic_corridor_widths,
                "min_pass_distance_m": self.min_pass_distance_m,
                "max_pass_distance_m": self.max_pass_distance_m,
                "interceptor_near_dist_m": self.interceptor_near_dist_m,
            },
            "numerical_superiority": {
                "radii": self.superiority_radii,
                "default_radius_m": self.default_superiority_radius_m,
            },
            "coverage_quality": {
                "min_high": self.min_players_high_coverage,
                "min_medium": self.min_players_medium_coverage,
            },
            "carry_sectors": self.carry_sectors_count,
            "actor_attribution": {
                "max_ball_distance_m": self.max_actor_ball_distance_m,
                "pre_action_window_frames": self.actor_pre_action_window_frames,
                "separation_window_frames": self.actor_separation_window_frames,
            },
            "persistent_identity": {
                "reid_similarity_threshold": self.reid_merge_similarity_threshold,
                "max_frame_gap": self.max_merge_frame_gap,
                "jersey_ocr_confidence_min": self.jersey_ocr_confidence_min,
            },
            "snapshot_offsets_s": self.snapshot_offsets_s,
        }
