"""Stage 4 Multi-Object Tracking & Re-ID Configuration."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class TrackingConfig:
    """Explicit parameters governing player and ball tracking, association, and motion modeling."""

    # Detection confidence thresholds
    high_thresh: float = 0.50
    low_thresh: float = 0.15

    # Association matching thresholds (cost = 1.0 - score)
    first_match_thresh: float = 0.65
    second_match_thresh: float = 0.50

    # Multi-cue cost fusion weights (must sum to 1.0)
    weight_motion: float = 0.30
    weight_reid: float = 0.45
    weight_kit: float = 0.25

    # Rejection gates
    max_reid_dist: float = 0.40           # Cosine distance gate (0=identical, 1=orthogonal)
    max_kit_dist: float = 0.40            # Torso HSV color Bhattacharyya distance gate
    max_pitch_jump_m: float = 2.50        # Max displacement per frame in pitch coordinates (meters)
    max_spatial_jump_px: float = 85.0     # Max image-space displacement per frame (pixels at 25 FPS)

    # Track lifecycle management
    max_age_frames: int = 35              # Frames before an unmatched active track becomes lost/stale
    reid_gallery_max_age_frames: int = 150 # Frames to keep lost tracks in long-term Re-ID recovery gallery (~6.0s)
    min_hits: int = 2                     # Hits required before tentative track is activated
    extrapolate_lost_frames: int = 3      # Maximum consecutive frames to extrapolate lost tracks in output observations

    # Camera Motion Compensation (CMC)
    enable_cmc: bool = True
    cmc_method: str = "homography_or_affine"  # "homography_or_affine", "affine", or "none"
    cmc_max_features: int = 400

    # Motion model & Kalman filter tuning
    std_weight_position: float = 1.0 / 20.0
    std_weight_velocity: float = 1.0 / 160.0

    # Visualization-tier adaptive smoothing (One-Euro Filter)
    enable_adaptive_smoothing: bool = True
    one_euro_min_cutoff: float = 0.04     # Low cutoff at low speed to eliminate detector jitter (Hz)
    one_euro_beta: float = 0.65           # Speed coefficient: scales cutoff with velocity to eliminate lag
    one_euro_d_cutoff: float = 1.0        # Cutoff for derivative estimation (Hz)

    # Ball tracking specific
    ball_max_speed_mps: float = 45.0
    ball_reacquisition_dist_px: float = 120.0

    metadata: Dict[str, Any] = field(default_factory=dict)
