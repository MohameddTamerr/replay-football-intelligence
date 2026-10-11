"""RE:PLAY Tactical Feature Extraction module (Stage 9)."""

from replay.tactics.config import TacticsConfig
from replay.tactics.geometry import (
    point_to_segment_distance,
    polygon_area,
    clip_polygon_to_box,
    compute_bounded_voronoi,
    compute_forward_space,
    compute_carry_sectors,
    classify_pitch_zone,
)
from replay.tactics.direction import infer_match_attack_directions
from replay.tactics.pressure import compute_pressure_features
from replay.tactics.passing import evaluate_passing_lanes
from replay.tactics.shape import compute_team_shape_features
from replay.tactics.attribution import attribute_action_actors
from replay.tactics.identity import build_player_identity_map
from replay.tactics.extractor import TacticalFeatureExtractor
from replay.tactics.visualizer import TacticalVisualizer

__all__ = [
    "TacticsConfig",
    "point_to_segment_distance",
    "polygon_area",
    "clip_polygon_to_box",
    "compute_bounded_voronoi",
    "compute_forward_space",
    "compute_carry_sectors",
    "classify_pitch_zone",
    "infer_match_attack_directions",
    "compute_pressure_features",
    "evaluate_passing_lanes",
    "compute_team_shape_features",
    "attribute_action_actors",
    "build_player_identity_map",
    "TacticalFeatureExtractor",
    "TacticalVisualizer",
]
