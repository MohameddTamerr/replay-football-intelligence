"""Team shape, spatial extent, compactness, and defensive line analysis for Stage 9."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional
import numpy as np
from scipy.spatial import ConvexHull
from replay.schemas.tactics import AttackDirection, CoverageQuality, TeamShapeFeatures
from replay.tactics.config import TacticsConfig


def compute_team_shape_features(
    team_label: str,
    players: List[Dict[str, Any]],  # each with 'pitch_x', 'pitch_y', 'track_id'
    ball_pos: Optional[Tuple[float, float]],
    attack_direction: AttackDirection,
    config: TacticsConfig,
    is_calib_held: bool = False,
    raw_track_count: int = 0,
    duplicate_suppressed_count: int = 0,
) -> Optional[TeamShapeFeatures]:
    """Compute spatial team shape, spread, convex hull, and defensive line metrics."""
    valid_coords = []
    for p in players:
        px = p.get("pitch_x")
        py = p.get("pitch_y")
        if px is not None and py is not None:
            valid_coords.append([px, py])

    n_players = len(valid_coords)
    if n_players == 0:
        return None

    # Coverage Quality
    # Base coverage from physical player count:
    if n_players >= config.min_players_high_coverage:
        coverage = CoverageQuality.HIGH
    elif n_players >= config.min_players_medium_coverage:
        coverage = CoverageQuality.MEDIUM
    else:
        coverage = CoverageQuality.LOW

    # Invariants for physical counts:
    # 1. Coverage HIGH cannot result from duplicate inflation (already ensured because n_players is physical count)
    # 2. If raw count > 11 and unresolved: coverage cannot be HIGH
    # 3. If physical entity count > 11: coverage is degraded
    if raw_track_count > 0:
        if raw_track_count > 11 and duplicate_suppressed_count == 0:
            if coverage == CoverageQuality.HIGH:
                coverage = CoverageQuality.MEDIUM
        if n_players > 11:
            coverage = CoverageQuality.LOW

    if is_calib_held and coverage == CoverageQuality.HIGH:
        coverage = CoverageQuality.MEDIUM

    pts = np.array(valid_coords, dtype=float)
    c_x = float(np.mean(pts[:, 0]))
    c_y = float(np.mean(pts[:, 1]))

    min_x, max_x = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    min_y, max_y = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))

    depth = max_x - min_x
    width = max_y - min_y

    # Compactness: mean Euclidean distance from each player to team centroid
    dists_to_centroid = np.hypot(pts[:, 0] - c_x, pts[:, 1] - c_y)
    compactness = float(np.mean(dists_to_centroid))

    # Convex hull area
    if n_players >= 3:
        try:
            hull = ConvexHull(pts)
            hull_area = float(hull.volume)  # In 2D, hull.volume is polygon area
        except Exception:
            hull_area = 0.0
    else:
        hull_area = 0.0

    hull_per_player = (hull_area / n_players) if n_players > 0 else 0.0

    # Defensive line / last defender calculation
    if attack_direction == AttackDirection.POSITIVE_X:
        defensive_line_x = min_x  # Deepest player defending against attack towards +X
    elif attack_direction == AttackDirection.NEGATIVE_X:
        defensive_line_x = max_x  # Deepest player defending against attack towards -X
    else:
        defensive_line_x = min_x if abs(min_x) > abs(max_x) else max_x

    # Players behind / ahead of ball
    players_behind = 0
    players_ahead = 0
    if ball_pos is not None:
        bx, _ = ball_pos
        for px, _ in valid_coords:
            if attack_direction == AttackDirection.POSITIVE_X:
                if px < bx:
                    players_behind += 1
                elif px > bx:
                    players_ahead += 1
            elif attack_direction == AttackDirection.NEGATIVE_X:
                if px > bx:
                    players_behind += 1
                elif px < bx:
                    players_ahead += 1
            else:
                if px < bx:
                    players_behind += 1
                else:
                    players_ahead += 1

    return TeamShapeFeatures(
        team_label=team_label,
        centroid_x=round(c_x, 2),
        centroid_y=round(c_y, 2),
        width_m=round(width, 2),
        depth_m=round(depth, 2),
        convex_hull_area_m2=round(hull_area, 2),
        compactness=round(compactness, 2),
        convex_hull_per_player=round(hull_per_player, 2),
        team_length=round(depth, 2),
        team_width=round(width, 2),
        defensive_line_x=round(defensive_line_x, 2),
        last_defender_x=round(defensive_line_x, 2),
        number_of_players_behind_ball=players_behind,
        number_of_players_ahead_of_ball=players_ahead,
        visible_player_count=n_players,
        raw_track_count=raw_track_count if raw_track_count > 0 else n_players,
        physical_entity_count=n_players,
        duplicate_suppressed_count=duplicate_suppressed_count,
        coverage_quality=coverage,
    )
