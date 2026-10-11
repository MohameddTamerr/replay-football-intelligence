"""Decomposed spatial pressure modeling for Stage 9."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from replay.schemas.tactics import PressureFeatures, PressureIntensity, PressureQuality
from replay.tactics.config import TacticsConfig


def classify_pressure_intensity(score: float) -> PressureIntensity:
    """Classify pressure intensity magnitude separately from measurement quality."""
    if score >= 0.60:
        return PressureIntensity.HIGH
    elif score >= 0.25:
        return PressureIntensity.MEDIUM
    else:
        return PressureIntensity.LOW


def compute_pressure_features(
    player_pos: Tuple[float, float],
    player_vel: Optional[Tuple[float, float]],
    opponents: List[Dict[str, Any]],  # each with 'pos': (x,y), 'vel': (vx,vy) or None, 'track_id': id
    config: TacticsConfig,
    is_ball_observed: bool = True,
    ball_predicted_age: int = 0,
    coverage_quality: str = "HIGH",
    ball_discontinuity: bool = False,
) -> PressureFeatures:
    """Evaluate multi-signal decomposed spatial pressure on a target player.
    
    Decomposition:
    - Distance decay: non-linear decay from 0m to 5m.
    - Local density: opponent count in 2m, 3m, 5m concentric bands.
    - Closing dynamics: opponents closing in with positive approach vector.
    - Escape restriction: available open angular escape sectors around player.
    - Boundary restriction: touchline proximity penalty.
    """
    px, py = player_pos
    if not opponents:
        return PressureFeatures(
            pressure_score=0.0,
            nearest_opponent_distance=None,
            pressure_count_2m=0,
            pressure_count_3m=0,
            pressure_count_5m=0,
            closing_opponent_count=0,
            closing_speed_mps=None,
            escape_angle_deg=360.0,
            pressure_quality=PressureQuality.UNAVAILABLE,
            pressure_intensity=PressureIntensity.LOW,
            details={"reason": "NO_OPPONENTS_VISIBLE"},
        )

    # 1. Opponent distances and closing velocities
    distances: List[float] = []
    closing_speeds: List[float] = []
    count_2m = 0
    count_3m = 0
    count_5m = 0
    closing_count = 0

    p_vx, p_vy = player_vel if player_vel is not None else (0.0, 0.0)

    for opp in opponents:
        ox, oy = opp["pos"]
        dx = px - ox
        dy = py - oy
        d = math.hypot(dx, dy)
        distances.append(d)

        if d <= config.pressure_radius_2m:
            count_2m += 1
        if d <= config.pressure_radius_3m:
            count_3m += 1
        if d <= config.pressure_radius_5m:
            count_5m += 1

        # Closing velocity calculation (unit vector pointing towards player)
        o_vel = opp.get("vel")
        if o_vel is not None and d > 1e-3 and d <= config.pressure_radius_8m:
            o_vx, o_vy = o_vel
            ux = dx / d
            uy = dy / d
            # Relative speed along approach line
            rel_closing = (o_vx - p_vx) * ux + (o_vy - p_vy) * uy
            if rel_closing > config.closing_speed_min_mps:
                closing_count += 1
                closing_speeds.append(rel_closing)

    nearest_dist = min(distances) if distances else None
    max_closing_speed = max(closing_speeds) if closing_speeds else 0.0

    # 2. Open angular escape span
    # Sample 16 radial sectors of 22.5 deg each
    num_sectors = 16
    sector_deg = 360.0 / num_sectors
    open_sectors = [True] * num_sectors

    for opp in opponents:
        ox, oy = opp["pos"]
        dx = ox - px
        dy = oy - py
        d = math.hypot(dx, dy)
        if d <= config.escape_angle_gap_dist_m and d > 1e-4:
            ang = math.degrees(math.atan2(dy, dx)) % 360.0
            s_idx = int(ang // sector_deg) % num_sectors
            open_sectors[s_idx] = False

    # Also block sectors that point directly outside touchlines
    dist_touchline_x = min(abs(px - config.pitch_half_length_m), abs(px + config.pitch_half_length_m))
    dist_touchline_y = min(abs(py - config.pitch_half_width_m), abs(py + config.pitch_half_width_m))
    touchline_dist = min(dist_touchline_x, dist_touchline_y)

    if touchline_dist <= config.touchline_restriction_dist_m:
        for s_idx in range(num_sectors):
            ang = s_idx * sector_deg + (sector_deg / 2.0)
            rad = math.radians(ang)
            test_x = px + 3.0 * math.cos(rad)
            test_y = py + 3.0 * math.sin(rad)
            if abs(test_x) > config.pitch_half_length_m or abs(test_y) > config.pitch_half_width_m:
                open_sectors[s_idx] = False

    # Find longest contiguous sequence of open sectors
    max_contiguous_open = 0
    curr_run = 0
    # Repeat array twice to handle circular wrap-around
    for is_open in open_sectors * 2:
        if is_open:
            curr_run += 1
            max_contiguous_open = max(max_contiguous_open, curr_run)
        else:
            curr_run = 0
    max_contiguous_open = min(num_sectors, max_contiguous_open)
    escape_angle_deg = float(max_contiguous_open * sector_deg)

    # 3. Decomposed score calculation
    # A) Distance component [0, 1]
    if nearest_dist is not None:
        s_dist = max(0.0, 1.0 - (nearest_dist / 5.0))
    else:
        s_dist = 0.0

    # B) Density component [0, 1]
    s_density = min(1.0, 0.40 * count_2m + 0.25 * count_3m + 0.10 * count_5m)

    # C) Closing component [0, 1]
    s_closing = min(1.0, 0.25 * closing_count + 0.15 * min(3.0, max_closing_speed) / 3.0)

    # D) Boundary penalty
    boundary_penalty = 0.10 if touchline_dist <= config.touchline_restriction_dist_m else 0.0

    # E) Escape restriction penalty (if largest open angle is small)
    escape_penalty = max(0.0, (180.0 - escape_angle_deg) / 180.0) * 0.15

    raw_score = (
        config.pressure_dist_weight * s_dist +
        config.pressure_density_weight * s_density +
        config.pressure_closing_weight * s_closing +
        boundary_penalty +
        escape_penalty
    )
    pressure_score = float(np.clip(raw_score, 0.0, 1.0))

    # 4. Pressure Quality Determination
    if ball_discontinuity or coverage_quality == "LOW":
        quality = PressureQuality.LOW
    elif not is_ball_observed and ball_predicted_age > 3:
        quality = PressureQuality.LOW
    elif coverage_quality == "MEDIUM" or (not is_ball_observed):
        quality = PressureQuality.MEDIUM
    elif player_vel is None:
        quality = PressureQuality.MEDIUM
    else:
        quality = PressureQuality.HIGH

    details = {
        "distance_component": round(s_dist, 3),
        "density_component": round(s_density, 3),
        "closing_component": round(s_closing, 3),
        "boundary_penalty": round(boundary_penalty, 3),
        "escape_penalty": round(escape_penalty, 3),
        "touchline_distance_m": round(touchline_dist, 2),
        "num_opponents_observed": len(opponents),
    }

    return PressureFeatures(
        pressure_score=round(pressure_score, 3),
        nearest_opponent_distance=round(nearest_dist, 2) if nearest_dist is not None else None,
        pressure_count_2m=count_2m,
        pressure_count_3m=count_3m,
        pressure_count_5m=count_5m,
        closing_opponent_count=closing_count,
        closing_speed_mps=round(max_closing_speed, 2) if closing_speeds else None,
        escape_angle_deg=round(escape_angle_deg, 1),
        pressure_quality=quality,
        pressure_intensity=classify_pressure_intensity(pressure_score),
        details=details,
    )
