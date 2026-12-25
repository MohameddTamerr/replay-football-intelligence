"""Passing lane geometry, interception analysis, and candidate evaluation for Stage 9."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
from replay.schemas.tactics import AttackDirection, PassingLaneFeatures, PassingLaneQuality
from replay.tactics.config import TacticsConfig
from replay.tactics.geometry import point_to_segment_distance


def check_lane_interception(
    ox: float, oy: float,
    cx: float, cy: float,
    rx: float, ry: float,
    corridor_width_m: float,
) -> Tuple[bool, float, float]:
    """Check whether an opponent at (ox, oy) blocks pass corridor from (cx, cy) to (rx, ry).
    
    A blocker must:
    1. Fall along active pass travel corridor: 0.05 <= t_proj <= 0.95 (not behind source or behind receiver).
    2. Fall within corridor half-width (radius): d_perp <= (corridor_width_m / 2.0).
    """
    d_perp, t_proj = point_to_segment_distance(ox, oy, cx, cy, rx, ry)
    half_width = corridor_width_m / 2.0
    is_blocking = (0.05 <= t_proj <= 0.95) and (d_perp <= half_width)
    return is_blocking, d_perp, t_proj


def evaluate_passing_lanes(
    controller_pos: Tuple[float, float],
    controller_track_id: int,
    controller_team: str,
    teammates: List[Dict[str, Any]],  # each with 'pos': (x,y), 'track_id': id, 'team_label': team
    opponents: List[Dict[str, Any]],   # each with 'pos': (x,y), 'track_id': id, 'team_label': team
    attack_direction: AttackDirection,
    config: TacticsConfig,
    coverage_quality: str = "HIGH",
    ball_predicted: bool = False,
) -> List[PassingLaneFeatures]:
    """Evaluate candidate teammate passing options from a given controller position.
    
    Computes:
    - Distance, angle, and progression metrics
    - Segment corridor clearance against opponent blockers
    - Receiver pressure and surrounding space
    - Blocked status based on configurable corridor radius
    """
    cx, cy = controller_pos
    lanes: List[PassingLaneFeatures] = []

    # Opponent goal coordinate proxy
    if attack_direction == AttackDirection.POSITIVE_X:
        goal_x, goal_y = (config.pitch_half_length_m, 0.0)
    elif attack_direction == AttackDirection.NEGATIVE_X:
        goal_x, goal_y = (-config.pitch_half_length_m, 0.0)
    else:
        goal_x, goal_y = (None, None)

    dist_controller_to_goal = math.hypot(cx - goal_x, cy - goal_y) if goal_x is not None else None

    for tm in teammates:
        tm_id = tm["track_id"]
        if tm_id == controller_track_id:
            continue
        rx, ry = tm["pos"]
        pass_dist = math.hypot(rx - cx, ry - cy)

        # Distance filter
        if pass_dist < config.min_pass_distance_m or pass_dist > config.max_pass_distance_m:
            continue

        # Progression along pitch length
        if attack_direction == AttackDirection.POSITIVE_X:
            fwd_progress = rx - cx
        elif attack_direction == AttackDirection.NEGATIVE_X:
            fwd_progress = cx - rx
        else:
            fwd_progress = None

        lateral_disp = abs(ry - cy)

        # Goal progress
        if goal_x is not None and dist_controller_to_goal is not None:
            dist_receiver_to_goal = math.hypot(rx - goal_x, ry - goal_y)
            goal_progress = dist_controller_to_goal - dist_receiver_to_goal
        else:
            goal_progress = None

        # Passing angle in degrees (-180 to 180, where 0 deg is towards +X)
        passing_angle = math.degrees(math.atan2(ry - cy, rx - cx))

        # Lane clearance vs all opponents
        nearest_interceptor_dist = float("inf")
        opponents_near = 0
        is_blocked = False

        for opp in opponents:
            ox, oy = opp["pos"]
            blocks, d_perp, t_proj = check_lane_interception(ox, oy, cx, cy, rx, ry, config.corridor_width_m)
            if 0.05 <= t_proj <= 0.95:
                if d_perp < nearest_interceptor_dist:
                    nearest_interceptor_dist = d_perp
                if d_perp <= config.interceptor_near_dist_m:
                    opponents_near += 1
            if blocks:
                is_blocked = True

        if nearest_interceptor_dist == float("inf"):
            nearest_interceptor_dist = 10.0

        lane_width = min(8.0, 2.0 * nearest_interceptor_dist)

        # Receiver space and pressure estimate
        opp_dists_to_receiver = [math.hypot(opp["pos"][0] - rx, opp["pos"][1] - ry) for opp in opponents]
        nearest_opp_to_receiver = min(opp_dists_to_receiver) if opp_dists_to_receiver else 10.0
        receiver_space = min(10.0, nearest_opp_to_receiver)
        receiver_pressure = max(0.0, min(1.0, 1.0 - (nearest_opp_to_receiver / 4.0)))

        # Quality determination
        if coverage_quality == "LOW" or ball_predicted:
            q = PassingLaneQuality.LOW
        elif coverage_quality == "MEDIUM":
            q = PassingLaneQuality.MEDIUM
        else:
            q = PassingLaneQuality.HIGH

        lane = PassingLaneFeatures(
            receiver_track_id=tm_id,
            receiver_team_label=tm.get("team_label", controller_team),
            pass_distance_m=round(pass_dist, 2),
            forward_progress_m=round(fwd_progress, 2) if fwd_progress is not None else None,
            lateral_displacement_m=round(lateral_disp, 2),
            goal_progress_m=round(goal_progress, 2) if goal_progress is not None else None,
            passing_angle_deg=round(passing_angle, 1),
            lane_width_estimate=round(lane_width, 2),
            nearest_interceptor_distance_to_lane=round(nearest_interceptor_dist, 2),
            opponents_near_lane=opponents_near,
            receiver_pressure=round(receiver_pressure, 3),
            receiver_space=round(receiver_space, 2),
            line_blocked=is_blocked,
            lane_quality=q,
        )
        lanes.append(lane)

    # Sort geometrically by forward progress or pass distance (stable deterministic output)
    lanes.sort(key=lambda l: (-(l.forward_progress_m or 0.0), l.pass_distance_m))
    return lanes
