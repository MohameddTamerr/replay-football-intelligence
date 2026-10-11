"""Unified Positioning Value Evaluator.

Provides ONE positioning evaluator used for both STAY (current position)
and all candidate movement positions. Features, weights, normalization,
penalties, and context semantics are identical for both.
"""

from __future__ import annotations
import math
from typing import Any, Dict, Optional, Tuple


def evaluate_position_state(
    target_x: float,
    target_y: float,
    target_op_dist: float,
    opp_goal_x: float,
    own_goal_x: float,
    ball_pt: Optional[Tuple[float, float]],
    context_type: str,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate absolute tactical value of ANY spatial position (STAY or alternative) under the given context.
    
    The evaluator produces absolute position scores V in [0.0, 1.0].
    Candidate delta is computed as: delta = candidate_val - stay_val.
    When candidate == current_pos, delta is mathematically 0.0.
    """
    if weights is None:
        weights = {}

    # 1. Goal progression [0, 1]
    dist_to_opp_goal = math.hypot(opp_goal_x - target_x, -target_y)
    goal_prog_norm = max(0.0, min(1.0, 1.0 - (dist_to_opp_goal / 105.0)))

    # 2. Defensive depth to own goal [0, 1]
    dist_to_own_goal = math.hypot(own_goal_x - target_x, -target_y)
    defensive_depth_norm = max(0.0, min(1.0, 1.0 - (dist_to_own_goal / 50.0)))

    # 3. Available space / opponent clearance [0, 1]
    space_norm = max(0.0, min(1.0, target_op_dist / 8.0))

    # 4. Touchline restriction / Boundary penalty [0, 1]
    inside_touch = min(34.0 - abs(target_y), 52.5 - abs(target_x))
    boundary_penalty = max(0.0, min(1.0, (2.5 - inside_touch) / 2.5)) if inside_touch < 2.5 else 0.0

    # 5. Ball-relative features
    bx, by = ball_pt if ball_pt is not None else (0.0, 0.0)
    dist_to_ball = math.hypot(target_x - bx, target_y - by)
    dist_ball_to_own_goal = math.hypot(own_goal_x - bx, -by)

    # Goal-side positioning: closer to own goal than the ball
    goalside_margin = dist_ball_to_own_goal - dist_to_own_goal
    goalside_norm = max(0.0, min(1.0, (goalside_margin + 10.0) / 20.0))

    # Support distance factor: optimal support is ~8m-12m from ball
    support_dist_score = max(0.0, min(1.0, 1.0 - abs(dist_to_ball - 10.0) / 10.0))

    # Pressure access: closing ball distance within 12m
    pressure_access_score = max(0.0, min(1.0, 1.0 - (dist_to_ball / 12.0)))

    # Central protection: staying within central corridor |y| <= 15m
    central_protection = max(0.0, min(1.0, 1.0 - (abs(target_y) / 25.0)))

    # 6. Context-specific combinations
    w_space = weights.get("space", 1.0)
    w_prog = weights.get("prog", 1.0)
    w_bound = weights.get("bound", 1.0)
    w_goalside = weights.get("goalside", 1.0)
    w_access = weights.get("access", 1.0)
    w_depth = weights.get("depth", 1.0)
    w_central = weights.get("central", 1.0)

    if context_type == "ATTACKING_SUPPORT":
        val = (
            0.35 * w_space * space_norm
            + 0.30 * w_prog * support_dist_score
            + 0.25 * w_prog * goal_prog_norm
            - 0.15 * w_bound * boundary_penalty
            + 0.15
        )
        comps = {
            "space_norm": round(space_norm, 4),
            "support_dist_score": round(support_dist_score, 4),
            "goal_prog_norm": round(goal_prog_norm, 4),
            "boundary_penalty": round(boundary_penalty, 4),
        }
    elif context_type == "ATTACKING_SPACE_OCCUPATION":
        val = (
            0.40 * w_space * space_norm
            + 0.35 * w_prog * goal_prog_norm
            - 0.15 * w_bound * boundary_penalty
            + 0.15
        )
        comps = {
            "space_norm": round(space_norm, 4),
            "goal_prog_norm": round(goal_prog_norm, 4),
            "boundary_penalty": round(boundary_penalty, 4),
        }
    elif context_type == "DEFENSIVE_COVER":
        val = (
            0.35 * w_goalside * goalside_norm
            + 0.30 * w_depth * defensive_depth_norm
            + 0.20 * w_space * space_norm
            - 0.15 * w_bound * boundary_penalty
            + 0.15
        )
        comps = {
            "goalside_norm": round(goalside_norm, 4),
            "defensive_depth_norm": round(defensive_depth_norm, 4),
            "space_norm": round(space_norm, 4),
            "boundary_penalty": round(boundary_penalty, 4),
        }
    elif context_type == "DEFENSIVE_COMPACTNESS":
        val = (
            0.35 * w_goalside * goalside_norm
            + 0.30 * w_central * central_protection
            + 0.20 * w_space * space_norm
            - 0.15 * w_bound * boundary_penalty
            + 0.15
        )
        comps = {
            "goalside_norm": round(goalside_norm, 4),
            "central_protection": round(central_protection, 4),
            "space_norm": round(space_norm, 4),
            "boundary_penalty": round(boundary_penalty, 4),
        }
    elif context_type == "PRESSURE_ACCESS":
        val = (
            0.45 * w_access * pressure_access_score
            + 0.25 * w_goalside * goalside_norm
            + 0.20 * w_space * space_norm
            - 0.15 * w_bound * boundary_penalty
            + 0.15
        )
        comps = {
            "pressure_access_score": round(pressure_access_score, 4),
            "goalside_norm": round(goalside_norm, 4),
            "space_norm": round(space_norm, 4),
            "boundary_penalty": round(boundary_penalty, 4),
        }
    else:  # LANE_OBSTRUCTION
        val = (
            0.40 * w_goalside * goalside_norm
            + 0.30 * w_access * pressure_access_score
            + 0.20 * w_space * space_norm
            - 0.15 * w_bound * boundary_penalty
            + 0.15
        )
        comps = {
            "goalside_norm": round(goalside_norm, 4),
            "pressure_access_score": round(pressure_access_score, 4),
            "space_norm": round(space_norm, 4),
            "boundary_penalty": round(boundary_penalty, 4),
        }

    clamped_val = round(max(0.0, min(1.0, val)), 4)
    return clamped_val, comps
