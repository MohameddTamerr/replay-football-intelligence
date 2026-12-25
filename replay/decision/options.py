"""Candidate Option Generation and Decomposed Ex-Ante Value Evaluation."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

from replay.decision.config import DecisionConfig
from replay.decision.schemas import (
    CandidateOption,
    OptionFamily,
    ReceiverCensusEntry,
)


def compute_point_to_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    """Perpendicular distance from point (px, py) to line segment (x1, y1)-(x2, y2)."""
    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-9:
        return math.hypot(px - x1, py - y1)
    # Projection parameter t clamped to [0, 1]
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len_sq))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def generate_options_and_census(
    decision_frame: int,
    actor_track_id: int,
    actor_team: Optional[str],
    gamestate_frame: Dict[str, Any],
    tactical_frame: Dict[str, Any],
    attack_direction: Optional[str],
    config: Optional[DecisionConfig] = None,
) -> Tuple[List[CandidateOption], List[ReceiverCensusEntry]]:
    """Generate all eligible candidate options (PASS, CARRY, HOLD, SHOT) with receiver census."""
    if config is None:
        config = DecisionConfig()

    entities = gamestate_frame.get("entities", [])
    actor_ent = [e for e in entities if e.get("track_id") == actor_track_id]
    if not actor_ent or actor_ent[0].get("pitch_x") is None:
        return [], []

    ax = float(actor_ent[0]["pitch_x"])
    ay = float(actor_ent[0]["pitch_y"])

    # Opponent goal coordinate (canonical 105m pitch)
    # If attacking right (+X), goal is at (+52.5, 0.0); if attacking left (-X), goal is at (-52.5, 0.0)
    opp_goal_x = 52.5 if attack_direction == "RIGHT" else -52.5
    opp_goal_y = 0.0
    dir_mult = 1.0 if attack_direction == "RIGHT" else (-1.0 if attack_direction == "LEFT" else 1.0)

    teammates = []
    opponents = []
    seen_track_ids = set()

    # Partition players into teammates and opponents
    for e in entities:
        tid = e.get("track_id")
        if tid is None or tid in seen_track_ids:
            continue
        seen_track_ids.add(tid)
        px = e.get("pitch_x")
        py = e.get("pitch_y")
        team = e.get("team_label") or e.get("team")
        if px is not None and py is not None:
            pos = (float(px), float(py))
            if team == actor_team:
                teammates.append((tid, pos, e))
            else:
                opponents.append((tid, pos, e))

    # Stage 9 physical tactical entity set
    physical_tids = set()
    if tactical_frame and "per_player_features" in tactical_frame:
        physical_tids = set(
            int(k) for k, v in tactical_frame["per_player_features"].items()
            if v.get("team_label") == actor_team or v.get("team") == actor_team
        )

    # Pre-detect any simultaneous spatial duplicates (< 0.8m) among teammates when physical_tids not provided
    spatial_duplicates: Dict[int, int] = {}
    if not physical_tids:
        for i, (tid1, (x1, y1), e1) in enumerate(teammates):
            if tid1 == actor_track_id:
                continue
            for tid2, (x2, y2), e2 in teammates[:i]:
                if tid2 == actor_track_id or tid2 in spatial_duplicates:
                    continue
                if math.hypot(x1 - x2, y1 - y2) <= 0.8:
                    spatial_duplicates[tid1] = tid2
                    break

    census_entries: List[ReceiverCensusEntry] = []
    pass_options: List[CandidateOption] = []

    # -------------------------------------------------------------
    # 1. PASS OPTIONS & RECEIVER CENSUS
    # -------------------------------------------------------------
    for tid, (tx, ty), ent in teammates:
        is_actor = (tid == actor_track_id)
        pos_valid = (config.pitch_x_min <= tx <= config.pitch_x_max and config.pitch_y_min <= ty <= config.pitch_y_max)
        is_tac_elig = ent.get("tactical_analysis_eligible", True)

        if physical_tids:
            is_phys = (tid in physical_tids)
        else:
            is_phys = ent.get("physical_entity_valid", True) and is_tac_elig and (tid not in spatial_duplicates)

        dup_of = None
        is_dup = False
        rejection_reason = None

        if is_actor:
            rejection_reason = "ACTOR_SELF"
        elif not pos_valid:
            rejection_reason = "OFF_PITCH_POSITION"
        elif tid in spatial_duplicates:
            is_dup = True
            dup_of = spatial_duplicates[tid]
            rejection_reason = f"DUPLICATE_TRACK_OF_T{dup_of}"
        elif not is_phys or not is_tac_elig:
            is_dup = True
            cand_phys = physical_tids if physical_tids else [t[0] for t in teammates if t[0] != tid and t[2].get("tactical_analysis_eligible", True)]
            min_d = float("inf")
            best_phys = None
            for p_tid in cand_phys:
                if p_tid == tid:
                    continue
                p_ent = next((e for _, (x, y), e in teammates if e["track_id"] == p_tid), None)
                if p_ent and p_ent.get("pitch_x") is not None:
                    d = math.hypot(tx - float(p_ent["pitch_x"]), ty - float(p_ent["pitch_y"]))
                    if d < min_d:
                        min_d = d
                        best_phys = p_tid
            dup_of = best_phys
            rejection_reason = f"DUPLICATE_TRACK_OF_T{best_phys}" if min_d < 2.5 else "INELIGIBLE_TACTICAL_ENTITY"
        else:
            pass_dist = math.hypot(tx - ax, ty - ay)
            if pass_dist < 1.5:
                rejection_reason = "IMPLAUSIBLE_PROXIMITY_OVERLAP"

        receiver_eligible = (not is_actor) and pos_valid and is_phys and is_tac_elig and (rejection_reason is None)

        is_blocked = False
        min_interceptor_dist = float("inf")
        if receiver_eligible:
            pass_dist = math.hypot(tx - ax, ty - ay)
            for op_tid, (ox, oy), _ in opponents:
                d_to_lane = compute_point_to_segment_distance(ox, oy, ax, ay, tx, ty)
                if d_to_lane < min_interceptor_dist:
                    min_interceptor_dist = d_to_lane
                if d_to_lane <= config.corridor_half_width_m:
                    is_blocked = True

            opps_near_receiver = sum(1 for _, (ox, oy), _ in opponents if math.hypot(ox - tx, oy - ty) <= 3.0)
            fwd_prog = (tx - ax) * dir_mult
            dist_curr_to_goal = math.hypot(opp_goal_x - ax, opp_goal_y - ay)
            dist_target_to_goal = math.hypot(opp_goal_x - tx, opp_goal_y - ty)
            goal_prog = dist_curr_to_goal - dist_target_to_goal
            pass_angle = math.degrees(math.atan2(ty - ay, (tx - ax) * dir_mult))

            pass_opt = CandidateOption(
                option_id=f"opt_pass_t{tid}",
                option_family=OptionFamily.PASS,
                target_track_id=tid,
                target_x=round(tx, 2),
                target_y=round(ty, 2),
                distance_m=round(pass_dist, 2),
                line_blocked=is_blocked,
                nearest_interceptor_dist_m=round(min_interceptor_dist, 2) if min_interceptor_dist < float("inf") else 10.0,
                features={
                    "forward_progress_m": round(fwd_prog, 2),
                    "goal_progress_m": round(goal_prog, 2),
                    "pass_angle_deg": round(pass_angle, 1),
                    "opponents_near_receiver": opps_near_receiver,
                },
            )
            pass_options.append(pass_opt)

        census_entries.append(ReceiverCensusEntry(
            track_id=tid,
            team=actor_team,
            same_team=True,
            raw_entity=True,
            physical_entity_id=tid if is_phys else dup_of,
            duplicate_of_track_id=dup_of,
            duplicate_suppressed=is_dup,
            actor_self=is_actor,
            pitch_position_valid=pos_valid,
            tactical_analysis_eligible=is_tac_elig,
            receiver_eligible=receiver_eligible,
            rejection_reason=rejection_reason,
            canonical_pass_option_generated=receiver_eligible,
            line_blocked=is_blocked if receiver_eligible else False,
            visualized=receiver_eligible,
            tactical_eligible=receiver_eligible,
            receiver_candidate=receiver_eligible,
            lane_generated=receiver_eligible,
            physical_entity_valid=not is_dup,
        ))

    # -------------------------------------------------------------
    # 2. CARRY OPTIONS (8 Directional Sectors)
    # -------------------------------------------------------------
    carry_options: List[CandidateOption] = []
    # Sectors: 0=forward, 45=forward-right, 90=right, etc.
    sector_angles_deg = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    carry_radius = config.carry_horizon_distance_m

    for s_idx, deg in enumerate(sector_angles_deg):
        rad = math.radians(deg)
        # In attacking coordinates: 0 deg points along attack direction
        dx = carry_radius * math.cos(rad) * dir_mult
        dy = carry_radius * math.sin(rad)
        cx = ax + dx
        cy = ay + dy

        # Clip carry endpoint to pitch bounds
        cx_clipped = max(config.pitch_x_min, min(config.pitch_x_max, cx))
        cy_clipped = max(config.pitch_y_min, min(config.pitch_y_max, cy))
        actual_dist = math.hypot(cx_clipped - ax, cy_clipped - ay)

        # Free distance before nearest opponent along carry ray
        min_op_dist = float("inf")
        for _, (ox, oy), _ in opponents:
            d_ray = compute_point_to_segment_distance(ox, oy, ax, ay, cx_clipped, cy_clipped)
            if d_ray < min_op_dist:
                min_op_dist = d_ray

        fwd_prog = (cx_clipped - ax) * dir_mult
        dist_curr_to_goal = math.hypot(opp_goal_x - ax, opp_goal_y - ay)
        dist_dest_to_goal = math.hypot(opp_goal_x - cx_clipped, opp_goal_y - cy_clipped)
        goal_prog = dist_curr_to_goal - dist_dest_to_goal

        carry_opt = CandidateOption(
            option_id=f"opt_carry_sector_{s_idx}",
            option_family=OptionFamily.CARRY,
            direction_deg=deg,
            target_x=round(cx_clipped, 2),
            target_y=round(cy_clipped, 2),
            distance_m=round(actual_dist, 2),
            nearest_interceptor_dist_m=round(min_op_dist, 2) if min_op_dist < float("inf") else 10.0,
            features={
                "forward_progress_m": round(fwd_prog, 2),
                "goal_progress_m": round(goal_prog, 2),
                "free_distance_m": round(min(actual_dist, min_op_dist * 2.5), 2),
            },
        )
        carry_options.append(carry_opt)

    # -------------------------------------------------------------
    # 3. HOLD / RETAIN OPTION
    # -------------------------------------------------------------
    hold_opt = CandidateOption(
        option_id="opt_hold",
        option_family=OptionFamily.HOLD,
        target_x=round(ax, 2),
        target_y=round(ay, 2),
        distance_m=0.0,
        features={
            "forward_progress_m": 0.0,
            "goal_progress_m": 0.0,
            "retains_possession": True,
        },
    )

    # -------------------------------------------------------------
    # 4. SHOT OPTION (If Plausible)
    # -------------------------------------------------------------
    all_options: List[CandidateOption] = pass_options + carry_options + [hold_opt]
    dist_to_goal = math.hypot(opp_goal_x - ax, opp_goal_y - ay)
    if dist_to_goal <= config.shot_max_distance_m:
        # Check angle to goal
        goal_top_y = 3.66
        goal_bot_y = -3.66
        shot_opt = CandidateOption(
            option_id="opt_shot",
            option_family=OptionFamily.SHOT,
            target_x=opp_goal_x,
            target_y=0.0,
            distance_m=round(dist_to_goal, 2),
            features={
                "forward_progress_m": round(dist_to_goal, 2),
                "goal_progress_m": round(dist_to_goal, 2),
                "distance_to_goal_m": round(dist_to_goal, 2),
            },
        )
        all_options.append(shot_opt)

    # Compute decomposed ex-ante values for all options
    score_and_rank_options(all_options, ax, ay, opponents, config)

    return all_options, census_entries


def score_and_rank_options(
    options: List[CandidateOption],
    actor_x: float,
    actor_y: float,
    opponents: List[Tuple[int, Tuple[float, float], Any]],
    config: DecisionConfig,
) -> None:
    """Compute decomposed ex-ante value components and assign rankings."""
    # Compute immediate pressure on actor
    nearest_op_to_actor = min(
        [math.hypot(ox - actor_x, oy - actor_y) for _, (ox, oy), _ in opponents],
        default=10.0
    )

    for opt in options:
        feats = opt.features
        fwd_prog = feats.get("forward_progress_m", 0.0)
        goal_prog = feats.get("goal_progress_m", 0.0)

        # 1. Progression Value (normalized, capped)
        prog_val = round(max(-0.2, min(0.35, fwd_prog / 35.0)) * config.weight_progression, 4)

        # 2. Goal Access Value
        goal_val = round(max(-0.1, min(0.30, goal_prog / 25.0)) * config.weight_goal_access, 4)

        # 3. Space Gain Value
        dest_x = opt.target_x or actor_x
        dest_y = opt.target_y or actor_y
        nearest_op_to_dest = min(
            [math.hypot(ox - dest_x, oy - dest_y) for _, (ox, oy), _ in opponents],
            default=10.0
        )
        space_val = round(min(0.20, nearest_op_to_dest / 15.0) * config.weight_space_gain, 4)

        # 4. Pressure Relief Value
        pressure_relief = nearest_op_to_dest - nearest_op_to_actor
        relief_val = round(max(-0.1, min(0.20, pressure_relief / 10.0)) * config.weight_pressure_relief, 4)

        # 5. Lane Safety Value
        interceptor_dist = opt.nearest_interceptor_dist_m or 5.0
        is_blocked = opt.line_blocked or False
        if opt.option_family == OptionFamily.PASS:
            if is_blocked:
                safety_val = 0.02
            else:
                safety_val = round(min(0.25, interceptor_dist / 6.0) * config.weight_lane_safety, 4)
        elif opt.option_family == OptionFamily.CARRY:
            safety_val = round(min(0.20, interceptor_dist / 5.0) * config.weight_lane_safety, 4)
        elif opt.option_family == OptionFamily.HOLD:
            safety_val = round(min(0.15, nearest_op_to_actor / 5.0) * config.weight_lane_safety, 4)
        else:
            safety_val = 0.10

        # 6. Receiver Support Value
        if opt.option_family == OptionFamily.PASS:
            support_val = round(config.weight_receiver_support * 0.8, 4)
        elif opt.option_family == OptionFamily.HOLD:
            support_val = round(config.weight_receiver_support * 0.5, 4)
        else:
            support_val = 0.0

        # 7. Ball Retention Base
        retention_val = 0.10 if opt.option_family in (OptionFamily.PASS, OptionFamily.HOLD) else 0.05

        # Penalties
        # Turnover risk penalty
        if is_blocked:
            turnover_pen = -round(config.penalty_turnover_risk * 0.90, 4)
        elif interceptor_dist < 1.5:
            turnover_pen = -round(config.penalty_turnover_risk * 0.60, 4)
        else:
            turnover_pen = -round(config.penalty_turnover_risk * 0.15, 4)

        # Boundary penalty (near touchline)
        touchline_dist = min(abs(config.pitch_y_max - dest_y), abs(dest_y - config.pitch_y_min))
        if touchline_dist < 2.0:
            bound_pen = -round(config.penalty_boundary * 0.75, 4)
        else:
            bound_pen = 0.0

        cov_pen = opt.coverage_penalty if opt.coverage_penalty != 0.0 else 0.0
        unc_pen = opt.uncertainty_penalty if opt.uncertainty_penalty != 0.0 else 0.0

        total_score = round(
            prog_val + goal_val + space_val + relief_val + safety_val + support_val + retention_val
            + turnover_pen + bound_pen + cov_pen + unc_pen,
            4
        )

        opt.progression_value = prog_val
        opt.goal_access_value = goal_val
        opt.space_gain_value = space_val
        opt.pressure_relief_value = relief_val
        opt.lane_safety_value = safety_val
        opt.receiver_support_value = support_val
        opt.ball_retention_value = retention_val
        opt.turnover_risk_penalty = turnover_pen
        opt.boundary_penalty = bound_pen
        opt.coverage_penalty = cov_pen
        opt.uncertainty_penalty = unc_pen
        opt.option_value_score = total_score

    # Rank options by option_value_score descending
    sorted_opts = sorted(options, key=lambda o: o.option_value_score, reverse=True)
    for rank_idx, opt in enumerate(sorted_opts, 1):
        opt.option_rank = rank_idx
