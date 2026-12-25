"""Off-Ball Tactical Positioning Preparation for Stage 10."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

from replay.decision.config import DecisionConfig
from replay.decision.schemas import (
    AnalysisQuality,
    PositioningMovementCandidate,
    PositioningOpportunity,
)

# A positioning candidate is a player. Referees, assistant referees, coaches,
# staff and the ball are tracked on the same pitch and can score well against a
# geometric model, but they have no tactical role to judge: the scenario's track
# 13 is a referee, and it produced a "MISTAKE" before this filter existed.
NON_PLAYER_CLASSES = {"referee", "ball", "official", "staff", "coach", "other"}
NON_PLAYER_ROLES = {"referee", "match_official", "assistant_referee", "official", "ball"}
NON_PLAYER_TEAMS = {"REFEREE", "REF", "OFFICIAL", "BALL", "OTHER"}


def is_player_entity(entity: Dict[str, Any]) -> bool:
    """True when the tracked entity is a player (or a goalkeeper), not an official."""
    if str(entity.get("team_label") or entity.get("team") or "").upper() in NON_PLAYER_TEAMS:
        return False
    if str(entity.get("class_name") or "").lower() in NON_PLAYER_CLASSES:
        return False
    if str(entity.get("role_hint") or "").lower() in NON_PLAYER_ROLES:
        return False
    return True


def evaluate_off_ball_positioning_frame(
    frame_id: int,
    timestamp_ms: int,
    gamestate_frame: Dict[str, Any],
    possession_state: Dict[str, Any],
    tactical_frame: Dict[str, Any],
    validated_ball_track: Dict[int, Dict[str, Any]],
    config: Optional[DecisionConfig] = None,
) -> List[PositioningOpportunity]:
    """Sample off-ball positioning opportunities for all visible players in a frame."""
    if config is None:
        config = DecisionConfig()

    entities = gamestate_frame.get("entities", [])
    ball_pt = validated_ball_track.get(frame_id, {})
    bx, by = ball_pt.get("x"), ball_pt.get("y")

    poss_team = possession_state.get("team_label")
    poss_player_tid = possession_state.get("player_track_id")

    attack_dir = tactical_frame.get("context", {}).get("attack_direction", "RIGHT")
    dir_mult = 1.0 if attack_dir == "RIGHT" else -1.0

    opp_goal_x = 52.5 if attack_dir == "RIGHT" else -52.5

    coverage_quality = (
        tactical_frame.get("global_features", {}).get("coverage_quality")
        or tactical_frame.get("coverage_quality", "HIGH")
    )
    uncertainty_list = tactical_frame.get("uncertainty", [])
    roster_implausible = "ROSTER_COUNT_IMPLAUSIBLE" in uncertainty_list
    ball_status = ball_pt.get("final_status") or ball_pt.get("status", "UNAVAILABLE")
    ball_reliable = ball_status in ("OBSERVED_VALIDATED", "PREDICTED")

    opportunities: List[PositioningOpportunity] = []

    # Filter out ball controller / active player and ineligible physical entities
    for ent in entities:
        tid = ent.get("track_id")
        team = ent.get("team_label") or ent.get("team")
        px = ent.get("pitch_x")
        py = ent.get("pitch_y")
        
        # Check tactical analysis eligibility (suppresses duplicate tracks and off-pitch detections)
        if not ent.get("tactical_analysis_eligible", True):
            continue
        # Only players are judged on positioning: referees and officials are on
        # the pitch but carry no tactical role.
        if not is_player_entity(ent):
            continue
        if tid is None or px is None or py is None or tid == poss_player_tid:
            continue

        px = float(px)
        py = float(py)

        # Physical pitch bounds check (canonical 105m x 68m, +/-52.5m, +/-34.0m with 0.05m tolerance)
        dx_out = max(0.0, config.pitch_x_min - px, px - config.pitch_x_max)
        dy_out = max(0.0, config.pitch_y_min - py, py - config.pitch_y_max)
        outside_dist = math.hypot(dx_out, dy_out)
        if outside_dist > 0.05:
            # Exclude off-pitch source positions per Section 8
            continue

        # Tactical phase: attacking if player's team has possession, defending otherwise
        is_attacking = (team == poss_team) if (team and poss_team) else True
        phase = "ATTACKING" if is_attacking else "DEFENDING"

        # Ball-relative geometry
        ball_dist = math.hypot(px - bx, py - by) if (bx is not None and by is not None) else None
        ball_rel = {
            "ball_distance_m": round(ball_dist, 2) if ball_dist is not None else None,
            "is_ahead_of_ball": ((px - bx) * dir_mult > 0) if (bx is not None and dir_mult is not None) else None,
        }

        # Find nearest teammates and opponents
        teammate_dists = []
        opponent_dists = []
        for other in entities:
            if not other.get("tactical_analysis_eligible", True):
                continue
            otid = other.get("track_id")
            ox = other.get("pitch_x")
            oy = other.get("pitch_y")
            oteam = other.get("team")
            if otid is not None and otid != tid and ox is not None and oy is not None:
                ox = float(ox)
                oy = float(oy)
                # Ensure other is on-pitch
                if max(0.0, config.pitch_x_min - ox, ox - config.pitch_x_max) <= 0.05 and max(0.0, config.pitch_y_min - oy, oy - config.pitch_y_max) <= 0.05:
                    d = math.hypot(px - ox, py - oy)
                    if oteam == team:
                        teammate_dists.append(d)
                    else:
                        opponent_dists.append(d)

        nearest_tm_dist = min(teammate_dists, default=10.0)
        nearest_op_dist = min(opponent_dists, default=10.0)

        inside_touchline_dist = min(config.pitch_y_max - py, py - config.pitch_y_min)

        curr_feats = {
            "nearest_teammate_dist_m": round(nearest_tm_dist, 2),
            "nearest_opponent_dist_m": round(nearest_op_dist, 2),
            "distance_to_opp_goal_m": round(math.hypot(opp_goal_x - px, -py), 2),
            "touchline_distance_m": round(max(0.0, inside_touchline_dist), 2),
            "inside_touchline_distance_m": round(max(0.0, inside_touchline_dist), 2),
            "outside_pitch_distance_m": 0.0,
        }

        # Generate candidate movement options: STAY + 8 directions at 2m and 4m
        movement_options: List[PositioningMovementCandidate] = []

        # STAY option
        movement_options.append(PositioningMovementCandidate(
            movement_id="move_stay",
            direction_deg=0.0,
            target_x=round(px, 2),
            target_y=round(py, 2),
            displacement_m=0.0,
            is_stay=True,
            decomposed_features={"space_gain_m": 0.0, "progress_m": 0.0},
            positioning_option_value=0.50,
        ))

        # Directional options (8 sectors)
        sectors = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
        for dist in config.positioning_displacements_m:
            for deg in sectors:
                rad = math.radians(deg)
                dx = dist * math.cos(rad) * dir_mult
                dy = dist * math.sin(rad)
                mx = px + dx
                my = py + dy

                # Boundary clipping to pitch bounds
                mx_clip = max(config.pitch_x_min, min(config.pitch_x_max, mx))
                my_clip = max(config.pitch_y_min, min(config.pitch_y_max, my))
                actual_disp = math.hypot(mx_clip - px, my_clip - py)

                fwd_prog = (mx_clip - px) * dir_mult
                # Space change proxy
                target_op_dist = min(
                    [math.hypot(ox - mx_clip, oy - my_clip) for other in entities if other.get("tactical_analysis_eligible", True) and (ox := other.get("pitch_x")) and (oy := other.get("pitch_y")) and other.get("team") != team],
                    default=10.0
                )
                space_gain = target_op_dist - nearest_op_dist

                # Preliminary heuristic positioning value (decomposed, uncertainty-aware)
                if is_attacking:
                    pos_val = round(0.50 + 0.03 * fwd_prog + 0.04 * space_gain, 4)
                else:
                    # Defending: compacting space towards goal and opponent
                    pos_val = round(0.50 - 0.02 * fwd_prog + 0.03 * (5.0 - target_op_dist), 4)

                movement_options.append(PositioningMovementCandidate(
                    movement_id=f"move_{deg:.0f}deg_{dist:.0f}m",
                    direction_deg=deg,
                    target_x=round(mx_clip, 2),
                    target_y=round(my_clip, 2),
                    displacement_m=round(actual_disp, 2),
                    is_stay=False,
                    decomposed_features={
                        "forward_progress_m": round(fwd_prog, 2),
                        "space_gain_m": round(space_gain, 2),
                        "clipped_to_pitch": (mx_clip != mx or my_clip != my),
                    },
                    positioning_option_value=pos_val,
                ))

        # Quality determination inheriting Stage 9 coverage & roster plausibility
        downgrade_reasons: List[str] = []
        if coverage_quality == "LOW":
            downgrade_reasons.append("STAGE9_LOW_COVERAGE")
        if roster_implausible:
            downgrade_reasons.append("ROSTER_COUNT_IMPLAUSIBLE")
        if not ball_reliable:
            downgrade_reasons.append("BALL_UNRELIABLE_FOR_RELATIVE_FEATURES")

        if coverage_quality == "LOW" or roster_implausible:
            qual = AnalysisQuality.LOW
        elif coverage_quality == "MEDIUM" or not ball_reliable:
            qual = AnalysisQuality.MEDIUM
            if coverage_quality == "MEDIUM" and "STAGE9_MEDIUM_COVERAGE" not in downgrade_reasons:
                downgrade_reasons.append("STAGE9_MEDIUM_COVERAGE")
        else:
            qual = AnalysisQuality.HIGH

        opp = PositioningOpportunity(
            opportunity_id=f"pos_f{frame_id:04d}_t{tid:03d}",
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            track_id=tid,
            team=team,
            x=round(px, 2),
            y=round(py, 2),
            pitch_position_valid=True,
            inside_touchline_distance_m=round(max(0.0, inside_touchline_dist), 2),
            outside_pitch_distance_m=0.0,
            ball_relative_position=ball_rel,
            possession_context={"possession_team": poss_team, "tactical_phase": phase},
            attack_direction=attack_dir,
            role_context="UNKNOWN",
            tactical_phase=phase,
            current_position_features=curr_feats,
            candidate_movement_options=movement_options,
            coverage_quality=coverage_quality,
            positioning_analysis_quality=qual,
            uncertainty_reasons=downgrade_reasons,
        )
        opportunities.append(opp)

    return opportunities
