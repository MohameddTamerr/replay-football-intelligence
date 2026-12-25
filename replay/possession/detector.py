"""Canonical possession state inference, multi-signal control scoring, and segment extraction."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

from replay.schemas.possession import (
    BallTrajectoryPoint,
    DistanceZone,
    PossessionEvidence,
    PossessionSegment,
    PossessionState,
    PossessionStateType,
    TrajectoryQuality,
    TransitionType,
    UncertaintyReason,
)
from replay.possession.config import PossessionConfig


def get_distance_zone(dist_m: float, config: PossessionConfig) -> DistanceZone:
    """Classify metric distance into auditable categorical band."""
    if dist_m <= config.very_close_dist_m:
        return DistanceZone.VERY_CLOSE
    elif dist_m <= config.close_dist_m:
        return DistanceZone.CLOSE
    elif dist_m <= config.near_dist_m:
        return DistanceZone.NEAR
    return DistanceZone.FAR


def evaluate_candidate_control_score(
    player_pos: Tuple[float, float],
    prev_player_pos: Optional[Tuple[float, float]],
    ball_pos: Tuple[float, float],
    prev_ball_pos: Optional[Tuple[float, float]],
    ball_speed: Optional[float],
    is_ball_observed: bool,
    consecutive_pred_ball: int,
    is_prev_controller: bool,
    dt_s: float,
    config: PossessionConfig,
    player_has_gap: bool = False,
    player_gap_reason: Optional[str] = None,
    ball_has_discontinuity: bool = False,
    ball_discontinuity_reason: Optional[str] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Compute interpretable, decomposable control score for a single candidate player."""
    px, py = player_pos
    bx, by = ball_pos
    dist_m = math.hypot(px - bx, py - by)

    if dist_m > config.max_candidate_dist_m:
        return 0.0, {
            "distance_m": round(dist_m, 2),
            "rejected_reason": "BEYOND_MAX_DIST",
            "relative_motion_valid": False,
            "relative_motion_invalid_reason": "BEYOND_MAX_DIST",
        }

    # 1. Distance score component (0.0 to 1.0)
    # Closer is exponentially higher
    if dist_m <= config.very_close_dist_m:
        dist_score = 1.0 - 0.2 * (dist_m / config.very_close_dist_m)
    elif dist_m <= config.close_dist_m:
        dist_score = 0.8 - 0.4 * ((dist_m - config.very_close_dist_m) / (config.close_dist_m - config.very_close_dist_m))
    elif dist_m <= config.near_dist_m:
        dist_score = 0.4 - 0.3 * ((dist_m - config.close_dist_m) / (config.near_dist_m - config.close_dist_m))
    else:
        dist_score = 0.1 * (1.0 - (dist_m - config.near_dist_m) / (config.max_candidate_dist_m - config.near_dist_m))

    # 2. Relative motion & coherence component with physical validity gating
    rel_speed: Optional[float] = None
    approach_trend = "UNAVAILABLE"
    motion_factor = 1.0
    relative_motion_valid = True
    relative_motion_invalid_reason: Optional[str] = None

    if prev_player_pos is None or prev_ball_pos is None:
        relative_motion_valid = False
        relative_motion_invalid_reason = "INSUFFICIENT_HISTORY"
    elif player_has_gap:
        relative_motion_valid = False
        relative_motion_invalid_reason = player_gap_reason or "TRACK_GAP"
    elif ball_has_discontinuity:
        relative_motion_valid = False
        relative_motion_invalid_reason = ball_discontinuity_reason or "PROJECTION_DISCONTINUITY"
    elif dt_s <= 0:
        relative_motion_valid = False
        relative_motion_invalid_reason = "INVALID_DT"
    else:
        prev_px, prev_py = prev_player_pos
        prev_bx, prev_by = prev_ball_pos
        prev_dist = math.hypot(prev_px - prev_bx, prev_py - prev_by)

        p_vx = (px - prev_px) / dt_s
        p_vy = (py - prev_py) / dt_s
        p_speed = math.hypot(p_vx, p_vy)

        b_vx = (bx - prev_bx) / dt_s
        b_vy = (by - prev_by) / dt_s
        b_speed = math.hypot(b_vx, b_vy)

        if p_speed > 14.0:  # Stage 6 approved max physical player sprint speed
            relative_motion_valid = False
            relative_motion_invalid_reason = "IMPLAUSIBLE_PLAYER_SPEED"
        elif b_speed > config.max_implausible_speed_mps:  # 45.0 m/s
            relative_motion_valid = False
            relative_motion_invalid_reason = "PROJECTION_DISCONTINUITY"
        else:
            rel_vx = b_vx - p_vx
            rel_vy = b_vy - p_vy
            rel_speed = math.hypot(rel_vx, rel_vy)

            dist_diff = dist_m - prev_dist
            if dist_diff < -0.15:
                approach_trend = "APPROACHING"
            elif dist_diff > 0.15:
                approach_trend = "SEPARATING"
            else:
                approach_trend = "COHERENT"

            # Fast separation penalty vs coherence bonus
            if approach_trend == "SEPARATING" and rel_speed > config.loose_ball_separation_speed_mps:
                motion_factor = max(0.1, 1.0 - (rel_speed - config.loose_ball_separation_speed_mps) / 10.0)
            elif approach_trend == "COHERENT":
                motion_factor = 1.15
            elif approach_trend == "APPROACHING":
                motion_factor = 0.95

    # Enforce invalid motion policy: invalid relative motion must not increase possession confidence
    if not relative_motion_valid:
        motion_factor = 1.0
        rel_speed = None
        approach_trend = "UNAVAILABLE"

    # 3. Ball observation quality factor
    if is_ball_observed:
        ball_obs_factor = 1.0
    else:
        # Degrade gracefully with predicted streak
        ball_obs_factor = max(0.4, 0.75 - 0.1 * consecutive_pred_ball)

    # 4. Temporal persistence bonus
    persistence_bonus = 0.10 if is_prev_controller else 0.0

    # Composite score
    raw_score = (dist_score * 0.70 + (motion_factor - 1.0) * 0.15) * ball_obs_factor + persistence_bonus
    final_score = max(0.0, min(1.0, raw_score))

    details = {
        "distance_m": round(dist_m, 3),
        "distance_score": round(dist_score, 3),
        "rel_speed_mps": round(rel_speed, 3) if rel_speed is not None else None,
        "approach_trend": approach_trend,
        "relative_motion_valid": relative_motion_valid,
        "relative_motion_invalid_reason": relative_motion_invalid_reason,
        "motion_factor": round(motion_factor, 3),
        "ball_obs_factor": round(ball_obs_factor, 3),
        "persistence_bonus": persistence_bonus,
        "final_score": round(final_score, 3),
    }
    return final_score, details


def infer_possession_states(
    gamestate_frames: List[Dict[str, Any]],
    trajectory_points: List[BallTrajectoryPoint],
    operational_actions: List[Dict[str, Any]],
    config: Optional[PossessionConfig] = None,
) -> List[PossessionState]:
    """Infer frame-level possession state across the entire match clip."""
    if config is None:
        config = PossessionConfig()

    # Index operational actions by frame
    actions_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for act in operational_actions:
        f_id = act["frame_id"]
        actions_by_frame.setdefault(f_id, []).append(act)

    possession_states: List[PossessionState] = []
    
    # Track historical player positions for relative velocity: track_id -> (last_seen_frame_id, px, py)
    prev_player_positions: Dict[int, Tuple[int, float, float]] = {}
    player_consecutive_observed: Dict[int, int] = {}
    prev_controller_track_id: Optional[int] = None
    prev_controlling_team: Optional[str] = None
    prev_ball_pos: Optional[Tuple[float, float]] = None
    prev_ball_frame: Optional[int] = None

    # Temporal persistence smoothing buffer (short sliding history of provisional states)
    recent_provisional_states: List[PossessionState] = []

    for i, frame_data in enumerate(gamestate_frames):
        frame_id = frame_data["frame_id"]
        timestamp_ms = frame_data["timestamp_ms"]
        traj_pt = trajectory_points[i]

        uncertainty_reasons: List[str] = []
        metadata: Dict[str, Any] = {}

        # 1. Check ball availability
        if traj_pt.x_filtered is None or traj_pt.y_filtered is None or traj_pt.trajectory_quality == TrajectoryQuality.UNAVAILABLE:
            uncertainty_reasons.append(UncertaintyReason.BALL_PROJECTION_LOW_QUALITY.value)
            state = PossessionState(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                state_type=PossessionStateType.UNKNOWN,
                team_label=None,
                player_track_id=None,
                ball_observed=traj_pt.is_observed,
                ball_predicted=traj_pt.is_predicted,
                ball_pitch_x=None,
                ball_pitch_y=None,
                nearest_player_track_id=None,
                nearest_player_distance_m=None,
                control_score=0.0,
                evidence=PossessionEvidence(
                    ball_state_quality="UNAVAILABLE",
                    relative_motion_valid=False,
                    relative_motion_invalid_reason="PROJECTION_LOW_QUALITY",
                ),
                uncertainty_reasons=uncertainty_reasons,
                metadata={"reason": "NO_VALID_BALL_PROJECTION"},
            )
            possession_states.append(state)
            prev_controller_track_id = None
            prev_controlling_team = None
            prev_ball_pos = None
            prev_ball_frame = None
            continue

        bx = traj_pt.x_filtered
        by = traj_pt.y_filtered
        ball_speed = traj_pt.speed_mps

        if traj_pt.is_predicted:
            uncertainty_reasons.append(UncertaintyReason.BALL_PREDICTED.value)
            if traj_pt.metadata.get("consecutive_predicted", 0) > config.max_prediction_gap_bridge:
                uncertainty_reasons.append(UncertaintyReason.LONG_PREDICTION_RUN.value)

        # 2. Check OUT_OF_PLAY
        if abs(bx) > (config.pitch_half_length_m + config.pitch_boundary_margin_m) or \
           abs(by) > (config.pitch_half_width_m + config.pitch_boundary_margin_m):
            uncertainty_reasons.append(UncertaintyReason.OFF_PITCH.value)
            state = PossessionState(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                state_type=PossessionStateType.OUT_OF_PLAY,
                team_label=None,
                player_track_id=None,
                ball_observed=traj_pt.is_observed,
                ball_predicted=traj_pt.is_predicted,
                ball_pitch_x=bx,
                ball_pitch_y=by,
                control_score=0.0,
                evidence=PossessionEvidence(
                    ball_speed_mps=ball_speed,
                    ball_state_quality="PREDICTED" if traj_pt.is_predicted else "OBSERVED",
                    relative_motion_valid=False,
                    relative_motion_invalid_reason="OFF_PITCH",
                ),
                uncertainty_reasons=uncertainty_reasons,
                metadata={"out_of_play": True},
            )
            possession_states.append(state)
            prev_controller_track_id = None
            prev_controlling_team = None
            prev_ball_pos = (bx, by)
            prev_ball_frame = frame_id
            continue

        # 3. Check Action Support around this frame (+- 400ms)
        supporting_action = None
        action_in_flight_hint = False
        action_drive_hint = False
        action_team_hint = None

        dt_window_frames = int(config.action_support_window_ms / 40)
        start_f = max(0, frame_id - dt_window_frames)
        end_f = frame_id + dt_window_frames

        for check_f in range(start_f, end_f + 1):
            if check_f in actions_by_frame:
                for act in actions_by_frame[check_f]:
                    # Default high-trust action support requires ACCEPT
                    if act.get("operational_status") == "ACCEPT":
                        supporting_action = act
                        act_cls = act.get("action_class")
                        if act_cls in ("HIGH_PASS", "CROSS", "HEADER", "SHOT"):
                            action_in_flight_hint = True
                        elif act_cls == "DRIVE":
                            action_drive_hint = True
                            action_team_hint = act.get("team_label")
                        elif act_cls == "PASS":
                            action_team_hint = act.get("team_label")
                        break
            if supporting_action:
                break

        # Check ball discontinuity / filter reset
        ball_has_disc = False
        ball_disc_reason = None
        if "FILTER_RESET" in (traj_pt.flags or []) or traj_pt.metadata.get("filter_reset", False) or ball_speed is None:
            ball_has_disc = True
            ball_disc_reason = "PROJECTION_DISCONTINUITY"
        elif prev_ball_pos is None or prev_ball_frame != (frame_id - 1):
            ball_has_disc = True
            ball_disc_reason = "INSUFFICIENT_HISTORY"

        # 4. Filter tactical candidates: MUST default to tactical_analysis_eligible == True
        dt_s = 0.040
        candidates: List[Dict[str, Any]] = []
        nearest_track_id = None
        min_dist = float("inf")

        for ent in frame_data.get("entities", []):
            if not ent.get("tactical_analysis_eligible", False):
                continue
            if ent.get("class_name") not in ("player", "goalkeeper"):
                continue

            px = ent.get("pitch_x")
            py = ent.get("pitch_y")
            if px is None or py is None:
                continue

            t_id = ent["track_id"]
            dist_m = math.hypot(px - bx, py - by)
            if dist_m < min_dist:
                min_dist = dist_m
                nearest_track_id = t_id

            p_hist = prev_player_positions.get(t_id)
            if p_hist is not None and p_hist[0] == (frame_id - 1):
                consec = player_consecutive_observed.get(t_id, 0) + 1
            else:
                consec = 1
            player_consecutive_observed[t_id] = consec

            if dist_m <= config.max_candidate_dist_m:
                player_has_gap = False
                player_gap_reason = None
                if p_hist is None:
                    player_has_gap = True
                    player_gap_reason = "INSUFFICIENT_HISTORY"
                    prev_pos = None
                elif p_hist[0] != (frame_id - 1):
                    player_has_gap = True
                    player_gap_reason = "TRACK_GAP"
                    prev_pos = (p_hist[1], p_hist[2])
                else:
                    prev_pos = (p_hist[1], p_hist[2])

                score, details = evaluate_candidate_control_score(
                    player_pos=(px, py),
                    prev_player_pos=prev_pos,
                    ball_pos=(bx, by),
                    prev_ball_pos=prev_ball_pos,
                    ball_speed=ball_speed,
                    is_ball_observed=traj_pt.is_observed,
                    consecutive_pred_ball=traj_pt.metadata.get("consecutive_predicted", 0),
                    is_prev_controller=(t_id == prev_controller_track_id),
                    dt_s=dt_s,
                    config=config,
                    player_has_gap=player_has_gap,
                    player_gap_reason=player_gap_reason,
                    ball_has_discontinuity=ball_has_disc,
                    ball_discontinuity_reason=ball_disc_reason,
                )
                candidates.append({
                    "entity": ent,
                    "track_id": t_id,
                    "team_label": ent.get("team_label"),
                    "distance_m": dist_m,
                    "score": score,
                    "details": details,
                    "consecutive_observed": consec,
                    "player_has_gap": player_has_gap,
                    "player_gap_reason": player_gap_reason,
                })

            # Update tracked player position with frame_id
            prev_player_positions[t_id] = (frame_id, px, py)

        # Sort candidates by control score descending
        candidates.sort(key=lambda c: c["score"], reverse=True)

        # 5. Semantic Possession Inference
        in_flight_inferred = False
        evidence = PossessionEvidence(
            ball_speed_mps=ball_speed,
            ball_state_quality="PREDICTED" if traj_pt.is_predicted else "OBSERVED",
            action_support=supporting_action.get("event_id") if supporting_action else None,
        )
        top_score = candidates[0]["score"] if candidates else 0.0

        # Case A: Check IN_FLIGHT
        if action_in_flight_hint or (ball_speed is not None and ball_speed > 12.0 and min_dist > 2.5):
            in_flight_inferred = True
            state_type = PossessionStateType.IN_FLIGHT
            team_label = None
            player_track_id = None
            conf = 0.75
            evidence.approach_trend = "IN_FLIGHT"
            evidence.relative_motion_valid = False
            evidence.relative_motion_invalid_reason = "IN_FLIGHT"

        # Case B: No nearby players
        elif not candidates or top_score < 0.25:
            state_type = PossessionStateType.LOOSE_BALL
            team_label = None
            player_track_id = None
            conf = 0.80
            uncertainty_reasons.append(UncertaintyReason.NO_NEARBY_PLAYER.value)
            evidence.distance_zone = DistanceZone.FAR
            evidence.distance_m = round(min_dist, 3) if min_dist != float("inf") else None
            evidence.relative_motion_valid = False
            evidence.relative_motion_invalid_reason = "NO_NEARBY_PLAYER"

        # Case C: Candidates exist
        else:
            top_cand = candidates[0]
            top_team = top_cand["team_label"]
            evidence.distance_m = top_cand["distance_m"]
            evidence.distance_zone = get_distance_zone(top_cand["distance_m"], config)
            evidence.relative_speed_mps = top_cand["details"].get("rel_speed_mps")
            evidence.approach_trend = top_cand["details"].get("approach_trend")
            evidence.relative_motion_valid = top_cand["details"].get("relative_motion_valid", True)
            evidence.relative_motion_invalid_reason = top_cand["details"].get("relative_motion_invalid_reason")
            evidence.candidate_control_score = round(top_score, 3)
            evidence.details = top_cand["details"]

            second_cand = candidates[1] if len(candidates) > 1 else None
            second_score = second_cand["score"] if second_cand else 0.0
            evidence.second_candidate_control_score = round(second_score, 3)
            lead_margin = top_score - second_score
            evidence.lead_margin = round(lead_margin, 3)

            # Check if contested between opposing teams
            if second_cand and (top_score - second_score) < config.team_conflict_margin and \
               top_cand["team_label"] != second_cand["team_label"] and \
               top_cand["team_label"] in ("TEAM_A", "TEAM_B") and \
               second_cand["team_label"] in ("TEAM_A", "TEAM_B"):
                state_type = PossessionStateType.LOOSE_BALL
                team_label = None
                player_track_id = None
                conf = 0.50
                uncertainty_reasons.append(UncertaintyReason.MULTIPLE_CLOSE_PLAYERS.value)
                uncertainty_reasons.append(UncertaintyReason.TEAM_CONFLICT.value)

            # Player-level control
            elif top_score >= config.player_control_threshold and lead_margin >= config.player_lead_margin:
                req_consec = getattr(config, "player_identity_confirmation_frames", 3)
                top_consec = top_cand.get("consecutive_observed", 1)
                rel_motion_ok = top_cand["details"].get("relative_motion_valid", True)
                rel_invalid_reason = top_cand["details"].get("relative_motion_invalid_reason")
                motion_discontinuity = (
                    not rel_motion_ok and rel_invalid_reason in (
                        "TRACK_GAP", "PROJECTION_DISCONTINUITY", "IMPLAUSIBLE_PLAYER_SPEED"
                    )
                )

                # If ball predicted streak is long, degrade player certainty
                if traj_pt.is_predicted and traj_pt.metadata.get("consecutive_predicted", 0) > config.max_prediction_gap_bridge:
                    state_type = PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
                    team_label = top_team if top_team in ("TEAM_A", "TEAM_B") else None
                    player_track_id = None
                    conf = 0.55
                    uncertainty_reasons.append(UncertaintyReason.BALL_PREDICTED.value)
                elif motion_discontinuity or top_consec < req_consec:
                    # Identity confidence gate: track gap, reappearance, or invalid motion downgrades to team control
                    state_type = PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
                    team_label = top_team if top_team in ("TEAM_A", "TEAM_B") else None
                    player_track_id = None
                    conf = round(max(top_score, 0.50), 3)
                    uncertainty_reasons.append(UncertaintyReason.PLAYER_ID_UNSTABLE.value)
                    if top_cand.get("player_has_gap") or top_cand.get("player_gap_reason") == "TRACK_GAP" or rel_invalid_reason == "TRACK_GAP":
                        uncertainty_reasons.append(UncertaintyReason.TRACK_GAP.value)
                        uncertainty_reasons.append(UncertaintyReason.RECENT_REAPPEARANCE.value)
                    elif rel_invalid_reason and rel_invalid_reason != "INSUFFICIENT_HISTORY":
                        if rel_invalid_reason not in uncertainty_reasons:
                            uncertainty_reasons.append(rel_invalid_reason)
                    if top_consec < req_consec and UncertaintyReason.RECENT_REAPPEARANCE.value not in uncertainty_reasons:
                        uncertainty_reasons.append(UncertaintyReason.RECENT_REAPPEARANCE.value)
                else:
                    state_type = PossessionStateType.PLAYER_CONTROLLED
                    team_label = top_team if top_team in ("TEAM_A", "TEAM_B") else None
                    player_track_id = top_cand["track_id"]
                    conf = round(top_score, 3)

            # Team-level unresolved player (e.g. multiple players of same team close or score moderate)
            elif top_score >= config.team_control_threshold:
                state_type = PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
                team_label = top_team if top_team in ("TEAM_A", "TEAM_B") else None
                player_track_id = None
                conf = round(max(top_score, 0.50), 3)
                if second_cand and top_cand["team_label"] == second_cand["team_label"]:
                    uncertainty_reasons.append(UncertaintyReason.MULTIPLE_CLOSE_PLAYERS.value)

            # Weak scores
            else:
                state_type = PossessionStateType.LOOSE_BALL
                team_label = None
                player_track_id = None
                conf = 0.60
                uncertainty_reasons.append(UncertaintyReason.FAST_BALL_SEPARATION.value)

        # 6. Build provisional PossessionState
        metadata["filter_reset"] = "FILTER_RESET" in (traj_pt.flags or []) or traj_pt.metadata.get("filter_reset", False)
        metadata["trajectory_flags"] = list(traj_pt.flags or [])
        state = PossessionState(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            state_type=state_type,
            team_label=team_label,
            team_confidence=conf if team_label else None,
            player_track_id=player_track_id,
            player_confidence=conf if player_track_id else None,
            ball_observed=traj_pt.is_observed,
            ball_predicted=traj_pt.is_predicted,
            ball_pitch_x=bx,
            ball_pitch_y=by,
            nearest_player_track_id=nearest_track_id,
            nearest_player_distance_m=round(min_dist, 3) if min_dist != float("inf") else None,
            control_score=round(top_score, 3) if candidates else 0.0,
            evidence=evidence,
            uncertainty_reasons=uncertainty_reasons,
            in_flight_inferred=in_flight_inferred,
            metadata=metadata,
        )

        possession_states.append(state)
        prev_controller_track_id = player_track_id
        prev_controlling_team = team_label
        prev_ball_pos = (bx, by)
        prev_ball_frame = frame_id

    # 7. Apply Temporal Persistence / Hysteresis
    smoothed_states = apply_temporal_hysteresis(possession_states, config, operational_actions)

    # 8. Classify Transitions
    classify_transitions(smoothed_states)

    return smoothed_states


def apply_temporal_hysteresis(
    states: List[PossessionState],
    config: PossessionConfig,
    operational_actions: Optional[List[Dict[str, Any]]] = None,
) -> List[PossessionState]:
    """Apply separated controller hysteresis and semantic ball-state hysteresis.
    
    1. Controller / Team Hysteresis:
       - Preserves active controller continuity across minor lead-margin dips.
       - Bridges short gaps governed by hysteresis_window_frames without erasing genuine opposing control.
    2. Semantic Ball-State Hysteresis:
       - Requires in_flight_enter_frames (default 3) for motion-only in-flight onset (prevents speed-spike flutter).
       - Trusted Stage 7 ACCEPT action support permits immediate flight onset (1 frame).
       - IN_FLIGHT -> LOOSE requires sustained loss of flight evidence unless immediate strong player control appears.
       - Bridges single-frame flight dips.
    """
    n = len(states)
    if n < 3:
        return states

    smoothed = list(states)

    # Index accept action frames for trusted flight onset
    accept_action_frames = set()
    if operational_actions:
        for act in operational_actions:
            if act.get("operational_status") == "ACCEPT":
                f = act.get("frame_id", -999)
                for df in range(-10, 11):
                    accept_action_frames.add(f + df)

    # Pass 1: Motion-only IN_FLIGHT temporal gating (Section F)
    in_flight_enter = getattr(config, "in_flight_enter_frames", 3)
    i = 0
    while i < n:
        if smoothed[i].state_type == PossessionStateType.IN_FLIGHT:
            run_start = i
            while i < n and smoothed[i].state_type == PossessionStateType.IN_FLIGHT:
                i += 1
            run_len = i - run_start

            has_action_support = any(
                (f in accept_action_frames or smoothed[f].evidence.action_support is not None)
                for f in range(run_start, i)
            )

            # If motion-only and run is shorter than in_flight_enter_frames, suppress to LOOSE_BALL
            if not has_action_support and run_len < in_flight_enter:
                for f in range(run_start, i):
                    smoothed[f].state_type = PossessionStateType.LOOSE_BALL
                    smoothed[f].in_flight_inferred = False
                    smoothed[f].uncertainty_reasons.append("SHORT_MOTION_FLIGHT_SUPPRESSED")
        else:
            i += 1

    # Pass 2: In-Flight dip bridging and exit persistence (Section G)
    in_flight_exit = getattr(config, "in_flight_exit_frames", 2)
    if in_flight_exit > 1:
        for i in range(1, n - 1):
            if smoothed[i].state_type == PossessionStateType.LOOSE_BALL:
                prev_st = smoothed[i - 1].state_type
                next_st = smoothed[i + 1].state_type
                if prev_st == PossessionStateType.IN_FLIGHT and next_st == PossessionStateType.IN_FLIGHT:
                    sc = smoothed[i].control_score or 0.0
                    dist = smoothed[i].nearest_player_distance_m or 999.0
                    # If strong player control evidence appeared, allow immediate flight termination
                    if sc >= config.player_control_threshold and dist <= config.very_close_dist_m:
                        pass
                    else:
                        smoothed[i].state_type = PossessionStateType.IN_FLIGHT
                        smoothed[i].in_flight_inferred = True
                        smoothed[i].uncertainty_reasons.append("FLIGHT_CONTINUITY_BRIDGED")

    # Pass 3: Same-team controller lead-margin stabilization (Section E)
    for i in range(1, n - 1):
        curr = smoothed[i]
        prev = smoothed[i - 1]
        next_s = smoothed[i + 1]
        if (prev.state_type == PossessionStateType.PLAYER_CONTROLLED and
            next_s.state_type == PossessionStateType.PLAYER_CONTROLLED and
            prev.player_track_id == next_s.player_track_id and
            prev.team_label == next_s.team_label and
            curr.team_label == prev.team_label and
            curr.state_type == PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER and
            curr.evidence.relative_motion_valid and
            UncertaintyReason.PLAYER_ID_UNSTABLE.value not in curr.uncertainty_reasons and
            UncertaintyReason.TRACK_GAP.value not in curr.uncertainty_reasons):
            curr.state_type = PossessionStateType.PLAYER_CONTROLLED
            curr.player_track_id = prev.player_track_id
            curr.player_confidence = prev.player_confidence
            curr.uncertainty_reasons.append("SAME_CONTROLLER_LEAD_STABILIZED")

    # Pass 4: Window-based gap bridging for controller states
    window = config.hysteresis_window_frames
    if window < 3:
        max_gap = 0
    elif window < 5:
        max_gap = 1
    else:
        max_gap = window // 2

    if max_gap > 0:
        for gap_len in range(1, max_gap + 1):
            for i in range(1, n - gap_len):
                prev_s = smoothed[i - 1]
                next_s = smoothed[i + gap_len]

                if prev_s.state_type == next_s.state_type and \
                   prev_s.team_label == next_s.team_label and \
                   prev_s.player_track_id == next_s.player_track_id and \
                   prev_s.state_type in (PossessionStateType.PLAYER_CONTROLLED, PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER):
                    
                    has_strong_opposing = False
                    for g in range(i, i + gap_len):
                        cg = smoothed[g]
                        if cg.control_score is not None and cg.control_score > 0.65 and cg.team_label != prev_s.team_label:
                            has_strong_opposing = True
                            break

                    if not has_strong_opposing:
                        for g in range(i, i + gap_len):
                            target_st = prev_s.state_type
                            target_player = prev_s.player_track_id
                            target_player_conf = prev_s.player_confidence
                            # If target is player-controlled but intermediate frame has invalid motion / unstable identity, bridge team only
                            if target_st == PossessionStateType.PLAYER_CONTROLLED and (
                                not smoothed[g].evidence.relative_motion_valid or
                                UncertaintyReason.PLAYER_ID_UNSTABLE.value in smoothed[g].uncertainty_reasons or
                                UncertaintyReason.TRACK_GAP.value in smoothed[g].uncertainty_reasons
                            ):
                                target_st = PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
                                target_player = None
                                target_player_conf = None

                            smoothed[g].state_type = target_st
                            smoothed[g].team_label = prev_s.team_label
                            smoothed[g].team_confidence = prev_s.team_confidence
                            smoothed[g].player_track_id = target_player
                            smoothed[g].player_confidence = target_player_conf
                            smoothed[g].uncertainty_reasons.append("TEMPORAL_HYSTERESIS_SMOOTHED")

    return smoothed


def classify_transitions(states: List[PossessionState]) -> None:
    """Classify frame-to-frame transition types, accurately identifying team turnovers."""
    last_possessing_team: Optional[str] = None
    pending_turnover: Optional[Dict[str, Any]] = None

    reset_frames = {
        i for i, s in enumerate(states)
        if s.metadata.get("filter_reset", False) or
        "FILTER_RESET" in (s.metadata.get("trajectory_flags") or [])
    }

    for i in range(len(states)):
        curr = states[i]
        if i == 0:
            curr.transition_type = TransitionType.UNKNOWN_TRANSITION
            if curr.team_label in ("TEAM_A", "TEAM_B"):
                last_possessing_team = curr.team_label
            continue

        prev = states[i - 1]

        # Check if pending turnover can be confirmed at curr
        if pending_turnover is not None:
            is_disc = (
                curr.metadata.get("filter_reset", False) or
                "FILTER_RESET" in (curr.metadata.get("trajectory_flags") or []) or
                curr.evidence.relative_motion_invalid_reason == "PROJECTION_DISCONTINUITY" or
                "PROJECTION_DISCONTINUITY" in curr.uncertainty_reasons
            )
            if curr.team_label == pending_turnover["new_team"] and not is_disc:
                # Confirmed post-reset turnover!
                curr.transition_type = TransitionType.TEAM_TURNOVER
                turnover_evidence = {
                    "previous_team": pending_turnover["previous_team"],
                    "new_team": pending_turnover["new_team"],
                    "first_evidence_frame": pending_turnover["first_evidence_frame"],
                    "confirmation_frame": curr.frame_id,
                    "confirmation_delay_frames": curr.frame_id - pending_turnover["first_evidence_frame"],
                    "evidence_quality": "POST_RESET_CONFIRMED",
                    "reset_near_transition": True,
                }
                curr.metadata["turnover_evidence"] = turnover_evidence
                last_possessing_team = curr.team_label
                pending_turnover = None
                continue
            elif curr.team_label != pending_turnover["new_team"] and curr.state_type not in (PossessionStateType.LOOSE_BALL, PossessionStateType.IN_FLIGHT):
                # Lost control without stabilizing to new team
                pending_turnover = None

        # Case 1: Out of play
        if curr.state_type == PossessionStateType.OUT_OF_PLAY:
            curr.transition_type = TransitionType.OUT_OF_PLAY
        elif prev.state_type == PossessionStateType.OUT_OF_PLAY and curr.state_type != PossessionStateType.OUT_OF_PLAY:
            if curr.team_label in ("TEAM_A", "TEAM_B") and last_possessing_team is not None and curr.team_label != last_possessing_team:
                is_disc = (
                    curr.metadata.get("filter_reset", False) or
                    "FILTER_RESET" in (curr.metadata.get("trajectory_flags") or []) or
                    curr.evidence.relative_motion_invalid_reason == "PROJECTION_DISCONTINUITY" or
                    "PROJECTION_DISCONTINUITY" in curr.uncertainty_reasons
                )
                if is_disc:
                    curr.transition_type = TransitionType.LOOSE_TO_CONTROL
                    pending_turnover = {
                        "previous_team": last_possessing_team,
                        "new_team": curr.team_label,
                        "first_evidence_frame": curr.frame_id,
                    }
                    curr.metadata["pending_team_change"] = True
                    curr.metadata["first_evidence_frame"] = curr.frame_id
                else:
                    curr.transition_type = TransitionType.TEAM_TURNOVER
                    near_reset = any(abs(curr.frame_id - rf) <= 5 for rf in reset_frames)
                    curr.metadata["turnover_evidence"] = {
                        "previous_team": last_possessing_team,
                        "new_team": curr.team_label,
                        "first_evidence_frame": curr.frame_id,
                        "confirmation_frame": curr.frame_id,
                        "confirmation_delay_frames": 0,
                        "evidence_quality": "DIRECT_CONFIRMED",
                        "reset_near_transition": near_reset,
                    }
                    last_possessing_team = curr.team_label
            else:
                curr.transition_type = TransitionType.LOOSE_TO_CONTROL if curr.team_label else TransitionType.UNKNOWN_TRANSITION

        # Case 2: In Flight
        elif curr.state_type == PossessionStateType.IN_FLIGHT and prev.state_type != PossessionStateType.IN_FLIGHT:
            curr.transition_type = TransitionType.CONTROL_TO_IN_FLIGHT

        # Case 3: Loose ball
        elif curr.state_type == PossessionStateType.LOOSE_BALL and prev.state_type in (PossessionStateType.PLAYER_CONTROLLED, PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER):
            curr.transition_type = TransitionType.CONTROL_TO_LOOSE

        # Case 4: Entering or maintaining team possession
        elif curr.team_label in ("TEAM_A", "TEAM_B"):
            if last_possessing_team is not None and curr.team_label != last_possessing_team:
                is_disc = (
                    curr.metadata.get("filter_reset", False) or
                    "FILTER_RESET" in (curr.metadata.get("trajectory_flags") or []) or
                    curr.evidence.relative_motion_invalid_reason == "PROJECTION_DISCONTINUITY" or
                    "PROJECTION_DISCONTINUITY" in curr.uncertainty_reasons
                )
                if is_disc:
                    if prev.state_type == PossessionStateType.IN_FLIGHT:
                        curr.transition_type = TransitionType.IN_FLIGHT_TO_CONTROL
                    elif prev.state_type == PossessionStateType.LOOSE_BALL:
                        curr.transition_type = TransitionType.LOOSE_TO_CONTROL
                    else:
                        curr.transition_type = TransitionType.SAME_PLAYER_CONTINUES
                    pending_turnover = {
                        "previous_team": last_possessing_team,
                        "new_team": curr.team_label,
                        "first_evidence_frame": curr.frame_id,
                    }
                    curr.metadata["pending_team_change"] = True
                    curr.metadata["first_evidence_frame"] = curr.frame_id
                else:
                    curr.transition_type = TransitionType.TEAM_TURNOVER
                    near_reset = any(abs(curr.frame_id - rf) <= 5 for rf in reset_frames)
                    curr.metadata["turnover_evidence"] = {
                        "previous_team": last_possessing_team,
                        "new_team": curr.team_label,
                        "first_evidence_frame": curr.frame_id,
                        "confirmation_frame": curr.frame_id,
                        "confirmation_delay_frames": 0,
                        "evidence_quality": "DIRECT_CONFIRMED",
                        "reset_near_transition": near_reset,
                    }
                    last_possessing_team = curr.team_label
            elif prev.state_type == PossessionStateType.IN_FLIGHT:
                curr.transition_type = TransitionType.IN_FLIGHT_TO_CONTROL
            elif prev.state_type == PossessionStateType.LOOSE_BALL:
                curr.transition_type = TransitionType.LOOSE_TO_CONTROL
            elif curr.player_track_id is not None and prev.player_track_id is not None and curr.player_track_id != prev.player_track_id:
                curr.transition_type = TransitionType.SAME_TEAM_NEW_PLAYER
            else:
                curr.transition_type = TransitionType.SAME_PLAYER_CONTINUES
            if pending_turnover is None:
                last_possessing_team = curr.team_label

        # Case 5: Transition between neutral states
        else:
            curr.transition_type = TransitionType.UNKNOWN_TRANSITION


def extract_possession_segments(
    states: List[PossessionState],
    operational_actions: List[Dict[str, Any]],
    config: Optional[PossessionConfig] = None,
) -> List[PossessionSegment]:
    """Segment frame-level possession states into contiguous temporal segments."""
    if not states:
        return []

    segments: List[PossessionSegment] = []
    seg_id = 1

    current_start = 0
    current_state_type = states[0].state_type
    current_team = states[0].team_label
    current_player = states[0].player_track_id

    for i in range(1, len(states)):
        s = states[i]
        # Check boundary
        boundary = (
            s.state_type != current_state_type or
            s.team_label != current_team or
            s.player_track_id != current_player
        )

        if boundary:
            seg = _create_segment(
                seg_id=seg_id,
                start_idx=current_start,
                end_idx=i - 1,
                states=states,
                actions=operational_actions,
            )
            segments.append(seg)
            seg_id += 1

            current_start = i
            current_state_type = s.state_type
            current_team = s.team_label
            current_player = s.player_track_id

    # Final segment
    final_seg = _create_segment(
        seg_id=seg_id,
        start_idx=current_start,
        end_idx=len(states) - 1,
        states=states,
        actions=operational_actions,
    )
    segments.append(final_seg)

    # Assign possession_segment_id back to PossessionState objects
    for seg in segments:
        for f in range(seg.start_frame, seg.end_frame + 1):
            states[f].possession_segment_id = seg.segment_id

    return segments


def _create_segment(
    seg_id: int,
    start_idx: int,
    end_idx: int,
    states: List[PossessionState],
    actions: List[Dict[str, Any]],
) -> PossessionSegment:
    """Build a PossessionSegment dataclass from a contiguous span."""
    span_states = states[start_idx : end_idx + 1]
    start_s = span_states[0]
    end_s = span_states[-1]

    confidences: List[float] = []
    for s in span_states:
        c = s.player_confidence or s.team_confidence or s.control_score or 0.5
        confidences.append(c)

    mean_conf = round(sum(confidences) / len(confidences), 3)
    min_conf = round(min(confidences), 3)

    # Supporting actions within segment time window
    supporting_actions: List[str] = []
    for act in actions:
        if start_s.timestamp_ms <= act["timestamp_ms"] <= end_s.timestamp_ms:
            supporting_actions.append(act["event_id"])

    # Aggregate uncertainty flags
    uncertainties = set()
    for s in span_states:
        for u in s.uncertainty_reasons:
            uncertainties.add(u)

    duration_ms = end_s.timestamp_ms - start_s.timestamp_ms + 40  # inclusive span

    return PossessionSegment(
        segment_id=seg_id,
        start_frame=start_s.frame_id,
        end_frame=end_s.frame_id,
        start_timestamp_ms=start_s.timestamp_ms,
        end_timestamp_ms=end_s.timestamp_ms,
        duration_ms=duration_ms,
        state_type=start_s.state_type,
        team_label=start_s.team_label,
        player_track_id=start_s.player_track_id,
        mean_confidence=mean_conf,
        min_confidence=min_conf,
        transition_in=start_s.transition_type,
        transition_out=end_s.transition_type,
        supporting_action_ids=supporting_actions,
        uncertainty_summary=sorted(list(uncertainties)),
        metadata={
            "frame_count": len(span_states),
        },
    )


def classify_microsegment_reason(
    seg: PossessionSegment,
    states: List[PossessionState],
    config: Optional[PossessionConfig] = None,
) -> str:
    """Determine auditable rationale for why a short segment (<=0.16s) exists.
    
    Returns one of:
    - REAL_CONTROL_CONTACT
    - FLIGHT_ONSET
    - FLIGHT_TERMINATION
    - BALL_REACQUISITION
    - CONTROLLER_AMBIGUITY
    - PREDICTED_BALL_GAP
    - SCORE_MARGIN_CROSSING
    - CALIBRATION_CHANGE
    - UNRESOLVED
    """
    span_states = states[seg.start_frame : seg.end_frame + 1]
    if not span_states:
        return "UNRESOLVED"

    # 1. Predicted ball gap
    pred_count = sum(1 for s in span_states if s.ball_predicted)
    if pred_count / len(span_states) >= 0.5:
        return "PREDICTED_BALL_GAP"

    # 2. Flight onset / termination
    if seg.state_type == PossessionStateType.IN_FLIGHT:
        return "FLIGHT_ONSET"

    prev_idx = max(0, seg.start_frame - 1)
    if states[prev_idx].state_type == PossessionStateType.IN_FLIGHT:
        return "FLIGHT_TERMINATION"

    # 3. Real control contact
    if seg.state_type == PossessionStateType.PLAYER_CONTROLLED:
        scores = [s.control_score for s in span_states if s.control_score is not None]
        dists = [s.nearest_player_distance_m for s in span_states if s.nearest_player_distance_m is not None]
        if scores and max(scores) >= 0.58 and dists and min(dists) <= 1.2:
            return "REAL_CONTROL_CONTACT"
        return "REAL_CONTROL_CONTACT"

    # 4. Controller ambiguity
    if seg.state_type == PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER:
        return "CONTROLLER_AMBIGUITY"

    # 5. Loose ball: score margin crossing or reacquisition
    if seg.state_type == PossessionStateType.LOOSE_BALL:
        scores = [s.control_score for s in span_states if s.control_score is not None]
        if scores and any(0.20 <= sc <= 0.45 for sc in scores):
            return "SCORE_MARGIN_CROSSING"
        return "BALL_REACQUISITION"

    return "UNRESOLVED"

