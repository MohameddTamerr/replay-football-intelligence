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
) -> Tuple[float, Dict[str, Any]]:
    """Compute interpretable, decomposable control score for a single candidate player."""
    px, py = player_pos
    bx, by = ball_pos
    dist_m = math.hypot(px - bx, py - by)

    if dist_m > config.max_candidate_dist_m:
        return 0.0, {"distance_m": round(dist_m, 2), "rejected_reason": "BEYOND_MAX_DIST"}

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

    # 2. Relative motion & coherence component
    rel_speed = 0.0
    approach_trend = "STATIONARY"
    motion_factor = 1.0

    if prev_player_pos is not None and prev_ball_pos is not None and dt_s > 0:
        prev_px, prev_py = prev_player_pos
        prev_bx, prev_by = prev_ball_pos
        prev_dist = math.hypot(prev_px - prev_bx, prev_py - prev_by)

        p_vx = (px - prev_px) / dt_s
        p_vy = (py - prev_py) / dt_s
        b_vx = (bx - prev_bx) / dt_s
        b_vy = (by - prev_by) / dt_s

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

        # Check fast separation penalty
        if approach_trend == "SEPARATING" and rel_speed > config.loose_ball_separation_speed_mps:
            motion_factor = max(0.1, 1.0 - (rel_speed - config.loose_ball_separation_speed_mps) / 10.0)
        elif approach_trend == "COHERENT":
            motion_factor = 1.15
        elif approach_trend == "APPROACHING":
            motion_factor = 0.95
    else:
        if ball_speed is not None and ball_speed < config.stationary_ball_max_speed_mps:
            motion_factor = 1.1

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
        "rel_speed_mps": round(rel_speed, 3),
        "approach_trend": approach_trend,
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
    
    # Track historical player positions for relative velocity
    prev_player_positions: Dict[int, Tuple[float, float]] = {}
    prev_controller_track_id: Optional[int] = None
    prev_controlling_team: Optional[str] = None
    prev_ball_pos: Optional[Tuple[float, float]] = None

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
                evidence=PossessionEvidence(ball_state_quality="UNAVAILABLE"),
                uncertainty_reasons=uncertainty_reasons,
                metadata={"reason": "NO_VALID_BALL_PROJECTION"},
            )
            possession_states.append(state)
            prev_controller_track_id = None
            prev_controlling_team = None
            prev_ball_pos = None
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
                ),
                uncertainty_reasons=uncertainty_reasons,
                metadata={"out_of_play": True},
            )
            possession_states.append(state)
            prev_controller_track_id = None
            prev_controlling_team = None
            prev_ball_pos = (bx, by)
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

            if dist_m <= config.max_candidate_dist_m:
                prev_pos = prev_player_positions.get(t_id)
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
                )
                candidates.append({
                    "entity": ent,
                    "track_id": t_id,
                    "team_label": ent.get("team_label"),
                    "distance_m": dist_m,
                    "score": score,
                    "details": details,
                })

            # Update tracked player position
            prev_player_positions[t_id] = (px, py)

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

        # Case B: No nearby players
        elif not candidates or top_score < 0.25:
            state_type = PossessionStateType.LOOSE_BALL
            team_label = None
            player_track_id = None
            conf = 0.80
            uncertainty_reasons.append(UncertaintyReason.NO_NEARBY_PLAYER.value)
            evidence.distance_zone = DistanceZone.FAR
            evidence.distance_m = round(min_dist, 3) if min_dist != float("inf") else None

        # Case C: Candidates exist
        else:
            top_cand = candidates[0]
            top_team = top_cand["team_label"]
            evidence.distance_m = top_cand["distance_m"]
            evidence.distance_zone = get_distance_zone(top_cand["distance_m"], config)
            evidence.relative_speed_mps = top_cand["details"].get("rel_speed_mps")
            evidence.approach_trend = top_cand["details"].get("approach_trend")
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
                # If ball predicted streak is long, degrade player certainty
                if traj_pt.is_predicted and traj_pt.metadata.get("consecutive_predicted", 0) > config.max_prediction_gap_bridge:
                    state_type = PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
                    team_label = top_team if top_team in ("TEAM_A", "TEAM_B") else None
                    player_track_id = None
                    conf = 0.55
                    uncertainty_reasons.append(UncertaintyReason.BALL_PREDICTED.value)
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

    # 7. Apply Temporal Persistence / Hysteresis
    smoothed_states = apply_temporal_hysteresis(possession_states, config)

    # 8. Classify Transitions
    classify_transitions(smoothed_states)

    return smoothed_states


def apply_temporal_hysteresis(
    states: List[PossessionState],
    config: PossessionConfig,
) -> List[PossessionState]:
    """Smooth isolated flickers while preserving rapid turnovers and loose-ball breaks.
    
    The maximum bridged flicker duration is governed by hysteresis_window_frames:
    - window = 2: bridges 0 frames (strict, no smoothing of competing pulses)
    - window = 4: bridges 1-frame isolated flickers (default baseline)
    - window >= 6: bridges up to (window // 2) frame flickers
    """
    n = len(states)
    if n < 3:
        return states

    smoothed = list(states)
    window = config.hysteresis_window_frames
    if window < 3:
        max_gap = 0
    elif window < 5:
        max_gap = 1
    else:
        max_gap = window // 2

    if max_gap == 0:
        return smoothed

    for gap_len in range(1, max_gap + 1):
        for i in range(1, n - gap_len):
            prev_s = smoothed[i - 1]
            next_s = smoothed[i + gap_len]

            # If previous and next agree on (state_type, team_label, player_track_id)
            if prev_s.state_type == next_s.state_type and \
               prev_s.team_label == next_s.team_label and \
               prev_s.player_track_id == next_s.player_track_id and \
               prev_s.state_type in (PossessionStateType.PLAYER_CONTROLLED, PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER):
                
                # Do NOT smooth away if any frame in gap has strong opposing control score
                has_strong_opposing = False
                for g in range(i, i + gap_len):
                    cg = smoothed[g]
                    if cg.control_score is not None and cg.control_score > 0.65 and cg.team_label != prev_s.team_label:
                        has_strong_opposing = True
                        break

                if not has_strong_opposing:
                    for g in range(i, i + gap_len):
                        smoothed[g].state_type = prev_s.state_type
                        smoothed[g].team_label = prev_s.team_label
                        smoothed[g].team_confidence = prev_s.team_confidence
                        smoothed[g].player_track_id = prev_s.player_track_id
                        smoothed[g].player_confidence = prev_s.player_confidence
                        smoothed[g].uncertainty_reasons.append("TEMPORAL_HYSTERESIS_SMOOTHED")

    return smoothed


def classify_transitions(states: List[PossessionState]) -> None:
    """Classify frame-to-frame transition types, accurately identifying team turnovers."""
    last_possessing_team: Optional[str] = None

    for i in range(len(states)):
        if i == 0:
            states[i].transition_type = TransitionType.UNKNOWN_TRANSITION
            if states[i].team_label in ("TEAM_A", "TEAM_B"):
                last_possessing_team = states[i].team_label
            continue

        prev = states[i - 1]
        curr = states[i]

        # Case 1: Out of play
        if curr.state_type == PossessionStateType.OUT_OF_PLAY:
            curr.transition_type = TransitionType.OUT_OF_PLAY
        elif prev.state_type == PossessionStateType.OUT_OF_PLAY and curr.state_type != PossessionStateType.OUT_OF_PLAY:
            if curr.team_label in ("TEAM_A", "TEAM_B") and last_possessing_team is not None and curr.team_label != last_possessing_team:
                curr.transition_type = TransitionType.TEAM_TURNOVER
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
                curr.transition_type = TransitionType.TEAM_TURNOVER
            elif prev.state_type == PossessionStateType.IN_FLIGHT:
                curr.transition_type = TransitionType.IN_FLIGHT_TO_CONTROL
            elif prev.state_type == PossessionStateType.LOOSE_BALL:
                curr.transition_type = TransitionType.LOOSE_TO_CONTROL
            elif curr.player_track_id is not None and prev.player_track_id is not None and curr.player_track_id != prev.player_track_id:
                curr.transition_type = TransitionType.SAME_TEAM_NEW_PLAYER
            else:
                curr.transition_type = TransitionType.SAME_PLAYER_CONTINUES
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
