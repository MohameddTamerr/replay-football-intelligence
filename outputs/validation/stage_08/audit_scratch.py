import sys
sys.path.insert(0, ".")
import json
import math
from typing import Dict, Any, List, Optional, Tuple

from replay.possession.config import PossessionConfig
from replay.possession.trajectory import reconstruct_ball_trajectory
from replay.schemas.possession import (
    PossessionEvidence,
    PossessionState,
    PossessionStateType,
    TransitionType,
    UncertaintyReason,
    DistanceZone,
)
from replay.possession.detector import (
    evaluate_candidate_control_score,
    get_distance_zone,
    apply_temporal_hysteresis,
    classify_transitions,
)

cfg = PossessionConfig()
cfg.player_identity_confirmation_frames = 3

frames = [json.loads(l) for l in open("outputs/sample_match/gamestate/game_state.jsonl")]
actions = [json.loads(l) for l in open("outputs/sample_match/actions/operational_action_spots.jsonl")]
trajs, _ = reconstruct_ball_trajectory(frames, cfg)

# Let's write modified infer_possession_states with candidate identity gate
def infer_possession_states_tested(
    gamestate_frames: List[Dict[str, Any]],
    trajectory_points: List[Any],
    operational_actions: List[Dict[str, Any]],
    config: PossessionConfig,
) -> List[PossessionState]:
    actions_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for act in operational_actions:
        f_id = act["frame_id"]
        actions_by_frame.setdefault(f_id, []).append(act)

    possession_states: List[PossessionState] = []
    prev_player_positions: Dict[int, Tuple[int, float, float]] = {}
    player_consecutive_observed: Dict[int, int] = {}
    prev_controller_track_id: Optional[int] = None
    prev_controlling_team: Optional[str] = None
    prev_ball_pos: Optional[Tuple[float, float]] = None
    prev_ball_frame: Optional[int] = None

    for i, frame_data in enumerate(gamestate_frames):
        frame_id = frame_data["frame_id"]
        timestamp_ms = frame_data["timestamp_ms"]
        traj_pt = trajectory_points[i]

        uncertainty_reasons: List[str] = []
        metadata: Dict[str, Any] = {}

        if traj_pt.x_filtered is None or traj_pt.y_filtered is None or traj_pt.trajectory_quality.value == "UNAVAILABLE":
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

        # Check OUT_OF_PLAY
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

        # Action Support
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

        ball_has_disc = False
        ball_disc_reason = None
        if "FILTER_RESET" in (traj_pt.flags or []) or traj_pt.metadata.get("filter_reset", False) or ball_speed is None:
            ball_has_disc = True
            ball_disc_reason = "PROJECTION_DISCONTINUITY"
        elif prev_ball_pos is None or prev_ball_frame != (frame_id - 1):
            ball_has_disc = True
            ball_disc_reason = "INSUFFICIENT_HISTORY"

        dt_s = 0.040
        candidates: List[Dict[str, Any]] = []
        nearest_track_id = None
        min_dist = float("inf")

        current_frame_tracks = set()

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
            current_frame_tracks.add(t_id)

            p_hist = prev_player_positions.get(t_id)
            if p_hist is not None and p_hist[0] == (frame_id - 1):
                consec = player_consecutive_observed.get(t_id, 0) + 1
            else:
                consec = 1
            player_consecutive_observed[t_id] = consec

            dist_m = math.hypot(px - bx, py - by)
            if dist_m < min_dist:
                min_dist = dist_m
                nearest_track_id = t_id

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

            prev_player_positions[t_id] = (frame_id, px, py)

        candidates.sort(key=lambda c: c["score"], reverse=True)

        in_flight_inferred = False
        evidence = PossessionEvidence(
            ball_speed_mps=ball_speed,
            ball_state_quality="PREDICTED" if traj_pt.is_predicted else "OBSERVED",
            action_support=supporting_action.get("event_id") if supporting_action else None,
        )
        top_score = candidates[0]["score"] if candidates else 0.0

        if action_in_flight_hint or (ball_speed is not None and ball_speed > 12.0 and min_dist > 2.5):
            in_flight_inferred = True
            state_type = PossessionStateType.IN_FLIGHT
            team_label = None
            player_track_id = None
            conf = 0.75
            evidence.approach_trend = "IN_FLIGHT"
            evidence.relative_motion_valid = False
            evidence.relative_motion_invalid_reason = "IN_FLIGHT"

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

            elif top_score >= config.player_control_threshold and lead_margin >= config.player_lead_margin:
                # Check identity gate & motion validity
                req_consec = getattr(config, "player_identity_confirmation_frames", 3)
                top_consec = top_cand["consecutive_observed"]
                rel_motion_ok = top_cand["details"].get("relative_motion_valid", True)

                if traj_pt.is_predicted and traj_pt.metadata.get("consecutive_predicted", 0) > config.max_prediction_gap_bridge:
                    state_type = PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
                    team_label = top_team if top_team in ("TEAM_A", "TEAM_B") else None
                    player_track_id = None
                    conf = 0.55
                    uncertainty_reasons.append(UncertaintyReason.BALL_PREDICTED.value)
                elif not rel_motion_ok or top_consec < req_consec:
                    # Downgrade to team control due to identity gate / invalid relative motion
                    state_type = PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
                    team_label = top_team if top_team in ("TEAM_A", "TEAM_B") else None
                    player_track_id = None
                    conf = round(max(top_score, 0.50), 3)
                    uncertainty_reasons.append(UncertaintyReason.PLAYER_ID_UNSTABLE.value)
                    if top_cand.get("player_has_gap") or top_cand.get("player_gap_reason") == "TRACK_GAP":
                        uncertainty_reasons.append("TRACK_GAP")
                        uncertainty_reasons.append("RECENT_REAPPEARANCE")
                    elif top_cand["details"].get("relative_motion_invalid_reason"):
                        inv_r = top_cand["details"]["relative_motion_invalid_reason"]
                        if inv_r not in uncertainty_reasons:
                            uncertainty_reasons.append(inv_r)
                    if top_consec < req_consec and "RECENT_REAPPEARANCE" not in uncertainty_reasons:
                        uncertainty_reasons.append("RECENT_REAPPEARANCE")
                else:
                    state_type = PossessionStateType.PLAYER_CONTROLLED
                    team_label = top_team if top_team in ("TEAM_A", "TEAM_B") else None
                    player_track_id = top_cand["track_id"]
                    conf = round(top_score, 3)

            elif top_score >= config.team_control_threshold:
                state_type = PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
                team_label = top_team if top_team in ("TEAM_A", "TEAM_B") else None
                player_track_id = None
                conf = round(max(top_score, 0.50), 3)
                if second_cand and top_cand["team_label"] == second_cand["team_label"]:
                    uncertainty_reasons.append(UncertaintyReason.MULTIPLE_CLOSE_PLAYERS.value)

            else:
                state_type = PossessionStateType.LOOSE_BALL
                team_label = None
                player_track_id = None
                conf = 0.60
                uncertainty_reasons.append(UncertaintyReason.FAST_BALL_SEPARATION.value)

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

    return possession_states

raw_states = infer_possession_states_tested(frames, trajs, actions, cfg)
# Check PLAYER_CONTROLLED with invalid relative motion before hysteresis
invalid_before_hyst = [s for s in raw_states if s.state_type == PossessionStateType.PLAYER_CONTROLLED and not s.evidence.relative_motion_valid]
print(f"Raw states: PLAYER_CONTROLLED with relative_motion_valid == False: {len(invalid_before_hyst)}")

# Now apply hysteresis and see
smoothed = apply_temporal_hysteresis(raw_states, cfg, actions)
invalid_after_hyst = [s for s in smoothed if s.state_type == PossessionStateType.PLAYER_CONTROLLED and not s.evidence.relative_motion_valid]
print(f"After existing hysteresis: PLAYER_CONTROLLED with relative_motion_valid == False: {len(invalid_after_hyst)}")
for s in invalid_after_hyst:
    print(f"  F{s.frame_id}: player={s.player_track_id}, reason={s.evidence.relative_motion_invalid_reason}, uncert={s.uncertainty_reasons}")
