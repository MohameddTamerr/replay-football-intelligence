"""Actual Action Resolution and Mapping to Candidate Option Set."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

from replay.decision.schemas import (
    ActualActionResolution,
    CandidateOption,
    OptionFamily,
    ResolutionStatus,
)


def resolve_actual_action(
    event_id: str,
    event_peak_frame: int,
    decision_frame: int,
    execution_frame: int,
    action_class: str,
    actor_track_id: Optional[int],
    actor_team: Optional[str],
    gamestate_frames: Dict[int, Dict[str, Any]],
    possession_states: Dict[int, Dict[str, Any]],
    validated_ball_track: Dict[int, Dict[str, Any]],
    post_horizon_s: float = 1.0,
    drive_horizon_s: float = 0.6,
    fps: float = 25.0,
    frame_count: Optional[int] = None,
) -> ActualActionResolution:
    """Resolve actual action choice, receiver target (for pass), or movement vector (for drive)."""
    if actor_track_id is None:
        return ActualActionResolution(
            event_id=event_id,
            event_peak_frame=event_peak_frame,
            decision_frame=decision_frame,
            execution_frame=execution_frame,
            actor_track_id=None,
            action_class=action_class,
            actual_option_type="UNRESOLVED",
            resolution_status=ResolutionStatus.UNRESOLVED,
            resolution_confidence=0.0,
            evidence={},
            uncertainty_reasons=["ACTOR_UNRESOLVED"],
        )

    is_pass = action_class in ("PASS", "HIGH_PASS", "CROSS")
    is_drive = action_class in ("DRIVE", "DRIBBLE")

    actor_gs = gamestate_frames.get(decision_frame, {})
    actor_ents = [e for e in actor_gs.get("entities", []) if e.get("track_id") == actor_track_id]
    actor_pos = (float(actor_ents[0]["pitch_x"]), float(actor_ents[0]["pitch_y"])) if (actor_ents and actor_ents[0].get("pitch_x") is not None) else None

    last_frame = max(gamestate_frames.keys(), default=execution_frame) if frame_count is None else max(0, frame_count - 1)
    if is_pass:
        # Trace ball trajectory after execution_frame to identify intended target
        target_track_id: Optional[int] = None
        target_endpoint: Optional[Tuple[float, float]] = None
        status = ResolutionStatus.UNRESOLVED
        conf = 0.0
        evidence: Dict[str, Any] = {}
        uncertainty: List[str] = []

        # Look ahead across post-execution frames
        end_search_f = min(last_frame, execution_frame + max(1, int(round(post_horizon_s * fps))))
        candidate_data: Dict[int, Dict[str, Any]] = {}

        for f in range(execution_frame + 1, end_search_f + 1):
            ball_pt = validated_ball_track.get(f, {})
            bx, by = ball_pt.get("x"), ball_pt.get("y")
            gs = gamestate_frames.get(f, {})
            p_state = possession_states.get(f, {})
            p_ctrl = p_state.get("controlling_player_track_id")

            for e in gs.get("entities", []):
                tid = e.get("track_id")
                team = e.get("team_label") or e.get("team")
                px = e.get("pitch_x")
                py = e.get("pitch_y")
                if tid is not None and tid != actor_track_id and team == actor_team and px is not None and py is not None:
                    if tid not in candidate_data:
                        candidate_data[tid] = {
                            "min_dist": float("inf"),
                            "min_frame": -1,
                            "subsequent_control": False,
                        }
                    if p_ctrl == tid:
                        candidate_data[tid]["subsequent_control"] = True
                    if bx is not None and by is not None:
                        d = math.hypot(float(px) - float(bx), float(py) - float(by))
                        if d < candidate_data[tid]["min_dist"]:
                            candidate_data[tid]["min_dist"] = d
                            candidate_data[tid]["min_frame"] = f

        # Build top 3 receiver hypotheses
        sorted_cands = sorted(candidate_data.items(), key=lambda x: x[1]["min_dist"])
        top_hypotheses: List[Dict[str, Any]] = []
        for tid, dinfo in sorted_cands[:3]:
            if dinfo["subsequent_control"]:
                h_conf = 0.90
            elif dinfo["min_dist"] <= 2.5:
                h_conf = 0.55
            elif dinfo["min_dist"] <= 7.0:
                h_conf = 0.35
            elif dinfo["min_dist"] <= 10.0:
                h_conf = 0.20
            else:
                h_conf = 0.10
            top_hypotheses.append({
                "track_id": tid,
                "min_ball_distance_m": round(dinfo["min_dist"], 2) if dinfo["min_dist"] != float("inf") else None,
                "min_distance_frame": dinfo["min_frame"],
                "subsequent_control": dinfo["subsequent_control"],
                "confidence": h_conf,
            })

        target_hypothesis_tid: Optional[int] = None
        target_hypothesis_conf = 0.0
        target_hypothesis_ev: Dict[str, Any] = {}

        if top_hypotheses:
            best_hyp = top_hypotheses[0]
            best_tid = best_hyp["track_id"]
            best_dist = best_hyp["min_ball_distance_m"]
            has_ctrl = best_hyp["subsequent_control"]

            target_hypothesis_tid = best_tid
            target_hypothesis_conf = best_hyp["confidence"]
            target_hypothesis_ev = {
                "min_ball_distance_m": best_dist,
                "min_distance_frame": best_hyp["min_distance_frame"],
                "subsequent_control": has_ctrl,
            }

            # Hard resolution criteria: CONFIRMED requires subsequent control OR close receipt <= 1.0m
            if has_ctrl or (best_dist is not None and best_dist <= 1.0):
                target_track_id = best_tid
                rec_ent = [e for e in actor_gs.get("entities", []) if e.get("track_id") == best_tid]
                if rec_ent and rec_ent[0].get("pitch_x") is not None:
                    target_endpoint = (float(rec_ent[0]["pitch_x"]), float(rec_ent[0]["pitch_y"]))
                status = ResolutionStatus.CONFIRMED
                conf = 0.90
                evidence = {
                    "inferred_receiver_track_id": target_track_id,
                    "min_ball_distance_m": best_dist,
                    "subsequent_control": has_ctrl,
                }
            else:
                # Strictly UNRESOLVED - do not write candidate teammate as authoritative actual target
                target_track_id = None
                status = ResolutionStatus.UNRESOLVED
                conf = target_hypothesis_conf
                if best_dist is not None and best_dist <= 2.5:
                    uncertainty.append("BALL_APPROACHED_TEAMMATE_WITHOUT_CONFIRMED_CONTROL")
                else:
                    uncertainty.append("NO_CONFIRMED_RECEIVER_ALONG_TRAJECTORY")
        else:
            status = ResolutionStatus.UNRESOLVED
            conf = 0.0
            uncertainty.append("NO_TEAMMATE_NEAR_POST_PASS_TRAJECTORY")

        # Direction from actor to endpoint
        direction_deg = None
        if actor_pos and target_endpoint:
            dx = target_endpoint[0] - actor_pos[0]
            dy = target_endpoint[1] - actor_pos[1]
            direction_deg = round(math.degrees(math.atan2(dy, dx)), 1)

        return ActualActionResolution(
            event_id=event_id,
            event_peak_frame=event_peak_frame,
            decision_frame=decision_frame,
            execution_frame=execution_frame,
            actor_track_id=actor_track_id,
            action_class=action_class,
            actual_option_type="PASS",
            actual_target_track_id=target_track_id,
            actual_target_status=status,
            target_hypothesis_track_id=target_hypothesis_tid,
            target_hypothesis_confidence=target_hypothesis_conf,
            target_hypothesis_evidence=target_hypothesis_ev,
            top_hypotheses=top_hypotheses,
            actual_direction_deg=direction_deg,
            actual_endpoint_x=round(target_endpoint[0], 2) if target_endpoint else None,
            actual_endpoint_y=round(target_endpoint[1], 2) if target_endpoint else None,
            resolution_status=status,
            resolution_confidence=conf,
            evidence=evidence,
            uncertainty_reasons=uncertainty,
        )

    elif is_drive:
        # Trace actor movement over post-decision window (drive execution start / commit frame)
        end_drive_f = min(last_frame, execution_frame + max(1, int(round(drive_horizon_s * fps))))
        future_pos = None
        for f in range(end_drive_f, execution_frame, -1):
            gs = gamestate_frames.get(f, {})
            ent = [e for e in gs.get("entities", []) if e.get("track_id") == actor_track_id]
            if ent and ent[0].get("pitch_x") is not None:
                future_pos = (float(ent[0]["pitch_x"]), float(ent[0]["pitch_y"]))
                break

        direction_deg = None
        dist_carried = 0.0
        if actor_pos and future_pos:
            dx = future_pos[0] - actor_pos[0]
            dy = future_pos[1] - actor_pos[1]
            dist_carried = math.hypot(dx, dy)
            direction_deg = round(math.degrees(math.atan2(dy, dx)), 1)
            status = ResolutionStatus.CONFIRMED if dist_carried >= 1.0 else ResolutionStatus.PROBABLE
            conf = 0.85
        else:
            status = ResolutionStatus.APPROXIMATE
            conf = 0.50

        return ActualActionResolution(
            event_id=event_id,
            event_peak_frame=event_peak_frame,
            decision_frame=decision_frame,
            execution_frame=execution_frame,
            actor_track_id=actor_track_id,
            action_class=action_class,
            actual_option_type="DRIVE",
            actual_target_track_id=None,
            actual_target_status=status,
            actual_direction_deg=direction_deg,
            actual_endpoint_x=round(future_pos[0], 2) if future_pos else None,
            actual_endpoint_y=round(future_pos[1], 2) if future_pos else None,
            resolution_status=status,
            resolution_confidence=conf,
            evidence={"distance_carried_m": round(dist_carried, 2), "timing_semantic": "drive_execution_start"},
            uncertainty_reasons=[],
        )

    else:
        return ActualActionResolution(
            event_id=event_id,
            event_peak_frame=event_peak_frame,
            decision_frame=decision_frame,
            execution_frame=execution_frame,
            actor_track_id=actor_track_id,
            action_class=action_class,
            actual_option_type="HOLD",
            actual_target_status=ResolutionStatus.APPROXIMATE,
            resolution_status=ResolutionStatus.APPROXIMATE,
            resolution_confidence=0.60,
            evidence={"reason": "DEFAULT_HOLD_CLASSIFICATION"},
            uncertainty_reasons=[],
        )


def map_actual_action_to_options(
    actual: ActualActionResolution,
    options: List[CandidateOption],
) -> Tuple[
    Optional[str],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[int],
    str,
    Optional[str],
    Optional[float],
]:
    """Map the resolved actual action to the candidate option set and compute value gap.
    
    If actual option cannot be confidently resolved (resolution_status != CONFIRMED):
    actual_option_id, actual_option_value, actual_option_rank, and value_gap remain strictly NULL!
    A provisional hypothesis option and gap may be provided if a target hypothesis exists.
    
    Returns:
        (actual_option_id, actual_option_value, highest_available_option_value, value_gap, actual_option_rank,
         actual_assessment_status, provisional_hypothesis_option_id, provisional_hypothesis_value_gap)
    """
    if not options:
        return None, None, None, None, None, "UNRESOLVED", None, None

    highest_opt = max(options, key=lambda o: o.option_value_score)
    highest_val = highest_opt.option_value_score

    # Check if actual action is CONFIRMED
    if actual.resolution_status == ResolutionStatus.CONFIRMED:
        matched_opt: Optional[CandidateOption] = None

        if actual.actual_option_type == "PASS" and actual.actual_target_track_id is not None:
            for opt in options:
                if opt.option_family == OptionFamily.PASS and opt.target_track_id == actual.actual_target_track_id:
                    matched_opt = opt
                    break
        elif actual.actual_option_type == "DRIVE" and actual.actual_direction_deg is not None:
            best_angle_diff = float("inf")
            for opt in options:
                if opt.option_family == OptionFamily.CARRY and opt.direction_deg is not None:
                    diff = abs((opt.direction_deg - actual.actual_direction_deg + 180) % 360 - 180)
                    if diff < best_angle_diff:
                        best_angle_diff = diff
                        matched_opt = opt
        elif actual.actual_option_type == "HOLD":
            for opt in options:
                if opt.option_family == OptionFamily.HOLD:
                    matched_opt = opt
                    break

        if matched_opt is not None:
            matched_opt.is_actual_choice = True
            actual_id = matched_opt.option_id
            actual_val = matched_opt.option_value_score
            actual_rank = matched_opt.option_rank
            value_gap = round(highest_val - actual_val, 4)
            return actual_id, actual_val, highest_val, value_gap, actual_rank, "CONFIRMED", None, None

    # If not CONFIRMED, check if there is a target hypothesis for PASS
    prov_opt_id: Optional[str] = None
    prov_gap: Optional[float] = None
    if actual.target_hypothesis_track_id is not None:
        for opt in options:
            if opt.option_family == OptionFamily.PASS and opt.target_track_id == actual.target_hypothesis_track_id:
                prov_opt_id = opt.option_id
                prov_gap = round(highest_val - opt.option_value_score, 4)
                break

    status_str = "HYPOTHESIS_DEPENDENT" if actual.resolution_status == ResolutionStatus.PROBABLE else "UNRESOLVED"
    # Authoritative option fields MUST remain None per Sections 7, 8, 10
    return None, None, highest_val, None, None, status_str, prov_opt_id, prov_gap
