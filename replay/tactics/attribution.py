"""Action actor attribution logic with strict Stage 8 identity safety constraints."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional
from replay.schemas.tactics import ActionActorAttribution, ActorAttributionStatus, TacticalUncertaintyReason
from replay.schemas.possession import PossessionStateType
from replay.tactics.config import TacticsConfig


def attribute_action_actors(
    operational_actions: List[Dict[str, Any]],
    possession_states: List[Dict[str, Any]],
    gamestate_frames: List[Dict[str, Any]],
    config: TacticsConfig,
    trajectory_points: Optional[List[Dict[str, Any]]] = None,
) -> List[ActionActorAttribution]:
    """Assign player actor to each Stage 7 operational action spot using pre-action possession evidence."""
    attributions: List[ActionActorAttribution] = []

    # Index inputs by frame_id for robust lookup across full runs and partial test slices
    poss_by_frame = {p.get("frame_id", idx): p for idx, p in enumerate(possession_states)}
    traj_by_frame = {t.get("frame_id", idx): t for idx, t in enumerate(trajectory_points)} if trajectory_points else {}
    gs_by_frame = {g.get("frame_id", idx): g for idx, g in enumerate(gamestate_frames)}

    for act in operational_actions:
        event_id = act.get("event_id", "")
        f_id = act.get("frame_id", 0)
        ts_ms = act.get("timestamp_ms", 0)
        action_class = act.get("action_class", "")
        team_label = act.get("team_label")
        op_status = act.get("operational_status", "REVIEW")

        uncertainties: List[str] = []
        evidence: Dict[str, Any] = {
            "operational_status": op_status,
            "action_confidence": act.get("action_confidence"),
            "stage7_team_label": team_label,
        }

        # 1. Inspect Stage 8 possession states in pre-action window [-0.40s, 0.0s] (10 frames)
        pre_frames = [poss_by_frame[f] for f in range(f_id - 10, f_id + 1) if f in poss_by_frame]
        
        # Check carrier observations
        carrier_candidates = [p["player_track_id"] for p in pre_frames if p.get("player_track_id") is not None]
        unresolved_team_frames = [p for p in pre_frames if p.get("state_type") == "TEAM_CONTROLLED_UNRESOLVED_PLAYER"]
        loose_or_flight_frames = [p for p in pre_frames if p.get("state_type") in ("LOOSE_BALL", "IN_FLIGHT")]

        curr_state = poss_by_frame.get(f_id, {})
        evidence["possession_state_at_event"] = curr_state.get("state_type")
        evidence["stage8_player_at_event"] = curr_state.get("player_track_id")
        evidence["stage8_team_at_event"] = curr_state.get("team_label")

        # 2. Check entities and ball at action frame
        gs_frame = gs_by_frame.get(f_id, {})
        frame_entities = gs_frame.get("entities", [])

        # Robust ball position: prefer trajectory_points then game_state
        bx, by = None, None
        tp = traj_by_frame.get(f_id)
        if tp:
            bx = tp.get("x_filtered") or tp.get("x_raw")
            by = tp.get("y_filtered") or tp.get("y_raw")
        if bx is None and gs_frame.get("ball"):
            b_info = gs_frame["ball"]
            if b_info.get("pitch_position"):
                bx, by = b_info["pitch_position"][0], b_info["pitch_position"][1]
            elif b_info.get("pitch_x") is not None:
                bx, by = b_info["pitch_x"], b_info.get("pitch_y", 0.0)

        # Calculate distances of all tactical players to ball at event frame
        player_ball_dists = []
        if bx is not None and by is not None:
            for ent in frame_entities:
                if ent.get("tactical_analysis_eligible") and ent.get("pitch_x") is not None:
                    ex, ey = ent["pitch_x"], ent["pitch_y"]
                    d = math.hypot(ex - bx, ey - by)
                    player_ball_dists.append((ent["track_id"], ent.get("team_label"), d, ent))
        player_ball_dists.sort(key=lambda x: x[2])

        nearest_track_id = player_ball_dists[0][0] if player_ball_dists else None
        nearest_track_team = player_ball_dists[0][1] if player_ball_dists else None
        nearest_ball_dist = player_ball_dists[0][2] if player_ball_dists else None

        evidence["nearest_player_track_id"] = nearest_track_id
        evidence["nearest_player_distance_m"] = round(nearest_ball_dist, 2) if nearest_ball_dist is not None else None

        # 3. Separate Stage 7 authoritative team from local context team
        stage7_team = act.get("team_label")
        stage7_status = act.get("team_mapping_status")

        local_context_team = None
        local_context_team_conf = None
        local_context_team_ev = None

        if curr_state.get("team_label"):
            local_context_team = curr_state.get("team_label")
            local_context_team_conf = 0.85
            local_context_team_ev = f"Stage 8 possession at event frame is {curr_state.get('state_type')} ({local_context_team})"
        else:
            pre_teams = [p.get("team_label") for p in pre_frames if p.get("team_label")]
            if pre_teams:
                from collections import Counter
                mc_team, mc_cnt = Counter(pre_teams).most_common(1)[0]
                local_context_team = mc_team
                local_context_team_conf = round(mc_cnt / max(1, len(pre_frames)), 2)
                local_context_team_ev = f"Stage 8 pre-action window control ({mc_cnt}/{len(pre_frames)} frames) belongs to {mc_team}"
            elif stage7_team:
                local_context_team = stage7_team
                local_context_team_conf = act.get("team_mapping_confidence", 0.90)
                local_context_team_ev = f"Stage 7 mapped team: {stage7_team}"
            else:
                local_context_team = None
                local_context_team_conf = None
                local_context_team_ev = "No unambiguous team identified in Stage 7 or local Stage 8 context"

        evidence["stage7_team_label"] = stage7_team
        evidence["stage7_team_mapping_status"] = stage7_status
        evidence["local_context_team"] = local_context_team
        evidence["local_context_team_confidence"] = local_context_team_conf
        evidence["local_context_team_evidence"] = local_context_team_ev

        effective_eval_team = stage7_team or local_context_team
        depended_on_local_team = False

        status = ActorAttributionStatus.UNRESOLVED
        actor_id: Optional[int] = None
        actor_conf = 0.0

        from collections import Counter
        carrier_counts = Counter(carrier_candidates)
        top_carrier, top_carrier_count = carrier_counts.most_common(1)[0] if carrier_counts else (None, 0)
        has_stable_pre_control = (top_carrier_count >= 3)

        # Check if pre-action controller had stable control immediately before event
        if has_stable_pre_control and top_carrier is not None:
            cand_ent_matches = [p for p in player_ball_dists if p[0] == top_carrier]
            cand_dist = cand_ent_matches[0][2] if cand_ent_matches else None
            cand_team = cand_ent_matches[0][1] if cand_ent_matches else None

            # Fallback if ball wasn't observed / player_ball_dists is empty
            if not cand_ent_matches:
                for ent in frame_entities:
                    if ent.get("track_id") == top_carrier:
                        cand_team = ent.get("team_label")
                        cand_dist = 0.5  # nominal proximity
                        cand_ent_matches = [(top_carrier, cand_team, cand_dist, ent)]
                        break

            team_consistent = (effective_eval_team is None) or (cand_team == effective_eval_team)

            # Max allowed distance at event: 2.0m for general actions, 2.5m for release passes where ball is already separating
            max_dist_allowed = 2.5 if action_class in ("PASS", "HIGH_PASS", "CROSS", "SHOT") else config.max_actor_ball_distance_m

            if cand_dist is not None and cand_dist <= max_dist_allowed and team_consistent:
                cand_ent = cand_ent_matches[0][3]
                actor_id = top_carrier
                if stage7_team is None and local_context_team is not None:
                    depended_on_local_team = True
                    uncertainties.append(TacticalUncertaintyReason.INFERRED_LOCAL_TEAM_CONTEXT.value)
                    status = ActorAttributionStatus.PROBABLE
                    actor_conf = 0.70
                    evidence["decision_rationale"] = f"Pre-action controller T{top_carrier} ({top_carrier_count} frames) verified via inferred local team context ({local_context_team})"
                elif cand_ent.get("metadata", {}).get("is_track_gap") or cand_ent.get("prediction_age_frames", 0) > 0:
                    status = ActorAttributionStatus.PROBABLE
                    actor_conf = 0.72
                    uncertainties.append(TacticalUncertaintyReason.TRACK_GAP.value)
                    evidence["decision_rationale"] = f"Pre-action controller T{top_carrier} ({top_carrier_count} frames) close to ball ({cand_dist:.2f}m) with minor track uncertainty"
                else:
                    status = ActorAttributionStatus.CONFIRMED if op_status == "ACCEPT" else ActorAttributionStatus.PROBABLE
                    actor_conf = 0.90 if op_status == "ACCEPT" else 0.78
                    evidence["decision_rationale"] = f"Pre-action controller T{top_carrier} confirmed across {top_carrier_count} frames (dist={cand_dist:.2f}m)"
            elif team_consistent:
                status = ActorAttributionStatus.PROBABLE
                actor_id = top_carrier
                actor_conf = 0.60
                uncertainties.append(TacticalUncertaintyReason.NO_LOCAL_BALL_SUPPORT.value)
                evidence["decision_rationale"] = f"Pre-action controller T{top_carrier} ({top_carrier_count} frames), separated from ball ({cand_dist}m)"
            else:
                actor_id = None
                actor_conf = 0.40
                status = ActorAttributionStatus.TEAM_ONLY if stage7_team else ActorAttributionStatus.UNRESOLVED
                uncertainties.append(TacticalUncertaintyReason.PLAYER_ID_UNSTABLE.value)

        elif curr_state.get("state_type") == "TEAM_CONTROLLED_UNRESOLVED_PLAYER" or len(unresolved_team_frames) >= 2:
            actor_id = None
            actor_conf = 0.50
            status = ActorAttributionStatus.TEAM_ONLY if stage7_team else ActorAttributionStatus.UNRESOLVED
            uncertainties.extend([
                TacticalUncertaintyReason.TEAM_ONLY_POSSESSION.value,
                TacticalUncertaintyReason.PLAYER_ID_UNSTABLE.value,
            ])
            evidence["decision_rationale"] = "Stage 8 possession is TEAM_CONTROLLED_UNRESOLVED_PLAYER without pre-event player control; player identity protected"

        else:
            # No pre-action player controller: check nearest player geometry conservatively
            if nearest_ball_dist is not None and nearest_ball_dist <= 1.20:
                second_dist = player_ball_dists[1][2] if len(player_ball_dists) > 1 else 99.0
                margin = second_dist - nearest_ball_dist

                if margin >= 1.0 and (effective_eval_team is None or nearest_track_team == effective_eval_team):
                    actor_id = nearest_track_id
                    if stage7_team is None and local_context_team is not None:
                        depended_on_local_team = True
                        uncertainties.append(TacticalUncertaintyReason.INFERRED_LOCAL_TEAM_CONTEXT.value)
                    status = ActorAttributionStatus.PROBABLE
                    actor_conf = 0.65
                    evidence["decision_rationale"] = f"Unambiguous nearest player T{nearest_track_id} ({nearest_ball_dist:.2f}m, margin {margin:.2f}m)"
                else:
                    actor_id = None
                    actor_conf = 0.45
                    status = ActorAttributionStatus.TEAM_ONLY if stage7_team else ActorAttributionStatus.UNRESOLVED
                    uncertainties.append(TacticalUncertaintyReason.MULTIPLE_ACTOR_CANDIDATES.value)
                    evidence["decision_rationale"] = f"Multiple competing candidates near ball (d1={nearest_ball_dist:.2f}m, d2={second_dist:.2f}m)"
            else:
                actor_id = None
                actor_conf = 0.35
                status = ActorAttributionStatus.TEAM_ONLY if stage7_team else ActorAttributionStatus.UNRESOLVED
                uncertainties.append(TacticalUncertaintyReason.NO_LOCAL_BALL_SUPPORT.value)
                evidence["decision_rationale"] = "No player sufficiently close to ball at action event"

        # Final check: if action is a REVIEW event, cap confidence
        if op_status == "REVIEW" and status == ActorAttributionStatus.CONFIRMED:
            status = ActorAttributionStatus.PROBABLE
            actor_conf = min(0.75, actor_conf)

        evidence["actor_attribution_depended_on_inferred_local_team"] = depended_on_local_team

        attribution = ActionActorAttribution(
            event_id=event_id,
            frame_id=f_id,
            timestamp_ms=ts_ms,
            action_class=action_class,
            team_label=stage7_team,  # Strictly Stage 7 authoritative team; never overwritten
            stage7_team_label=stage7_team,
            stage7_team_mapping_status=stage7_status,
            local_context_team=local_context_team,
            local_context_team_confidence=local_context_team_conf,
            local_context_team_evidence=local_context_team_ev,
            actor_track_id=actor_id,
            actor_confidence=round(actor_conf, 2),
            attribution_status=status,
            evidence=evidence,
            uncertainty_reasons=uncertainties,
        )
        attributions.append(attribution)

    return attributions
