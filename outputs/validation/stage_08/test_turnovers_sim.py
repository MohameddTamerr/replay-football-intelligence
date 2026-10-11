import sys
sys.path.insert(0, ".")
import json
from outputs.validation.stage_08.audit_scratch import (
    frames, trajs, actions, cfg, infer_possession_states_tested, apply_temporal_hysteresis
)
from replay.schemas.possession import PossessionStateType, TransitionType

raw_states = infer_possession_states_tested(frames, trajs, actions, cfg)
smoothed = apply_temporal_hysteresis(raw_states, cfg, actions)

# Add filter_reset flag to metadata for test
for i, s in enumerate(smoothed):
    t_pt = trajs[i]
    is_reset = "FILTER_RESET" in (t_pt.flags or []) or t_pt.metadata.get("filter_reset", False)
    s.metadata["filter_reset"] = is_reset

def classify_transitions_tested(states):
    last_possessing_team = None
    pending_turnover = None

    reset_frames = {i for i, s in enumerate(states) if s.metadata.get("filter_reset", False)}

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
                curr.evidence.relative_motion_invalid_reason == "PROJECTION_DISCONTINUITY" or
                curr.evidence.ball_speed_mps is None
            )
            if curr.team_label == pending_turnover["new_team"] and not is_disc:
                # Confirmed!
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
                    curr.evidence.relative_motion_invalid_reason == "PROJECTION_DISCONTINUITY" or
                    curr.evidence.ball_speed_mps is None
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
                    curr.evidence.relative_motion_invalid_reason == "PROJECTION_DISCONTINUITY" or
                    curr.evidence.ball_speed_mps is None
                )
                if is_disc:
                    # Pending turnover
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

        else:
            curr.transition_type = TransitionType.UNKNOWN_TRANSITION

classify_transitions_tested(smoothed)

# Find all turnovers
tos = [s for s in smoothed if s.transition_type == TransitionType.TEAM_TURNOVER]
print(f"Total turnovers detected: {len(tos)}")
for s in tos:
    ev = s.metadata.get("turnover_evidence", {})
    print(f"Frame {s.frame_id}: {ev}")

print(f"F742 transition: {smoothed[742].transition_type.value}, pending={smoothed[742].metadata.get('pending_team_change')}")
print(f"F743 transition: {smoothed[743].transition_type.value}")
