import sys
sys.path.insert(0, ".")
import json
from pathlib import Path

from replay.possession.config import PossessionConfig
from replay.possession.trajectory import reconstruct_ball_trajectory
from replay.possession.detector import infer_possession_states, extract_possession_segments
from replay.schemas.possession import BallTrajectoryPoint, PossessionState, PossessionSegment, PossessionStateType, TransitionType

cfg = PossessionConfig()
frames = [json.loads(l) for l in open("outputs/sample_match/gamestate/game_state.jsonl")]
actions = [json.loads(l) for l in open("outputs/sample_match/actions/operational_action_spots.jsonl")]

# 1. Trajectory determinism
trajs_recomp, _ = reconstruct_ball_trajectory(frames, cfg)
trajs_canon = [BallTrajectoryPoint.model_validate_json(l) for l in open("outputs/sample_match/possession/ball_trajectory.jsonl")]

traj_matches = 0
for r, c in zip(trajs_recomp, trajs_canon):
    if (r.frame_id == c.frame_id and
        r.x_filtered == c.x_filtered and
        r.y_filtered == c.y_filtered and
        r.speed_mps == c.speed_mps and
        r.trajectory_quality == c.trajectory_quality):
        traj_matches += 1
print(f"trajectory determinism: {traj_matches} / {len(trajs_canon)}")

# 2. Possession determinism
states_recomp = infer_possession_states(frames, trajs_recomp, actions, cfg)
states_canon = [PossessionState.model_validate_json(l) for l in open("outputs/sample_match/possession/possession_states.jsonl")]

pos_matches = 0
for r, c in zip(states_recomp, states_canon):
    if (r.frame_id == c.frame_id and
        r.state_type == c.state_type and
        r.team_label == c.team_label and
        r.player_track_id == c.player_track_id and
        r.transition_type == c.transition_type):
        pos_matches += 1
print(f"possession determinism: {pos_matches} / {len(states_canon)}")

# 3. Segment-state consistency
segs_canon = [PossessionSegment.model_validate(d) for d in json.load(open("outputs/sample_match/possession/possession_segments.json"))]
expanded = [None] * len(states_canon)
for seg in segs_canon:
    for f in range(seg.start_frame, seg.end_frame + 1):
        expanded[f] = seg

seg_matches = 0
for f in range(len(states_canon)):
    st = states_canon[f]
    sg = expanded[f]
    if sg is not None and st.state_type == sg.state_type and st.team_label == sg.team_label and st.player_track_id == sg.player_track_id:
        seg_matches += 1
print(f"segment-state consistency: {seg_matches} / {len(states_canon)}")

# 4. State/team semantic invariant
inv_violations = 0
for s in states_canon:
    if s.state_type == PossessionStateType.PLAYER_CONTROLLED:
        if s.team_label is None or s.player_track_id is None:
            inv_violations += 1
    elif s.state_type == PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER:
        if s.team_label is None or s.player_track_id is not None:
            inv_violations += 1
    elif s.state_type in (PossessionStateType.LOOSE_BALL, PossessionStateType.IN_FLIGHT, PossessionStateType.OUT_OF_PLAY, PossessionStateType.UNKNOWN):
        if s.team_label is not None or s.player_track_id is not None:
            inv_violations += 1
print(f"state/team semantic invariant violations: {inv_violations}")

# 5. Invalid motion frames in PLAYER_CONTROLLED
invalid_pc = [s for s in states_canon if s.state_type == PossessionStateType.PLAYER_CONTROLLED and not s.evidence.relative_motion_valid]
print(f"PLAYER_CONTROLLED frames with invalid motion AFTER policy: {len(invalid_pc)}")

# 6. Turnovers AFTER
turnovers = [s for s in states_canon if s.transition_type == TransitionType.TEAM_TURNOVER]
print(f"Total turnovers AFTER: {len(turnovers)}")
for t in turnovers:
    ev = t.metadata.get("turnover_evidence", {})
    print(f"  first_evidence_frame: {ev.get('first_evidence_frame')}, confirmation_frame: {ev.get('confirmation_frame')}, previous_team: {ev.get('previous_team')}, new_team: {ev.get('new_team')}, evidence_quality: {ev.get('evidence_quality')}")

# 7. F679 & F742
s679 = states_canon[679]
print(f"F679: final state: {s679.state_type.value}, team: {s679.team_label}, player: {s679.player_track_id}, uncert: {s679.uncertainty_reasons}")

s742 = states_canon[742]
s743 = states_canon[743]
t742_ev = s743.metadata.get("turnover_evidence", {})
print(f"F742: first evidence frame: {t742_ev.get('first_evidence_frame')}, confirmation frame: {t742_ev.get('confirmation_frame')}, final team: {s742.team_label}, reset status: {s742.metadata.get('filter_reset')}")

# 8. Distribution & Segment count
dist = {}
for s in states_canon:
    dist[s.state_type.value] = dist.get(s.state_type.value, 0) + 1
print(f"final state distribution: {dist}")
print(f"final segment count: {len(segs_canon)}")
