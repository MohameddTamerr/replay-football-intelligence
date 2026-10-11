import sys
sys.path.insert(0, ".")
import json
from outputs.validation.stage_08.test_turnovers_sim import (
    smoothed, cfg, actions, frames
)
from replay.possession.detector import extract_possession_segments
from replay.schemas.possession import PossessionStateType, TransitionType

segments = extract_possession_segments(smoothed, actions, cfg)
print(f"Total segments: {len(segments)}")

# Verify segment-state consistency
expanded = [None] * len(smoothed)
for seg in segments:
    for f in range(seg.start_frame, seg.end_frame + 1):
        expanded[f] = seg

mismatches = 0
for f in range(len(smoothed)):
    st = smoothed[f]
    sg = expanded[f]
    if sg is None or st.state_type != sg.state_type or st.team_label != sg.team_label or st.player_track_id != sg.player_track_id:
        mismatches += 1
print(f"Segment-state mismatches: {mismatches} / {len(smoothed)}")

# Invariants check:
# PLAYER_CONTROLLED: team_label is not None, player_track_id is not None
# TEAM_CONTROLLED_UNRESOLVED_PLAYER: team_label is not None, player_track_id is None
# LOOSE_BALL: team_label is None, player_track_id is None
# IN_FLIGHT: team_label is None, player_track_id is None
# OUT_OF_PLAY: team_label is None, player_track_id is None
# UNKNOWN: team_label is None, player_track_id is None
inv_violations = 0
for s in smoothed:
    if s.state_type == PossessionStateType.PLAYER_CONTROLLED:
        if s.team_label is None or s.player_track_id is None:
            inv_violations += 1
    elif s.state_type == PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER:
        if s.team_label is None or s.player_track_id is not None:
            inv_violations += 1
    elif s.state_type in (PossessionStateType.LOOSE_BALL, PossessionStateType.IN_FLIGHT, PossessionStateType.OUT_OF_PLAY, PossessionStateType.UNKNOWN):
        if s.team_label is not None or s.player_track_id is not None:
            inv_violations += 1
print(f"State/team semantic invariant violations: {inv_violations}")

# Distribution
counts = {}
for s in smoothed:
    counts[s.state_type.value] = counts.get(s.state_type.value, 0) + 1
print("State distribution:", counts)
