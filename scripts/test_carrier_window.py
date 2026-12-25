import json
from pathlib import Path
from collections import Counter

actions = [json.loads(line) for line in open('outputs/sample_match/actions/operational_action_spots.jsonl', encoding='utf-8') if line.strip()]
pos_states = [json.loads(line) for line in open('outputs/sample_match/possession/possession_states.jsonl', encoding='utf-8') if line.strip()]
gs_frames = [json.loads(line) for line in open('outputs/sample_match/gamestate/game_state.jsonl', encoding='utf-8') if line.strip()]
ball_traj = [json.loads(line) for line in open('outputs/sample_match/possession/ball_trajectory.jsonl', encoding='utf-8') if line.strip()]

for act in actions:
    eid = act['event_id']
    fid = act['frame_id']
    aclass = act['action_class']
    team = act.get('team_label')
    op_status = act.get('operational_status')

    # Inspect pre-event window [-10 to 0 frames, i.e. -0.40s to 0s]
    pre_window = pos_states[max(0, fid - 10):fid + 1]
    player_ctrl_frames = [p for p in pre_window if p.get('state_type') == 'PLAYER_CONTROLLED']
    carrier_counts = Counter(p.get('player_track_id') for p in player_ctrl_frames if p.get('player_track_id') is not None)

    # Ball position from trajectory
    traj = ball_traj[fid]
    bx, by = traj.get('x_filtered'), traj.get('y_filtered')

    gf = gs_frames[fid]
    ents = {e['track_id']: e for e in gf.get('entities', []) if e.get('tactical_analysis_eligible')}

    # Check top carrier
    top_carrier = carrier_counts.most_common(1)[0][0] if carrier_counts else None
    top_count = carrier_counts.most_common(1)[0][1] if carrier_counts else 0

    dist_to_ball = None
    carrier_team = None
    if top_carrier is not None and top_carrier in ents and bx is not None and by is not None:
        e = ents[top_carrier]
        dist_to_ball = round(((e['pitch_x'] - bx)**2 + (e['pitch_y'] - by)**2)**0.5, 2)
        carrier_team = e.get('team_label')

    print(f"{eid} | F{fid:03d} | {aclass:9s} | OpStat: {op_status:6s} | TopCarrier: {top_carrier} (frames: {top_count}/11) | Dist: {dist_to_ball}m | Team: {carrier_team} vs {team} | CurrState: {pos_states[fid].get('state_type')}")
