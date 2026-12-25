import json
from pathlib import Path

actions = [json.loads(line) for line in open('outputs/sample_match/actions/operational_action_spots.jsonl', encoding='utf-8') if line.strip()]
pos_states = [json.loads(line) for line in open('outputs/sample_match/possession/possession_states.jsonl', encoding='utf-8') if line.strip()]
gs_frames = [json.loads(line) for line in open('outputs/sample_match/gamestate/game_state.jsonl', encoding='utf-8') if line.strip()]
ball_traj = [json.loads(line) for line in open('outputs/sample_match/possession/ball_trajectory.jsonl', encoding='utf-8') if line.strip()]

print(f"Total operational actions: {len(actions)}")

for act in actions:
    eid = act['event_id']
    fid = act['frame_id']
    aclass = act['action_class']
    team = act.get('team_label')
    op_status = act.get('operational_status')

    print("=" * 60)
    print(f"Event: {eid} | Frame: F{fid:03d} ({fid*0.04:.2f}s) | Action: {aclass} | Team: {team} | Status: {op_status}")
    print("-" * 60)

    # Sample -0.40s (-10f), -0.20s (-5f), event (0f), +0.20s (+5f), +0.40s (+10f)
    offsets = [-10, -5, 0, 5, 10]
    for off in offsets:
        target_f = fid + off
        if 0 <= target_f < len(pos_states):
            ps = pos_states[target_f]
            traj = ball_traj[target_f]
            gf = gs_frames[target_f]
            bx = traj.get('x_filtered')
            by = traj.get('y_filtered')

            ents = gf.get('entities', [])
            # Find closest players to ball
            p_dists = []
            if bx is not None and by is not None:
                for e in ents:
                    if e.get('tactical_analysis_eligible') and e.get('pitch_x') is not None:
                        d = ((e['pitch_x'] - bx)**2 + (e['pitch_y'] - by)**2)**0.5
                        p_dists.append((e['track_id'], e.get('team_label'), e.get('class_name'), round(d, 2)))
            p_dists.sort(key=lambda x: x[3])

            p_ctrl = f"T{ps.get('player_track_id')}" if ps.get('player_track_id') else "None"
            print(f"  {off*0.04:+5.2f}s (F{target_f:03d}): State={ps.get('state_type')} | PossTeam={ps.get('team_label')} | PossPlayer={p_ctrl} | BallSpeed={traj.get('speed_mps')} | Top3Near={p_dists[:3]}")
