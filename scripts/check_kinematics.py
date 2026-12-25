import json
import math
import sys

with open('outputs/sample_match/gamestate/game_state.jsonl') as f:
    frames = {json.loads(line)['frame_id']: json.loads(line) for line in f if line.strip()}

b_events = [
    (22, 'DRIVE'),
    (52, 'PASS'),
    (126, 'PASS'),
    (170, 'DRIVE'),
    (300, 'PASS'),
    (448, 'DRIVE'),
    (680, 'PASS'),
    (706, 'PASS'),
    (730, 'DRIVE')
]

print("Event | Class | Peak Ball Pred | d0 (m) | d1 (m) (after +0.32s) | Separation (d1 - d0) | Ball Disp (m)")
print("-" * 90)

for fid, cls_name in b_events:
    gs0 = frames.get(fid)
    gs_post = frames.get(fid + 8)
    b0 = gs0.get('ball', {})
    b1 = gs_post.get('ball', {}) if gs_post else {}
    b0_pt = (b0.get('pitch_x'), b0.get('pitch_y'))
    b1_pt = (b1.get('pitch_x'), b1.get('pitch_y'))
    b_disp = math.hypot(b1_pt[0] - b0_pt[0], b1_pt[1] - b0_pt[1]) if b0_pt[0] is not None and b1_pt[0] is not None else 0.0
    
    p0_dists = []
    for p in gs0.get('entities', []):
        if p.get('tactical_analysis_eligible') and p.get('pitch_x') is not None and b0_pt[0] is not None:
            p0_dists.append((math.hypot(p['pitch_x'] - b0_pt[0], p['pitch_y'] - b0_pt[1]), p['track_id']))
    p0_dists.sort()
    
    p_id = p0_dists[0][1] if p0_dists else None
    d0 = p0_dists[0][0] if p0_dists else 999.0
    d1 = 999.0
    if gs_post and p_id:
        for p in gs_post.get('entities', []):
            if p.get('track_id') == p_id and p.get('pitch_x') is not None and b1_pt[0] is not None:
                d1 = math.hypot(p['pitch_x'] - b1_pt[0], p['pitch_y'] - b1_pt[1])
                break
    sep = d1 - d0 if d1 < 900 else 0.0
    is_pred = b0.get('is_predicted', False)
    print(f"F{fid:03d}  | {cls_name:<5} | {str(is_pred):<14} | {d0:<6.2f} | {d1:<21.2f} | {sep:<20.2f} | {b_disp:.2f}")

print("\nNear-Threshold Baseline A Events:")
near_a = [
    (364, 'PASS'),
    (408, 'PASS'),
    (606, 'DRIVE'),
    (562, 'HIGH_PASS'),
]
for fid, cls_name in near_a:
    gs0 = frames.get(fid)
    gs_post = frames.get(fid + 8)
    b0 = gs0.get('ball', {})
    b1 = gs_post.get('ball', {}) if gs_post else {}
    b0_pt = (b0.get('pitch_x'), b0.get('pitch_y'))
    b1_pt = (b1.get('pitch_x'), b1.get('pitch_y'))
    b_disp = math.hypot(b1_pt[0] - b0_pt[0], b1_pt[1] - b0_pt[1]) if b0_pt[0] is not None and b1_pt[0] is not None else 0.0
    p0_dists = []
    for p in gs0.get('entities', []):
        if p.get('tactical_analysis_eligible') and p.get('pitch_x') is not None and b0_pt[0] is not None:
            p0_dists.append((math.hypot(p['pitch_x'] - b0_pt[0], p['pitch_y'] - b0_pt[1]), p['track_id']))
    p0_dists.sort()
    p_id = p0_dists[0][1] if p0_dists else None
    d0 = p0_dists[0][0] if p0_dists else 999.0
    d1 = 999.0
    if gs_post and p_id:
        for p in gs_post.get('entities', []):
            if p.get('track_id') == p_id and p.get('pitch_x') is not None and b1_pt[0] is not None:
                d1 = math.hypot(p['pitch_x'] - b1_pt[0], p['pitch_y'] - b1_pt[1])
                break
    sep = d1 - d0 if d1 < 900 else 0.0
    is_pred = b0.get('is_predicted', False)
    print(f"F{fid:03d}  | {cls_name:<9} | {str(is_pred):<14} | {d0:<6.2f} | {d1:<21.2f} | {sep:<20.2f} | {b_disp:.2f}")
