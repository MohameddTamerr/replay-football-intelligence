import json
with open('outputs/sample_match/gamestate/game_state.jsonl') as f:
    frames = {json.loads(line)['frame_id']: json.loads(line) for line in f if line.strip()}
b_events = [22, 52, 126, 170, 300, 448, 680, 706, 730]
for fid in b_events:
    preds = [frames.get(f, {}).get('ball', {}).get('is_predicted') for f in range(fid-8, fid+9)]
    peak_pred = frames[fid].get('ball', {}).get('is_predicted')
    print(f"F{fid:03d}: peak_pred={peak_pred}, true_in_window={preds.count(True)}/17")
