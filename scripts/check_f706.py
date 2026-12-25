import json, math
with open('outputs/sample_match/gamestate/game_state.jsonl') as f:
    frames = {json.loads(line)['frame_id']: json.loads(line) for line in f if line.strip()}
b706 = frames[706]['ball']
print("F706 ball:", b706['pitch_x'], b706['pitch_y'])
for off in range(1, 16):
    b = frames.get(706 + off, {}).get('ball', {})
    if b.get('pitch_x') is not None:
        disp = math.hypot(b['pitch_x'] - b706['pitch_x'], b['pitch_y'] - b706['pitch_y'])
        px, py = b['pitch_x'], b['pitch_y']
        is_pred = b.get('is_predicted')
        print(f"+{off}f (F{706+off}): pitch=({px:.2f}, {py:.2f}) disp={disp:.2f}m pred={is_pred}")
