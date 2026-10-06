import json

with open("outputs/sample_match/gamestate/game_state.jsonl") as f:
    frames = {json.loads(l)["frame_id"]: json.loads(l) for l in f if l.strip()}

b_events = [22, 52, 126, 170, 300, 448, 680, 706, 730]
print("Baseline B Events Ball Status:")
for fid in b_events:
    gs = frames.get(fid)
    if not gs:
        print(f"F{fid}: NO GAMESTATE")
        continue
    b = gs.get("ball", {})
    center = b.get("image_center")
    bbox = b.get("image_bbox")
    is_pred = b.get("is_predicted")
    status = "PREDICTED" if is_pred else "OBSERVED"
    print(f"F{fid:03d}: center={center}, bbox={bbox}, status={status}")

print("\nOffsets (-8, -4, 0, +4, +8) Ball Availability:")
for fid in b_events:
    for off in [-8, -4, 0, 4, 8]:
        target_f = fid + off
        gs = frames.get(target_f)
        b = gs.get("ball", {}) if gs else {}
        center = b.get("image_center")
        is_pred = b.get("is_predicted")
        status = "PRED" if is_pred else "OBS"
        # print first failure or summary
        if not center:
            print(f"MISSING BALL: F{fid} offset {off} (F{target_f})")
print("Offsets check done.")
