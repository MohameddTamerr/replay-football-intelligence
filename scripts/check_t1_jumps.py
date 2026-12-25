import json

tracks_by_f = {}
with open("outputs/sample_match_baseline_c/tracking/tracks.jsonl") as f:
    for line in f:
        data = json.loads(line)
        tracks_by_f[data["frame_id"]] = data["tracks"]

# Find where T001 jumps
for f in range(749):
    obs1 = next((o for o in tracks_by_f.get(f, []) if o["track_id"] == 1), None)
    obs2 = next((o for o in tracks_by_f.get(f + 1, []) if o["track_id"] == 1), None)
    if obs1 and obs2:
        b1 = obs1["bbox"]
        b2 = obs2["bbox"]
        c1 = ((b1["x1"] + b1["x2"])/2, (b1["y1"] + b1["y2"])/2)
        c2 = ((b2["x1"] + b2["x2"])/2, (b2["y1"] + b2["y2"])/2)
        dist = ((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)**0.5
        if dist > 80:
            print(f"T001 jump at frame {f}->{f+1}: {dist:.1f}px, is_pred1={obs1['is_predicted']}, is_pred2={obs2['is_predicted']}, kit_dist={obs2['metadata'].get('kit_distance')}")
