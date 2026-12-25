import json

with open("outputs/sample_match_baseline_c/tracking/tracks.jsonl") as f:
    for line in f:
        data = json.loads(line)
        if data["frame_id"] in [8, 9, 10, 11]:
            t1 = [t for t in data["tracks"] if t["track_id"] == 1]
            print(f"Frame {data['frame_id']}:", t1)
