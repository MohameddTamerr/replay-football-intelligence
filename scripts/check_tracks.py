import json

with open("outputs/sample_match_baseline_c/tracking/tracklets.json") as f:
    data = json.load(f)

for t in data:
    if t["track_id"] in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        print(f"T{t['track_id']:03d}: start={t['start_frame']}, end={t['end_frame']}, obs={t['observation_count']}, class={t['class_name']}")
