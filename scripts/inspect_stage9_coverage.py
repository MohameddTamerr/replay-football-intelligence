import json

with open("outputs/sample_match/tactics/tactical_frames.jsonl") as f:
    tf_lines = [json.loads(line) for line in f]

cov_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
roster_implausible_frames = []
for tf in tf_lines:
    cov = tf["global_features"]["coverage_quality"]
    cov_counts[cov] = cov_counts.get(cov, 0) + 1
    if "ROSTER_COUNT_IMPLAUSIBLE" in tf.get("uncertainty", []):
        roster_implausible_frames.append(tf["frame_id"])

print("Stage 9 Coverage Quality across 750 frames:")
print(cov_counts)
print(f"Roster implausible frames ({len(roster_implausible_frames)}): {roster_implausible_frames[:20]}")
