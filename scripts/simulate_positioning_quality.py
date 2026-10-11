import json

with open("outputs/sample_match/gamestate/game_state.jsonl") as f:
    gs_lines = [json.loads(l) for l in f]

with open("outputs/sample_match/tactics/tactical_frames.jsonl") as f:
    tf_lines = [json.loads(l) for l in f]

sampled_frames = [f for f in range(0, 750, 5)] # 5 Hz sampling = 150 frames
event_frames = [22, 52, 126, 170, 300, 680, 706]
all_frames = sorted(list(set(sampled_frames + event_frames)))

print(f"Total sampled frames: {len(all_frames)}")

# Count physical players and coverage
counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
opp_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
total_opps = 0
excluded_ineligible = 0

for fid in all_frames:
    tf = tf_lines[fid]
    gs = gs_lines[fid]
    cov = tf["global_features"].get("coverage_quality", "HIGH")
    roster_imp = "ROSTER_COUNT_IMPLAUSIBLE" in tf.get("uncertainty", [])
    
    if cov == "LOW" or roster_imp:
        f_qual = "LOW"
    elif cov == "MEDIUM":
        f_qual = "MEDIUM"
    else:
        f_qual = "HIGH"
    counts[f_qual] += 1
    
    for ent in gs.get("entities", []):
        if ent.get("class_name") in ("player", "goalkeeper"):
            if not ent.get("tactical_analysis_eligible"):
                excluded_ineligible += 1
                continue
            opp_counts[f_qual] += 1
            total_opps += 1

print(f"Frame quality breakdown: {counts}")
print(f"Opportunity quality breakdown: {opp_counts}")
print(f"Total valid opportunities: {total_opps}, Excluded duplicate/ineligible tracks: {excluded_ineligible}")
