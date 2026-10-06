import json
with open('outputs/sample_match/actions/operational_action_spots.jsonl') as f:
    spots = [json.loads(line) for line in f]
targets = [300, 448, 730, 364, 408]
for fid in targets:
    s = next(s for s in spots if s['frame_id'] == fid)
    t_s = s['timestamp_ms'] / 1000.0
    print(f"F{fid} ({t_s:.2f}s) {s['action_class']}:")
    print(f"  confidence_tier: {s['confidence_tier']}")
    print(f"  ball_evidence_status: {s['ball_evidence_status']}")
    print(f"  kinematic_support_status: {s['kinematic_support_status']}")
    print(f"  operational_status: {s['operational_status']}")
    print(f"  team_mapping_evidence_quality: {s.get('team_mapping_evidence_quality')}")
    print()
