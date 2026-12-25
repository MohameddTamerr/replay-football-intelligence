import json

print("==================== ISSUE 1: F022 AUDIT ====================")
with open("outputs/sample_match/decisions/decision_opportunities.jsonl") as f:
    opps = [json.loads(l) for l in f]

for o in opps:
    if o.get("actor_track_id"):
        print(f"\nEvent {o['event_id']} (Decision F{o['decision_frame']}, Actor T{o['actor_track_id']}):")
        print(f"  actual_option_id: {o.get('actual_option_id')}")
        print(f"  actual_option_value: {o.get('actual_option_value')}")
        print(f"  actual_option_rank: {o.get('actual_option_rank')}")
        print(f"  highest_available_option_value: {o.get('highest_available_option_value')}")
        print(f"  value_gap: {o.get('value_gap')}")
        total_opts = len(o.get('candidate_options', []))
        print(f"  number_of_total_options: {total_opts}")
        
        sorted_opts = sorted(o['candidate_options'], key=lambda x: x['option_value_score'], reverse=True)
        if sorted_opts:
            print(f"  highest_option_id: {sorted_opts[0]['option_id']}")
            print(f"  highest_option_value: {sorted_opts[0]['option_value_score']}")
            for idx, opt in enumerate(sorted_opts, 1):
                if opt['option_id'] == o.get('actual_option_id'):
                    print(f"  sorted position: #{idx} (score={opt['option_value_score']}, stored rank={opt.get('option_rank')})")

print("\n==================== ISSUE 2: F052 & F300 AUDIT ====================")
with open("outputs/sample_match/decisions/actual_action_resolutions.jsonl") as f:
    res_list = [json.loads(l) for l in f]

for r in res_list:
    print(f"\nResolution Event {r['event_id']} (Peak F{r['event_peak_frame']}, Decision F{r['decision_frame']}):")
    print(f"  action_class: {r.get('action_class')}")
    print(f"  actual_target_track_id: {r.get('actual_target_track_id')}")
    print(f"  actual_target_status: {r.get('actual_target_status')}")
    print(f"  target_hypothesis_track_id: {r.get('target_hypothesis_track_id')}")
    print(f"  target_hypothesis_confidence: {r.get('target_hypothesis_confidence')}")
    print(f"  top_hypotheses: {r.get('top_hypotheses')}")
