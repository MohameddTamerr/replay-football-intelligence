import json

with open("outputs/sample_match/decisions/decision_opportunities.jsonl") as f:
    opps = [json.loads(l) for l in f]

for o in opps:
    if o.get("actor_track_id"):
        print(f"\n=== Event {o['event_id']} (Decision F{o['decision_frame']}, Actor T{o['actor_track_id']}) ===")
        for c in o["receiver_census"]:
            print(f"Track T{c['track_id']:03d}: elig={c['receiver_eligible']} pass_gen={c['canonical_pass_option_generated']} reason={c['rejection_reason']}")
