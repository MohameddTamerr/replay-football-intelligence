import json
with open('outputs/sample_match/actions/action_reliability.jsonl') as f:
    spots = [json.loads(line) for line in f]
rev = [s for s in spots if 0.15 <= s['action_confidence'] < 0.25]
print("Review tier spots in action_reliability.jsonl:")
for s in rev:
    print(s['event_id'], s['frame_id'], s['timestamp_ms']/1000.0, s['action_class'], s['action_confidence'])
