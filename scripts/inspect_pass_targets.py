import json, math

# Load validated ball track, gamestate, and possession states
with open("outputs/sample_match/ball_reliability/validated_ball_track.jsonl") as f:
    ball_track = {json.loads(l)["frame_id"]: json.loads(l) for l in f}

with open("outputs/sample_match/gamestate/game_state.jsonl") as f:
    gs_frames = {json.loads(l)["frame_id"]: json.loads(l) for l in f}

with open("outputs/sample_match/possession/possession_states.jsonl") as f:
    poss_states = {json.loads(l)["frame_id"]: json.loads(l) for l in f}

for event_name, peak_f, dec_f, exec_f, actor_tid, team in [
    ("F052 PASS", 52, 49, 51, 30, "TEAM_A"),
    ("F300 PASS", 300, 300, 302, 88, "TEAM_A"),
]:
    print(f"\n==================== {event_name} (Actor T{actor_tid}) ====================")
    print(f"Decision frame: {dec_f}, Exec frame: {exec_f}")
    
    # Check ball trajectory for 30 frames after release
    print("Post-release ball frames:")
    for f in range(exec_f, exec_f + 25):
        b = ball_track.get(f, {})
        p = poss_states.get(f, {})
        print(f"  F{f:03d}: ball=({b.get('x')}, {b.get('y')}) status={b.get('final_status')} poss={p.get('possession_state')} ctrl={p.get('controlling_player_track_id')} team={p.get('controlling_team')}")

    # For each teammate, compute min distance to ball in the post-release window
    teammates = {}
    actor_gs = gs_frames.get(exec_f, {})
    for e in actor_gs.get("entities", []):
        if (e.get("team_label") == team or e.get("team") == team) and e.get("track_id") != actor_tid and e.get("tactical_analysis_eligible"):
            teammates[e["track_id"]] = (e.get("pitch_x"), e.get("pitch_y"))

    print(f"\nTeammate candidates at F{exec_f}: {list(teammates.keys())}")
    
    cand_scores = []
    for tid in teammates:
        min_d = float("inf")
        min_f = -1
        subsequent_ctrl = False
        for f in range(exec_f + 1, exec_f + 30):
            b = ball_track.get(f, {})
            bx, by = b.get("x"), b.get("y")
            gs = gs_frames.get(f, {})
            p = poss_states.get(f, {})
            if p.get("controlling_player_track_id") == tid:
                subsequent_ctrl = True
            if bx is not None and by is not None:
                for ent in gs.get("entities", []):
                    if ent.get("track_id") == tid and ent.get("pitch_x") is not None:
                        d = math.hypot(float(ent["pitch_x"]) - float(bx), float(ent["pitch_y"]) - float(by))
                        if d < min_d:
                            min_d = d
                            min_f = f
        cand_scores.append((tid, min_d, min_f, subsequent_ctrl))

    cand_scores.sort(key=lambda x: x[1])
    print("\nTop Teammate Receiver Hypotheses (by closest approach to ball):")
    for tid, min_d, min_f, ctrl in cand_scores[:5]:
        print(f"  Track T{tid:02d}: min_dist={min_d:.2f}m at F{min_f} | subsequent_ctrl={ctrl}")
