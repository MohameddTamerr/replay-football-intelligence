import json

with open("outputs/sample_match/gamestate/game_state.jsonl") as f:
    gs_by_f = {json.loads(l)["frame_id"]: json.loads(l) for l in f}

with open("outputs/sample_match/tactics/tactical_frames.jsonl") as f:
    tf_by_f = {json.loads(l)["frame_id"]: json.loads(l) for l in f}

for f in range(51, 80):
    gs = gs_by_f[f]
    tf = tf_by_f[f]
    for e in gs["entities"]:
        tid = e.get("track_id")
        if tid in (5, 43, 44):
            # check if it is in tactical_frame per_player_features
            in_tac = str(tid) in tf.get("per_player_features", {})
            print(f"F{f:03d} T{tid:02d}: team={e.get('team')} pos=({e.get('pitch_x')}, {e.get('pitch_y')}) tac_elig={e.get('tactical_analysis_eligible')} in_stage9_phys={in_tac}")
