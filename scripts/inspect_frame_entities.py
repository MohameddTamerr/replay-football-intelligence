import json

with open("outputs/sample_match/gamestate/game_state.jsonl") as f:
    for line in f:
        gs = json.loads(line)
        fid = gs["frame_id"]
        if fid in (10, 22, 49, 52, 300):
            print(f"=== GS FRAME {fid} ===")
            ta_ents = [e for e in gs["entities"] if e.get("team_label") == "TEAM_A"]
            tb_ents = [e for e in gs["entities"] if e.get("team_label") == "TEAM_B"]
            print(f"TEAM_A count = {len(ta_ents)}, tracks = {[e['track_id'] for e in ta_ents]}")
            for e in ta_ents:
                print(f"  T{e['track_id']}: elig={e.get('tactical_analysis_eligible')}, class={e.get('class_name')}, x={e.get('pitch_x')}, y={e.get('pitch_y')}")
            print(f"TEAM_B count = {len(tb_ents)}, tracks = {[e['track_id'] for e in tb_ents]}")
