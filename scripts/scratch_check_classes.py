import json

gs_frames = [json.loads(line) for line in open('outputs/sample_match/gamestate/game_state.jsonl', encoding='utf-8') if line.strip()]

for fid in [172, 195, 216, 248, 257, 273]:
    gf = gs_frames[fid]
    ents = {e['track_id']: e for e in gf['entities']}
    for tid in [55, 62, 87, 88]:
        if tid in ents:
            print(f"F{fid} track {tid}: class={ents[tid].get('class_name')} eligible={ents[tid].get('tactical_analysis_eligible')}")
