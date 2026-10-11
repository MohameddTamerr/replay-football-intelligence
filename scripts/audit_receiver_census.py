import json, math

with open("outputs/sample_match/gamestate/game_state.jsonl") as f:
    gs_by_frame = {json.loads(l)["frame_id"]: json.loads(l) for l in f}

with open("outputs/sample_match/tactics/tactical_frames.jsonl") as f:
    tf_by_frame = {json.loads(l)["frame_id"]: json.loads(l) for l in f}

def audit_decision_receivers(frame_id, actor_tid, team_label):
    gs = gs_by_frame[frame_id]
    tf = tf_by_frame[frame_id]
    
    physical_tids = set(int(k) for k, v in tf["per_player_features"].items() if v["team_label"] == team_label)
    
    same_team_ents = [e for e in gs["entities"] if e.get("team_label") == team_label or e.get("team") == team_label]
    
    print(f"\n=================== FRAME {frame_id} (Actor T{actor_tid}, Team {team_label}) ===================")
    print(f"Total raw tracks on team: {len(same_team_ents)}")
    print(f"Stage 9 physical entities on team: {len(physical_tids)}: {sorted(list(physical_tids))}")
    
    results = []
    for ent in same_team_ents:
        tid = ent["track_id"]
        is_actor = (tid == actor_tid)
        px, py = ent.get("pitch_x"), ent.get("pitch_y")
        pos_valid = (px is not None and py is not None and -52.5 <= px <= 52.5 and -34.0 <= py <= 34.0)
        
        is_raw = True
        is_phys = (tid in physical_tids)
        is_tac_elig = ent.get("tactical_analysis_eligible", True)
        
        dup_of = None
        is_dup = False
        rejection_reason = None
        
        if is_actor:
            rejection_reason = "ACTOR_HIMSELF"
        elif not pos_valid:
            rejection_reason = "OFF_PITCH_POSITION"
        elif not is_phys or not is_tac_elig:
            is_dup = True
            # Find which physical entity it duplicates
            min_d = float("inf")
            best_phys = None
            for p_tid in physical_tids:
                if p_tid == tid: continue
                p_ent = next((e for e in same_team_ents if e["track_id"] == p_tid), None)
                if p_ent and p_ent.get("pitch_x") is not None:
                    d = math.hypot(float(ent["pitch_x"]) - float(p_ent["pitch_x"]), float(ent["pitch_y"]) - float(p_ent["pitch_y"]))
                    if d < min_d:
                        min_d = d
                        best_phys = p_tid
            dup_of = best_phys
            rejection_reason = f"DUPLICATE_TRACK_OF_T{best_phys}" if min_d < 2.0 else "INELIGIBLE_TACTICAL_ENTITY"
        
        receiver_eligible = (not is_actor) and pos_valid and is_phys and is_tac_elig
        
        res = {
            "track_id": tid,
            "team": team_label,
            "raw_entity": True,
            "physical_entity_id": tid if is_phys else dup_of,
            "duplicate_of_track_id": dup_of,
            "duplicate_suppressed": is_dup,
            "actor_self": is_actor,
            "pitch_position_valid": pos_valid,
            "tactical_analysis_eligible": is_tac_elig,
            "receiver_eligible": receiver_eligible,
            "canonical_pass_option_generated": receiver_eligible,
            "rejection_reason": rejection_reason,
            "x": px,
            "y": py
        }
        results.append(res)
        print(f"T{tid:03d}: phys={is_phys} dup={is_dup}(of {dup_of}) actor={is_actor} pos_valid={pos_valid} elig={receiver_eligible} reason={rejection_reason}")
    
    eligible_count = sum(1 for r in results if r["receiver_eligible"])
    print(f"SUMMARY: Raw tracks = {len(results)}, Eligible receivers = {eligible_count}")
    return results

audit_decision_receivers(10, 30, "TEAM_A")
audit_decision_receivers(49, 30, "TEAM_A")
audit_decision_receivers(300, 88, "TEAM_A")
