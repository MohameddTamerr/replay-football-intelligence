import json
import os
import sys
sys.path.insert(0, os.path.abspath("."))
from replay.actions.spotter import ActionSpotter
from replay.schemas.action import ActionSpot, ActionClass, TeamSide, TeamMappingStatus, SuppressionStatus

def load_spots(jsonl_path: str):
    spots = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            d = json.loads(line)
            s = ActionSpot(
                event_id=d["event_id"],
                frame_id=d["frame_id"],
                timestamp_ms=d["timestamp_ms"],
                action_class=ActionClass(d["action_class"]),
                action_confidence=d["action_confidence"],
                raw_model_action_class=d.get("raw_model_action_class", d["action_class"]),
                raw_model_action_score=d.get("raw_model_action_score", d["action_confidence"]),
                model_team_side=TeamSide(d["model_team_side"]),
                model_team_confidence=d.get("model_team_confidence", d["action_confidence"]),
                team_label=None,
                team_mapping_status=TeamMappingStatus.AMBIGUOUS,
                team_mapping_confidence=None,
                temporal_window_start_ms=d.get("temporal_window_start_ms", d["timestamp_ms"] - 500),
                temporal_window_end_ms=d.get("temporal_window_end_ms", d["timestamp_ms"] + 500),
                suppression_status=SuppressionStatus.SELECTED,
                suppression_parent_id=None,
                suppressed_duplicates_count=d.get("suppressed_duplicates_count", 0),
                source_backend="RE:PLAY Conservative Hard-NMS (Baseline B)",
                source_checkpoint=d.get("source_checkpoint", ""),
                metadata=d.get("metadata", {}),
            )
            spots.append(s)
    return spots

spotter = ActionSpotter()
spots = load_spots("outputs/sample_match/actions/action_spots_baseline_b.jsonl")
reconciled = spotter.reconcile_teams(spots, "outputs/sample_match/gamestate/game_state.jsonl")

print("Event | Frame | Time | Raw Side | Screen Team | Nearest Player Team | Nearest Dist | Final Team | Status")
print("-" * 105)
for s in reconciled:
    ev = s.metadata.get("reconciliation_evidence", {})
    t_s = s.timestamp_ms / 1000.0
    print(f"{s.event_id} | F{s.frame_id:03d} | {t_s:05.2f}s | {s.model_team_side.value:<8} | {ev.get('screen_side_team', 'N/A'):<11} | {ev.get('nearest_ball_player_team', 'N/A'):<19} | {str(ev.get('nearest_ball_dist_m', 'N/A')) + 'm':<12} | {str(s.team_label):<10} | {s.team_mapping_status.value}")
