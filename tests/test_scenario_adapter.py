import json
from pathlib import Path

from replay.scenario import GameStateScenarioAdapter


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def entity(track_id, x, y, predicted=False, status="VALID_ON_PITCH", team="UNKNOWN"):
    return {"track_id": track_id, "class_name": "player", "team_label": team,
            "pitch_x": x, "pitch_y": y, "pitch_position_filtered": [x, y],
            "projection_status": status, "is_predicted": predicted, "tracking_confidence": .8,
            "image_bbox":{"x1":10.0,"y1":20.0,"x2":30.0,"y2":60.0},
            "image_anchor_point":[20.0,60.0]}


def test_adapter_observation_velocity_missing_and_team_provenance(tmp_path):
    rows = [
        {"frame_id":0,"timestamp_ms":0,"shot_id":0,"entities":[entity(1,0,0),entity(2,5,5)],"ball":None},
        {"frame_id":1,"timestamp_ms":40,"shot_id":0,"entities":[entity(1,1,0),entity(2,6,5,True)],"ball":None},
        {"frame_id":2,"timestamp_ms":80,"shot_id":0,"entities":[entity(1,2,0)],"ball":None},
    ]
    teams = [{**frame,"entities":[{**e,"team_label":"TEAM_A" if e["track_id"]==1 else "TEAM_B"} for e in frame["entities"]]} for frame in rows]
    source=tmp_path/"source.jsonl"; team=tmp_path/"teams.jsonl"; write_jsonl(source,rows); write_jsonl(team,teams)
    scenario=GameStateScenarioAdapter().convert(source,team,duration_seconds=.12)
    assert [f.scenario_time_ms for f in scenario.frames] == [0,40,80]
    sample=next(e for e in scenario.frames[1].entities if e.entity_id=="track:1")
    assert sample.observation_state == "observed" and sample.velocity_x_mps == 25.0
    assert sample.image_bbox == {"x1":10.0,"y1":20.0,"x2":30.0,"y2":60.0}
    inferred=next(e for e in scenario.frames[1].entities if e.entity_id=="track:2")
    assert inferred.observation_state == "inferred" and inferred.velocity_x_mps is None
    assert "track:2" in scenario.frames[2].missing_entity_ids
    assert next(e for e in scenario.entities if e.entity_id=="track:1").team_id == "TEAM_A"


def test_adapter_rejects_invalid_pitch_samples_and_preserves_coordinate_definition(tmp_path):
    rows=[{"frame_id":0,"timestamp_ms":0,"entities":[entity(1,0,0),entity(2,60,0,status="VALID_OFF_PITCH")],"ball":None},
          {"frame_id":1,"timestamp_ms":40,"entities":[entity(1,0,1)],"ball":None}]
    source=tmp_path/"source.jsonl"; write_jsonl(source,rows)
    scenario=GameStateScenarioAdapter().convert(source,source,duration_seconds=.08)
    assert scenario.frames[0].rejected_source_entities == 1
    assert scenario.frames[0].rejected_observations[0].entity_id == "track:2"
    assert scenario.coordinate_system["origin"] == "pitch center spot"
    assert scenario.coordinate_system["viewer_mapping"] == "three_x=x_m, three_y=z_m, three_z=-y_m"
    assert scenario.data_kind == "real_reconstructed_tracking_not_ground_truth"


def test_nonzero_source_start_is_mapped_to_zero_scenario_time(tmp_path):
    rows=[{"frame_id":25,"timestamp_ms":1000,"entities":[entity(1,0,0)],"ball":None},
          {"frame_id":26,"timestamp_ms":1040,"entities":[entity(1,0,1)],"ball":None},
          {"frame_id":27,"timestamp_ms":1080,"entities":[entity(1,0,2)],"ball":None}]
    source=tmp_path/"source.jsonl"; write_jsonl(source,rows)
    scenario=GameStateScenarioAdapter().convert(source,source,start_frame=26,duration_seconds=.08)
    assert scenario.source["source_start_timestamp_ms"] == 1040
    assert scenario.frames[0].frame_id == 26
    assert [frame.scenario_time_ms for frame in scenario.frames] == [0,40]


def test_real_ten_second_source_is_available_and_monotonic():
    game=Path("outputs/validation/combined_best_pipeline/sample_match/gamestate.jsonl")
    teams=Path("outputs/sample_match/gamestate/game_state.jsonl")
    if not game.exists() or not teams.exists():
        return
    scenario=GameStateScenarioAdapter().convert(game,teams,0,10.0)
    assert len(scenario.frames) == 250
    assert scenario.duration_ms == 9960
    assert scenario.validation["timestamp_monotonic"] is True
    assert scenario.validation["observed_entity_samples"] > 5000
    assert {e.team_id for e in scenario.entities} >= {"TEAM_A","TEAM_B"}
