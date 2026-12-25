import copy
import json
from pathlib import Path

from replay.scenario import (
    TacticalScenario, bbox_iou, classify_movement_evidence,
    disjoint_tracklet_link_is_safe, duplicate_link_is_safe,
    movement_is_suspicious, reconcile_confirmed_duplicate,
)


def sample(entity_id, x=0.0, y=0.0, state="observed"):
    return {"entity_id":entity_id,"x_m":x,"y_m":y,"z_m":0.0,"velocity_x_mps":None,
            "velocity_y_mps":None,"speed_mps":None,"observation_state":state,
            "source_confidence":.9,"source_frame_id":0,"image_bbox":{"x1":0.0,"y1":0.0,"x2":10.0,"y2":20.0},
            "image_anchor_point":[5.0,20.0],"projection_status":"VALID_ON_PITCH",
            "original_entity_id":None,"reconciliation_status":None}


def tiny_scenario():
    entities=[]
    for track_id,team in ((31,"TEAM_B"),(32,"TEAM_A")):
        entities.append({"entity_id":f"track:{track_id}","source_track_id":track_id,"display_name":f"P{track_id:03d}",
                         "role":"player","team_id":team,"identity_kind":"tracker_identity_not_roster_identity",
                         "team_provenance":"test","original_tracker_ids":[],"proposed_physical_player_id":None,
                         "identity_confidence":None,"identity_provenance":None})
    return {"schema_version":"replay.tactical-scenario.v1","scenario_id":"test","title":"test","data_kind":"real",
            "duration_ms":40,"nominal_fps":25.0,"coordinate_system":{"viewer_mapping":"three_x=x_m, three_y=z_m, three_z=-y_m"},
            "pitch":{"length_m":105,"width_m":68},"interpolation_policy":{"maximum_gap_ms":120},"source":{},"entities":entities,
            "frames":[{"frame_id":0,"source_timestamp_ms":0,"scenario_time_ms":0,"shot_id":None,
                       "entities":[sample("track:31"),sample("track:32",.02,.01)],"ball":None,"missing_entity_ids":[],
                       "rejected_source_entities":0,"rejected_observations":[],"calibration_status":"not_reported","homography_image_to_pitch":None},
                      {"frame_id":1,"source_timestamp_ms":40,"scenario_time_ms":40,"shot_id":None,
                       "entities":[sample("track:32",.1,.1)],"ball":None,"missing_entity_ids":["track:31"],
                       "rejected_source_entities":0,"rejected_observations":[],"calibration_status":"not_reported","homography_image_to_pitch":None}],
            "validation":{}}


def test_duplicate_detection_requires_more_than_proximity():
    assert bbox_iou({"x1":0,"y1":0,"x2":10,"y2":10},{"x1":0,"y1":0,"x2":10,"y2":10}) == 1.0
    assert duplicate_link_is_safe({"overlap_frames":82,"median_bbox_iou":.958,"median_pitch_distance_m":.042,
                                   "appearance_similarity":1.0,"same_source_pixels_ratio":.585})
    assert not duplicate_link_is_safe({"overlap_frames":82,"median_bbox_iou":.2,"median_pitch_distance_m":.042,
                                       "appearance_similarity":1.0,"same_source_pixels_ratio":.585})


def test_disjoint_tracklet_linking_requires_all_independent_gates():
    evidence={"temporal_overlap_frames":0,"gap_ms":80,"spatial_gap_m":.8,"appearance_similarity":.92,
              "team_compatible":True,"role_compatible":True}
    assert disjoint_tracklet_link_is_safe(evidence)
    assert not disjoint_tracklet_link_is_safe({**evidence,"temporal_overlap_frames":1})
    assert not disjoint_tracklet_link_is_safe({**evidence,"team_compatible":False})


def test_reconciliation_is_non_destructive_and_preserves_original_identity():
    original=tiny_scenario(); snapshot=copy.deepcopy(original)
    corrected=reconcile_confirmed_duplicate(original,"track:31","track:32",proposed_id="proposal:physical:31-32",
        confidence=.97,provenance="test evidence")
    assert original == snapshot
    proposed=next(entity for entity in corrected["entities"] if entity["entity_id"]=="proposal:physical:31-32")
    assert proposed["original_tracker_ids"] == [31,32]
    assert proposed["team_id"] == "UNKNOWN"
    assert len(corrected["frames"][0]["entities"]) == 1
    assert corrected["frames"][0]["entities"][0]["original_entity_id"] in {"track:31","track:32"}
    assert corrected["frames"][1]["missing_entity_ids"] == []


def test_movement_trigger_and_evidence_classification():
    assert movement_is_suspicious(.5,40)
    assert not movement_is_suspicious(.4,40)
    label,confidence=classify_movement_evidence({"gap_ms":40,"image_motion_component_m":.1,
        "homography_change_component_m":.8,"normalized_image_displacement_box_heights":.1,"appearance_similarity":.9})
    assert (label,confidence)==("calibration/projection instability","medium")
    assert classify_movement_evidence({"gap_ms":160})[0] == "missing-observation artifact"


def test_coordinate_system_and_original_compatibility():
    original_path=Path("outputs/validation/phase3d12/original_scenario.json")
    corrected_path=Path("outputs/validation/phase3d12/experimental_corrected_scenario.json")
    if not original_path.exists() or not corrected_path.exists():
        return
    original=json.loads(original_path.read_text(encoding="utf-8")); corrected=json.loads(corrected_path.read_text(encoding="utf-8"))
    assert original["coordinate_system"] == corrected["coordinate_system"]
    assert original["source"]["game_state_sha256"] == corrected["source"]["game_state_sha256"]
    assert TacticalScenario.model_validate(original)
    assert TacticalScenario.model_validate(corrected)
