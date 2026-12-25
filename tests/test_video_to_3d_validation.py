import json
from pathlib import Path

from replay.scenario.schema import TacticalScenario


SCENARIO_PATH = Path("viewer/tactical-3d/public/data/sample_match_10s.json")


def load_scenario():
    return json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))


def test_source_frame_timestamp_mapping_is_exact():
    if not SCENARIO_PATH.exists():
        return
    scenario = load_scenario()
    frames = scenario["frames"]
    fps = scenario["source"]["video"]["fps"]
    assert scenario["source"]["video"]["scenario_to_video"] == "video_time_ms = source_start_timestamp_ms + scenario_time_ms"
    assert all(frame["source_timestamp_ms"] == round(frame["frame_id"] * 1000 / fps) for frame in frames)
    assert all(frame["scenario_time_ms"] == frame["source_timestamp_ms"] - frames[0]["source_timestamp_ms"] for frame in frames)


def test_image_to_pitch_correspondence_evidence_is_exported():
    if not SCENARIO_PATH.exists():
        return
    scenario = load_scenario()
    assert all(frame["calibration_status"] == "homography_present" for frame in scenario["frames"])
    assert all(frame["homography_image_to_pitch"] for frame in scenario["frames"])
    observed = [sample for frame in scenario["frames"] for sample in frame["entities"] if sample["observation_state"] == "observed"]
    assert all(sample["image_bbox"] and sample["image_anchor_point"] for sample in observed)
    assert sum(len(frame["rejected_observations"]) for frame in scenario["frames"]) == scenario["validation"]["rejected_source_entity_samples"]


def test_track_to_avatar_keys_and_missing_sets_are_stable():
    if not SCENARIO_PATH.exists():
        return
    scenario = load_scenario()
    catalog = {entity["entity_id"] for entity in scenario["entities"]}
    assert len(catalog) == len(scenario["entities"])
    for frame in scenario["frames"]:
        present = {sample["entity_id"] for sample in frame["entities"]}
        assert len(present) == len(frame["entities"])
        assert set(frame["missing_entity_ids"]) == catalog - present


def test_v1_payload_without_debug_extensions_remains_valid():
    if not SCENARIO_PATH.exists():
        return
    data = load_scenario()
    for frame in data["frames"]:
        frame.pop("rejected_observations", None)
        frame.pop("calibration_status", None)
        frame.pop("homography_image_to_pitch", None)
        for sample in frame["entities"]:
            sample.pop("image_bbox", None)
            sample.pop("image_anchor_point", None)
            sample.pop("projection_status", None)
        if frame.get("ball"):
            frame["ball"].pop("image_bbox", None)
            frame["ball"].pop("image_center", None)
    assert TacticalScenario.model_validate(data).schema_version == "replay.tactical-scenario.v1"
