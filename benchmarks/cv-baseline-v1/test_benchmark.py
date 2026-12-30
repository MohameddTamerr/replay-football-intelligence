import json

import numpy as np
import pytest

from runner import HERE, load, save
from scoring import attributes, detection_summary, encode, errors, iou, match, official, pitch, team_sides, timeline


def test_timeline_requires_source_frame_and_timestamp():
    rows = [{"frame_id": 0, "timestamp_ms": 0}, {"frame_id": 1, "timestamp_ms": 40}]
    assert timeline(rows, 2, 25) == rows
    with pytest.raises(ValueError, match="timestamps"):
        timeline(rows, 2, 30)
    with pytest.raises(ValueError, match="contiguous"):
        timeline(rows[1:], 1, 25)


def test_pitch_axes_and_attribute_provenance():
    assert pitch((-52.5, 34)) == (-52.5, -34)
    assert pitch((52.5, -34)) == (52.5, 34)
    assert pitch((0, 0)) == (0, 0)
    row = encode("2021000001", 709, {"role": "player", "team": None, "jersey": None}, 0.3, xy=pitch((2, 3)))
    assert row["track_id"] == 709
    assert row["bbox_pitch"]["y_bottom_middle"] == -3
    assert row["attributes"]["team"] is None
    attrs = attributes({"class_name": "player", "team_label": "TEAM_B", "jersey_number": 6,
                        "jersey_status": "LOW_CONFIDENCE"}, {})
    assert attrs == {"role": "player", "team": None, "jersey": None}


def test_goalkeeper_mapping_uses_prediction_only_and_preserves_unknown():
    assert team_sides([]) == {}
    entity = {"class_name": "goalkeeper", "track_id": 99, "is_predicted": False,
              "team_label": "TEAM_B", "pitch_x": -42, "pitch_y": 3, "projection_status": "VALID_ON_PITCH"}
    frame = {"entities": [entity]}
    assert team_sides([frame] * 9) == {}
    assert team_sides([frame] * 10) == {"TEAM_B": "left", "TEAM_A": "right"}


def test_detection_ap_and_geometry_metrics():
    box = (0, 0, 10, 10)
    missed = (30, 30, 10, 10)
    gt = [("player", box)]
    perfect = detection_summary([(gt, [("player", box, 0.8)])])
    assert perfect["map50_95"] == pytest.approx(1)
    json.dumps(perfect, allow_nan=False)
    duplicate = detection_summary([(gt, [("player", missed, 0.9), ("player", box, 0.8),
                                          ("player", box, 0.7)])])
    assert duplicate["map50"] == pytest.approx(0.5)
    assert duplicate["classes"]["player"]["precision50"] == pytest.approx(1 / 3)
    np.testing.assert_array_equal(iou([box], [box, missed]), [[1, 0]])
    assert match(np.array([[0.99, 0.51], [0.50, 0.49]])) == [(0, 1), (1, 0)]
    assert errors([1, 3], 4) == {"scored": 2, "reference_count": 4, "coverage": 0.5,
                                 "median_m": 2.0, "p90_m": 2.8}


def test_official_perfect_identity_with_different_ids_and_switch(tmp_path, monkeypatch):
    checkout = HERE / "runs/sn-trackeval"
    if not checkout.is_dir():
        pytest.skip("Requires pinned official TrackEval source checkout")
    # Keep the import path local even when the test starts from another directory.
    monkeypatch.syspath_prepend(str(checkout))
    sequence = "SNGS-021"
    attrs = {"role": "player", "team": "left", "jersey": "8"}
    frames, truth, perfect, switched, wrong = [], [], [], [], []
    for i in range(4):
        image = f"2021{i+1:06d}"
        frames.append({"image_id": image, "has_labeled_person": True,
                       "has_labeled_pitch": True, "has_labeled_camera": True})
        truth.append(encode(image, 5, attrs, 1, bbox=(0, 0, 10, 10), xy=(3, -4)))
        perfect.append(encode(image, 177, attrs, 1, bbox=(0, 0, 10, 10), xy=(3, -4)))
        switched.append(encode(image, 177 + i // 2, attrs, 1, bbox=(0, 0, 10, 10), xy=(3, -4)))
        wrong.append(encode(image, 177, {**attrs, "jersey": None}, 1, xy=(3, -4)))
    save(tmp_path / f"valid/{sequence}/Labels-GameState.json",
         {"categories": [{"id": 1, "name": "object"}], "images": frames, "annotations": truth})
    commit = load(HERE / "config.json")["evaluator_commit"]
    prediction = tmp_path / f"pred/SoccerNetGS-valid/replay/{sequence}.json"
    save(prediction, {"predictions": perfect})
    scores = official(checkout, commit, tmp_path, tmp_path / "pred", tmp_path / "score1", [sequence])
    assert scores["COMBINED_SEQ"]["GS-HOTA"] == pytest.approx(1)
    save(prediction, {"predictions": switched})
    scores = official(checkout, commit, tmp_path, tmp_path / "pred", tmp_path / "score2", [sequence], image=True)
    assert scores[sequence]["IDSW"] == 1
    assert scores[sequence]["IDF1"] == pytest.approx(0.5)
    assert scores[sequence]["DetA"] == pytest.approx(1)
    assert scores[sequence]["AssA"] == pytest.approx(0.5)
    save(prediction, {"predictions": wrong})
    scores = official(checkout, commit, tmp_path, tmp_path / "pred", tmp_path / "score3", [sequence])
    assert scores[sequence]["GS-HOTA"] == 0
