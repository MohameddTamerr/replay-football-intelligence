from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from replay.annotation.ai_assistance import SuggestionReviewStore
from replay.calibration.landmark_predictor import YOLO32_TO_REPLAY29, YoloPitchLandmarkPredictor


def _bare_predictor(threshold=0.5):
    predictor = object.__new__(YoloPitchLandmarkPredictor)
    predictor.raw_score_threshold = threshold
    predictor.weights_sha256 = "abc"
    return predictor


def _record(points):
    return {"frame_id": 7, "keypoints": points}


def _point(index, x, y, score):
    return {"index": index, "image_xy": [x, y], "confidence": score}


def test_predictor_emits_only_supported_semantic_ids_and_raw_scores():
    output = _bare_predictor()._translate(_record([_point(13, 50, 60, .81), _point(10, 70, 80, .99)]), 100, 100)
    assert [item["landmark_id"] for item in output] == ["halfway_top"]
    assert output[0]["confidence"] == .81
    assert output[0]["score_kind"] == "raw_model_keypoint_score_not_calibrated_probability"
    assert len(YOLO32_TO_REPLAY29) == 28


def test_predictor_filters_invisible_low_score_invalid_and_duplicate_points():
    points = [_point(13, 0, 0, .9), _point(14, 20, 20, .2), _point(15, 120, 20, .9),
              _point(16, 30, 40, .7), _point(16, 31, 41, .8)]
    output = _bare_predictor()._translate(_record(points), 100, 100)
    assert [(item["landmark_id"], item["image_x"]) for item in output] == [("halfway_bottom", 30.0)]


def test_prediction_cache_prevents_repeated_inference(tmp_path, monkeypatch):
    fake_python = tmp_path / "python.exe"; fake_worker = tmp_path / "worker.py"; fake_weights = tmp_path / "weights.pt"
    for path in (fake_python, fake_worker, fake_weights): path.write_bytes(b"x")
    video = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    writer.write(np.zeros((48, 64, 3), dtype=np.uint8)); writer.release()
    predictor = YoloPitchLandmarkPredictor(fake_python, fake_worker, fake_weights)
    calls = {"count": 0}

    def fake_monitor(command):
        calls["count"] += 1
        output = Path(command[command.index("--output_json") + 1])
        output.write_text(json.dumps({"device": "cpu", "total_runtime_seconds": .1, "results": [
            {"frame_id": 0, "timestamp_ms": 0, "success": True,
             "keypoints": [_point(13, 20, 20, .8)]}]}), encoding="utf-8")
        return 0, .2, 1024

    monkeypatch.setattr(predictor, "_monitor", fake_monitor)
    cache = tmp_path / "cache.json"
    first = predictor.predict_batch(video, [0], cache); second = predictor.predict_batch(video, [0], cache)
    assert not first["cache"]["hit"] and second["cache"]["hit"]
    assert calls["count"] == 1


def _suggestions(path):
    payload = {"schema_version": "replay.phase07.landmark-suggestions.v1", "frames": [{"frame_id": 7, "suggestions": [{
        "suggestion_id": "f000007:halfway_top", "landmark_id": "halfway_top", "image_x": 50.0, "image_y": 20.0,
        "confidence": .81, "score_kind": "raw_model_keypoint_score_not_calibrated_probability", "model": "m", "model_sha256": "h"}]}]}
    path.write_text(json.dumps(payload), encoding="utf-8")


def _geometry():
    manifest = {"coordinate_convention": "replay.pitch.center.xy-m.v1",
                "landmark_catalog": [{"landmark_id": "halfway_top", "pitch_x": 0.0, "pitch_y": 34.0}]}
    source = {"source_id": "sample_match", "pitch_dimensions": {"provenance": "nominal"}}
    return manifest, source


def test_accept_and_correct_preserve_human_and_model_provenance(tmp_path):
    suggestions = tmp_path / "suggestions.json"; review = tmp_path / "review.json"; _suggestions(suggestions)
    store = SuggestionReviewStore(suggestions, review); suggestion = store.pending_for_frame("sample_match", 7)[0]
    manifest, source = _geometry()
    accepted = store.record("sample_match", 7, suggestion, "accepted", "alice", True)
    annotation = store.final_annotation(accepted, manifest, source, "high", "visible", "seg_000")
    assert annotation["provenance"]["method"] == "ai_assisted_accepted"
    assert annotation["provenance"]["human_inspected"] is True
    corrected = store.record("sample_match", 7, suggestion, "corrected", "alice", True, (55, 25))
    annotation = store.final_annotation(corrected, manifest, source, "medium", "visible", "seg_000")
    assert (annotation["image_x"], annotation["image_y"]) == (55.0, 25.0)
    assert annotation["provenance"]["method"] == "ai_assisted_corrected"


def test_rejection_and_ground_truth_separation(tmp_path):
    suggestions = tmp_path / "suggestions.json"; review = tmp_path / "review.json"; _suggestions(suggestions)
    store = SuggestionReviewStore(suggestions, review); suggestion = store.pending_for_frame("sample_match", 7)[0]
    decision = store.record("sample_match", 7, suggestion, "rejected", "bob", True)
    manifest, source = _geometry()
    assert store.final_annotation(decision, manifest, source, "low", "uncertain", None) is None
    annotations = {"schema_version": "replay.phase06.annotations.v1", "videos": [{"source_id": "sample_match", "frames": []}]}
    assert annotations["videos"][0]["frames"] == []
    assert json.loads(review.read_text(encoding="utf-8"))["decisions"][0]["decision"] == "rejected"


def test_review_requires_named_human_inspection(tmp_path):
    suggestions = tmp_path / "suggestions.json"; _suggestions(suggestions)
    store = SuggestionReviewStore(suggestions, tmp_path / "review.json"); suggestion = store.pending_for_frame("sample_match", 7)[0]
    with pytest.raises(ValueError, match="human reviewer"):
        store.record("sample_match", 7, suggestion, "accepted", "", False)
