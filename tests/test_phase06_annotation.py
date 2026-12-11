from __future__ import annotations

from replay.evaluation.annotation_quality import validate_annotation_document, validate_annotation_frame


def _source():
    return {"source_id": "sample_match", "width": 1920, "height": 1080,
            "pitch_dimensions": {"length_m": 105.0, "width_m": 68.0, "provenance": "unverified nominal"},
            "candidate_frames": [{"frame_id": 10}]}


def _landmark(landmark_id, image_x, image_y, pitch_x, pitch_y):
    return {"source_id": "sample_match", "frame_id": 10, "shot_id": "seg_000", "landmark_id": landmark_id,
            "image_x": image_x, "image_y": image_y, "pitch_x": pitch_x, "pitch_y": pitch_y,
            "coordinate_convention": "replay.pitch.center.xy-m.v1", "pitch_dimension_source": "unverified nominal",
            "annotation_confidence": "high", "visibility": "visible", "provenance": {"method": "manual_click"}}


def test_frame_qc_accepts_diverse_manual_landmarks():
    frame = {"frame_id": 10, "landmarks": [_landmark("a", 100, 100, -52.5, -34),
                                             _landmark("b", 1800, 100, 52.5, -34),
                                             _landmark("c", 1800, 900, 52.5, 34),
                                             _landmark("d", 100, 900, -52.5, 34)],
             "review": {"status": "validated", "annotator": "reviewer"}}
    result = validate_annotation_frame(frame, _source())
    assert result["valid"]
    assert not result["warnings"]


def test_frame_qc_detects_duplicate_bounds_range_and_concentration():
    frame = {"frame_id": 10, "landmarks": [_landmark("a", -1, 2, -60, 0),
                                             _landmark("a", 4, 2, 0, 0),
                                             _landmark("c", 5, 3, 1, 0),
                                             _landmark("d", 6, 4, 2, 0)],
             "review": {"status": "draft", "annotator": ""}}
    result = validate_annotation_frame(frame, _source())
    assert any(value.startswith("duplicate_semantic_landmarks") for value in result["errors"])
    assert "landmark_0_outside_image" in result["errors"]
    assert "landmark_0_pitch_coordinate_out_of_range" in result["errors"]
    assert "collinear_pitch_landmarks" in result["warnings"]
    assert "landmarks_concentrated_in_small_image_region" in result["warnings"]


def test_document_qc_rejects_frames_outside_queue():
    manifest = {"sources": [_source()]}
    document = {"schema_version": "replay.phase06.annotations.v1", "videos": [
        {"source_id": "sample_match", "frames": [{"frame_id": 11, "landmarks": [], "review": {"status": "draft"}}]}]}
    result = validate_annotation_document(document, manifest)
    assert not result["valid"]
    assert result["error_count"] == 1
