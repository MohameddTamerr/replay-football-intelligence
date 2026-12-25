import json

import pytest

from replay.evaluation.phase0 import evaluate_phase0


def test_phase0_evaluator_persists_diagnostics_and_unavailable_accuracy(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps([
        {
            "frame_id": 0, "timestamp_ms": 0, "success": True, "confidence": 0.8,
            "fitted_correspondence_residual_px": 2.0,
            "homography_pitch_to_image": [[10, 0, 100], [0, 10, 100], [0, 0, 1]],
            "homography_image_to_pitch": [[0.1, 0, -10], [0, 0.1, -10], [0, 0, 1]],
        },
        {
            "frame_id": 1, "timestamp_ms": 40, "success": True, "confidence": 0.7,
            "fitted_correspondence_residual_px": 3.0,
            "homography_pitch_to_image": [[10, 0, 102], [0, 10, 100], [0, 0, 1]],
            "homography_image_to_pitch": [[0.1, 0, -10.2], [0, 0.1, -10], [0, 0, 1]],
        },
        {"frame_id": 2, "timestamp_ms": 80, "success": False, "failure_reason": "no_keypoints"},
    ]), encoding="utf-8")
    tracks = tmp_path / "tracks.jsonl"
    tracks.write_text("\n".join([
        json.dumps({"frame_id": 0, "timestamp_ms": 0, "tracks": [{"track_id": 1, "bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}, "is_predicted": False}]}),
        json.dumps({"frame_id": 1, "timestamp_ms": 40, "tracks": [{"track_id": 1, "bbox": {"x1": 150, "y1": 0, "x2": 160, "y2": 10}, "is_predicted": True}]}),
    ]), encoding="utf-8")

    result = evaluate_phase0(tmp_path / "out", calibration_path=calibration, tracks_path=tracks)

    assert result["calibration"]["calibration_success_rate"] == pytest.approx(2 / 3, abs=1e-6)
    assert result["calibration"]["failure_categories"] == {"no_keypoints": 1}
    assert result["calibration"]["ground_position_error"]["status"] == "unavailable"
    assert result["tracking"]["teleport_diagnostics"]["count"] == 1
    assert result["tracking"]["accuracy_metrics"]["IDF1"]["status"] == "unavailable"
    assert (tmp_path / "out" / "evaluation.json").exists()
    assert (tmp_path / "out" / "calibration_transitions.csv").exists()
    assert (tmp_path / "out" / "tracking_teleports.csv").exists()
