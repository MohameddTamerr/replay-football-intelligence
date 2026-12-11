import json
from pathlib import Path

import cv2
import numpy as np

from replay.calibration.backends.yolo_semantic_calibrator import YoloSemanticCalibrator, _project, adapt_phase07_suggestions
from replay.calibration.pitch_model import PitchModel


def predictions(H, names):
    model = PitchModel()
    pts = np.array([model.get_landmarks()[name] for name in names], dtype=float)
    uv = _project(H, pts)
    return [{"landmark_id": name, "image_x": float(p[0]), "image_y": float(p[1]),
             "raw_model_score": .9, "visible": True, "source": "synthetic", "model_version": "test"}
            for name, p in zip(names, uv)]


def test_synthetic_robust_homography_and_outlier_rejection():
    H = np.array([[12., .3, 960.], [.1, -8., 540.], [.0002, .0001, 1.]])
    names = ["corner_top_left", "corner_bottom_left", "corner_top_right", "corner_bottom_right",
             "halfway_top", "halfway_bottom", "penalty_box_left_top_outer", "penalty_box_right_bottom_outer"]
    rows = predictions(H, names)
    rows[-1]["image_x"] += 250
    frame = np.zeros((1080, 1920, 3), np.uint8); frame[:] = (20, 120, 20)
    result = YoloSemanticCalibrator().calibrate_from_predictions(frame, rows)
    assert result.success
    assert result.metadata["ransac"]["outlier_count"] == 1
    assert result.metadata["verification_levels"]["mathematically_solvable"] is True
    assert result.confidence == 0.0


def test_prediction_contract_rejects_duplicates_ambiguity_and_invalid_values():
    backend = YoloSemanticCalibrator()
    rows = [
        {"landmark_id": "halfway_top", "image_x": 10, "image_y": 20, "raw_model_score": .9, "visible": True, "source": "x", "model_version": "x"},
        {"landmark_id": "halfway_top", "image_x": 11, "image_y": 21, "raw_model_score": .8, "visible": True, "source": "x", "model_version": "x"},
        {"landmark_id": "center_circle_left", "image_x": 20, "image_y": 20, "raw_model_score": .9, "visible": True, "source": "x", "model_version": "x"},
        {"landmark_id": "center_spot", "image_x": float("nan"), "image_y": 20, "raw_model_score": .9, "visible": True, "source": "x", "model_version": "x"},
    ]
    valid, rejected = backend.validate_predictions(rows, (100, 100))
    assert not valid
    reasons = [r["reason"] for r in rejected]
    assert reasons.count("duplicate_semantic_id") == 2
    assert "smooth_circle_apex_not_an_exact_painted_intersection" in reasons
    assert "non_finite_coordinate_or_score" in reasons


def test_cached_pilot_integration_returns_structured_result():
    suggestions_path = Path("outputs/validation/phase07/suggestions/sample_match_pilot_suggestions.json")
    video_path = Path("data/test/sample_match.mp4")
    if not suggestions_path.exists() or not video_path.exists():
        return
    payload = json.loads(suggestions_path.read_text(encoding="utf-8"))
    item = payload["frames"][0]
    cap = cv2.VideoCapture(str(video_path)); ok, frame = cap.read(); cap.release()
    assert ok
    result = YoloSemanticCalibrator().calibrate_from_predictions(frame, adapt_phase07_suggestions(item["suggestions"]), item["frame_id"])
    assert result.backend == "experimental_yolo_semantic_v1"
    assert "verification_levels" in result.metadata
    assert result.is_interpolated is False


def test_missing_and_degenerate_correspondences_fail_structurally():
    H = np.array([[10., 0, 960.], [0, -8., 540.], [0, 0, 1.]])
    frame = np.zeros((1080, 1920, 3), np.uint8)
    backend = YoloSemanticCalibrator()
    too_few = predictions(H, ["corner_top_left", "corner_bottom_left", "halfway_top", "halfway_bottom"])
    result = backend.calibrate_from_predictions(frame, too_few)
    assert result.failure_reason == "insufficient_exact_correspondences_lt_6"
    collinear = predictions(H, ["corner_top_left", "corner_bottom_left", "penalty_box_left_top_goal",
                                 "penalty_box_left_bottom_goal", "goal_area_left_top_goal", "goal_area_left_bottom_goal"])
    result = backend.calibrate_from_predictions(frame, collinear)
    assert result.failure_reason == "degenerate_correspondence_distribution"


def test_inverse_consistency_and_mirrored_vertical_convention_detection():
    names = ["corner_top_left", "corner_bottom_left", "corner_top_right", "corner_bottom_right",
             "halfway_top", "halfway_bottom", "penalty_box_left_top_outer", "penalty_box_right_bottom_outer"]
    frame = np.zeros((1080, 1920, 3), np.uint8)
    good = np.array([[10., 0, 960.], [0, -8., 540.], [0, 0, 1.]])
    result = YoloSemanticCalibrator().calibrate_from_predictions(frame, predictions(good, names))
    assert result.success
    assert np.allclose(result.to_h_pitch_to_image_matrix() @ result.to_h_image_to_pitch_matrix(), np.eye(3), atol=1e-7)
    mirrored = np.array([[10., 0, 960.], [0, 8., 540.], [0, 0, 1.]])
    result = YoloSemanticCalibrator().calibrate_from_predictions(frame, predictions(mirrored, names))
    assert not result.success
    assert "inverted_pitch_vertical_axis" in result.failure_reason or result.failure_reason == "semantic_ordering_failed"


def test_backend_is_optional_and_does_not_read_annotations():
    backend = YoloSemanticCalibrator()
    assert backend.backend_name == "experimental_yolo_semantic_v1"
    assert backend.predictor is None
    assert backend.calibrate_frame(np.zeros((10, 10, 3), np.uint8)).failure_reason == "predictor_not_loaded"
