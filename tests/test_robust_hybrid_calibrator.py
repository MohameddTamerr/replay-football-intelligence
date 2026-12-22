import numpy as np

import replay.calibration.backends.robust_hybrid_calibrator as hybrid_module
from replay.calibration.backends import PitchLineCalibrator
from replay.calibration.backends.robust_hybrid_calibrator import RobustHybridSelector
from replay.calibration.pitch_model import PitchModel
from replay.schemas.calibration import CalibrationResult


H = np.array([[10., 0., 960.], [0., -8., 540.], [0., 0., 1.]])
NAMES = ["corner_top_left", "corner_bottom_left", "corner_top_right", "corner_bottom_right",
         "halfway_top", "halfway_bottom", "penalty_box_left_top_outer", "penalty_box_right_bottom_outer"]


def result(success=True, backend="candidate", matrix=H):
    if not success:
        return CalibrationResult(frame_id=0, timestamp_ms=0, backend=backend, success=False,
                                 failure_reason="unavailable")
    inv = np.linalg.inv(matrix); inv /= inv[2, 2]
    return CalibrationResult(frame_id=0, timestamp_ms=0, backend=backend, success=True,
        homography_pitch_to_image=matrix.tolist(), homography_image_to_pitch=inv.tolist(),
        confidence=0, reprojection_error_px=0, correspondence_count=8)


def predictions(matrix=H, names=NAMES):
    lm = PitchModel().get_landmarks(); pitch = np.array([lm[n] for n in names])
    q = (matrix @ np.c_[pitch, np.ones(len(pitch))].T).T; uv = q[:, :2]/q[:, 2:]
    return [{"landmark_id": n, "image_x": float(p[0]), "image_y": float(p[1]),
             "raw_model_score": .9, "visible": True, "source": "yolo_pitch", "model_version": "test"}
            for n,p in zip(names, uv)]


def line_metrics(median=3., overlap=.4):
    return {"visible_projected_line_overlap_ratio": overlap,
            "visible_projected_line_median_distance_px": median,
            "visible_projected_line_p90_distance_px": median*2,
            "visible_projected_pixels_count": 1000}


def test_prefers_accepted_hybrid(monkeypatch):
    monkeypatch.setattr(hybrid_module, "compute_visible_line_metrics", lambda *x: line_metrics())
    selected, provenance = RobustHybridSelector().select(np.zeros((1080,1920,3),np.uint8),
        result(backend="existing"), result(backend="ai"), result(backend="hybrid"), predictions(), 0, 0, "s")
    assert selected.success and provenance["selected_backend"] == "ai_supported_hybrid"


def test_controlled_fallback_and_invalid_fallback(monkeypatch):
    monkeypatch.setattr(hybrid_module, "compute_visible_line_metrics", lambda *x: line_metrics())
    selector = RobustHybridSelector(); frame=np.zeros((1080,1920,3),np.uint8)
    selected, provenance = selector.select(frame, result(backend="existing"), result(False,"ai"),
                                            result(False,"hybrid"), predictions(), 0, 0, "s")
    assert selected.success and provenance["selected_backend"] == "existing_fallback"
    monkeypatch.setattr(hybrid_module, "compute_visible_line_metrics", lambda *x: line_metrics(80,.01))
    selected, provenance = selector.select(frame, result(backend="existing"), result(False,"ai"),
                                            result(False,"hybrid"), predictions(), 0, 0, "s")
    assert not selected.success and provenance["selected_backend"] is None


def test_wrong_but_self_consistent_semantics_rejected_by_line_evidence(monkeypatch):
    wrong = H.copy(); wrong[0, 2] += 150
    monkeypatch.setattr(hybrid_module, "compute_visible_line_metrics", lambda *x: line_metrics(70,.01))
    assessment = RobustHybridSelector().assess(np.zeros((1080,1920,3),np.uint8),
                                                result(matrix=wrong), predictions(wrong), "ai_supported_hybrid")
    assert assessment["semantic_cross_check"]["median_px"] < 1e-6
    assert not assessment["accepted"] and "line_alignment_median_above_30px" in assessment["rejection_reasons"]


def test_degenerate_fallback_and_invalid_semantics(monkeypatch):
    monkeypatch.setattr(hybrid_module, "compute_visible_line_metrics", lambda *x: line_metrics())
    names = ["corner_top_left", "corner_bottom_left", "penalty_box_left_top_goal",
             "penalty_box_left_bottom_goal", "goal_area_left_top_goal", "goal_area_left_bottom_goal"]
    selector=RobustHybridSelector(); rows=predictions(names=names)
    rows.append({"landmark_id":"unknown", "image_x":1., "image_y":2., "raw_model_score":.9,
                 "visible":True, "source":"yolo_pitch", "model_version":"test"})
    assessment=selector.assess(np.zeros((1080,1920,3),np.uint8),result(),rows,"existing_fallback")
    assert not assessment["accepted"]
    assert "fallback_semantic_cross_check_degenerate" in assessment["rejection_reasons"]
    assert assessment["semantic_rejections"][0]["reason"] == "unsupported_landmark_id"


def test_coordinate_convention_inverse_and_backward_compatibility(monkeypatch):
    monkeypatch.setattr(hybrid_module, "compute_visible_line_metrics", lambda *x: line_metrics())
    selected, _ = RobustHybridSelector().select(np.zeros((1080,1920,3),np.uint8), result(), result(), result(),
                                                 predictions(), 0, 0, "s")
    assert np.allclose(selected.to_h_pitch_to_image_matrix() @ selected.to_h_image_to_pitch_matrix(), np.eye(3))
    assert isinstance(PitchLineCalibrator(), PitchLineCalibrator)
    assert selected.confidence == 0.0  # no annotations or calibrated uncertainty are injected
