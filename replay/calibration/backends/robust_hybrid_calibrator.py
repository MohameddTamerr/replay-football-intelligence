"""Phase 0.85 experimental hybrid candidate assessment and controlled fallback."""

from __future__ import annotations

from typing import Any, Iterable

import cv2
import numpy as np

from replay.calibration.backends.learned_pitch_calibrator import compute_visible_line_metrics
from replay.calibration.backends.yolo_semantic_calibrator import YoloSemanticCalibrator
from replay.calibration.homography_validator import validate_homography
from replay.calibration.pitch_model import PitchModel
from replay.schemas.calibration import CalibrationResult


def _project(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    q = (H @ np.c_[points, np.ones(len(points))].T).T
    out = np.full((len(points), 2), np.nan, dtype=np.float64)
    good = np.abs(q[:, 2]) > 1e-9
    out[good] = q[good, :2] / q[good, 2:3]
    return out


class RobustHybridSelector:
    """Select among preserved candidates using explicit, auditable gates.

    This class never averages homography entries. The hybrid candidate must be
    produced by the existing bounded image-line optimizer. Here it is assessed
    against a separately extracted white-line mask and semantic residuals.
    """

    def __init__(self, pitch_model: PitchModel | None = None):
        self.pitch_model = pitch_model or PitchModel()
        self.semantic_validator = YoloSemanticCalibrator()

    def assess(self, frame_bgr: np.ndarray, result: CalibrationResult,
               predictions: Iterable[dict[str, Any]], role: str) -> dict[str, Any]:
        valid, rejected = self.semantic_validator.validate_predictions(list(predictions), frame_bgr.shape[:2])
        record: dict[str, Any] = {"role": role, "candidate_available": result.success,
            "candidate_backend": result.backend, "accepted": False, "rejection_reasons": [],
            "semantic_observations": len(valid), "semantic_rejections": rejected,
            "thresholds": {"line_median_px_max": 30.0, "line_overlap_min": 0.05,
                           "semantic_median_px_max": 20.0, "semantic_p90_px_max": 40.0}}
        if not result.success:
            record["rejection_reasons"].append("candidate_generation_failed:" + str(result.failure_reason))
            return record
        H = result.to_h_pitch_to_image_matrix()
        check = validate_homography(H, self.pitch_model, frame_bgr.shape[1], frame_bgr.shape[0],
                                    result.correspondence_count, result.reprojection_error_px)
        record["canonical_geometry"] = {"valid": check.is_valid, "failure_reason": check.failure_reason,
                                        "visible_pitch_fraction": check.visible_pitch_fraction,
                                        "condition_number": float(np.linalg.cond(H))}
        if not check.is_valid:
            record["rejection_reasons"].append("canonical_geometry_invalid:" + str(check.failure_reason))
            return record
        line = compute_visible_line_metrics(frame_bgr, H, self.pitch_model)
        record["separate_image_line_validation"] = line
        if line["visible_projected_pixels_count"] < 100:
            record["rejection_reasons"].append("insufficient_visible_line_pixels")
        if line["visible_projected_line_median_distance_px"] > 30.0:
            record["rejection_reasons"].append("line_alignment_median_above_30px")
        if line["visible_projected_line_overlap_ratio"] < 0.05:
            record["rejection_reasons"].append("line_overlap_below_0.05")
        if valid:
            pitch = np.array([self.pitch_model.get_landmarks()[r["landmark_id"]] for r in valid], np.float64)
            image = np.array([[r["image_x"], r["image_y"]] for r in valid], np.float64)
            residuals = np.linalg.norm(_project(H, pitch) - image, axis=1)
            median, p90 = float(np.median(residuals)), float(np.percentile(residuals, 90))
            hull_fraction = float(cv2.contourArea(cv2.convexHull(pitch.astype(np.float32))) /
                                  (self.pitch_model.length * self.pitch_model.width))
            record["semantic_cross_check"] = {"median_px": median, "p90_px": p90,
                "max_px": float(np.max(residuals)), "pitch_hull_fraction": hull_fraction,
                "per_landmark_px": {r["landmark_id"]: float(e) for r, e in zip(valid, residuals)}}
            if median > 20.0:
                record["rejection_reasons"].append("semantic_median_residual_above_20px")
            if p90 > 40.0:
                record["rejection_reasons"].append("semantic_p90_residual_above_40px")
            # A fallback cannot be certified by collinear centre-line points.
            if role == "existing_fallback" and hull_fraction < 0.002:
                record["rejection_reasons"].append("fallback_semantic_cross_check_degenerate")
        elif role == "existing_fallback":
            record["rejection_reasons"].append("fallback_has_no_semantic_cross_check")
        record["estimated_uncertainty"] = {
            "semantic_residual_p90_px": record.get("semantic_cross_check", {}).get("p90_px"),
            "line_distance_p90_px": line["visible_projected_line_p90_distance_px"],
            "statistical_status": "diagnostic_residuals_only_no_calibrated_noise_model",
        }
        record["accepted"] = not record["rejection_reasons"]
        return record

    def select(self, frame_bgr: np.ndarray, existing: CalibrationResult, ai: CalibrationResult,
               hybrid: CalibrationResult, predictions: Iterable[dict[str, Any]],
               frame_id: int, timestamp_ms: int, shot_id: str) -> tuple[CalibrationResult, dict[str, Any]]:
        rows = list(predictions)
        candidates = {
            "ai_semantic": self.assess(frame_bgr, ai, rows, "ai_semantic"),
            "ai_supported_hybrid": self.assess(frame_bgr, hybrid, rows, "ai_supported_hybrid"),
            "existing_fallback": self.assess(frame_bgr, existing, rows, "existing_fallback"),
        }
        selected_name = None; source = None; reason = None
        if candidates["ai_supported_hybrid"]["accepted"]:
            selected_name, source, reason = "ai_supported_hybrid", hybrid, "hybrid_passed_semantic_geometry_and_separate_line_gates"
        elif candidates["existing_fallback"]["accepted"]:
            selected_name, source, reason = "existing_fallback", existing, "ai_hybrid_unavailable_or_rejected_existing_passed_controlled_gates"
        else:
            reason = "neither_hybrid_nor_existing_candidate_passed_controlled_gates"
        provenance = {"frame_id": frame_id, "shot_id": shot_id, "selected_backend": selected_name,
                      "selection_reason": reason, "candidates": candidates,
                      "observation_provenance": ["yolo_pitch_semantic_points", "hsv_white_line_extraction"],
                      "camera_cut_policy": "never_propagate_across_confirmed_cut",
                      "temporal_interpolation": "disabled"}
        if source is None:
            return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms,
                backend="phase085_hybrid_with_controlled_fallback", success=False,
                failure_reason="no_reliable_calibration_candidate", metadata=provenance), provenance
        metadata = dict(source.metadata); metadata["phase085_selection"] = provenance
        return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms,
            backend="phase085_hybrid_with_controlled_fallback", success=True,
            homography_image_to_pitch=source.homography_image_to_pitch,
            homography_pitch_to_image=source.homography_pitch_to_image,
            confidence=0.0, reprojection_error_px=source.reprojection_error_px,
            correspondence_count=source.correspondence_count,
            visible_pitch_fraction=source.visible_pitch_fraction, is_interpolated=False,
            metadata=metadata), provenance
