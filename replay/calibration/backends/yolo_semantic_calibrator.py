"""Experimental semantic-keypoint homography backend (AGPL research path).

The model score is used only to filter observations.  It is deliberately not
reported as a calibrated homography confidence.  Correspondence self-fit and
white-line alignment are retained as separate diagnostics.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Optional

import cv2
import numpy as np

from replay.calibration.base import BaseCalibrator
from replay.calibration.backends.learned_pitch_calibrator import compute_visible_line_metrics
from replay.calibration.homography_validator import validate_homography
from replay.calibration.landmark_predictor import YoloPitchLandmarkPredictor
from replay.calibration.pitch_model import PitchModel
from replay.schemas.calibration import CalibrationResult


# These are fixed painted-line intersections or fixed painted spots.  The two
# horizontal circle apex labels are intentionally excluded: they are positions
# on a smooth curve, not independently identifiable painted intersections, and
# can be confused with image-dependent ellipse extrema.
AMBIGUOUS_LANDMARKS = {
    "center_circle_left": "smooth_circle_apex_not_an_exact_painted_intersection",
    "center_circle_right": "smooth_circle_apex_not_an_exact_painted_intersection",
}


def adapt_phase07_suggestions(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Explicit compatibility adapter for the immutable Phase-0.7 pilot cache."""
    adapted = []
    for row in rows:
        item = dict(row)
        item.setdefault("raw_model_score", item.get("confidence"))
        item.setdefault("visible", True)  # Phase-0.7 serialized only visible worker outputs
        item.setdefault("model_version", item.get("model"))
        item["source"] = "yolo_pitch"
        item["legacy_provenance"] = "phase07_visible_suggestion_cache"
        adapted.append(item)
    return adapted


def _project(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    q = (H @ np.c_[points, np.ones(len(points))].T).T
    return q[:, :2] / q[:, 2:3]


def _normalized_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Hartley-normalized DLT, used only to refine RANSAC inliers."""
    def normalize(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        center = points.mean(axis=0)
        rms = np.sqrt(np.mean(np.sum((points - center) ** 2, axis=1)))
        if not np.isfinite(rms) or rms < 1e-9:
            raise ValueError("degenerate_point_scale")
        scale = np.sqrt(2.0) / rms
        T = np.array([[scale, 0.0, -scale * center[0]],
                      [0.0, scale, -scale * center[1]], [0.0, 0.0, 1.0]])
        return _project(T, points), T

    s, Ts = normalize(np.asarray(src, dtype=np.float64))
    d, Td = normalize(np.asarray(dst, dtype=np.float64))
    A = []
    for (x, y), (u, v) in zip(s, d):
        A.extend(([-x, -y, -1, 0, 0, 0, u*x, u*y, u],
                  [0, 0, 0, -x, -y, -1, v*x, v*y, v]))
    _, _, vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    if not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        raise ValueError("non_finite_or_unscalable_homography")
    return H / H[2, 2]


class YoloSemanticCalibrator(BaseCalibrator):
    """Strict adapter from semantic model outputs to canonical homography."""

    def __init__(self, predictor: Optional[YoloPitchLandmarkPredictor] = None,
                 score_threshold: float = 0.50, ransac_threshold_px: float = 8.0):
        super().__init__(backend_name="experimental_yolo_semantic_v1")
        self.predictor = predictor
        self.score_threshold = float(score_threshold)
        self.ransac_threshold_px = float(ransac_threshold_px)
        self.is_loaded = predictor is not None

    def load_model(self, weights_path: Optional[str] = None, device: str = "cpu") -> None:
        self.predictor = YoloPitchLandmarkPredictor(weights_path=weights_path or
            "models/calibration/yolo_pitch_detection.pt", device=device,
            raw_score_threshold=self.score_threshold)
        self.is_loaded = True

    def unload_model(self) -> None:
        self.predictor = None
        self.is_loaded = False

    def validate_predictions(self, predictions: Iterable[dict[str, Any]],
                             image_shape: tuple[int, int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        height, width = image_shape
        rows = list(predictions)
        counts = Counter(str(r.get("landmark_id")) for r in rows)
        valid, rejected = [], []
        landmarks = self.pitch_model.get_landmarks()
        required = {"landmark_id", "image_x", "image_y", "raw_model_score", "visible", "source", "model_version"}
        for index, row in enumerate(rows):
            reason = None
            missing = sorted(required - row.keys())
            landmark_id = str(row.get("landmark_id", ""))
            score = row.get("raw_model_score")
            visible = row.get("visible")
            if missing:
                reason = "missing_fields:" + ",".join(missing)
            elif landmark_id not in landmarks:
                reason = "unsupported_landmark_id"
            elif counts[landmark_id] > 1:
                reason = "duplicate_semantic_id"
            elif landmark_id in AMBIGUOUS_LANDMARKS:
                reason = AMBIGUOUS_LANDMARKS[landmark_id]
            elif visible is not True:
                reason = "not_visible"
            try:
                x, y, value = float(row.get("image_x")), float(row.get("image_y")), float(score)
            except (TypeError, ValueError):
                x = y = value = float("nan")
                reason = reason or "non_numeric_coordinate_or_score"
            if reason is None and not np.all(np.isfinite([x, y, value])):
                reason = "non_finite_coordinate_or_score"
            elif reason is None and not 0.0 <= value <= 1.0:
                reason = "score_out_of_range"
            elif reason is None and value < self.score_threshold:
                reason = "below_score_threshold"
            elif reason is None and not (0.0 <= x < width and 0.0 <= y < height):
                reason = "coordinate_outside_image"
            if reason:
                rejected.append({"index": index, "landmark_id": landmark_id, "reason": reason})
            else:
                valid.append({"landmark_id": landmark_id, "image_x": x, "image_y": y,
                              "raw_model_score": value, "visible": True,
                              "source": row.get("source"),
                              "model_version": row.get("model_version", row.get("model"))})
        return valid, rejected

    def calibrate_from_predictions(self, frame: np.ndarray, predictions: Iterable[dict[str, Any]],
                                   frame_id: int = 0, timestamp_ms: int = 0) -> CalibrationResult:
        h, w = frame.shape[:2]
        prediction_rows = list(predictions)
        valid, rejected = self.validate_predictions(prediction_rows, (h, w))
        exact_supported = sorted(set(self.pitch_model.get_landmarks()) - set(AMBIGUOUS_LANDMARKS) - {"center_spot"})
        present = {row["landmark_id"] for row in valid}
        metadata: dict[str, Any] = {
            "prediction_validation": {"input_count": len(prediction_rows),
                                      "accepted_count": len(valid), "accepted": valid, "rejected": rejected,
                                      "supported_exact_landmark_count": len(exact_supported),
                                      "missing_exact_landmark_ids": sorted(set(exact_supported) - present)},
            "circle_semantics": {"center_circle_top_bottom": "fixed intersections of halfway line and circle",
                                 "center_circle_left_right": "excluded smooth-curve apex labels; never treated as image extrema"},
            "confidence_status": "not_computed_no_calibrated_combined_confidence",
            "verification_levels": {"mathematically_solvable": len(valid) >= 4,
                                    "geometrically_supported": False,
                                    "independently_verified": False},
        }
        if len(valid) < 6:
            return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms, backend=self.backend_name,
                                     success=False, failure_reason="insufficient_exact_correspondences_lt_6",
                                     correspondence_count=len(valid), metadata=metadata)
        pitch = np.array([self.pitch_model.get_landmarks()[r["landmark_id"]] for r in valid], np.float64)
        image = np.array([[r["image_x"], r["image_y"]] for r in valid], np.float64)
        pitch_span = np.ptp(pitch, axis=0); image_span = np.ptp(image, axis=0)
        pitch_hull_area = float(cv2.contourArea(cv2.convexHull(pitch.astype(np.float32))))
        image_hull_area = float(cv2.contourArea(cv2.convexHull(image.astype(np.float32))))
        diversity = {"pitch_span_m": pitch_span.tolist(), "image_span_px": image_span.tolist(),
                     "pitch_hull_fraction": pitch_hull_area / (self.pitch_model.length * self.pitch_model.width),
                     "image_hull_fraction": image_hull_area / (w * h)}
        metadata["distribution"] = diversity
        if min(pitch_span) < 10.0 or min(image_span) < 20.0 or diversity["pitch_hull_fraction"] < 0.002:
            return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms, backend=self.backend_name,
                                     success=False, failure_reason="degenerate_correspondence_distribution",
                                     correspondence_count=len(valid), metadata=metadata)
        H0, mask = cv2.findHomography(pitch, image, cv2.RANSAC, self.ransac_threshold_px,
                                      maxIters=5000, confidence=0.999)
        if H0 is None or mask is None:
            return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms, backend=self.backend_name,
                                     success=False, failure_reason="ransac_homography_failed",
                                     correspondence_count=len(valid), metadata=metadata)
        inlier = mask.ravel().astype(bool); n_in = int(inlier.sum()); ratio = n_in / len(valid)
        ids = [r["landmark_id"] for r in valid]
        metadata["ransac"] = {"threshold_px": self.ransac_threshold_px, "inlier_count": n_in,
                              "outlier_count": len(valid)-n_in, "inlier_ratio": ratio,
                              "inlier_landmark_ids": [x for x, keep in zip(ids, inlier) if keep],
                              "outlier_landmark_ids": [x for x, keep in zip(ids, inlier) if not keep]}
        if n_in < 6 or ratio < 0.60:
            return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms, backend=self.backend_name,
                                     success=False, failure_reason="insufficient_ransac_support",
                                     correspondence_count=n_in, metadata=metadata)
        try:
            H = _normalized_dlt(pitch[inlier], image[inlier])
            Hinv = np.linalg.inv(H); Hinv /= Hinv[2, 2]
        except (ValueError, np.linalg.LinAlgError):
            return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms, backend=self.backend_name,
                                     success=False, failure_reason="normalized_dlt_refinement_failed",
                                     correspondence_count=n_in, metadata=metadata)
        residuals = np.linalg.norm(_project(H, pitch) - image, axis=1)
        in_res = residuals[inlier]
        condition = float(np.linalg.cond(H))
        validation = validate_homography(H, self.pitch_model, w, h, n_in, float(np.mean(in_res)))
        line = compute_visible_line_metrics(frame, H, self.pitch_model)
        intersection_mask = np.array([("penalty_spot" not in name and "center_circle" not in name)
                                      for name in ids]) & inlier
        intersection_res = residuals[intersection_mask]
        top_bottom = [(a, b) for a, b in (("halfway_top", "halfway_bottom"),
                     ("center_circle_top", "center_circle_bottom")) if a in ids and b in ids]
        ordering_ok = all(image[ids.index(a), 1] < image[ids.index(b), 1] for a, b in top_bottom)
        line_supported = (line["visible_projected_pixels_count"] >= 100 and
                          line["visible_projected_line_median_distance_px"] <= 30.0)
        geometric_supported = bool(validation.is_valid and ordering_ok and ratio >= .60)
        metadata.update({
            "self_fit_residuals_px": {"mean_inliers": float(np.mean(in_res)), "median_inliers": float(np.median(in_res)),
                                      "p95_inliers": float(np.percentile(in_res, 95)),
                                      "mean_all": float(np.mean(residuals))},
            "matrix_condition_number": condition,
            "line_intersection_consistency": {
                "tested_inlier_count": int(intersection_mask.sum()),
                "median_self_fit_px": float(np.median(intersection_res)) if len(intersection_res) else None,
                "within_ransac_threshold": bool(len(intersection_res) and np.median(intersection_res) <= self.ransac_threshold_px),
            },
            "semantic_ordering": {"tested_pairs": top_bottom, "top_before_bottom": ordering_ok},
            "pitch_orientation": {"vertical_axis_supported": ordering_ok,
                                  "left_right_absolute_identity": "model_assigned_not_externally_verified",
                                  "mirror_ambiguity_resolved": False},
            "independent_white_line_evidence": line,
            "unsupported_extrapolation_check": {"visible_pitch_fraction": validation.visible_pitch_fraction,
                                                 "passes_viewport_gate": validation.visible_pitch_fraction >= 0.02},
            "verification_levels": {"mathematically_solvable": True,
                                    "geometrically_supported": geometric_supported,
                                    "independently_verified": line_supported,
                                    "independent_ground_truth_accuracy": "unavailable"},
        })
        if not validation.is_valid or not ordering_ok:
            return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms, backend=self.backend_name,
                                     success=False, failure_reason=validation.failure_reason or "semantic_ordering_failed",
                                     reprojection_error_px=float(np.mean(in_res)), correspondence_count=n_in,
                                     visible_pitch_fraction=validation.visible_pitch_fraction, metadata=metadata)
        return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms, backend=self.backend_name,
                                 success=True, homography_image_to_pitch=Hinv.tolist(),
                                 homography_pitch_to_image=H.tolist(), confidence=0.0,
                                 reprojection_error_px=float(np.mean(in_res)), correspondence_count=n_in,
                                 visible_pitch_fraction=validation.visible_pitch_fraction,
                                 is_interpolated=False, metadata=metadata)

    def calibrate_frame(self, frame: Any, frame_id: int = 0, timestamp_ms: int = 0) -> CalibrationResult:
        if self.predictor is None:
            return CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms, backend=self.backend_name,
                                     success=False, failure_reason="predictor_not_loaded")
        return self.calibrate_from_predictions(frame, self.predictor.predict(frame), frame_id, timestamp_ms)
