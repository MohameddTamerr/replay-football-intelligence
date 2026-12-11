"""Independent annotation benchmark preparation and calibration evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from replay.calibration.pitch_model import PitchModel


LANDMARKS: dict[str, tuple[float, float]] = {
    "corner_left_far": (-52.5, 34.0), "corner_left_near": (-52.5, -34.0),
    "corner_right_far": (52.5, 34.0), "corner_right_near": (52.5, -34.0),
    "halfway_far_touchline": (0.0, 34.0), "halfway_near_touchline": (0.0, -34.0),
    "center_spot": (0.0, 0.0), "center_circle_left": (-9.15, 0.0),
    "center_circle_right": (9.15, 0.0), "center_circle_far": (0.0, 9.15),
    "center_circle_near": (0.0, -9.15), "left_penalty_spot": (-41.5, 0.0),
    "right_penalty_spot": (41.5, 0.0),
    "left_penalty_area_far": (-36.0, 20.16), "left_penalty_area_near": (-36.0, -20.16),
    "right_penalty_area_far": (36.0, 20.16), "right_penalty_area_near": (36.0, -20.16),
    "left_goal_area_far": (-47.0, 9.16), "left_goal_area_near": (-47.0, -9.16),
    "right_goal_area_far": (47.0, 9.16), "right_goal_area_near": (47.0, -9.16),
}

FAILURE_CATEGORIES = {
    "wrong_semantic_correspondences", "insufficient_landmarks", "degenerate_geometry",
    "incorrect_homography", "camera_cut_propagation", "temporal_interpolation_artifact",
    "stale_calibration_state", "incorrect_pitch_dimensions", "segmentation_contamination",
    "unknown_cause",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_revision(root: Path) -> dict[str, Any]:
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
        return {"commit": revision, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def _video_metadata(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"fps": fps, "frame_count": frames, "width": width, "height": height,
            "duration_seconds": frames / fps if fps > 0 else None}


def _detected_cuts(path: Optional[Path]) -> list[int]:
    if path is None or not path.exists():
        return []
    result: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        value = row.get("frame_id", row.get("start_frame"))
        if value is not None:
            result.append(int(value))
    return sorted(set(result))


def _candidate_frames(frame_count: int, cuts: list[int], extra: list[int] | None = None) -> list[dict[str, Any]]:
    chosen: dict[int, set[str]] = {}
    for fraction in (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99):
        fid = min(max(0, int(round((frame_count - 1) * fraction))), max(0, frame_count - 1))
        chosen.setdefault(fid, set()).add(f"uniform_{fraction:.2f}")
    selected_cuts = cuts
    if len(cuts) > 8:
        selected_cuts = [cuts[i] for i in np.linspace(0, len(cuts) - 1, 8, dtype=int)]
    for cut in selected_cuts:
        for offset in (-2, 0, 2):
            fid = cut + offset
            if 0 <= fid < frame_count:
                chosen.setdefault(fid, set()).add("detector_cut_context")
    for fid in extra or []:
        if 0 <= fid < frame_count:
            chosen.setdefault(fid, set()).add("phase0_motion_review_candidate")
    return [{"frame_id": fid, "selection_reasons": sorted(reasons), "review_tags": []}
            for fid, reasons in sorted(chosen.items())]


def prepare_benchmark(root: Path | str, output_dir: Path | str) -> dict[str, Any]:
    root_path, out = Path(root).resolve(), Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(exist_ok=True)
    specs = [
        ("sample_match", "development", "data/test/sample_match.mp4",
         "outputs/sample_match/broadcast/camera_cuts.jsonl", "outputs/validation/stage_02/calibration.json",
         "sparse_learned", [48, 96, 108, 120, 132, 144, 156, 168]),
        ("known_true_replay", "validation", "data/test/known_true_replay.mp4",
         "outputs/known_true_replay_test/broadcast/camera_cuts.jsonl",
         "outputs/validation/combined_best_pipeline/known_true_replay/calibration.json", "sparse_summary", []),
        ("broadcast_replay_test", "held_out_test", "data/test/broadcast_replay_test.mp4",
         "outputs/broadcast_replay_test/broadcast/camera_cuts.jsonl",
         "outputs/validation/combined_best_pipeline/broadcast_replay_test/calibration.json", "sparse_summary", []),
    ]
    sources = []
    for source_id, split, video_rel, cuts_rel, calib_rel, calib_kind, extra in specs:
        video = root_path / video_rel
        if not video.exists():
            continue
        cuts = root_path / cuts_rel
        calibration = root_path / calib_rel
        metadata = _video_metadata(video)
        cut_frames = _detected_cuts(cuts)
        sources.append({
            "source_id": source_id, "split": split, "camera_type": "broadcast_or_edited_broadcast",
            "camera_type_evidence": "filename/repository usage only; annotator must verify",
            "video_path": str(video), "video_sha256": _sha256(video), **metadata,
            "pitch_dimensions": {"length_m": 105.0, "width_m": 68.0, "status": "assumed_unverified_for_source",
                                 "provenance": "RE:PLAY canonical PitchModel / IFAB-compatible nominal dimensions"},
            "calibration_artifact": str(calibration) if calibration.exists() else None,
            "calibration_artifact_kind": calib_kind,
            "calibration_sha256": _sha256(calibration) if calibration.exists() else None,
            "cut_predictions_path": str(cuts) if cuts.exists() else None,
            "cut_predictions_sha256": _sha256(cuts) if cuts.exists() else None,
            "detected_cut_frames": cut_frames,
            "candidate_frames": _candidate_frames(metadata["frame_count"], cut_frames, extra),
        })
    manifest = {
        "schema_version": "replay.phase05.benchmark-manifest.v1", "benchmark_id": "phase05_smoke_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "repository": _git_revision(root_path),
        "integrity": {"split_unit": "source_video", "test_set_tuning_forbidden": True,
                      "annotations_must_not_be_used_by_calibration": True},
        "coverage": {"available_sources": len(sources), "fixed_camera_sources": 0,
                     "missing": ["fixed/wide-angle footage", "verified stadium identities", "verified source-specific pitch dimensions"]},
        "requested_review_tags": ["clear_markings", "partial_pitch", "difficult_angle", "zoom", "pan_tilt",
                                  "occlusion", "weak_lines", "suspected_failure", "camera_cut"],
        "independent_quality_gate": {"status": "not_preregistered", "image_reprojection_threshold_px": None,
                                     "ground_error_threshold_m": None},
        "landmark_catalog": [{"landmark_id": key, "pitch_x": xy[0], "pitch_y": xy[1]} for key, xy in LANDMARKS.items()],
        "sources": sources,
    }
    (out / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    annotations = {
        "schema_version": "replay.phase05.annotations.v1", "benchmark_id": manifest["benchmark_id"],
        "annotation_version": "0.1.0-draft", "status": "empty_template",
        "protocol": {"minimum_frame_reviewers": 1, "recommended_frame_reviewers": 2,
                     "allowed_confidence": ["high", "medium", "low"],
                     "validated_frames_only_in_metrics": True},
        "videos": [{"source_id": s["source_id"], "video_sha256": s["video_sha256"],
                    "cut_review_ranges": [], "frames": []} for s in sources],
    }
    annotation_path = out / "ground_truth_annotations.json"
    if not annotation_path.exists():
        annotation_path.write_text(json.dumps(annotations, indent=2), encoding="utf-8")
    return manifest


def _parse_matrix(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, list) and len(value) == 3 and all(isinstance(row, str) for row in value):
        value = [[float(x) for x in row.split()] for row in value]
    matrix = np.asarray(value, dtype=np.float64)
    return matrix if matrix.shape == (3, 3) and np.all(np.isfinite(matrix)) else None


def _load_calibration(path: Path) -> dict[int, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload if isinstance(payload, list) else payload.get("sample_homographies", payload.get("records", []))
    result = {}
    for record in records:
        p2i = _parse_matrix(record.get("homography_pitch_to_image", record.get("homography_p2i", record.get("homography_p2i_json"))))
        i2p = _parse_matrix(record.get("homography_image_to_pitch", record.get("homography_i2p", record.get("homography_i2p_json"))))
        if p2i is not None and i2p is None:
            try: i2p = np.linalg.inv(p2i)
            except np.linalg.LinAlgError: pass
        result[int(record["frame_id"])] = {**record, "p2i": p2i, "i2p": i2p,
                                           "success": bool(record.get("success", p2i is not None))}
    return result


def _project(H: np.ndarray, xy: tuple[float, float] | list[float]) -> Optional[np.ndarray]:
    q = H @ np.asarray([float(xy[0]), float(xy[1]), 1.0])
    return q[:2] / q[2] if abs(q[2]) > 1e-9 and np.all(np.isfinite(q)) else None


def _stats(values: list[float]) -> Optional[dict[str, float]]:
    if not values: return None
    a = np.asarray(values, dtype=np.float64)
    return {"count": len(values), "mean": round(float(np.mean(a)), 6), "median": round(float(np.median(a)), 6),
            "p90": round(float(np.percentile(a, 90)), 6), "p95": round(float(np.percentile(a, 95)), 6),
            "max": round(float(np.max(a)), 6)}


def _unavailable(reason: str, requires: str) -> dict[str, str]:
    return {"status": "unavailable", "reason": reason, "requires": requires}


def _validated_frames(annotations: dict[str, Any], source_id: str) -> list[dict[str, Any]]:
    video = next((v for v in annotations.get("videos", []) if v.get("source_id") == source_id), None)
    if not video: return []
    return [f for f in video.get("frames", []) if f.get("review", {}).get("status") == "validated"]


def _video_annotation_record(annotations: dict[str, Any], source_id: str) -> dict[str, Any]:
    return next((v for v in annotations.get("videos", []) if v.get("source_id") == source_id), {})


def _simple_plot(path: Path, title: str, points: list[tuple[float, float]], x_label: str, y_label: str) -> None:
    if not points:
        return
    canvas = np.full((720, 1100, 3), 250, dtype=np.uint8)
    left, top, right, bottom = 100, 70, 1050, 640
    cv2.rectangle(canvas, (left, top), (right, bottom), (30, 30, 30), 2)
    xs = np.asarray([p[0] for p in points]); ys = np.asarray([p[1] for p in points])
    xmin, xmax = float(xs.min()), float(xs.max()); ymin, ymax = float(ys.min()), float(ys.max())
    if xmax <= xmin: xmax = xmin + 1.0
    if ymax <= ymin: ymax = ymin + 1.0
    for x, y in points:
        px = int(left + (x - xmin) / (xmax - xmin) * (right - left))
        py = int(bottom - (y - ymin) / (ymax - ymin) * (bottom - top))
        cv2.circle(canvas, (px, py), 5, (25, 90, 210), -1)
    cv2.putText(canvas, title, (left, 38), cv2.FONT_HERSHEY_SIMPLEX, .9, (20, 20, 20), 2)
    cv2.putText(canvas, x_label, ((left + right) // 2 - 80, 695), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 1)
    cv2.putText(canvas, y_label, (8, 45), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1)
    cv2.imwrite(str(path), canvas)


def _evaluate_cuts(manifest: dict[str, Any], annotations: dict[str, Any], source_results: list[dict[str, Any]]) -> dict[str, Any]:
    predicted_total = true_total = tp = 0
    missed: list[dict[str, Any]] = []; false: list[dict[str, Any]] = []
    evaluated_ranges = 0; annotated_cut_rows: list[tuple[dict[str, Any], int]] = []
    for source in manifest.get("sources", []):
        ann = _video_annotation_record(annotations, source["source_id"])
        predicted = set(int(v) for v in source.get("detected_cut_frames", []))
        for review in ann.get("cut_review_ranges", []):
            if review.get("status") != "validated":
                continue
            start, end = int(review["start_frame"]), int(review["end_frame"])
            truth = set(int(v) for v in review.get("cut_frames", []))
            annotated_cut_rows.extend((source, value) for value in sorted(truth))
            pred = {v for v in predicted if start <= v <= end}
            overlap = truth & pred; tp += len(overlap); true_total += len(truth); predicted_total += len(pred); evaluated_ranges += 1
            missed.extend({"source_id": source["source_id"], "frame_id": v} for v in sorted(truth - pred))
            false.extend({"source_id": source["source_id"], "frame_id": v} for v in sorted(pred - truth))
    if not evaluated_ranges:
        return {"schema_version": "replay.phase05.cut-metrics.v1", **_unavailable(
            "No independently completed cut-review ranges exist.", "complete cut/no-cut labels over declared frame ranges"),
            "precision": None, "recall": None, "f1": None, "missed_cuts": [], "false_positives": [], "reacquisition": None}
    precision = tp / predicted_total if predicted_total else (1.0 if not true_total else 0.0)
    recall = tp / true_total if true_total else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    threshold = manifest.get("independent_quality_gate", {}).get("image_reprojection_threshold_px")
    reacquisition: Any = _unavailable("No preregistered independent geometric quality gate exists.",
                                      "per-frame validated landmarks and a preregistered pass threshold")
    if threshold is not None:
        rows = []
        result_by_source = {r["source_id"]: r for r in source_results}
        for source, cut_frame in annotated_cut_rows:
            per_frame = result_by_source.get(source["source_id"], {}).get("per_frame", [])
            passing = []
            for row in per_frame:
                summary = row.get("image_error_px")
                if row["frame_id"] >= cut_frame and summary and summary.get("median") is not None and summary["median"] <= float(threshold):
                    passing.append(row["frame_id"])
            first = min(passing) if passing else None
            latency = first - cut_frame if first is not None else None
            rows.append({"source_id": source["source_id"], "cut_frame": cut_frame, "reacquired_frame": first,
                         "latency_frames": latency,
                         "latency_seconds": round(latency / float(source["fps"]), 6) if latency is not None else None})
        reacquisition = {"status": "available", "quality_threshold_px": threshold, "cuts": rows}
    return {"schema_version": "replay.phase05.cut-metrics.v1", "status": "available", "evaluated_ranges": evaluated_ranges,
            "true_positives": tp, "predicted_cuts": predicted_total, "annotated_cuts": true_total,
            "precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6),
            "missed_cuts": missed, "false_positives": false, "reacquisition": reacquisition}


def _draw_overlay(video_path: Path, frame: dict[str, Any], prediction: dict[str, Any], target: Path) -> None:
    cap = cv2.VideoCapture(str(video_path)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame["frame_id"])); ok, image = cap.read(); cap.release()
    if not ok: return
    H = prediction.get("p2i")
    if H is not None:
        model = PitchModel()
        for poly in model.get_all_pitch_polylines().values():
            projected = []
            for point in poly:
                q = _project(H, point)
                if q is not None: projected.append(tuple(np.rint(q).astype(int)))
            if len(projected) >= 2: cv2.polylines(image, [np.asarray(projected, np.int32)], False, (255, 180, 0), 1)
    for landmark in frame.get("landmarks", []):
        gt = np.asarray([landmark["image_x"], landmark["image_y"]], dtype=float)
        pred = _project(H, [landmark["pitch_x"], landmark["pitch_y"]]) if H is not None else None
        cv2.circle(image, tuple(np.rint(gt).astype(int)), 6, (0, 255, 0), -1)
        if pred is not None:
            cv2.circle(image, tuple(np.rint(pred).astype(int)), 5, (0, 0, 255), -1)
            cv2.arrowedLine(image, tuple(np.rint(gt).astype(int)), tuple(np.rint(pred).astype(int)), (0, 255, 255), 2)
    cv2.imwrite(str(target), image)


def evaluate_benchmark(manifest_path: Path | str, annotations_path: Path | str, output_dir: Path | str) -> dict[str, Any]:
    manifest_path, annotations_path, out = Path(manifest_path), Path(annotations_path), Path(output_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True); (out / "diagnostics").mkdir(exist_ok=True)
    all_image_errors: list[float] = []; all_ground_errors: list[float] = []; confidence_pairs: list[tuple[float, float]] = []
    error_time_points: dict[str, list[tuple[float, float]]] = {}
    source_results = []; failures: list[dict[str, Any]] = []; temporal_deltas: list[float] = []
    source_type_errors: dict[str, list[float]] = {}
    image_region_errors: dict[str, list[float]] = {}
    camera_condition_errors: dict[str, list[float]] = {}
    total_validated = total_with_prediction = 0
    ground_scale_verified = True
    for source in manifest.get("sources", []):
        frames = _validated_frames(annotations, source["source_id"]); total_validated += len(frames)
        predictions = _load_calibration(Path(source["calibration_artifact"])) if source.get("calibration_artifact") and Path(source["calibration_artifact"]).exists() else {}
        image_errors: list[float] = []; ground_errors: list[float] = []; with_prediction = 0
        scale_ok = source.get("pitch_dimensions", {}).get("status") == "verified"
        ground_scale_verified &= scale_ok
        per_frame = []; source_error_points: list[tuple[float, float]] = []; residual_frames: list[dict[str, Any]] = []
        for frame in frames:
            pred = predictions.get(int(frame["frame_id"])); frame_image: list[float] = []; frame_ground: list[float] = []
            residuals: dict[str, list[float]] = {}
            if pred and pred.get("success") and pred.get("p2i") is not None:
                with_prediction += 1; total_with_prediction += 1
                for lm in frame.get("landmarks", []):
                    gt_img = np.asarray([lm["image_x"], lm["image_y"]], dtype=float)
                    projected_img = _project(pred["p2i"], [lm["pitch_x"], lm["pitch_y"]])
                    if projected_img is not None:
                        err = float(np.linalg.norm(projected_img - gt_img)); image_errors.append(err); all_image_errors.append(err); frame_image.append(err)
                        residuals[str(lm["landmark_id"])] = (projected_img - gt_img).tolist()
                        width, height = int(source.get("width", 0)), int(source.get("height", 0))
                        if width > 0 and height > 0:
                            col = min(2, max(0, int(3.0 * float(lm["image_x"]) / width)))
                            row = min(2, max(0, int(3.0 * float(lm["image_y"]) / height)))
                            image_region_errors.setdefault(f"r{row}_c{col}", []).append(err)
                        candidate = next((item for item in source.get("candidate_frames", []) if item.get("frame_id") == frame.get("frame_id")), {})
                        conditions = set(frame.get("review_tags", []))
                        conditions.add(str(candidate.get("queue_class", "unclassified")))
                        conditions.update(candidate.get("selection_reasons", []))
                        for condition in conditions:
                            camera_condition_errors.setdefault(condition, []).append(err)
                    if scale_ok and pred.get("i2p") is not None:
                        projected_pitch = _project(pred["i2p"], gt_img)
                        if projected_pitch is not None:
                            err = float(np.linalg.norm(projected_pitch - [lm["pitch_x"], lm["pitch_y"]])); ground_errors.append(err); all_ground_errors.append(err); frame_ground.append(err)
                conf = pred.get("confidence")
                if conf is not None and frame_image: confidence_pairs.append((float(conf), float(np.median(frame_image))))
                if frame_image: source_error_points.append((float(frame["frame_id"]), float(np.median(frame_image))))
                if frame_image:
                    source_label = str(pred.get("source_type", pred.get("source", "observed_sparse"))).lower()
                    source_type_errors.setdefault(source_label, []).extend(frame_image)
                _draw_overlay(Path(source["video_path"]), frame, pred, out / "diagnostics" / f'{source["source_id"]}_f{int(frame["frame_id"]):06d}.jpg')
            category = frame.get("failure_classification")
            if category:
                if category not in FAILURE_CATEGORIES: raise ValueError(f"Unknown failure category: {category}")
                failures.append({"source_id": source["source_id"], "frame_id": frame["frame_id"], "category": category,
                                 "evidence": frame.get("failure_evidence")})
            per_frame.append({"frame_id": frame["frame_id"], "landmark_count": len(frame.get("landmarks", [])),
                              "prediction_available": bool(pred), "image_error_px": _stats(frame_image),
                              "ground_error_m": _stats(frame_ground) if scale_ok else None})
            residual_frames.append({"frame_id": int(frame["frame_id"]), "shot_id": frame.get("shot_id"), "residuals": residuals})
        residual_frames.sort(key=lambda row: row["frame_id"])
        for previous, current in zip(residual_frames, residual_frames[1:]):
            if current["frame_id"] - previous["frame_id"] != 1:
                continue
            if previous.get("shot_id") is not None and current.get("shot_id") != previous.get("shot_id"):
                continue
            for landmark_id in set(previous["residuals"]) & set(current["residuals"]):
                temporal_deltas.append(float(np.linalg.norm(
                    np.asarray(current["residuals"][landmark_id]) - np.asarray(previous["residuals"][landmark_id])
                )))
        source_results.append({"source_id": source["source_id"], "split": source["split"], "validated_frames": len(frames),
                               "frames_with_valid_prediction": with_prediction, "image_reprojection_error_px": _stats(image_errors),
                               "ground_position_error_m": _stats(ground_errors) if scale_ok else _unavailable(
                                   "Source-specific pitch dimensions are not verified.", "verified pitch dimensions and provenance"),
                               "per_frame": per_frame})
        error_time_points[source["source_id"]] = source_error_points
        _simple_plot(out / "diagnostics" / f'{source["source_id"]}_error_over_time.png',
                     f'{source["source_id"]}: independent reprojection error', source_error_points, "frame", "median error px")
    if total_validated == 0:
        image_metric = _unavailable("No independently validated landmark annotations exist.", "validated manual landmark annotations")
        ground_metric = _unavailable("No independently validated landmarks or verified source pitch dimensions exist.", "validated landmarks and verified dimensions")
    else:
        image_metric = {"status": "available", "summary": _stats(all_image_errors)} if all_image_errors else _unavailable("No exact-frame predictions matched validated annotations.", "matching predictions")
        ground_metric = ({"status": "available", "summary": _stats(all_ground_errors)} if all_ground_errors else
                         _unavailable("Ground scale is unverified or no exact-frame predictions matched.", "verified dimensions and matching predictions"))
    gate = manifest.get("independent_quality_gate", {})
    image_gate = gate.get("image_reprojection_threshold_px")
    passing_geometric = None
    if image_gate is not None:
        passing_geometric = sum(
            1 for source_result in source_results for row in source_result["per_frame"]
            if row.get("image_error_px") and row["image_error_px"].get("median") is not None
            and row["image_error_px"]["median"] <= float(image_gate)
        )
    coverage = {"total_evaluated_frames": total_validated, "frames_with_valid_calibration": total_with_prediction,
                "frames_missing_calibration": total_validated - total_with_prediction,
                "frames_passing_independent_geometric_gate": passing_geometric,
                "frames_rejected_by_confidence_gate": None,
                "gate_status": gate.get("status", "not_preregistered")}
    temporal_metric = ({"status": "available", "consecutive_landmark_residual_delta_px": _stats(temporal_deltas),
                        "interpretation": "Change in prediction-minus-ground-truth residual; real camera motion is subtracted by the independent annotation.",
                        "error_by_calibration_source_type_px": {key: _stats(values) for key, values in sorted(source_type_errors.items())},
                        "error_by_image_region_px": {key: _stats(values) for key, values in sorted(image_region_errors.items())},
                        "error_by_camera_condition_px": {key: _stats(values) for key, values in sorted(camera_condition_errors.items())}}
                       if temporal_deltas else _unavailable(
                           "No consecutive validated frames share semantic landmarks within a shot.",
                           "dense consecutive landmark annotations with shot/cut labels"))
    metrics = {"schema_version": "replay.phase05.calibration-metrics.v1", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "image_reprojection_error_px": image_metric, "ground_position_error_m": ground_metric,
               "error_by_image_region_px": ({key: _stats(values) for key, values in sorted(image_region_errors.items())}
                                             if image_region_errors else _unavailable("No validated landmark errors exist.", "validated exact-frame annotations")),
               "error_by_camera_condition_px": ({key: _stats(values) for key, values in sorted(camera_condition_errors.items())}
                                                  if camera_condition_errors else _unavailable("No annotated camera-condition errors exist.", "validated annotations and camera tags")),
               "coverage": coverage, "temporal_stability": _unavailable(
                   "Validated dense landmark sequences and a preregistered quality gate are absent.", "consecutive validated frames with shot/cut labels") if total_validated == 0 else temporal_metric,
               "sources": source_results}
    (out / "calibration_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    cut_metrics = _evaluate_cuts(manifest, annotations, source_results)
    (out / "cut_detection_metrics.json").write_text(json.dumps(cut_metrics, indent=2), encoding="utf-8")
    if len(confidence_pairs) >= 3:
        confidence = np.asarray([p[0] for p in confidence_pairs]); errors = np.asarray([p[1] for p in confidence_pairs])
        corr = float(np.corrcoef(confidence, errors)[0, 1]) if np.std(confidence) and np.std(errors) else None
        conf_result = {"status": "available", "pair_count": len(confidence_pairs), "pearson_confidence_vs_median_image_error": corr,
                       "pairs": [{"confidence": a, "median_image_error_px": b} for a, b in confidence_pairs],
                       "threshold_selection": "not_performed; preregistration or development-set analysis required"}
        _simple_plot(out / "diagnostics" / "confidence_vs_error.png", "Confidence versus independent error",
                     confidence_pairs, "reported confidence", "median error px")
    else:
        conf_result = _unavailable("Fewer than three validated confidence/error pairs exist.", "validated exact-frame annotations")
    (out / "confidence_analysis.json").write_text(json.dumps({"schema_version": "replay.phase05.confidence-analysis.v1", **conf_result}, indent=2), encoding="utf-8")
    (out / "failure_cases.json").write_text(json.dumps({"schema_version": "replay.phase05.failure-cases.v1",
        "status": "available" if failures else "unavailable", "reason": None if failures else "No evidence-backed manual failure classifications exist.",
        "cases": failures, "counts": dict(Counter(case["category"] for case in failures))}, indent=2), encoding="utf-8")
    (out / "diagnostics" / "diagnostic_status.json").write_text(json.dumps({"status": "available" if total_validated else "unavailable",
        "reason": None if total_validated else "Visual overlays and plots require validated annotations.",
        "generated_overlay_count": len(list((out / "diagnostics").glob("*.jpg")))}, indent=2), encoding="utf-8")
    return metrics
