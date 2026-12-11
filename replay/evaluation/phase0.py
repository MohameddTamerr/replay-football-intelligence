"""Phase 0 evaluation of persisted calibration and tracking predictions.

The evaluator deliberately separates prediction-only diagnostics from accuracy
metrics that require independently annotated ground truth.  It never promotes a
smooth trajectory or a small homography self-fit residual to an accuracy claim.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np


ANCHORS_PITCH = np.asarray(
    [[0.0, 0.0], [-52.5, -34.0], [-52.5, 34.0], [52.5, -34.0], [52.5, 34.0]],
    dtype=np.float64,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values: Iterable[float]) -> Optional[dict[str, float]]:
    data = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))])
    if data.size == 0:
        return None
    return {
        "count": int(data.size),
        "mean": round(float(np.mean(data)), 6),
        "median": round(float(np.median(data)), 6),
        "p95": round(float(np.percentile(data, 95)), 6),
        "max": round(float(np.max(data)), 6),
    }


def _unavailable(reason: str, requires: str) -> dict[str, str]:
    return {"status": "unavailable", "reason": reason, "requires": requires}


def _load_json_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    if path.suffix.lower() == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("Reading Parquet requires pandas and pyarrow") from exc
        return pd.read_parquet(path).to_dict(orient="records")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    for key in ("records", "results", "frames"):
        value = payload.get(key) if isinstance(payload, dict) else None
        if isinstance(value, list):
            return value
    raise ValueError(f"Could not find a record list in {path}")


def _matrix(record: dict[str, Any], direct_key: str, json_key: str) -> Optional[np.ndarray]:
    value = record.get(direct_key)
    if value is None:
        alias = {
            "homography_pitch_to_image": "homography_p2i",
            "homography_image_to_pitch": "homography_i2p",
        }.get(direct_key)
        value = record.get(alias) if alias else None
    if value is None:
        value = record.get(json_key)
    if isinstance(value, str) and value.strip():
        value = json.loads(value)
    if value is None:
        return None
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return None
    return matrix


def _project(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.hstack([points, np.ones((len(points), 1), dtype=np.float64)])
    projected = (H @ homogeneous.T).T
    valid = np.abs(projected[:, 2]) > 1e-9
    result = np.full((len(points), 2), np.nan, dtype=np.float64)
    result[valid] = projected[valid, :2] / projected[valid, 2:3]
    return result


def _runtime_from(path: Optional[Path], frame_count: int, preferred_keys: tuple[str, ...]) -> dict[str, Any]:
    if path is None or not path.exists():
        return _unavailable("No persisted runtime metadata was supplied.", "run metadata with elapsed time")
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = [payload]
    for key in ("runtime", "metrics", "descriptive_metrics"):
        if isinstance(payload.get(key), dict):
            candidates.append(payload[key])
    seconds = None
    selected_key = None
    for candidate in candidates:
        for key in preferred_keys:
            if candidate.get(key) is not None:
                seconds = float(candidate[key])
                selected_key = key
                break
        if seconds is not None:
            break
    if seconds is None:
        return _unavailable("Supplied metadata contains no recognized elapsed-time field.", "persisted elapsed seconds")
    return {
        "status": "available",
        "total_seconds": round(seconds, 6),
        "ms_per_evaluated_frame": round(seconds * 1000.0 / max(1, frame_count), 6),
        "source_field": selected_key,
        "source": str(path),
    }


def evaluate_calibration(
    path: Path,
    runtime_metadata: Optional[Path] = None,
    ground_truth: Optional[Path] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records = _load_json_records(path)
    failures: Counter[str] = Counter()
    residuals: list[float] = []
    confidences: list[float] = []
    conditions: list[float] = []
    inverse_errors: list[float] = []
    transitions: list[dict[str, Any]] = []
    valid: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    for record in records:
        success = str(record.get("success", False)).lower() in ("true", "1") if isinstance(record.get("success"), str) else bool(record.get("success", False))
        if not success:
            failures[str(record.get("failure_reason") or "unspecified_calibration_failure")] += 1
            continue
        H_p2i = _matrix(record, "homography_pitch_to_image", "homography_p2i_json")
        H_i2p = _matrix(record, "homography_image_to_pitch", "homography_i2p_json")
        if H_p2i is None or H_i2p is None:
            failures["successful_record_missing_valid_homography"] += 1
            continue
        frame_id = int(record.get("frame_id", len(valid)))
        timestamp_ms = int(float(record.get("timestamp_ms", 0) or 0))
        valid.append((frame_id, timestamp_ms, H_p2i, H_i2p))
        value = record.get("fitted_correspondence_residual_px", record.get("reprojection_error_px"))
        if value not in (None, ""):
            residuals.append(float(value))
        if record.get("confidence") not in (None, ""):
            confidences.append(float(record["confidence"]))
        conditions.append(float(np.linalg.cond(H_p2i)))
        product = H_i2p @ H_p2i
        if abs(product[2, 2]) > 1e-12:
            product = product / product[2, 2]
        inverse_errors.append(float(np.linalg.norm(product - np.eye(3), ord="fro")))

    valid.sort(key=lambda item: item[0])
    for previous, current in zip(valid, valid[1:]):
        pf, pts, pH, _ = previous
        cf, cts, cH, _ = current
        pxy = _project(pH, ANCHORS_PITCH)
        cxy = _project(cH, ANCHORS_PITCH)
        distances = np.linalg.norm(cxy - pxy, axis=1)
        finite = distances[np.isfinite(distances)]
        transitions.append({
            "previous_frame_id": pf,
            "frame_id": cf,
            "frame_gap": cf - pf,
            "timestamp_gap_ms": cts - pts,
            "median_projected_anchor_motion_px": round(float(np.median(finite)), 6) if finite.size else None,
            "max_projected_anchor_motion_px": round(float(np.max(finite)), 6) if finite.size else None,
        })

    ground_metric: dict[str, Any]
    if ground_truth is None or not ground_truth.exists():
        ground_metric = _unavailable(
            "No independently annotated image-to-pitch correspondences were supplied.",
            "per-frame image_xy and pitch_xy annotations",
        )
    else:
        gt_records = _load_json_records(ground_truth)
        by_frame = {frame_id: H_i2p for frame_id, _, _, H_i2p in valid}
        errors: list[float] = []
        for frame in gt_records:
            H_i2p = by_frame.get(int(frame["frame_id"]))
            if H_i2p is None:
                continue
            for point in frame.get("points", frame.get("correspondences", [])):
                predicted = _project(H_i2p, np.asarray([point["image_xy"]], dtype=np.float64))[0]
                target = np.asarray(point["pitch_xy"], dtype=np.float64)
                if np.all(np.isfinite(predicted)):
                    errors.append(float(np.linalg.norm(predicted - target)))
        ground_metric = {"status": "available", "error_m": _summary(errors)} if errors else _unavailable(
            "Ground-truth file had no frame/correspondence matches with predictions.",
            "matching frame IDs and annotated points",
        )

    transition_values = [row["median_projected_anchor_motion_px"] for row in transitions if row["median_projected_anchor_motion_px"] is not None]
    return {
        "input_records": len(records),
        "valid_homography_records": len(valid),
        "calibration_success_rate": round(len(valid) / max(1, len(records)), 6),
        "failure_categories": dict(sorted(failures.items())),
        "fitted_correspondence_residual_px": {
            "status": "diagnostic_only",
            "summary": _summary(residuals),
            "warning": "Self-fit residual is not independent geometric accuracy.",
        },
        "reported_confidence": _summary(confidences),
        "homography_condition_number": _summary(conditions),
        "inverse_consistency_frobenius_error": _summary(inverse_errors),
        "temporal_consistency": {
            "status": "diagnostic_only",
            "inter_sample_projected_anchor_motion_px": _summary(transition_values),
            "warning": "This mixes real camera motion with estimator drift and is not an accuracy metric without camera-motion ground truth.",
        },
        "ground_position_error": ground_metric,
        "runtime": _runtime_from(runtime_metadata, len(records), ("total_runtime_seconds", "total_stage2_seconds", "elapsed_seconds")),
    }, transitions


def _bbox_center(track: dict[str, Any]) -> Optional[np.ndarray]:
    bbox = track.get("bbox")
    if not isinstance(bbox, dict):
        return None
    try:
        return np.asarray([(float(bbox["x1"]) + float(bbox["x2"])) / 2.0, (float(bbox["y1"]) + float(bbox["y2"])) / 2.0])
    except (KeyError, TypeError, ValueError):
        return None


def evaluate_tracking(
    path: Path,
    runtime_metadata: Optional[Path] = None,
    ground_truth: Optional[Path] = None,
    teleport_threshold_px: float = 100.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frames = _load_json_records(path)
    observations: list[dict[str, Any]] = []
    for frame in frames:
        for track in frame.get("tracks", []):
            item = dict(track)
            item.setdefault("frame_id", frame.get("frame_id"))
            item.setdefault("timestamp_ms", frame.get("timestamp_ms"))
            observations.append(item)

    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    predicted = 0
    detected = 0
    for observation in observations:
        by_track[str(observation.get("track_id"))].append(observation)
        if observation.get("is_predicted"):
            predicted += 1
        else:
            detected += 1

    teleports: list[dict[str, Any]] = []
    gap_events = 0
    for track_id, items in by_track.items():
        items.sort(key=lambda row: int(row.get("frame_id", 0)))
        for previous, current in zip(items, items[1:]):
            frame_gap = int(current.get("frame_id", 0)) - int(previous.get("frame_id", 0))
            if frame_gap > 1:
                gap_events += 1
            pc = _bbox_center(previous)
            cc = _bbox_center(current)
            if pc is None or cc is None or frame_gap != 1:
                continue
            distance = float(np.linalg.norm(cc - pc))
            if distance >= teleport_threshold_px:
                teleports.append({
                    "track_id": track_id,
                    "previous_frame_id": int(previous.get("frame_id", 0)),
                    "frame_id": int(current.get("frame_id", 0)),
                    "center_displacement_px": round(distance, 6),
                    "previous_predicted": bool(previous.get("is_predicted")),
                    "current_predicted": bool(current.get("is_predicted")),
                })

    no_gt_reason = "No complete frame-level identity ground truth is present or supplied."
    accuracy = {
        "HOTA": _unavailable(no_gt_reason, "complete detection and identity annotations"),
        "IDF1": _unavailable(no_gt_reason, "complete detection and identity annotations"),
        "identity_switches": _unavailable(no_gt_reason, "complete identity annotations"),
        "track_fragmentation": _unavailable(no_gt_reason, "complete identity annotations"),
        "detection_recall": _unavailable(no_gt_reason, "complete detection annotations"),
    }
    if ground_truth is not None and ground_truth.exists():
        accuracy["ground_truth_adapter"] = _unavailable(
            "A ground-truth path was supplied, but Phase 0 does not assume an annotation dialect or silently approximate HOTA/IDF1.",
            "a documented MOTChallenge adapter and validated TrackEval integration",
        )

    return {
        "input_frames": len(frames),
        "observations": len(observations),
        "unique_tracker_ids": len(by_track),
        "detected_observations": detected,
        "predicted_observations": predicted,
        "predicted_observation_ratio": round(predicted / max(1, len(observations)), 6),
        "within_track_gap_events": gap_events,
        "teleport_diagnostics": {
            "status": "diagnostic_only",
            "threshold_px": teleport_threshold_px,
            "count": len(teleports),
            "warning": "A large image-plane step is a review trigger, not proof of an identity switch.",
        },
        "accuracy_metrics": accuracy,
        "runtime": _runtime_from(runtime_metadata, len(frames), ("total_stage4_seconds", "total_runtime_seconds", "elapsed_seconds")),
    }, teleports


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_phase0(
    output_dir: Path | str,
    calibration_path: Path | str | None = None,
    tracks_path: Path | str | None = None,
    calibration_runtime_path: Path | str | None = None,
    tracking_runtime_path: Path | str | None = None,
    calibration_ground_truth_path: Path | str | None = None,
    tracking_ground_truth_path: Path | str | None = None,
    teleport_threshold_px: float = 100.0,
    invocation: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate supplied artifacts and persist a self-describing evidence bundle."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema_version": "replay.phase0.evaluation.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "invocation": invocation,
        "inputs": {},
        "calibration": _unavailable("No calibration artifact supplied.", "calibration predictions"),
        "tracking": _unavailable("No tracking artifact supplied.", "tracking predictions"),
    }

    if calibration_path is not None:
        path = Path(calibration_path).resolve()
        report["inputs"]["calibration"] = {"path": str(path), "sha256": _sha256(path)}
        metrics, transitions = evaluate_calibration(
            path,
            Path(calibration_runtime_path).resolve() if calibration_runtime_path else None,
            Path(calibration_ground_truth_path).resolve() if calibration_ground_truth_path else None,
        )
        report["calibration"] = metrics
        _write_csv(
            out / "calibration_transitions.csv",
            transitions,
            ["previous_frame_id", "frame_id", "frame_gap", "timestamp_gap_ms", "median_projected_anchor_motion_px", "max_projected_anchor_motion_px"],
        )

    if tracks_path is not None:
        path = Path(tracks_path).resolve()
        report["inputs"]["tracking"] = {"path": str(path), "sha256": _sha256(path)}
        metrics, teleports = evaluate_tracking(
            path,
            Path(tracking_runtime_path).resolve() if tracking_runtime_path else None,
            Path(tracking_ground_truth_path).resolve() if tracking_ground_truth_path else None,
            teleport_threshold_px,
        )
        report["tracking"] = metrics
        _write_csv(
            out / "tracking_teleports.csv",
            teleports,
            ["track_id", "previous_frame_id", "frame_id", "center_displacement_px", "previous_predicted", "current_predicted"],
        )

    target = out / "evaluation.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
