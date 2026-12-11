"""Prepare a deterministic, prediction-independent Phase 0.6 annotation queue."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from replay.calibration.pitch_model import PitchModel
from replay.evaluation.phase05 import _git_revision, _video_metadata


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_metrics(video: Path, frame_ids: list[int]) -> dict[int, dict[str, float]]:
    """Measure observable image properties without consulting calibration predictions."""
    cap = cv2.VideoCapture(str(video))
    result: dict[int, dict[str, float]] = {}
    previous_gray: np.ndarray | None = None
    previous_id: int | None = None
    for frame_id in sorted(frame_ids):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, image = cap.read()
        if not ok:
            continue
        small = cv2.resize(image, (480, 270), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        turf = cv2.inRange(hsv, (28, 25, 25), (95, 255, 255)) > 0
        white = cv2.inRange(hsv, (0, 0, 135), (180, 90, 255)) > 0
        near_turf = cv2.dilate(turf.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        rows = np.flatnonzero(np.mean(turf, axis=1) > 0.08)
        span = float((rows[-1] - rows[0] + 1) / turf.shape[0]) if len(rows) else 0.0
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        motion = 0.0
        if previous_gray is not None and previous_id is not None:
            corners = cv2.goodFeaturesToTrack(previous_gray, 180, 0.01, 7)
            if corners is not None:
                nxt, status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, corners, None)
                if nxt is not None and status is not None and np.any(status.ravel() == 1):
                    delta = nxt[status.ravel() == 1] - corners[status.ravel() == 1]
                    motion = float(np.median(np.linalg.norm(delta.reshape(-1, 2), axis=1)))
        result[frame_id] = {
            "turf_fraction": round(float(np.mean(turf)), 6),
            "white_on_or_near_turf_fraction": round(float(np.mean(white & near_turf)), 6),
            "turf_vertical_span_fraction": round(span, 6),
            "sampled_optical_flow_px": round(motion, 6),
        }
        previous_gray, previous_id = gray, frame_id
    cap.release()
    return result


def _audit_motion_frames(csv_path: Path, excluded: set[int], count: int = 2) -> list[int]:
    if not csv_path.exists():
        return []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float(row.get("median_projected_anchor_motion_px") or 0.0), reverse=True)
    selected: list[int] = []
    for row in rows:
        frame_id = int(row["frame_id"])
        if frame_id not in excluded and frame_id not in selected:
            selected.append(frame_id)
        if len(selected) == count:
            break
    return selected


def _choose_stress(metrics: dict[int, dict[str, float]], excluded: set[int], count: int) -> list[tuple[int, str]]:
    rankings = [
        ("high_camera_motion_proxy", "sampled_optical_flow_px", True),
        ("low_pitch_visibility_proxy", "turf_fraction", False),
        ("weak_marking_visibility_proxy", "white_on_or_near_turf_fraction", False),
        ("tight_vertical_pitch_coverage_proxy", "turf_vertical_span_fraction", False),
        ("wide_vertical_pitch_coverage_proxy", "turf_vertical_span_fraction", True),
    ]
    chosen: list[tuple[int, str]] = []
    for reason, key, reverse in rankings:
        ranked = sorted(metrics, key=lambda fid: metrics[fid][key], reverse=reverse)
        frame_id = next((fid for fid in ranked if fid not in excluded and all(abs(fid - prior) >= 10 for prior in excluded)), None)
        if frame_id is not None:
            chosen.append((frame_id, reason)); excluded.add(frame_id)
        if len(chosen) == count:
            return chosen
    # Deterministic fill using a robust sum of percentile ranks.
    keys = [item[1] for item in rankings]
    candidates = [fid for fid in metrics if fid not in excluded]
    score: dict[int, float] = {fid: 0.0 for fid in candidates}
    for key in keys:
        ordered = sorted(candidates, key=lambda fid: metrics[fid][key])
        denom = max(1, len(ordered) - 1)
        for rank, fid in enumerate(ordered):
            score[fid] += abs(rank / denom - 0.5)
    for frame_id in sorted(candidates, key=lambda fid: (-score[fid], fid)):
        if all(abs(frame_id - prior) >= 10 for prior in excluded):
            chosen.append((frame_id, "extreme_image_condition_proxy")); excluded.add(frame_id)
        if len(chosen) == count:
            break
    return chosen


def _render_contact_sheet(video: Path, candidates: list[dict[str, Any]], destination: Path) -> None:
    cap = cv2.VideoCapture(str(video)); tiles = []
    for item in candidates:
        cap.set(cv2.CAP_PROP_POS_FRAMES, item["frame_id"]); ok, image = cap.read()
        if not ok:
            continue
        image = cv2.resize(image, (384, 216), interpolation=cv2.INTER_AREA)
        label = f"{item['queue_class']}  f={item['frame_id']}  t={item['timestamp_seconds']:.2f}s"
        cv2.rectangle(image, (0, 0), (384, 28), (0, 0, 0), -1)
        cv2.putText(image, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(image)
    cap.release()
    rows = []
    for start in range(0, len(tiles), 4):
        row = tiles[start:start + 4]
        row.extend([np.zeros_like(tiles[0])] * (4 - len(row)))
        rows.append(np.hstack(row))
    if rows:
        cv2.imwrite(str(destination), np.vstack(rows))


def _load_records(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload if isinstance(payload, list) else payload.get("records", payload.get("sample_homographies", []))
    return {int(row["frame_id"]): row for row in records}


def prepare_annotation_queue(root: Path | str, output_dir: Path | str) -> dict[str, Any]:
    root_path, out = Path(root).resolve(), Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    video = root_path / "data/test/sample_match.mp4"
    meta = _video_metadata(video)
    fps, frame_count = float(meta["fps"]), int(meta["frame_count"])
    representative = sorted(set(int(round(x)) for x in np.linspace(0, frame_count - 1, 12)))
    sampled = list(range(0, frame_count, 5))
    if frame_count - 1 not in sampled:
        sampled.append(frame_count - 1)
    metrics = _frame_metrics(video, sampled)
    audit_frames = _audit_motion_frames(root_path / "outputs/validation/phase0/sample_match/calibration_transitions.csv", set(representative), 2)
    excluded = set(representative) | set(audit_frames)
    image_stress = _choose_stress(metrics, excluded, 8 - len(audit_frames))
    chosen: dict[int, dict[str, Any]] = {}
    for index, frame_id in enumerate(representative):
        nearest = min(metrics, key=lambda value: abs(value - frame_id))
        chosen[frame_id] = {"queue_class": "representative", "selection_reasons": [f"uniform_temporal_stratum_{index + 1:02d}_of_12"], "image_metrics": metrics[nearest]}
    for frame_id in audit_frames:
        nearest = min(metrics, key=lambda value: abs(value - frame_id))
        chosen[frame_id] = {"queue_class": "stress", "selection_reasons": ["phase0_large_inter_sample_motion_review_candidate"], "image_metrics": metrics[nearest]}
    for frame_id, reason in image_stress:
        chosen[frame_id] = {"queue_class": "stress", "selection_reasons": [reason], "image_metrics": metrics[frame_id]}
    candidates = []
    for frame_id, selection in sorted(chosen.items()):
        candidates.append({"frame_id": frame_id, "timestamp_seconds": round(frame_id / fps, 6), "shot_id": "seg_000",
                           "camera_cut_before": False, "review_tags": [], **selection})

    source = {
        "source_id": "sample_match", "split": "development", "camera_type": "broadcast_or_edited_broadcast",
        "camera_type_evidence": "repository usage and visual review; not source metadata",
        "video_path": str(video), "video_sha256": _sha256(video), **meta,
        "pitch_dimensions": {"length_m": 105.0, "width_m": 68.0, "status": "assumed_unverified_for_source",
                             "provenance": "RE:PLAY canonical PitchModel; source-specific field dimensions not verified"},
        "calibration_artifact": str(root_path / "outputs/validation/stage_02_temporal_candidate/temporal_calibration.json"),
        "calibration_artifact_kind": "dense_temporal_candidate",
        "calibration_sha256": _sha256(root_path / "outputs/validation/stage_02_temporal_candidate/temporal_calibration.json"),
        "candidate_frames": candidates,
    }
    selection_manifest = {
        "schema_version": "replay.phase06.frame-selection.v1", "selection_id": "phase06_sample_match_queue_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_id": "sample_match", "video_sha256": source["video_sha256"],
        "criteria": {"representative_count": 12, "stress_count": 8,
                     "representative": "12 inclusive uniform temporal strata across the complete 30 s clip",
                     "stress": "six extrema from image-only turf/marking/coverage/optical-flow proxies plus two prior audit motion candidates",
                     "prediction_independence": "18/20 selected without calibration outputs; two audit candidates intentionally probe suspected instability and do not use correctness labels",
                     "sampling_stride_frames_for_image_metrics": 5},
        "frames": candidates,
    }
    (out / "selection_manifest.json").write_text(json.dumps(selection_manifest, indent=2), encoding="utf-8")
    landmarks = PitchModel(105.0, 68.0).get_landmarks()
    manifest = {
        "schema_version": "replay.phase06.benchmark-manifest.v1", "benchmark_id": "phase06_sample_match_queue_v1",
        "created_at_utc": selection_manifest["created_at_utc"], "repository": _git_revision(root_path),
        "integrity": {"split_unit": "source_video", "test_set_tuning_forbidden": True, "annotations_must_not_be_used_by_calibration": True,
                      "predicted_calibration_hidden_during_annotation": True},
        "coordinate_convention": "replay.pitch.center.xy-m.v1",
        "landmark_catalog": [{"landmark_id": key, "pitch_x": xy[0], "pitch_y": xy[1]} for key, xy in landmarks.items()],
        "sources": [source],
    }
    (out / "annotation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    annotations = {
        "schema_version": "replay.phase06.annotations.v1", "benchmark_id": manifest["benchmark_id"],
        "annotation_version": "0.1.0-draft", "status": "empty_template",
        "protocol": {"minimum_frame_reviewers": 1, "recommended_frame_reviewers": 2,
                     "allowed_confidence": ["high", "medium", "low"],
                     "allowed_visibility": ["visible", "partially_occluded", "uncertain"],
                     "validated_frames_only_in_metrics": True},
        "videos": [{"source_id": "sample_match", "video_sha256": source["video_sha256"], "cut_review_ranges": [], "frames": []}],
    }
    annotation_path = out / "ground_truth_annotations.json"
    if not annotation_path.exists():
        annotation_path.write_text(json.dumps(annotations, indent=2), encoding="utf-8")

    canonical_path = root_path / "outputs/validation/stage_02/calibration.json"
    temporal_path = root_path / "outputs/validation/stage_02_temporal_candidate/temporal_calibration.json"
    canonical, temporal = _load_records(canonical_path), _load_records(temporal_path)
    with (out / "calibration_provenance.jsonl").open("w", encoding="utf-8") as handle:
        for item in candidates:
            fid = item["frame_id"]; sparse = canonical.get(fid); dense = temporal.get(fid)
            state = (dense or {}).get("source_type")
            observed = {"REACQUIRED": "observed", "DETECTOR_UPDATE": "observed", "TRACKED": "propagated", "HELD": "held"}.get(state, "unknown")
            record = {"schema_version": "replay.phase06.calibration-provenance.v1", "source_id": "sample_match", "frame_id": fid,
                      "shot_id": item["shot_id"], "camera_cut": item["camera_cut_before"], "observed_vs_propagated": observed,
                      "calibration_backend": (sparse or {}).get("backend", "temporal_pitch_tracker" if dense else None),
                      "homography_pitch_to_image": (dense or {}).get("homography_pitch_to_image"),
                      "homography_image_to_pitch": (dense or {}).get("homography_image_to_pitch"),
                      "state": (dense or {}).get("state"), "source_type": state,
                      "correspondence_count": (dense or sparse or {}).get("correspondence_count"),
                      "self_fit_residual_px": (dense or {}).get("reprojection_error_px", (sparse or {}).get("fitted_correspondence_residual_px")),
                      "calibration_confidence": (dense or sparse or {}).get("confidence"),
                      "failure_reason": (dense or {}).get("rejection_reason", (sparse or {}).get("failure_reason")),
                      "artifact_provenance": {"sparse_path": str(canonical_path), "sparse_sha256": _sha256(canonical_path),
                                              "temporal_path": str(temporal_path), "temporal_sha256": _sha256(temporal_path)},
                      "ground_truth_separation": "diagnostic file; not loaded by annotation interface"}
            handle.write(json.dumps(record) + "\n")
    _render_contact_sheet(video, candidates, out / "selected_frames_contact_sheet.jpg")
    return {"manifest": manifest, "selection_manifest": selection_manifest, "annotations_path": str(annotation_path)}

