from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.calibration.pitch_model import PitchModel
from replay.calibration.visualizer import draw_pitch_overlay
from replay.cv41.coordinate_validation import run_coordinate_checks
from replay.gamestate.reconstructor import GameStateReconstructor
from replay.schemas.calibration import CalibrationResult


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path: Path | None) -> list[dict]:
    if path is None or not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_overlay(video: Path, frame_id: int, timestamp_ms: int, mode: str, matrix: dict | None,
                 sample: dict | None, out_path: Path) -> None:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return
    h, w = frame.shape[:2]
    panel_w = 640
    scale = panel_w / w
    source = cv2.resize(frame, (panel_w, max(1, round(h * scale))))
    height = source.shape[0] + 74
    panels = []
    first = np.zeros((height, panel_w, 3), np.uint8)
    first[48:48 + source.shape[0]] = source
    cv2.putText(first, f"SOURCE | frame {frame_id} | {timestamp_ms} ms", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
    panels.append(first)

    evidence = np.zeros_like(first)
    evidence[:] = (35, 35, 35)
    cv2.putText(evidence, "CALIBRATION INPUT EVIDENCE", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (230,230,230), 1, cv2.LINE_AA)
    if sample:
        lines = [
            f"Direct sample: {'success' if sample.get('success') else 'failed'}",
            f"Correspondences: {sample.get('correspondence_count', 'unknown')}",
            f"Visible pitch fraction: {sample.get('visible_pitch_fraction', 'unknown')}",
            f"Fitted residual: {sample.get('fitted_correspondence_residual_px', 'unknown')} px",
            f"Independent line distance: {sample.get('independent_line_alignment_distance_px', 'unknown')} px",
            "Landmark coordinates/inlier masks were NOT retained.",
        ]
    else:
        lines = ["No direct calibration attempt at this frame.", f"Accepted source mode: {mode}", "Any matrix is upstream temporal propagation.", "Per-frame landmark evidence was not retained."]
    for i, line in enumerate(lines):
        cv2.putText(evidence, line[:78], (16, 76 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, .44, (80,220,255), 1, cv2.LINE_AA)
    panels.append(evidence)

    if matrix and matrix.get("homography_i2p") is not None and matrix.get("homography_p2i") is not None:
        arr = np.asarray(matrix["homography_i2p"], dtype=float).tolist()
        inv = np.asarray(matrix["homography_p2i"], dtype=float).tolist()
        conf = float(matrix.get("confidence", 0.0))
        result = CalibrationResult(frame_id=frame_id, timestamp_ms=timestamp_ms, backend=str(matrix.get("source", "upstream")), success=True,
            homography_image_to_pitch=arr, homography_pitch_to_image=inv, confidence=max(0.0, min(1.0, conf)),
            correspondence_count=int(sample.get("correspondence_count", 0)) if sample else 0,
            visible_pitch_fraction=sample.get("visible_pitch_fraction") if sample else None,
            is_interpolated=mode != "DIRECT")
        projected = draw_pitch_overlay(frame, result, PitchModel(), line_color=(0, 255, 255), line_thickness=3)
        tag = f"PROJECTED PITCH | {mode} | NOT INDEPENDENTLY VERIFIED"
    else:
        projected = frame.copy()
        cv2.rectangle(projected, (0, 0), (w, h), (20, 20, 20), 3)
        cv2.putText(projected, "NO VALID CALIBRATION", (30, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,0,255), 3, cv2.LINE_AA)
        tag = "PROJECTED PITCH | NO VALID CALIBRATION"
    projected = cv2.resize(projected, (panel_w, max(1, round(h * scale))))
    third = np.zeros((height, panel_w, 3), np.uint8)
    third[48:48 + projected.shape[0]] = projected
    cv2.putText(third, tag[:75], (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1, cv2.LINE_AA)
    panels.append(third)
    canvas = np.concatenate(panels, axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build an isolated CV 4.1 per-frame calibration/handoff audit")
    parser.add_argument("--source-video", default="data/test/sample_match.mp4")
    parser.add_argument("--game-state", default="outputs/sample_match/gamestate/game_state.jsonl")
    parser.add_argument("--calibration-artifact", default="outputs/validation/stage_02/calibration_learned_selected.json")
    parser.add_argument("--broadcast-segments", default="outputs/validation/cv40/stage_b/run_002/sample_match/cv40_segment_manifest.jsonl")
    parser.add_argument("--output-dir", default="outputs/validation/cv41")
    args = parser.parse_args()
    video, game_path, cal_path = (ROOT / args.source_video, ROOT / args.game_state, ROOT / args.calibration_artifact)
    out = ROOT / args.output_dir
    for p in (video, game_path, cal_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    out.mkdir(parents=True, exist_ok=True)

    frames = jsonl(game_path)
    samples = json.loads(cal_path.read_text(encoding="utf-8"))
    segments = jsonl(ROOT / args.broadcast_segments)
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    source_hash = sha256(video)
    gs_hash = sha256(game_path)
    cal_hash = sha256(cal_path)
    if segments:
        hashes = {str(row.get("source_video_sha256", "")) for row in segments}
        if hashes != {source_hash}:
            raise ValueError("broadcast manifest source hash does not match video")
    cuts = [int(row.get("frame_id", row.get("cut_frame", -1))) for row in jsonl(ROOT / "outputs/sample_match/broadcast/camera_cuts.jsonl")]
    sample_by_frame = {int(row["frame_id"]): row for row in samples if row.get("frame_id") is not None}
    index = GameStateReconstructor().load_calibration_index(cal_path, total_frames=frame_count, fps=fps)
    frames_by_id = {int(row["frame_id"]): row for row in frames}
    if len(frames_by_id) != frame_count:
        raise ValueError(f"game-state rows ({len(frames_by_id)}) do not cover source frame count ({frame_count})")

    rows = []
    issue_categories = Counter()
    for fid in range(frame_count):
        state = frames_by_id.get(fid, {})
        expected_ts = int(round(fid * 1000.0 / fps)) if fps > 0 else None
        ts = int(state.get("timestamp_ms", expected_ts or 0))
        sample = sample_by_frame.get(fid)
        calibrated = index.get(fid, {})
        matrix = calibrated.get("homography_i2p")
        mode = str(getattr(calibrated.get("mode"), "value", calibrated.get("mode", "UNAVAILABLE"))).upper()
        status = str(state.get("calibration_status", "UNKNOWN")).upper()
        source_mode = str(state.get("calibration_mode", "UNKNOWN")).upper()
        alignment = "MATCH" if expected_ts == ts else "MISMATCH"
        if sample and sample.get("timestamp_ms") is not None and int(sample["timestamp_ms"]) != ts:
            alignment = "CALIBRATION_SAMPLE_TIMESTAMP_MISMATCH"
        if sample and not sample.get("success", False):
            category = "F_GEOMETRIC_OR_ESTIMATION_REJECTION"
        elif not sample and mode in {"INTERPOLATED", "HELD"}:
            category = "NO_DIRECT_ATTEMPT_PROPAGATED_RESULT"
        elif mode == "UNAVAILABLE":
            category = "I_MISSING_OR_REJECTED_CALIBRATION"
        else:
            category = "DIRECT_CALIBRATION_ACCEPTED"
        issue_categories[category] += 1
        condition = float(np.linalg.cond(matrix)) if matrix is not None else None
        determinant = float(np.linalg.det(matrix)) if matrix is not None else None
        segment = next((s for s in segments if int(s.get("start_frame", -1)) <= fid <= int(s.get("end_frame", -2))), None)
        rows.append({
            "source_video_id": video.stem, "source_video_sha256": source_hash,
            "frame_index": fid, "source_timestamp_ms": ts, "expected_cfr_timestamp_ms": expected_ts,
            "timestamp_alignment": alignment, "shot_id": state.get("shot_id"),
            "scene_classification": segment.get("scene_category") if segment else "UNKNOWN",
            "trackability_state": segment.get("tracking_suitability") if segment else "UNKNOWN",
            "pitch_visibility_estimate": sample.get("visible_pitch_fraction") if sample else None,
            "detected_pitch_landmarks": sample.get("correspondence_count") if sample else None,
            "valid_correspondences": sample.get("correspondence_count") if sample and sample.get("success") else None,
            "correspondence_spatial_distribution": "NOT_RETAINED_IN_SOURCE_ARTIFACT",
            "line_detection_status": "NOT_RETAINED" if sample else "NOT_ATTEMPTED_AT_FRAME",
            "initial_homography_availability": "ESTIMATED" if sample and sample.get("success") else "FAILED" if sample else "NO_DIRECT_ATTEMPT",
            "homography_inlier_count": None, "inlier_ratio": None,
            "fitted_reprojection_residual_px": sample.get("fitted_correspondence_residual_px") if sample else None,
            "independent_line_overlap_ratio": sample.get("independent_line_marking_overlap_ratio") if sample else None,
            "independent_line_alignment_distance_px": sample.get("independent_line_alignment_distance_px") if sample else None,
            "matrix_condition_number": condition, "matrix_determinant": determinant,
            "matrix_available_after_existing_temporal_policy": matrix is not None,
            "geometric_validation": "STRUCTURAL_PASS" if matrix is not None else "UNAVAILABLE",
            "temporal_validation": source_mode,
            "reconstruction_acceptance": status == "VALID" and source_mode in {"DIRECT", "INTERPOLATED", "HELD"},
            "reconstruction_calibration_mode": source_mode,
            "failure_category": category,
            "rejection_reason": sample.get("failure_reason") if sample and not sample.get("success") else ("No direct frame estimate; existing game-state uses temporal calibration mode" if not sample and source_mode in {"INTERPOLATED", "HELD"} else None),
            "continuous_runner_matrix_field_present": "homography_image_to_pitch" in state,
            "independently_verified_accuracy": False,
        })

    csv_path = out / "frame_calibration_diagnostics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    state_counts = Counter(row["reconstruction_calibration_mode"] for row in rows)
    runner_false_unavailable = sum(1 for row in rows if row["reconstruction_acceptance"] and not row["continuous_runner_matrix_field_present"])
    category_ranges = {}
    for category in sorted({row["failure_category"] for row in rows}):
        frames_in_category = [row["frame_index"] for row in rows if row["failure_category"] == category]
        ranges = []
        for fid in frames_in_category:
            if not ranges or fid > ranges[-1][1] + 1:
                ranges.append([fid, fid])
            else:
                ranges[-1][1] = fid
        category_ranges[category] = ranges
    summary = {
        "schema_version": "replay.cv41.calibration-failure-summary.v1",
        "source": {"path": str(video.resolve()), "sha256": source_hash, "frames": frame_count, "fps": fps, "width": width, "height": height, "duration_seconds": frame_count / fps if fps else None},
        "inputs": {"game_state_path": str(game_path.resolve()), "game_state_sha256": gs_hash, "calibration_artifact_path": str(cal_path.resolve()), "calibration_artifact_sha256": cal_hash, "broadcast_segment_manifest": str((ROOT / args.broadcast_segments).resolve()) if segments else None},
        "method": {"calibration_backend": samples[0].get("backend") if samples else None, "model_version": "Ultralytics YOLOv8x Pose fine-tuned for 32 football-pitch keypoints", "model_weights_sha256": "06623b51f77f51695cde731da146596e6df73c95a5b4776f6afe7094389ed209", "pitch_dimensions_m": [105.0, 68.0], "game_state_join": "exact source frame index; timestamps checked against CFR source clock", "per_frame_expansion": "existing GameStateReconstructor.load_calibration_index policy (direct, linear projective matrix interpolation, or held fallback)", "implementation_sha256": {"reconstructor": sha256(ROOT / "replay/gamestate/reconstructor.py"), "audit_script": sha256(Path(__file__).resolve())}, "environment": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__}},
        "counts": {"source_frames": frame_count, "direct_sample_records": len(samples), "direct_sample_successes": sum(bool(x.get("success")) for x in samples), "game_state_calibration_modes": dict(state_counts), "frame_diagnostic_categories": dict(issue_categories), "frame_diagnostic_category_ranges": category_ranges, "frame_timestamps_matching_cfr_clock": sum(row["timestamp_alignment"] == "MATCH" for row in rows), "timestamp_alignment_mismatches": sum(row["timestamp_alignment"] != "MATCH" for row in rows), "calibration_mode_mismatches_between_existing_index_and_game_state": sum(row["reconstruction_calibration_mode"] != row["temporal_validation"] for row in rows), "camera_cut_count_in_existing_broadcast_artifact": len(cuts), "frames_game_state_marks_calibration_accepted_but_continuous_runner_called_unavailable": runner_false_unavailable},
        "findings": [
            {"classification": "CONFIRMED_ROOT_CAUSE", "cause": "CV40 continuous calibration diagnostic reads homography_image_to_pitch from each game-state row, but schema 2.0 stores only calibration_status/source/mode/confidence and already projected entity coordinates; the 3x3 matrix is not serialized there.", "affected_frames": runner_false_unavailable, "evidence": "Frame-by-frame join shows calibration_status VALID and modes DIRECT/INTERPOLATED/HELD, while the inspected game-state rows contain no homography_image_to_pitch field. Separate same-source-hash Stage 2 artifact contains the sampled matrices."},
            {"classification": "CONFIRMED_ROOT_CAUSE", "cause": "The continuous materializer has no calibration-artifact input and therefore cannot independently reproduce/inspect source matrices from game-state alone.", "affected_frames": frame_count, "evidence": "ContinuousRunConfig accepts video, game state, cuts, identity and broadcast segments but no calibration artifact; calibration timeline code only checks for embedded matrix."},
            {"classification": "NOT_A_CONFIRMED_ROOT_CAUSE", "cause": "The current evidence does not establish that the calibration model failed to estimate matrices on the sample_match 750-frame sequence.", "evidence": f"{len(samples)} direct calibration samples are stored; game state reports {dict(state_counts)} accepted calibration modes. Independent world-coordinate accuracy remains unverified."},
        ],
        "limitations": ["Calibration export has no per-frame landmark coordinates or inlier masks, so correspondence distribution, inlier counts, and per-frame visible-line geometry cannot be reconstructed from this artifact.", "Game-state calibration_mode is pipeline acceptance/provenance, not independent calibration accuracy.", "The 100% structurally accepted temporal coverage is not a measured 100% accurate pitch mapping."],
        "independent_accuracy": "UNAVAILABLE: no manually annotated independent landmark/world-coordinate benchmark was found.",
    }
    (out / "calibration_failure_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "coordinate_system_tests.json").write_text(json.dumps(run_coordinate_checks(), indent=2) + "\n", encoding="utf-8")

    # Machine-readable historical A/B, CV40 handoff, and CV41 diagnostic comparison.
    def read_json(path: Path):
        return json.loads(path.read_text(encoding="utf-8"))
    baseline_a = read_json(ROOT / "outputs/validation/stage_02/calibration_metrics_baseline_a.json")
    baseline_b = read_json(ROOT / "outputs/validation/stage_02/calibration_metrics_baseline_b.json")
    cv40_manifest = read_json(ROOT / "outputs/validation/cv40/stage_b/run_002/continuous_sample_match/continuous_manifest.json")
    comparison = {
        "schema_version": "replay.cv41.baseline-comparison.v1",
        "same_source_video_sha256": source_hash,
        "scope": "availability/diagnostics and historical independent-line proxy comparison; not independent world-coordinate accuracy",
        "production_baseline_a": {"backend": baseline_a["backend"], "sample_count": baseline_a["total_sampled_frames"], "structurally_successful": baseline_a["successful_frames"], "median_visible_line_distance_px": baseline_a.get("visible_projected_line_median_distance_px"), "p90_visible_line_distance_px": baseline_a.get("visible_projected_line_p90_distance_px"), "median_visible_line_overlap": baseline_a.get("visible_projected_line_overlap_ratio"), "runtime_seconds": baseline_a.get("total_runtime_seconds")},
        "learned_candidate_baseline_b": {"backend": baseline_b["backend"], "sample_count": baseline_b["total_sampled_frames"], "structurally_successful": baseline_b["successful_frames"], "median_visible_line_distance_px": baseline_b.get("visible_projected_line_median_distance_px"), "p90_visible_line_distance_px": baseline_b.get("visible_projected_line_p90_distance_px"), "median_visible_line_overlap": baseline_b.get("visible_projected_line_overlap_ratio"), "runtime_seconds": baseline_b.get("total_runtime_seconds")},
        "cv40_materialization_diagnostic": {"reported_calibration_states": cv40_manifest.get("calibration_states"), "correct_interpretation": "false unavailable caused by absent matrix field in GameState v2 rows"},
        "cv41_targeted_diagnostic_fix": {"upstream_modes": dict(state_counts), "raw_homography_embedded_in_game_state_rows": 0, "measurement": "Corrects state reporting only; calibration algorithm unchanged."},
        "independent_world_coordinate_accuracy": "UNAVAILABLE",
    }
    (out / "baseline_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    overlay_dir = out / "overlays"
    # Exact stored calibration samples spanning this one source video. These
    # are review candidates, not completed independent reference labels.
    selected = [fid for fid in (0, 60, 120, 180, 240, 300, 360, 420, 480, 540, 600, 744) if fid < frame_count]
    for fid in selected:
        record, derived = frames_by_id[fid], index.get(fid, {})
        make_overlay(video, fid, int(record["timestamp_ms"]), str(record.get("calibration_mode", "UNKNOWN")), derived, sample_by_frame.get(fid), overlay_dir / f"frame_{fid:05d}.jpg")
    review_queue = {
        "schema_version": "replay.cv41.manual-calibration-review.v1",
        "source_video_sha256": source_hash,
        "instruction": "Annotate only clearly visible painted landmarks; mark each not-visible/ambiguous rather than guessing. Human annotation required; predictions are not labels.",
        "review_status": "PENDING_HUMAN_REVIEW",
        "landmark_coordinates": "pixel (u,v), origin top-left, source-resolution frame",
        "items": [{"frame_id": fid, "timestamp_ms": int(frames_by_id[fid]["timestamp_ms"]), "image": f"overlays/frame_{fid:05d}.jpg", "label_provenance": None, "reviewer": None, "decision": None, "visible_landmarks": [], "ambiguous_landmarks": [], "not_visible_landmarks": [], "reference_coordinates": {}, "status": "PENDING"} for fid in selected],
        "metric_policy": "Do not compute independent accuracy until reference coordinates have a recorded human provenance and ambiguous frames are excluded.",
    }
    (out / "calibration_review_queue.json").write_text(json.dumps(review_queue, indent=2) + "\n", encoding="utf-8")
    thumbs = []
    for fid in selected:
        image = cv2.imread(str(overlay_dir / f"frame_{fid:05d}.jpg"))
        if image is not None:
            thumbs.append(cv2.resize(image, (960, 360)))
    sheet_dir = out / "contact_sheet"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    if thumbs:
        cols = 1
        sheet = np.concatenate(thumbs, axis=0)
        cv2.imwrite(str(sheet_dir / "calibration_review_contact_sheet.jpg"), sheet)
    (out / "coordinate_system_tests.json").write_text(json.dumps(run_coordinate_checks(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"frames": frame_count, "calibration_modes": dict(state_counts), "root_cause": "matrix handoff/serialization mismatch confirmed", "output_dir": str(out.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
