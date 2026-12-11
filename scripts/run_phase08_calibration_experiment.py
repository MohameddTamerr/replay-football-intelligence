"""Run the Phase 0.8 five-frame semantic calibration experiment."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.calibration.backends import PitchLineCalibrator, YoloSemanticCalibrator
from replay.calibration.backends.yolo_semantic_calibrator import adapt_phase07_suggestions
from replay.calibration.backends.learned_pitch_calibrator import compute_visible_line_metrics
from replay.calibration.homography_validator import validate_homography
from replay.calibration.pitch_model import PitchModel
from replay.calibration.temporal_pitch_tracker import generate_canonical_pitch_samples, refine_homography_with_pitch_lines
from replay.calibration.visualizer import draw_pitch_overlay
from replay.schemas.calibration import CalibrationResult


FRAMES = [0, 110, 185, 340, 590]


def dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def annotation_status(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = [f for v in data.get("videos", []) for f in v.get("frames", [])]
    validated = [f for f in frames if f.get("review", {}).get("status") == "validated"]
    return {"annotation_file": str(path.resolve()), "total_frames": len(frames),
            "validated_frames": len(validated),
            "draft_landmarks": sum(len(f.get("landmarks", [])) for f in frames),
            "independent_accuracy": "available" if validated else "unavailable_no_validated_ground_truth"}


def label(panel: np.ndarray, text: str) -> np.ndarray:
    out = panel.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 42), (15, 15, 15), -1)
    cv2.putText(out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_predictions(frame: np.ndarray, rows: list[dict], result: CalibrationResult) -> np.ndarray:
    out = frame.copy()
    rejected = {int(item["index"]): item["reason"] for item in
                result.metadata.get("prediction_validation", {}).get("rejected", [])}
    for index, row in enumerate(rows):
        point = (int(round(row["image_x"])), int(round(row["image_y"])))
        is_rejected = index in rejected
        color = (0, 0, 255) if is_rejected else (0, 255, 0)
        cv2.circle(out, point, 7, color, -1, cv2.LINE_AA)
        score = row.get("raw_model_score", row.get("confidence"))
        text = f"{row['landmark_id']} {float(score):.2f}" + (" REJECT" if is_rejected else "")
        cv2.putText(out, text, (point[0]+8, point[1]-6), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
    return out


def hybrid_result(frame: np.ndarray, ai: CalibrationResult) -> CalibrationResult:
    if not ai.success:
        return CalibrationResult(frame_id=ai.frame_id, timestamp_ms=ai.timestamp_ms,
                                 backend="experimental_yolo_plus_line_refinement_v1", success=False,
                                 failure_reason="ai_initialization_unavailable",
                                 metadata={"source_ai_failure": ai.failure_reason})
    model = PitchModel(); H0 = ai.to_h_pitch_to_image_matrix()
    H, accepted, before, after = refine_homography_with_pitch_lines(
        H0, frame, generate_canonical_pitch_samples(model))
    meta = {"initial_backend": ai.backend, "line_refinement_accepted": accepted,
            "line_objective_before_px": before, "line_objective_after_px": after,
            "note": "bounded image-space refinement; no temporal interpolation"}
    if not accepted:
        return CalibrationResult(frame_id=ai.frame_id, timestamp_ms=ai.timestamp_ms,
                                 backend="experimental_yolo_plus_line_refinement_v1", success=False,
                                 failure_reason="line_refinement_not_improved", metadata=meta)
    validation = validate_homography(H, model, frame.shape[1], frame.shape[0], ai.correspondence_count,
                                     ai.reprojection_error_px)
    if not validation.is_valid:
        return CalibrationResult(frame_id=ai.frame_id, timestamp_ms=ai.timestamp_ms,
                                 backend="experimental_yolo_plus_line_refinement_v1", success=False,
                                 failure_reason=validation.failure_reason, metadata=meta)
    Hinv = np.linalg.inv(H); Hinv /= Hinv[2, 2]
    meta["independent_white_line_evidence"] = compute_visible_line_metrics(frame, H, model)
    meta["confidence_status"] = "not_computed_no_calibrated_combined_confidence"
    return CalibrationResult(frame_id=ai.frame_id, timestamp_ms=ai.timestamp_ms,
                             backend="experimental_yolo_plus_line_refinement_v1", success=True,
                             homography_pitch_to_image=H.tolist(), homography_image_to_pitch=Hinv.tolist(),
                             confidence=0.0, reprojection_error_px=ai.reprojection_error_px,
                             correspondence_count=ai.correspondence_count,
                             visible_pitch_fraction=validation.visible_pitch_fraction, metadata=meta)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/validation/phase06/annotation_queue_v1/annotation_manifest.json")
    parser.add_argument("--annotations", default="outputs/validation/phase06/annotation_queue_v1/ground_truth_annotations.json")
    parser.add_argument("--suggestions", default="outputs/validation/phase07/suggestions/sample_match_pilot_suggestions.json")
    parser.add_argument("--output-dir", default="outputs/validation/phase08")
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    source = next(s for s in manifest["sources"] if s["source_id"] == "sample_match")
    video = Path(source["video_path"]); fps = float(source["fps"])
    suggestions_payload = json.loads(Path(args.suggestions).read_text(encoding="utf-8"))
    by_frame = {int(f["frame_id"]): f["suggestions"] for f in suggestions_payload["frames"]}
    root = Path(args.output_dir); baseline_dir = root/"baseline"; ai_dir = root/"ai_keypoints"
    hybrid_dir = root/"hybrid"; diagnostics_dir = root/"diagnostics"; comparisons_dir = root/"comparisons"
    for directory in (baseline_dir, ai_dir, hybrid_dir, diagnostics_dir, comparisons_dir): directory.mkdir(parents=True, exist_ok=True)
    baseline = PitchLineCalibrator(); ai_backend = YoloSemanticCalibrator()
    cap = cv2.VideoCapture(str(video)); records = []
    for fid in FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid); ok, frame = cap.read()
        if not ok: raise RuntimeError(f"could not read frame {fid}")
        ts = round(fid * 1000 / fps)
        t0 = time.perf_counter()
        base = baseline.calibrate_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), fid, ts)
        base_ms = (time.perf_counter()-t0)*1000
        t0 = time.perf_counter()
        prediction_rows = adapt_phase07_suggestions(by_frame.get(fid, []))
        ai = ai_backend.calibrate_from_predictions(frame, prediction_rows, fid, ts)
        ai_ms = (time.perf_counter()-t0)*1000
        t0 = time.perf_counter(); hybrid = hybrid_result(frame, ai); hybrid_ms = (time.perf_counter()-t0)*1000
        common = {"input_video": str(video.resolve()), "frame_index": fid,
                  "pitch_dimensions_m": [105.0, 68.0], "pitch_dimensions_provenance": "canonical assumption; source-unverified"}
        base_payload = base.model_dump(mode="json") | {"experiment": common | {"runtime_ms": base_ms}}
        ai_payload = ai.model_dump(mode="json") | {"experiment": common | {"runtime_ms_excluding_cached_inference": ai_ms,
            "model_identifier": suggestions_payload["predictor"]["model"],
            "model_checkpoint_sha256": suggestions_payload["predictor"]["weights_sha256"],
            "processing_configuration": {"score_threshold": .5, "ransac_threshold_px": 8.0, "minimum_inliers": 6},
            "keypoint_predictions": prediction_rows}}
        hybrid_payload = hybrid.model_dump(mode="json") | {"experiment": common | {"runtime_ms": hybrid_ms}}
        dump(baseline_dir/f"frame_{fid:06d}.json", base_payload)
        dump(ai_dir/f"frame_{fid:06d}.json", ai_payload)
        dump(hybrid_dir/f"frame_{fid:06d}.json", hybrid_payload)
        ai_visual = draw_pitch_overlay(draw_predictions(frame, prediction_rows, ai), ai)
        panels = [label(frame, "ORIGINAL"), label(draw_pitch_overlay(frame, base), "HSV/HOUGH BASELINE"),
                  label(ai_visual, "AI: GREEN ACCEPTED / RED REJECTED + RANSAC/DLT"),
                  label(draw_pitch_overlay(frame, hybrid), "AI + WHITE-LINE REFINEMENT")]
        target_h = 360
        panels = [cv2.resize(p, (round(p.shape[1]*target_h/p.shape[0]), target_h)) for p in panels]
        cv2.imwrite(str(diagnostics_dir/f"frame_{fid:06d}_comparison.jpg"), np.hstack(panels))
        records.append({"frame_id": fid,
                        "baseline": {"success": base.success, "failure_reason": base.failure_reason, "runtime_ms": base_ms,
                                     "line_evidence": base.metadata.get("visible_projected_line_median_distance_px")},
                        "ai": {"success": ai.success, "failure_reason": ai.failure_reason, "runtime_ms_excluding_inference": ai_ms,
                               "accepted_correspondences": ai.correspondence_count,
                               "inlier_ratio": ai.metadata.get("ransac", {}).get("inlier_ratio"),
                               "line_evidence": ai.metadata.get("independent_white_line_evidence")},
                        "hybrid": {"success": hybrid.success, "failure_reason": hybrid.failure_reason, "runtime_ms": hybrid_ms,
                                   "line_evidence": hybrid.metadata.get("independent_white_line_evidence")}})
    cap.release()
    gpu = subprocess.run(["external/replay-calib/Scripts/python.exe", "-c",
                          "import json,torch; print(json.dumps({'cuda_available':torch.cuda.is_available(),'torch':torch.__version__,'device_count':torch.cuda.device_count()}))"],
                         capture_output=True, text=True, check=False)
    summary = {"schema_version": "replay.phase08.experiment.v1", "frames": FRAMES,
               "source_video": str(video.resolve()), "prediction_runtime_from_phase07": suggestions_payload.get("runtime"),
               "gpu_runtime_probe": json.loads(gpu.stdout) if gpu.returncode == 0 else {"error": gpu.stderr[-500:]},
               "annotations": annotation_status(Path(args.annotations)), "results": records,
               "temporal_policy": "independent keyframes; no homography interpolation or smoothing",
               "license_status": "experimental AGPL-compatible research path; not enabled in default pipeline"}
    dump(comparisons_dir/"pilot_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
