"""Reproduce the Phase 0.85 controlled hybrid/fallback experiment."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from replay.calibration.backends.robust_hybrid_calibrator import RobustHybridSelector
from replay.calibration.pitch_model import PitchModel
from replay.calibration.visualizer import draw_pitch_overlay
from replay.schemas.calibration import CalibrationResult

FRAMES = [0, 110, 185, 340, 590]


def load_result(path: Path) -> tuple[CalibrationResult, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    fields = set(CalibrationResult.model_fields)
    return CalibrationResult.model_validate({k: v for k, v in payload.items() if k in fields}), payload


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def panel(frame: np.ndarray, result: CalibrationResult, title: str) -> np.ndarray:
    out = draw_pitch_overlay(frame, result)
    cv2.rectangle(out, (0, 0), (out.shape[1], 40), (12, 12, 12), -1)
    cv2.putText(out, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def projection_disagreement(a: CalibrationResult, b: CalibrationResult) -> dict:
    if not a.success or not b.success: return {"status": "unavailable"}
    pm = PitchModel(); landmarks = pm.get_landmarks()
    groups = {"centre": ["center_spot", "halfway_top", "halfway_bottom"],
              "left_penalty": ["penalty_spot_left", "penalty_box_left_top_outer", "penalty_box_left_bottom_outer"],
              "right_penalty": ["penalty_spot_right", "penalty_box_right_top_outer", "penalty_box_right_bottom_outer"],
              "touchline_corners": ["corner_top_left", "corner_bottom_left", "corner_top_right", "corner_bottom_right"]}
    values = {}
    for name, ids in groups.items():
        pts = np.array([landmarks[i] for i in ids])
        delta = np.linalg.norm(a.project_pitch_to_image(pts) - b.project_pitch_to_image(pts), axis=1)
        values[name] = {"median_px": float(np.median(delta)), "max_px": float(np.max(delta))}
    return {"status": "available", "regions": values}


def independent_error(result: CalibrationResult, annotation: dict | None) -> dict:
    if annotation is None:
        return {"status": "unavailable_no_validated_annotation"}
    if not result.success:
        return {"status": "calibration_failure", "failure_reason": result.failure_reason}
    # Smooth circle apex labels are not exact point correspondences even when manually clicked.
    rows = [r for r in annotation.get("landmarks", [])
            if r.get("landmark_id") not in {"center_circle_left", "center_circle_right"}]
    if not rows:
        return {"status": "unavailable_no_exact_validated_landmarks"}
    pitch = np.array([[float(r["pitch_x"]), float(r["pitch_y"])] for r in rows])
    image = np.array([[float(r["image_x"]), float(r["image_y"])] for r in rows])
    errors = np.linalg.norm(result.project_pitch_to_image(pitch)-image, axis=1)
    return {"status": "available", "count": len(rows), "mean_px": float(np.mean(errors)),
            "median_px": float(np.median(errors)), "p90_px": float(np.percentile(errors, 90)),
            "per_landmark_px": {r["landmark_id"]: float(e) for r,e in zip(rows, errors)},
            "ground_plane_error_m": None,
            "ground_plane_error_reason": "source-specific pitch dimensions are unverified"}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase08-dir", default="outputs/validation/phase08")
    p.add_argument("--manifest", default="outputs/validation/phase06/annotation_queue_v1/annotation_manifest.json")
    p.add_argument("--annotations", default="outputs/validation/phase06/annotation_queue_v1/ground_truth_annotations.json")
    p.add_argument("--output-dir", default="outputs/validation/phase085")
    a = p.parse_args(); p08 = Path(a.phase08_dir); out = Path(a.output_dir)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8")); source = manifest["sources"][0]
    shot_map = {int(row["frame_id"]): row.get("shot_id", "unknown") for row in source["candidate_frames"]}
    annotations = json.loads(Path(a.annotations).read_text(encoding="utf-8"))
    ann_frames = [f for v in annotations.get("videos", []) for f in v.get("frames", [])]
    validated = {int(f["frame_id"]): f for f in ann_frames if f.get("review", {}).get("status") == "validated"}
    video = Path(source["video_path"]); fps = float(source["fps"]); cap = cv2.VideoCapture(str(video))
    selector = RobustHybridSelector(); rows = []; temporal = []
    process = psutil.Process()
    for fid in FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid); ok, frame = cap.read()
        if not ok: raise RuntimeError(f"cannot read frame {fid}")
        existing, existing_raw = load_result(p08/"baseline"/f"frame_{fid:06d}.json")
        ai, ai_raw = load_result(p08/"ai_keypoints"/f"frame_{fid:06d}.json")
        hybrid, hybrid_raw = load_result(p08/"hybrid"/f"frame_{fid:06d}.json")
        predictions = ai_raw.get("experiment", {}).get("keypoint_predictions", [])
        rss_before = process.memory_info().rss; started = time.perf_counter()
        selected, provenance = selector.select(frame, existing, ai, hybrid, predictions, fid,
                                                round(fid*1000/fps), shot_map.get(fid, "unknown"))
        selector_ms = (time.perf_counter()-started)*1000; rss_after = process.memory_info().rss
        selected_payload = selected.model_dump(mode="json") | {"selection_runtime_ms": selector_ms,
            "input_video": str(video.resolve()), "source_pitch_dimensions": {"length_m": 105, "width_m": 68,
            "status": "assumed_source_unverified"}}
        dump(out/"selected"/f"frame_{fid:06d}.json", selected_payload)
        dump(out/"candidates"/f"frame_{fid:06d}.json", provenance)
        image_panels = [panel(frame, CalibrationResult(frame_id=fid, timestamp_ms=round(fid*1000/fps),
                         backend="original", success=False, failure_reason="original_frame"), "ORIGINAL")]
        # Do not use a failure renderer for the original image.
        image_panels[0] = frame.copy(); cv2.rectangle(image_panels[0], (0,0),(frame.shape[1],40),(12,12,12),-1)
        cv2.putText(image_panels[0], "ORIGINAL", (10,27), cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),2,cv2.LINE_AA)
        image_panels += [panel(frame, existing, "A EXISTING"), panel(frame, ai, "B AI SEMANTIC"),
                         panel(frame, hybrid, "C HYBRID"), panel(frame, selected, "D CONTROLLED SELECTION")]
        target_h=300; image_panels=[cv2.resize(x,(round(x.shape[1]*target_h/x.shape[0]),target_h)) for x in image_panels]
        (out/"diagnostics").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out/"diagnostics"/f"frame_{fid:06d}_five_way.jpg"), np.hstack(image_panels))
        independent = {"existing": independent_error(existing, validated.get(fid)),
                       "ai": independent_error(ai, validated.get(fid)),
                       "hybrid": independent_error(hybrid, validated.get(fid)),
                       "controlled": independent_error(selected, validated.get(fid))}
        rows.append({"frame_id": fid, "shot_id": shot_map.get(fid, "unknown"),
            "existing": provenance["candidates"]["existing_fallback"],
            "ai": provenance["candidates"]["ai_semantic"],
            "hybrid": provenance["candidates"]["ai_supported_hybrid"],
            "controlled": {"success": selected.success, "selected_backend": provenance["selected_backend"],
                           "selection_reason": provenance["selection_reason"], "runtime_ms": selector_ms,
                           "process_rss_before_bytes": rss_before, "process_rss_after_bytes": rss_after,
                           "rss_delta_bytes": rss_after-rss_before,
                           "memory_note": "endpoint RSS only; not a peak measurement"},
            "existing_vs_hybrid_disagreement": projection_disagreement(existing, hybrid),
            "independent_accuracy": independent})
        temporal.append({"frame_id": fid, "shot_id": shot_map.get(fid, "unknown"),
            "selected_backend": provenance["selected_backend"],
            "homography_pitch_to_image": selected.homography_pitch_to_image,
            "geometric_quality_diagnostics": provenance["candidates"],
            "observation_provenance": provenance["observation_provenance"],
            "candidate_rejection_reasons": {k:v["rejection_reasons"] for k,v in provenance["candidates"].items()},
            "estimated_uncertainty": (selected.metadata.get("phase085_selection", {}).get("candidates", {})
                                      .get(provenance["selected_backend"] or "", {}).get("estimated_uncertainty")),
            "camera_cut_before": next((x.get("camera_cut_before") for x in source["candidate_frames"] if int(x["frame_id"])==fid), None),
            "propagation_allowed": False})
    cap.release()
    counts = Counter(row["controlled"]["selected_backend"] or "no_reliable_calibration" for row in rows)
    summary = {"schema_version": "replay.phase085.comparison.v1", "input_video": str(video.resolve()),
        "frames": FRAMES, "results": rows, "selected_backend_frequency": dict(counts),
        "fallback_needed_count": sum(not r["hybrid"]["accepted"] for r in rows),
        "fallback_selected_count": counts.get("existing_fallback", 0),
        "independent_accuracy": {"status": "available" if validated else "unavailable",
            "validated_pilot_frames": sorted(set(FRAMES)&set(validated)),
            "reason": None if validated else "zero independently validated annotation frames"},
        "phase08_inference_resources": json.loads((p08/"comparisons"/"pilot_summary.json").read_text()).get("prediction_runtime_from_phase07"),
        "methodology_note": "line refinement and separate line extraction are image-derived evidence, not human ground truth"}
    dump(out/"comparisons"/"phase085_summary.json", summary)
    dump(out/"temporal"/"hybrid_observations.json", {"schema_version":"replay.phase085.temporal-observations.v1","records":temporal})
    print(json.dumps({"summary": str((out/"comparisons"/"phase085_summary.json").resolve()),
                      "selected_backend_frequency": dict(counts), "independent_accuracy": summary["independent_accuracy"]}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
