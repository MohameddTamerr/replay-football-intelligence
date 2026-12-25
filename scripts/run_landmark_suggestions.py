from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.annotation.ai_assistance import SuggestionReviewStore
from replay.calibration.landmark_predictor import YoloPitchLandmarkPredictor


DEFAULT_PILOT_FRAMES = [0, 110, 185, 340, 590]


def render_contact_sheet(video_path: str, frames: list[dict], output: Path) -> None:
    cap = cv2.VideoCapture(video_path); tiles = []
    for record in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(record["frame_id"])); ok, image = cap.read()
        if not ok: continue
        scale = 640.0 / image.shape[1]; image = cv2.resize(image, (640, int(round(image.shape[0] * scale))))
        for item in record.get("suggestions", []):
            point = (int(round(item["image_x"] * scale)), int(round(item["image_y"] * scale)))
            cv2.drawMarker(image, point, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
            cv2.putText(image, f"{item['landmark_id']} {item['confidence']:.2f}", (point[0] + 5, point[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, .32, (255, 0, 255), 1, cv2.LINE_AA)
        cv2.rectangle(image, (0, 0), (640, 25), (0, 0, 0), -1)
        cv2.putText(image, f"frame {record['frame_id']} | {len(record.get('suggestions', []))} raw suggestions",
                    (7, 17), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(image)
    cap.release()
    if tiles:
        width = max(tile.shape[1] for tile in tiles); height = max(tile.shape[0] for tile in tiles)
        padded = [cv2.copyMakeBorder(tile, 0, height - tile.shape[0], 0, width - tile.shape[1], cv2.BORDER_CONSTANT) for tile in tiles]
        rows = [np.hstack(padded[index:index + 2] + ([np.zeros_like(padded[0])] if len(padded[index:index + 2]) == 1 else []))
                for index in range(0, len(padded), 2)]
        output.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(output), np.vstack(rows))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate cached AI landmark suggestions; never writes ground truth.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-id", default="sample_match")
    parser.add_argument("--frame-ids", default=",".join(map(str, DEFAULT_PILOT_FRAMES)))
    parser.add_argument("--output", default="outputs/validation/phase07/suggestions/sample_match_pilot_suggestions.json")
    parser.add_argument("--review-output", default="outputs/validation/phase07/review/sample_match_pilot_review.json")
    parser.add_argument("--pilot-report", default="outputs/validation/phase07/pilot/pilot_results.json")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--raw-score-threshold", type=float, default=0.50)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    source = next(item for item in manifest["sources"] if item["source_id"] == args.source_id)
    selected_ids = {int(item["frame_id"]) for item in source["candidate_frames"]}
    frame_ids = [int(value.strip()) for value in args.frame_ids.split(",") if value.strip()]
    outside = sorted(set(frame_ids) - selected_ids)
    if outside:
        raise ValueError(f"frames are outside the Phase 0.6 queue: {outside}")
    if len(frame_ids) > 5:
        raise ValueError("Phase 0.7 pilot is capped at five frames until human review")

    predictor = YoloPitchLandmarkPredictor(device=args.device, raw_score_threshold=args.raw_score_threshold)
    output = Path(args.output)
    payload = predictor.predict_batch(source["video_path"], frame_ids, output)
    # Cache files created by an earlier generic call may not carry benchmark routing metadata.
    payload["source_id"] = args.source_id
    payload["coordinate_convention"] = manifest.get("coordinate_convention", "replay.pitch.center.xy-m.v1")
    if not payload.get("cache", {}).get("hit"):
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    review_store = SuggestionReviewStore(output, args.review_output)
    review_store.save()
    catalog_count = len(manifest["landmark_catalog"])
    counts = {int(frame["frame_id"]): len(frame.get("suggestions", [])) for frame in payload.get("frames", [])}
    pilot = {
        "schema_version": "replay.phase07.pilot-results.v1", "source_id": args.source_id,
        "frame_ids": frame_ids,
        "selection": {
            "0": "easy representative with halfway line and center circle",
            "110": "high camera-motion proxy",
            "185": "tight/partial vertical pitch coverage",
            "340": "mid-clip representative after camera movement",
            "590": "weak marking-visibility stress frame",
        },
        "model": payload["predictor"], "runtime": payload["runtime"], "cache": payload.get("cache"),
        "results": {"frames_requested": len(frame_ids), "frames_returned": len(payload.get("frames", [])),
                    "frames_with_suggestions": sum(value > 0 for value in counts.values()),
                    "suggested_landmarks": sum(counts.values()),
                    "semantically_valid_suggestions": sum(counts.values()),
                    "semantic_validity_definition": "ID belongs to the Phase 0.6 catalog and coordinate is in image bounds; not a correctness claim",
                    "missing_catalog_landmarks": sum(catalog_count - value for value in counts.values()),
                    "catalog_landmarks_per_frame": catalog_count, "suggestions_by_frame": counts},
        "accuracy": {"status": "unavailable", "reason": "No independent human reference annotations exist."},
        "gpu_memory": {"status": "unavailable", "reason": payload["runtime"].get("peak_gpu_memory_reason")},
        "ground_truth_written": False,
    }
    report = Path(args.pilot_report); report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(pilot, indent=2), encoding="utf-8")
    render_contact_sheet(source["video_path"], payload.get("frames", []), report.parent / "suggestion_contact_sheet.jpg")
    print(json.dumps({"suggestions": str(output.resolve()), "review": str(Path(args.review_output).resolve()),
                      "pilot_report": str(report.resolve()), **pilot["results"], "runtime": pilot["runtime"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
