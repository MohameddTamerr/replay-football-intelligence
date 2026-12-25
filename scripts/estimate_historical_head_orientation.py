"""Assess whether broadcast-video head orientation is observable.

This experiment is intentionally a feasibility gate, not a pose guesser.  It
associates each image-space player box with its tracker ID, measures the
available head-region pixels and image detail, and emits UNKNOWN unless a
separate, validated estimator supplies orientation angles.  Production
detection, tracking and calibration data are read-only.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


MIN_HEAD_WIDTH_PX = 24
MIN_HEAD_HEIGHT_PX = 24
MIN_DETAIL_VARIANCE = 18.0


def head_crop(frame: np.ndarray, bbox: dict) -> tuple[np.ndarray, dict]:
    height, width = frame.shape[:2]
    box_width = max(0.0, float(bbox["x2"]) - float(bbox["x1"]))
    box_height = max(0.0, float(bbox["y2"]) - float(bbox["y1"]))
    centre_x = (float(bbox["x1"]) + float(bbox["x2"])) / 2
    head_width = box_width * 0.55
    head_height = box_height * 0.28
    x1 = max(0, int(round(centre_x - head_width / 2)))
    x2 = min(width, int(round(centre_x + head_width / 2)))
    y1 = max(0, int(round(float(bbox["y1"]))))
    y2 = min(height, int(round(float(bbox["y1"]) + head_height)))
    crop = frame[y1:y2, x1:x2]
    detail = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if crop.size else 0.0
    return crop, {
        "head_bbox_xyxy": [x1, y1, x2, y2],
        "head_width_px": x2 - x1,
        "head_height_px": y2 - y1,
        "detail_variance": round(detail, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--contact-sheet-count", type=int, default=15)
    args = parser.parse_args()

    scenario = json.loads(args.scenario.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")

    observations = []
    by_track: dict[str, list[dict]] = defaultdict(list)
    candidate_crops: list[tuple[float, np.ndarray, dict]] = []
    for frame_record in scenario["frames"]:
        frame_id = int(frame_record["frame_id"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, frame = cap.read()
        if not ok:
            continue
        for entity in frame_record.get("entities", []):
            bbox = entity.get("image_bbox")
            if not bbox:
                continue
            crop, evidence = head_crop(frame, bbox)
            resolution_sufficient = (
                evidence["head_width_px"] >= MIN_HEAD_WIDTH_PX
                and evidence["head_height_px"] >= MIN_HEAD_HEIGHT_PX
            )
            appearance_sufficient = resolution_sufficient and evidence["detail_variance"] >= MIN_DETAIL_VARIANCE
            record = {
                "frame_id": frame_id,
                "scenario_time_ms": frame_record["scenario_time_ms"],
                "source_timestamp_ms": frame_record["source_timestamp_ms"],
                "entity_id": entity["entity_id"],
                "head_yaw_rad": None,
                "head_pitch_rad": None,
                "head_roll_rad": None,
                "confidence": 0.0,
                "state": "UNKNOWN",
                "provenance": "resolution_feasibility_assessment",
                "reason": "no_validated_head_pose_estimator",
                "resolution_sufficient_for_model_trial": appearance_sufficient,
                **evidence,
            }
            observations.append(record)
            by_track[entity["entity_id"]].append(record)
            if crop.size and resolution_sufficient:
                candidate_crops.append((evidence["head_width_px"] * evidence["head_height_px"], crop.copy(), record))
    cap.release()

    def track_summary(track_id: str, rows: list[dict]) -> dict:
        enough = sum(row["resolution_sufficient_for_model_trial"] for row in rows)
        return {
            "entity_id": track_id,
            "samples_with_player_box": len(rows),
            "samples_resolution_and_detail_sufficient_for_model_trial": enough,
            "trial_rate": round(enough / len(rows), 4) if rows else 0,
            "observed_head_orientations": 0,
            "unknown_head_orientations": len(rows),
        }

    summaries = [track_summary(track_id, rows) for track_id, rows in sorted(by_track.items())]
    enough_total = sum(row["resolution_sufficient_for_model_trial"] for row in observations)
    payload = {
        "schema_version": "replay.historical-head-orientation.v1",
        "scenario_id": scenario.get("scenario_id"),
        "coordinate_convention": {
            "yaw_pitch_roll": "null because no validated image-to-world head pose exists",
            "world_mapping": "pitch (x,y,z) maps to Three.js (x,z,-y)",
        },
        "claim_boundary": "Image-space head crops are feasibility evidence only. No historical gaze, eyesight, or world-space head direction is claimed.",
        "thresholds": {
            "minimum_head_width_px": MIN_HEAD_WIDTH_PX,
            "minimum_head_height_px": MIN_HEAD_HEIGHT_PX,
            "minimum_laplacian_variance": MIN_DETAIL_VARIANCE,
        },
        "summary": {
            "player_box_samples": len(observations),
            "samples_sufficient_for_model_trial": enough_total,
            "trial_rate": round(enough_total / len(observations), 4) if observations else 0,
            "historical_orientation_result": "UNKNOWN",
            "reason": "A minority of crops pass a coarse size/detail gate, but no independently validated head-pose model or world-orientation transform is available for this footage.",
        },
        "tracks": summaries,
        "orientations": observations,
        "coach_authored_keyframes": [],
    }
    output_path = args.output_dir / "historical_head_orientation.json"
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    chosen = sorted(candidate_crops, key=lambda item: item[0], reverse=True)[: args.contact_sheet_count]
    if chosen:
        tiles = []
        for _, crop, record in chosen:
            tile = np.full((170, 180, 3), 18, np.uint8)
            scale = min(140 / max(1, crop.shape[1]), 115 / max(1, crop.shape[0]))
            resized = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            x = (180 - resized.shape[1]) // 2
            tile[6 : 6 + resized.shape[0], x : x + resized.shape[1]] = resized
            cv2.putText(tile, f"{record['entity_id']} F{record['frame_id']}", (7, 142), cv2.FONT_HERSHEY_SIMPLEX, .42, (230, 240, 235), 1, cv2.LINE_AA)
            cv2.putText(tile, f"{record['head_width_px']}x{record['head_height_px']} px", (7, 160), cv2.FONT_HERSHEY_SIMPLEX, .42, (110, 220, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        columns = 5
        rows = [np.hstack(tiles[i:i + columns] + [np.full_like(tiles[0], 18)] * (columns - len(tiles[i:i + columns]))) for i in range(0, len(tiles), columns)]
        cv2.imwrite(str(args.output_dir / "head_crop_contact_sheet.jpg"), np.vstack(rows))

    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
