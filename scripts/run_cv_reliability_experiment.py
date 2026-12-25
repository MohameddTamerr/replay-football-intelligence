"""Build non-destructive CV reliability evidence and an experimental scenario.

The generated measurements are operational comparisons, not accuracy metrics.
Human labels in the review queue intentionally remain null until an independent
reviewer supplies them.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.cv_reliability import BallCandidate, BallReliabilityState, ExperimentalBallTracker
from replay.cv_reliability.quality_gates import evaluate_scenario_quality
from replay.scenario.schema import (
    ObservationState,
    ScenarioBallSample,
    ScenarioRejectedBallCandidate,
    TacticalScenario,
)


DEFAULT_SCENARIO = ROOT / "outputs/validation/phase3d12/experimental_corrected_scenario.json"
DEFAULT_DETECTIONS = ROOT / "outputs/sample_match/detections/detections.jsonl"
DEFAULT_VIDEO = ROOT / "data/test/sample_match.mp4"
DEFAULT_RELIABILITY = ROOT / "outputs/sample_match/ball_reliability"
DEFAULT_OUT = ROOT / "outputs/validation/cv_reliability"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def project(h: Optional[list[list[float]]], u: float, v: float) -> tuple[Optional[float], Optional[float]]:
    if h is None:
        return None, None
    matrix = np.asarray(h, dtype=float)
    point = matrix @ np.asarray([u, v, 1.0], dtype=float)
    if abs(point[2]) < 1e-8:
        return None, None
    return float(point[0] / point[2]), float(point[1] / point[2])


def nearest_player(frame: dict[str, Any], x: Optional[float], y: Optional[float]) -> Optional[float]:
    if x is None or y is None or not frame.get("entities"):
        return None
    return min(float(np.hypot(x - p["x_m"], y - p["y_m"])) for p in frame["entities"])


def build_candidates(frame: dict[str, Any], detection_row: dict[str, Any]) -> list[BallCandidate]:
    candidates: list[BallCandidate] = []
    homography = frame.get("homography_image_to_pitch")
    calibration_supported = homography is not None and "INVALID" not in frame.get("calibration_status", "").upper()
    for detection in detection_row.get("detections", []):
        if detection.get("class_name") != "ball":
            continue
        bbox = detection["bbox"]
        center = ((bbox["x1"] + bbox["x2"]) / 2.0, (bbox["y1"] + bbox["y2"]) / 2.0)
        px, py = project(homography, *center) if calibration_supported else (None, None)
        candidates.append(
            BallCandidate(
                candidate_id=detection["detection_id"],
                frame_id=frame["frame_id"],
                timestamp_ms=frame["source_timestamp_ms"],
                confidence=float(detection["confidence"]),
                image_bbox={k: float(bbox[k]) for k in ("x1", "y1", "x2", "y2")},
                image_center=center,
                pitch_x=px,
                pitch_y=py,
                calibration_supported=calibration_supported,
                nearest_player_distance_m=nearest_player(frame, px, py),
                provenance={
                    "detector": detection.get("backend"),
                    "detection_id": detection["detection_id"],
                    "projection_source": "scenario_frame_homography",
                    "calibration_status": frame.get("calibration_status"),
                },
            )
        )
    return candidates


def convert_scenario(
    source: dict[str, Any], detections: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scenario = deepcopy(source)
    scenario["scenario_id"] = source["scenario_id"] + "-cv-reliability-experimental"
    scenario["title"] = source["title"] + " — CV reliability experiment"
    scenario["data_kind"] = "real_tracking_experimental_cv_reliability_not_ground_truth"
    scenario["source"]["cv_reliability"] = {
        "status": "experimental_non_production",
        "identity_source": "phase3d12_confirmed_duplicate_only",
        "ball_method": "experimental_geometry_temporal_association_v1",
        "independent_human_labels": "pending",
    }
    by_frame = {int(row["frame_id"]): row for row in detections}
    # Three frames (120 ms at 25 fps) is the experimental evidence horizon.
    # Beyond it, location is explicitly UNKNOWN rather than extended solely to
    # maximize availability.
    tracker = ExperimentalBallTracker(max_inferred_frames=3)
    audit_rows: list[dict[str, Any]] = []
    for frame in scenario["frames"]:
        candidates = build_candidates(frame, by_frame.get(frame["frame_id"], {"detections": []}))
        result = tracker.update(frame["frame_id"], frame["source_timestamp_ms"], candidates)
        frame["ball_reliability_state"] = result.state.value
        frame["rejected_ball_candidates"] = [
            ScenarioRejectedBallCandidate(
                candidate_id=decision.candidate.candidate_id,
                source_confidence=decision.candidate.confidence,
                image_bbox=decision.candidate.image_bbox,
                image_center=list(decision.candidate.image_center),
                projected_x_m=decision.candidate.pitch_x,
                projected_y_m=decision.candidate.pitch_y,
                rejection_reasons=decision.reasons,
                provenance=decision.candidate.provenance,
            ).model_dump(mode="json")
            for decision in result.rejected
        ]
        if result.state in {BallReliabilityState.OBSERVED, BallReliabilityState.INFERRED}:
            observed = result.state == BallReliabilityState.OBSERVED
            frame["ball"] = ScenarioBallSample(
                x_m=float(result.x_m),
                y_m=float(result.y_m),
                z_m=0.0,
                velocity_x_mps=result.velocity_x_mps,
                velocity_y_mps=result.velocity_y_mps,
                observation_state=ObservationState.OBSERVED if observed else ObservationState.INFERRED,
                source_confidence=result.confidence,
                ground_plane_assumption=True,
                image_bbox=result.selected.image_bbox if observed and result.selected else None,
                image_center=list(result.selected.image_center) if observed and result.selected else None,
                reliability_state=result.state.value,
                reliability_provenance={
                    **result.provenance,
                    "selected_candidate_id": result.selected.candidate_id if result.selected else None,
                    "inference_age_frames": result.inference_age_frames,
                    "ground_plane_is_assumption": True,
                    "airborne_ball_not_verified": True,
                },
                airborne_ground_position_unverified=True,
            ).model_dump(mode="json")
        else:
            frame["ball"] = None
        audit_rows.append(
            {
                "frame_id": frame["frame_id"],
                "timestamp_ms": frame["source_timestamp_ms"],
                "state": result.state.value,
                "selected_candidate_id": result.selected.candidate_id if result.selected else None,
                "x_m": result.x_m,
                "y_m": result.y_m,
                "confidence": result.confidence,
                "inference_age_frames": result.inference_age_frames,
                "rejected_candidates": frame["rejected_ball_candidates"],
                "provenance": result.provenance,
            }
        )
    state_counts = Counter(row["state"] for row in audit_rows)
    scenario["validation"]["cv_reliability"] = {
        "status": "experimental_human_validation_pending",
        "state_counts": dict(state_counts),
        "rejected_candidate_count": sum(len(row["rejected_candidates"]) for row in audit_rows),
        "accuracy_metrics": None,
        "accuracy_metrics_reason": "independent human reference labels are pending",
    }
    return TacticalScenario.model_validate(scenario).model_dump(mode="json"), audit_rows


def original_counts(scenario: dict[str, Any]) -> Counter:
    return Counter(
        "MISSING" if frame.get("ball") is None else frame["ball"]["observation_state"].upper()
        for frame in scenario["frames"]
    )


def make_review_queue(
    source_scenario: dict[str, Any], audit_rows: list[dict[str, Any]], reliability_dir: Path
) -> list[dict[str, Any]]:
    categories: dict[int, set[str]] = {}
    def add(frame_id: int, category: str) -> None:
        categories.setdefault(frame_id, set()).add(category)

    for frame_id in [600, 627, 632, 661, 662, 666, 668, 737]:
        add(frame_id, "suspected_penalty_spot_false_positive")
    for frame_id in [603, 635, 675, 741, 742]:
        add(frame_id, "true_ball_reacquisition_candidate")
    for row in audit_rows:
        if row["rejected_candidates"]:
            add(row["frame_id"], "experimental_rejected_candidate")
        if row["state"] == "INFERRED":
            add(row["frame_id"], "short_occlusion_or_detector_miss")
        if row["state"] == "MISSING":
            add(row["frame_id"], "missing_ball")
    for frame_id in [0, 38, 75, 100, 140, 180, 220, 249]:
        add(frame_id, "routine_observed_candidate")
    for frame_id in [122, 145, 146]:
        add(frame_id, "player_overlap_or_duplicate_identity_context")

    # Fill deterministically to forty frames with state-transition neighbours.
    for row in audit_rows:
        if len(categories) >= 40:
            break
        if row["frame_id"] % 17 == 0:
            add(row["frame_id"], "coverage_sample")
    priority = [
        600, 627, 632, 661, 662, 666, 668, 737,
        603, 635, 675, 741, 742,
        4, 71, 91, 106, 199, 203, 218,
        25, 51, 61, 121, 122, 123, 124, 157, 190, 226, 238, 242,
        0, 38, 75, 100, 140, 180, 220, 249, 145, 146,
    ]
    selected = []
    for frame_id in priority + sorted(categories):
        if frame_id in categories and frame_id not in selected:
            selected.append(frame_id)
        if len(selected) == 40:
            break

    raw_full = load_jsonl(reliability_dir / "raw_ball_candidates.jsonl")
    raw_by_frame: dict[int, list[dict[str, Any]]] = {}
    for candidate in raw_full:
        raw_by_frame.setdefault(candidate["frame_id"], []).append(candidate)
    scenario_frames = {frame["frame_id"]: frame for frame in source_scenario["frames"]}
    queue = []
    for frame_id in selected:
        frame = scenario_frames.get(frame_id)
        queue.append(
            {
                "review_id": f"ball-frame-{frame_id:05d}",
                "source_frame_id": frame_id,
                "timestamp_ms": frame_id * 40,
                "categories": sorted(categories[frame_id]),
                "source_video": str(DEFAULT_VIDEO),
                "original_scenario_ball": frame.get("ball") if frame else None,
                "experimental_10s_result": audit_rows[frame_id] if frame_id < len(audit_rows) else None,
                "full_source_candidate_evidence": raw_by_frame.get(frame_id, []),
                "human_reference": {
                    "label": None,
                    "ball_center_px": None,
                    "occluded": None,
                    "reviewer": None,
                    "reviewed_at": None,
                    "notes": None,
                },
                "allowed_labels": ["BALL_VISIBLE", "BALL_OCCLUDED", "BALL_NOT_VISIBLE", "FALSE_POSITIVE_MARKING", "UNSURE"],
            }
        )
    return queue


def draw_ball(frame: np.ndarray, ball: Optional[dict[str, Any]], color: tuple[int, int, int], label: str) -> None:
    if not ball or not ball.get("image_center"):
        return
    x, y = (int(round(value)) for value in ball["image_center"])
    cv2.circle(frame, (x, y), 16, color, 3, cv2.LINE_AA)
    cv2.putText(frame, label, (x + 18, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)


def render_artifacts(
    video_path: Path,
    original: dict[str, Any],
    experimental: dict[str, Any],
    queue: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    visual_dir = output_dir / "visuals"
    visual_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    frames_needed = {item["source_frame_id"] for item in queue}
    captured: dict[int, np.ndarray] = {}
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index in frames_needed:
            captured[index] = frame.copy()
        index += 1
    cap.release()

    thumbs: list[np.ndarray] = []
    for item in queue:
        fid = item["source_frame_id"]
        frame = captured.get(fid)
        if frame is None:
            continue
        thumb = cv2.resize(frame, (480, 270))
        scale_x, scale_y = 480 / frame.shape[1], 270 / frame.shape[0]
        candidates = item.get("full_source_candidate_evidence") or []
        for candidate in candidates:
            bbox = candidate.get("image_bbox") or {}
            if bbox:
                p1 = (int(bbox["x1"] * scale_x), int(bbox["y1"] * scale_y))
                p2 = (int(bbox["x2"] * scale_x), int(bbox["y2"] * scale_y))
                color = (50, 60, 240) if candidate.get("validation_decision") == "REJECTED" else (0, 220, 255)
                cv2.rectangle(thumb, p1, p2, color, 2)
        cv2.rectangle(thumb, (0, 0), (480, 38), (5, 12, 8), -1)
        cv2.putText(thumb, f"F{fid} | {','.join(item['categories'])[:48]}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .48, (160, 255, 210), 1, cv2.LINE_AA)
        thumbs.append(thumb)
    if thumbs:
        rows = []
        for start in range(0, len(thumbs), 4):
            row = thumbs[start:start + 4]
            while len(row) < 4:
                row.append(np.zeros_like(thumbs[0]))
            rows.append(np.hstack(row))
        cv2.imwrite(str(visual_dir / "manual_review_contact_sheet.jpg"), np.vstack(rows))

    # Synchronized 10-second original/experimental ball overlay.
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(
        str(output_dir / "ball_tracking_before_after.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 540),
    )
    trails: dict[str, list[tuple[int, int]]] = {"ORIGINAL": [], "EXPERIMENTAL": []}
    for fid in range(min(len(original["frames"]), len(experimental["frames"]))):
        ok, frame = cap.read()
        if not ok:
            break
        left = cv2.resize(frame, (960, 540))
        right = left.copy()
        for panel, source_frame, color, label in [
            (left, original["frames"][fid], (0, 220, 255), "ORIGINAL"),
            (right, experimental["frames"][fid], (255, 230, 20), "EXPERIMENTAL"),
        ]:
            ball = source_frame.get("ball")
            if ball and ball.get("image_center"):
                scaled = deepcopy(ball)
                scaled["image_center"] = [ball["image_center"][0] * .5, ball["image_center"][1] * .5]
                draw_ball(panel, scaled, color, f"{label} {ball.get('observation_state','').upper()}")
                trails[label].append((int(scaled["image_center"][0]), int(scaled["image_center"][1])))
            else:
                trails[label].clear()
            if len(trails[label]) > 50:
                trails[label] = trails[label][-50:]
            if len(trails[label]) > 1:
                cv2.polylines(panel, [np.asarray(trails[label], dtype=np.int32)], False, (255, 232, 66), 2, cv2.LINE_AA)
            for rejected in source_frame.get("rejected_ball_candidates", []):
                if rejected.get("image_center"):
                    scaled = {"image_center": [rejected["image_center"][0] * .5, rejected["image_center"][1] * .5]}
                    draw_ball(panel, scaled, (40, 40, 240), "REJECTED CANDIDATE")
            cv2.rectangle(panel, (0, 0), (960, 42), (4, 12, 8), -1)
            cv2.putText(panel, f"{label} | FRAME {fid}", (18, 29), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2, cv2.LINE_AA)
        writer.write(np.hstack([left, right]))
    writer.release()
    cap.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--detections", type=Path, default=DEFAULT_DETECTIONS)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    original = json.loads(args.scenario.read_text(encoding="utf-8"))
    detections = load_jsonl(args.detections)
    experimental, audit_rows = convert_scenario(original, detections)
    queue = make_review_queue(original, audit_rows, DEFAULT_RELIABILITY)
    existing_queue_path = args.output_dir / "manual_review_queue.json"
    if existing_queue_path.exists():
        existing_items = json.loads(existing_queue_path.read_text(encoding="utf-8")).get("items", [])
        reviewed = {
            item["review_id"]: item["human_reference"]
            for item in existing_items
            if item.get("human_reference", {}).get("label") is not None
        }
        for item in queue:
            if item["review_id"] in reviewed:
                item["human_reference"] = reviewed[item["review_id"]]
    states = Counter(row["state"] for row in audit_rows)
    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": {"scenario_frames": len(original["frames"]), "full_source_frames": 750},
        "inputs": {
            "scenario": str(args.scenario), "scenario_sha256": sha256(args.scenario),
            "detections": str(args.detections), "detections_sha256": sha256(args.detections),
            "video": str(args.video), "video_sha256": sha256(args.video),
        },
        "original_ball_states": dict(original_counts(original)),
        "experimental_ball_states": dict(states),
        "experimental_rejected_candidates": sum(len(row["rejected_candidates"]) for row in audit_rows),
        "independent_human_review": {"status": "PENDING", "queue_size": len(queue)},
        "accuracy_metrics": {"precision": None, "recall": None, "localization_error": None},
        "accuracy_metrics_reason": "No independent human reference labels have been supplied.",
        "identity": {
            "confirmed_duplicate_pairs": [[31, 32]],
            "additional_confirmed_duplicates": 0,
            "additional_confirmed_identity_switches": 0,
            "claim_boundary": "No new physical identity relationship is asserted without independent evidence.",
        },
    }
    gate = evaluate_scenario_quality(
        focal_identity_resolved=None,
        ball_state_at_decision="MISSING",
        ball_required=True,
        ball_demonstrably_incorrect=False,
        critical_players_reliable=None,
        calibration_independently_supported=False,
    )
    quality = {
        "playback_available": gate.playback_available,
        "tactical_assessment_suitable": gate.tactical_assessment_suitable,
        "blocking_reasons": gate.blocking_reasons,
        "warnings": gate.warnings,
        "diagnostic_mode_allowed": True,
    }

    (args.output_dir / "experimental_scenario.json").write_text(json.dumps(experimental, indent=2), encoding="utf-8")
    (args.output_dir / "ball_audit.json").write_text(json.dumps(audit_rows, indent=2), encoding="utf-8")
    (args.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    (args.output_dir / "scenario_quality_gates.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    (args.output_dir / "manual_review_queue.json").write_text(json.dumps({"items": queue}, indent=2), encoding="utf-8")
    render_artifacts(args.video, original, experimental, queue, args.output_dir)
    source_identity = ROOT / "outputs/validation/phase3d12/visuals/before_after_track31_32.png"
    if source_identity.exists():
        shutil.copy2(source_identity, args.output_dir / "visuals/player_identity_comparison.png")
    identity_audit = ROOT / "outputs/validation/phase3d12/identity_analysis.json"
    if identity_audit.exists():
        shutil.copy2(identity_audit, args.output_dir / "player_identity_audit.json")
    viewer_data = ROOT / "viewer/tactical-3d/public/data/cv_reliability_experimental.json"
    shutil.copy2(args.output_dir / "experimental_scenario.json", viewer_data)
    shutil.copy2(args.output_dir / "comparison.json", ROOT / "viewer/tactical-3d/public/data/cv_reliability_comparison.json")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
