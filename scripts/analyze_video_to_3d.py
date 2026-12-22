"""Evidence-based diagnostics for a RE:PLAY video-to-3D scenario export."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def iou(a: dict, b: dict) -> float:
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    ab = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    return intersection / (aa + ab - intersection) if aa + ab > intersection else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="viewer/tactical-3d/public/data/sample_match_10s.json")
    parser.add_argument("--output", default="outputs/validation/video_to_3d/diagnostics.json")
    args = parser.parse_args()
    scenario = json.loads(Path(args.scenario).read_text(encoding="utf-8"))
    frames = scenario["frames"]
    all_ids = {entity["entity_id"] for entity in scenario["entities"]}
    track_points: dict[str, list[tuple[int, int, dict]]] = defaultdict(list)
    pair_counts, pair_examples = Counter(), {}
    jump_events = []
    missing_slots = inferred = observed = rejected = 0
    homography_present = 0

    for frame in frames:
        timestamp = frame["source_timestamp_ms"]
        samples = frame["entities"]
        missing_slots += len(frame["missing_entity_ids"])
        rejected += frame["rejected_source_entities"]
        homography_present += int(frame.get("calibration_status") == "homography_present")
        for sample in samples:
            if sample["observation_state"] == "observed":
                observed += 1
            else:
                inferred += 1
            track_points[sample["entity_id"]].append((frame["frame_id"], timestamp, sample))
        # A candidate duplicate requires agreement in both image and pitch space.
        for index, a in enumerate(samples):
            if not a.get("image_bbox"):
                continue
            for b in samples[index + 1:]:
                if not b.get("image_bbox"):
                    continue
                distance = math.hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"])
                overlap = iou(a["image_bbox"], b["image_bbox"])
                if distance <= 1.0 and overlap >= 0.25:
                    pair = tuple(sorted((a["entity_id"], b["entity_id"])))
                    pair_counts[pair] += 1
                    pair_examples.setdefault(pair, {"frame_id": frame["frame_id"], "pitch_distance_m": round(distance, 3), "bbox_iou": round(overlap, 3)})

    continuity = {}
    internal_gap_runs = []
    for entity_id in sorted(all_ids):
        points = track_points.get(entity_id, [])
        observed_points = [(fid, ts, sample) for fid, ts, sample in points if sample["observation_state"] == "observed"]
        present_frames = {fid for fid, _, _ in points}
        if points:
            first, last = points[0][0], points[-1][0]
            run_start = None
            for fid in range(first, last + 1):
                if fid not in present_frames and run_start is None:
                    run_start = fid
                if fid in present_frames and run_start is not None:
                    internal_gap_runs.append({"entity_id": entity_id, "start_frame": run_start, "end_frame": fid - 1, "length_frames": fid - run_start})
                    run_start = None
            if run_start is not None:
                internal_gap_runs.append({"entity_id": entity_id, "start_frame": run_start, "end_frame": last, "length_frames": last - run_start + 1})
        for (fa, ta, a), (fb, tb, b) in zip(observed_points, observed_points[1:]):
            dt = (tb - ta) / 1000
            if dt <= 0:
                continue
            distance = math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"])
            speed = distance / dt
            if speed > 12.0:
                jump_events.append({"entity_id": entity_id, "from_frame": fa, "to_frame": fb, "gap_ms": tb - ta,
                                    "distance_m": round(distance, 3), "implied_speed_mps": round(speed, 2)})
        continuity[entity_id] = {
            "first_frame": points[0][0] if points else None,
            "last_frame": points[-1][0] if points else None,
            "sample_count": len(points),
            "observed_count": len(observed_points),
            "coverage_percent": round(100 * len(points) / len(frames), 2),
        }

    duplicate_candidates = [
        {"entity_ids": list(pair), "overlap_frames": count, "example": pair_examples[pair]}
        for pair, count in pair_counts.most_common()
    ]
    jump_events.sort(key=lambda item: item["implied_speed_mps"], reverse=True)
    internal_gap_runs.sort(key=lambda item: item["length_frames"], reverse=True)
    short_tracks = [{"entity_id": entity_id, **stats} for entity_id, stats in continuity.items() if stats["coverage_percent"] < 80]
    calibration_shift_candidates = []
    for before, after in zip(frames, frames[1:]):
        prior = {sample["entity_id"]: sample for sample in before["entities"] if sample["observation_state"] == "observed" and sample.get("image_anchor_point")}
        current = {sample["entity_id"]: sample for sample in after["entities"] if sample["observation_state"] == "observed" and sample.get("image_anchor_point")}
        world_motion, image_motion, large_world = [], [], 0
        for entity_id in prior.keys() & current.keys():
            a, b = prior[entity_id], current[entity_id]
            world_distance = math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"])
            image_distance = math.hypot(b["image_anchor_point"][0] - a["image_anchor_point"][0], b["image_anchor_point"][1] - a["image_anchor_point"][1])
            world_motion.append(world_distance); image_motion.append(image_distance)
            large_world += int(world_distance > 0.5)
        if len(world_motion) >= 8 and large_world >= 5:
            calibration_shift_candidates.append({
                "from_frame": before["frame_id"], "to_frame": after["frame_id"], "shared_observations": len(world_motion),
                "entities_over_0_5m": large_world, "median_pitch_displacement_m": round(statistics.median(world_motion), 3),
                "median_image_anchor_displacement_px": round(statistics.median(image_motion), 3),
                "interpretation": "frame-global pitch shift candidate; association with calibration is plausible but not independently proven",
            })
    result = {
        "scope": "diagnostics_without_independent_identity_or_position_ground_truth",
        "synchronization": {
            "scenario_frames": len(frames), "first_frame": frames[0]["frame_id"], "last_frame": frames[-1]["frame_id"],
            "first_source_timestamp_ms": frames[0]["source_timestamp_ms"], "last_source_timestamp_ms": frames[-1]["source_timestamp_ms"],
            "constant_40ms_steps": all(b["source_timestamp_ms"] - a["source_timestamp_ms"] == 40 for a, b in zip(frames, frames[1:])),
            "frame_timestamp_formula_holds": all(frame["source_timestamp_ms"] == round(frame["frame_id"] * 1000 / scenario["nominal_fps"]) for frame in frames),
        },
        "sample_counts": {"observed": observed, "inferred": inferred, "missing_slots": missing_slots, "rejected": rejected},
        "calibration": {"homography_present_frames": homography_present, "total_frames": len(frames),
                        "frame_global_shift_candidates": calibration_shift_candidates,
                        "status_is_availability_not_accuracy": True},
        "identity": {
            "tracker_identity_count": len(all_ids), "verified_physical_player_count": None,
            "duplicate_identity_candidates": duplicate_candidates,
            "short_or_fragmented_track_candidates": sorted(short_tracks, key=lambda item: item["coverage_percent"]),
            "independent_identity_verification_available": False,
        },
        "motion": {
            "jump_threshold_mps": 12.0, "jump_event_count": len(jump_events), "largest_jump_events": jump_events[:100],
            "internal_missing_run_count": len(internal_gap_runs), "longest_internal_missing_runs": internal_gap_runs[:100],
        },
        "continuity_by_entity": continuity,
        "claims_boundary": "Candidate duplicates, fragmentation, jumps, and calibration associations are diagnostics, not ground-truth accuracy measurements.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output.resolve()), "summary": {"duplicates": len(duplicate_candidates), "jumps": len(jump_events), "gaps": len(internal_gap_runs), **result["sample_counts"]}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
