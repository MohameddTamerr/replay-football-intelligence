"""Compare three calibration passes and official fixed-track game-state scores."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import chain
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import time

HERE = Path(__file__).resolve().parent
PHASE1 = HERE.with_name("cv-baseline-v1")
PHASE2 = HERE.with_name("calibration-repair-v1")
sys.path[:0] = [str(PHASE1), str(PHASE2)]

from paired import paired
from profile_inputs import verify_packets
from rerun import CALIBRATION, GAMESTATE, execute_clip, frozen_artifact, score as fixed_track_score
from runner import digest, load, save
from scoring import errors, image_box, iou, match, position, reference_point, ROLES, stream, timeline
from replay.calibration.explicit_timeline import explicit_calibration_index

VERSIONS = ("baseline", "phase2a", "phase2b")


def summarize(rows):
    """Use identical reference IDs, and count abstentions as failures in within-5 m."""
    common = [row for row in rows if all(value[0] is not None for value in row[1:])]
    end_zone = sum(row[0] for row in rows)
    report = {"eligible": len(rows), "end_zone_eligible": end_zone, "shared": len(common),
              "end_zone_shared": sum(row[0] for row in common)}
    for index, version in enumerate(VERSIONS, 1):
        available = [row[index][0] for row in rows if row[index][0] is not None]
        report[version] = {
            **errors(available, len(rows)),
            "within_5m_eligible_fraction": sum(value <= 5 for value in available) / len(rows) if rows else None,
            "wrong_half": sum(row[0] and row[index][1] for row in rows),
            "end_zone_scored": sum(row[0] and row[index][0] is not None for row in rows),
            "common": {**errors([row[index][0] for row in common], len(common)),
                       "wrong_half": sum(row[0] and row[index][1] for row in common)},
        }
    return report


def calibration_rows(sequence, baseline, phase2a, phase2b):
    info = load(sequence / "Labels-GameState.json")["info"]
    for path in (phase2a, phase2b):
        data = load(path)
        if explicit_calibration_index(data, info["seq_length"]) is None or any(
                row["timestamp_ms"] != round(i * 1000 / info["frame_rate"]) for i, row in enumerate(data)):
            raise ValueError(f"Missing or misaligned explicit calibration timeline: {path}")
    for (end_a, base_a, old), (end_b, base_b, new) in zip(paired(sequence, baseline, phase2a),
                                                        paired(sequence, baseline, phase2b), strict=True):
        if end_a != end_b or base_a != base_b:
            raise ValueError("Calibration references do not match across comparisons")
        yield end_a, base_a, old, new


def localization_rows(sequence, paths):
    """Use official scorer image-IoU matching, then pair by the same label row."""
    labels = load(sequence / "Labels-GameState.json")
    length, fps = labels["info"]["seq_length"], labels["info"]["frame_rate"]
    images = sorted(labels["images"], key=lambda row: int(Path(row["file_name"]).stem))
    groups = defaultdict(list)
    for annotation in labels["annotations"]:
        if (annotation["supercategory"] == "object" and annotation.get("bbox_image")
                and annotation["attributes"]["role"] in ROLES):
            groups[annotation["image_id"]].append(annotation)
    states = [timeline(stream(path), length, fps) for path in paths]
    for i, image in enumerate(images):
        if not all(image[key] for key in ("has_labeled_camera", "has_labeled_pitch", "has_labeled_person")):
            continue
        if image["ignore_regions_x"] or image["ignore_regions_y"]:
            raise ValueError("Unsupported ignore region in localization cohort")
        refs = groups[image["image_id"]]
        boxes = [image_box(row["bbox_image"]) for row in refs]
        frame_entities = [rows[i]["entities"] for rows in states]
        matches = [dict(match(iou(boxes, [image_box(entity["image_bbox"], True) for entity in entities])))
                   for entities in frame_entities]
        for j, reference in enumerate(refs):
            xy = reference_point(reference)
            if xy is None:
                continue
            values = []
            for entities, lookup in zip(frame_entities, matches):
                estimate = position(entities[lookup[j]]) if j in lookup else None
                if estimate is None:
                    values.append((None, False))
                else:
                    values.append((math.dist(xy, estimate), abs(estimate[0]) >= 20 and estimate[0] * xy[0] < 0))
            yield (abs(xy[0]) >= 20, *values)


def check_extra(dataset, source, clip):
    labels_path = dataset / "valid" / clip / "Labels-GameState.json"
    metadata = load(source / "source_metadata.json")
    manifest = load(source / "calibration_run.json")
    if (metadata["labels_sha256"] != digest(labels_path)
            or metadata["source_avi_sha256"] != digest(source / "source.avi")
            or manifest["stage_2_sha256"] != digest(source / CALIBRATION)
            or manifest["source_metadata_sha256"] != digest(source / "source_metadata.json")):
        raise ValueError(f"Frozen source metadata or calibration mismatch for {clip}")
    return verify_packets(dataset / "valid" / clip, source / "source.avi", load(labels_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=HERE / "runs/candidate-final")
    parser.add_argument("--input", type=Path, default=HERE / "runs/input")
    parser.add_argument("--dataset", type=Path, default=HERE / "runs/dataset")
    parser.add_argument("--phase2a", type=Path, default=HERE / "runs/phase2a")
    parser.add_argument("--run", type=Path, default=HERE / "runs/fixed-tracks")
    parser.add_argument("--output", type=Path, default=HERE / "runs/comparison.json")
    parser.add_argument("--pilot-only", action="store_true", help="Score the pilot while the locked set is prepared")
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    root = (HERE / "runs").resolve()
    if not args.run.is_relative_to(root) or not args.output.is_relative_to(root):
        parser.error("Write scores only under Phase 2B runs")
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    p1, p2 = PHASE1 / "runs", PHASE2 / "runs"
    baseline_dir = p1 / "pilot-001"
    baseline_path = baseline_dir / "scores/pilot-001/results.json"
    prior_dir = p2 / "rerun-fixed-tracks"
    prior_path = prior_dir / "scores/results.json"
    config = load(PHASE1 / "config.json")
    freeze = load(baseline_dir / "freeze.json")
    pilot = list(config["pilot"])
    split = load(HERE / "split.json")
    development, locked = split["development"], split["locked"]
    if (development[:len(pilot)] != pilot or len(locked) < 3
            or len(set(development + locked)) != len(development + locked)):
        raise ValueError("Pilot, development and locked split membership changed")
    paths = {clip: args.candidate / f"{clip}.json" for clip in pilot}
    provenance = {
        "freeze": freeze,
        "scope": "frozen_stage_3_to_5_and_recomputed_stage_6",
        "baseline_scores_sha256": digest(baseline_path),
        "phase2a_frozen_tracks_scores_sha256": digest(prior_path),
        "locked_split_sha256": digest(HERE / "split.json"),
        "pilot_candidate_checksums": {clip: digest(path) for clip, path in paths.items()},
        "scorer_sha256": digest(Path(__file__)),
    }
    if freeze["config"] != config:
        raise ValueError("Pilot configuration changed")
    fixed_args = SimpleNamespace(mode="fixed-tracks", candidate=args.candidate, run=args.run,
                                 baseline=baseline_dir, dataset=p1 / "dataset", trackeval=p1 / "sn-trackeval")
    states = {clip: execute_clip(clip, fixed_args, provenance) for clip in pilot}
    fixed_track_score(fixed_args, pilot, states, provenance)
    score_sets = [load(path) for path in (baseline_path, prior_path, args.run / "scores/results.json")]
    for phase_result in score_sets:
        if list(phase_result["clips"]) != pilot:
            raise ValueError("Official score does not use the exact frozen pilot cohort")
        if phase_result["aggregate"]["detection"] != score_sets[0]["aggregate"]["detection"]:
            raise ValueError("Controlled scoring changed the frozen detection metrics")

    calibration, localization, per_clip = {}, {}, {}
    all_clips = pilot if args.pilot_only else development + locked
    for clip in all_clips:
        start = time.perf_counter()
        if clip in pilot:
            sequence = p1 / "dataset/valid" / clip
            baseline = baseline_dir / clip
            old = p2 / "release-calibration" / f"{clip}.json"
            paths = [directory / clip / GAMESTATE for directory in (baseline_dir, prior_dir, args.run)]
            for directory in (baseline_dir, prior_dir):
                frozen_artifact(directory / clip, load(directory / clip / "execution.json"), "gamestate", GAMESTATE)
            if digest(old) != digest(prior_dir / clip / CALIBRATION):
                raise ValueError(f"Phase 2A matrix differs from the one used in its fixed-track score for {clip}")
            alignment = score_sets[2]["clips"][clip]["frame_alignment"]
            gs_hota = {name: result["clips"][clip]["gamestate"]["GS-HOTA"]
                       for name, result in zip(VERSIONS, score_sets)}
            localization[clip] = list(localization_rows(sequence, paths))
        else:
            dataset = args.dataset if clip in locked else p2 / "dataset"
            baseline = (args.input if clip in locked else p2 / "holdout-base") / clip
            old = (args.phase2a if clip in locked else p2 / "fresh-holdout") / f"{clip}.json"
            sequence = dataset / "valid" / clip
            alignment = check_extra(dataset, baseline, clip)
            gs_hota = None
        candidate = args.candidate / f"{clip}.json"
        diagnostics = candidate.with_suffix(".verification.json")
        run_info = load(diagnostics) if diagnostics.is_file() else {}
        if run_info and (run_info["calibration_sha256"] != digest(baseline / CALIBRATION)
                         or run_info["video_sha256"] != digest(baseline / "source.avi")):
            raise ValueError(f"Candidate input checksum differs for {clip}")
        calibration[clip] = list(calibration_rows(sequence, baseline / CALIBRATION, old, candidate))
        per_clip[clip] = {
            "alignment": alignment,
            "calibration": summarize(calibration[clip]),
            "localization": summarize(localization[clip]) if clip in localization else None,
            "official_GS_HOTA": gs_hota,
            "unavailable_reason": None if gs_hota is not None else "No frozen detection, identity and tracking cache",
            "stage6_seconds": states[clip]["stages"]["gamestate"]["seconds"] if clip in states else None,
            "calibration_verification_seconds": run_info.get("seconds"),
            "benchmark_analysis_seconds": time.perf_counter() - start,
            "calibration_checksums": {name: digest(path) for name, path in
                                      zip(VERSIONS, (baseline / CALIBRATION, old, candidate))},
        }
        print(f"Compared {clip}", flush=True)
    aggregates = {
        "pilot": {
            "calibration": summarize(list(chain.from_iterable(calibration[clip] for clip in pilot))),
            "localization": summarize(list(chain.from_iterable(localization.values()))),
            "official_GS_HOTA": {name: result["aggregate"]["gamestate"]["GS-HOTA"]
                                 for name, result in zip(VERSIONS, score_sets)},
        }
    }
    if not args.pilot_only:
        for name, ids in (("development", development), ("locked", locked)):
            aggregates[name] = {"calibration": summarize(list(chain.from_iterable(calibration[clip] for clip in ids))),
                                "official_GS_HOTA": None}
    save(args.output, {"clips": per_clip, "aggregates": aggregates, "provenance": provenance,
                       "analysis_seconds": time.perf_counter() - started})


if __name__ == "__main__":
    main()
