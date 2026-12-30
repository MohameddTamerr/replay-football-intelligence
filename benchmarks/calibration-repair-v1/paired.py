"""Paired calibration scoring on all eligible GT anchors, with abstention accounted for."""
import argparse
import math
from collections import Counter
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/cv-baseline-v1"))
from runner import load, save
from scoring import reference_point
from replay.gamestate.reconstructor import GameStateReconstructor


def paired(sequence, baseline, candidate):
    label = load(sequence / "Labels-GameState.json")
    images = {image["image_id"]: image for image in label["images"]}
    info = label["info"]
    reader = GameStateReconstructor()
    indexes = [reader.load_calibration_index(path, info["seq_length"], info["frame_rate"])
               for path in (baseline, candidate)]
    samples = []
    for row in label["annotations"]:
        image = images[row["image_id"]]
        if not all(image[key] for key in ("has_labeled_pitch", "has_labeled_person", "has_labeled_camera")):
            continue
        if row.get("attributes", {}).get("role") not in {"player", "goalkeeper", "referee", "other"}:
            continue
        reference = reference_point(row, "bbox_pitch_raw")
        if reference is None or not row.get("bbox_image"):
            continue
        frame = int(Path(image["file_name"]).stem) - 1
        box = row["bbox_image"]
        anchor = (box["x"] + box["w"] / 2, box["y"] + box["h"], 1)
        values = []
        for index in indexes:
            entry = index[frame]
            matrix = entry["homography_i2p"]
            point = None
            if matrix is not None:
                vector = matrix @ anchor
                if abs(vector[2]) > 1e-9 and np.isfinite(vector).all():
                    point = (float(vector[0] / vector[2]), float(-vector[1] / vector[2]))
            error = math.dist(reference, point) if point is not None else None
            wrong_end = point is not None and abs(point[0]) >= 20 and point[0] * reference[0] < 0
            values.append((error, wrong_end, entry["mode"]))
        samples.append((abs(reference[0]) >= 20, *values))
    return samples


def summarize(samples):
    def stats(values):
        return {"n": len(values), "median_m": float(np.median(values)) if values else None,
                "p90_m": float(np.percentile(values, 90)) if values else None}
    summary = {}
    for i, tag in enumerate(("baseline", "candidate"), 1):
        stats_by_mode = {mode: stats([row[i][0] for row in samples if row[i][0] is not None and row[i][2] == mode])
                         for mode in ("DIRECT", "INTERPOLATED", "HELD", "UNAVAILABLE")}
        known = [row[i][0] for row in samples if row[i][0] is not None]
        shared = [row[i][0] for row in samples if row[1][0] is not None and row[2][0] is not None]
        summary[tag] = {**stats(known), "coverage": len(known) / len(samples), "shared": stats(shared),
                        "within_5m_fraction": sum(error <= 5 for error in known) / len(samples),
                        "opposite_half": sum(row[0] and row[i][1] for row in samples),
                        "end_zone_scored": sum(row[0] and row[i][0] is not None for row in samples),
                        "modes": stats_by_mode}
    summary["references"] = len(samples)
    summary["end_zone_references"] = sum(row[0] for row in samples)
    summary["baseline_error_on_newly_unknown"] = stats([a[0] for _, a, b in samples if a[0] is not None and b[0] is None])
    summary["baseline_wrong_end_now_unknown"] = sum(end and a[1] and b[0] is None for end, a, b in samples)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase1 = ROOT / "benchmarks/cv-baseline-v1/runs"
    parser.add_argument("--dataset", type=Path, default=phase1 / "dataset")
    parser.add_argument("--base", type=Path, default=phase1 / "pilot-001")
    parser.add_argument("--candidate", type=Path, default=HERE / "runs/candidate-calibration")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clip", action="append")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    all_samples = []
    clips = {}
    for clip in args.clip or load(ROOT / "benchmarks/cv-baseline-v1/config.json")["pilot"]:
        evidence = paired(args.dataset / "valid" / clip,
                          args.base / clip / "outputs/validation/stage_02/calibration.json",
                          args.candidate / (clip + ".json"))
        all_samples.extend(evidence)
        clips[clip] = summarize(evidence)
    save(args.out, {"clips": clips, "aggregate": summarize(all_samples)})


if __name__ == "__main__":
    main()
