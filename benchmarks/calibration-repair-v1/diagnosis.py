"""Offline calibration failure analysis with label-assisted flips marked diagnostic only."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from replay.gamestate.reconstructor import GameStateReconstructor


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "benchmarks/cv-baseline-v1"
SIGNS = np.asarray([(1, 1), (-1, 1), (1, -1), (-1, -1)])
SIGN_NAMES = ("identity", "flip_x", "flip_y", "rotate_180")


def project(homography, points):
    points = np.asarray(points)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ homography.T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def measure(prediction, reference):
    errors = np.linalg.norm(prediction - reference, axis=-1)
    opposite = np.count_nonzero(
        (np.abs(reference[:, 0]) >= 20) & (np.abs(prediction[:, 0]) >= 20)
        & (np.sign(reference[:, 0]) != np.sign(prediction[:, 0]))
    )
    return errors, int(opposite)


def summary(errors):
    values = np.concatenate(errors) if errors else []
    return {
        "anchors": len(values),
        "median_m": float(np.median(values)) if len(values) else None,
        "p90_m": float(np.percentile(values, 90)) if len(values) else None,
    }


def diagnose_clip(label_path, calibration_path):
    labels, samples = [
        json.loads(path.read_text(encoding="utf-8")) for path in (label_path, calibration_path)
    ]
    references = defaultdict(list)
    for row in labels["annotations"]:
        if row.get("attributes", {}).get("role") not in ("player", "goalkeeper", "referee", "other"):
            continue
        box, gt = row.get("bbox_image"), row.get("bbox_pitch_raw")
        if not box or not gt:
            continue
        references[str(row["image_id"])].append((
            (box["x"] + box["w"] / 2, box["y"] + box["h"]),
            (gt["x_bottom_middle"], gt["y_bottom_middle"]),
        ))
    index = GameStateReconstructor().load_calibration_index(calibration_path, 750, 25)
    samples_by_frame = {row["frame_id"]: row for row in samples}
    rows, modes = [], {}
    for frame, image in enumerate(labels["images"]):
        if not all(image.get("has_labeled_" + kind) for kind in ("person", "camera", "pitch")):
            continue
        anchors = references[str(image["image_id"])]
        h = index[frame].get("homography_i2p")
        if not anchors or h is None:
            continue
        image_xy, pitch_xy = np.asarray(anchors, dtype=float).transpose(1, 0, 2)
        result = project(h, image_xy) * np.array([1., -1.])
        errors, opposite = measure(result, pitch_xy)
        variant_errors = np.linalg.norm(result[None] * SIGNS[:, None] - pitch_xy[None], axis=2)
        medians = np.median(variant_errors, axis=1)
        best = int(np.argmin(medians))
        probe = np.median(image_xy, axis=0)
        p = project(h, [probe, probe + (1., 0), probe + (0., 1.)])
        sample = samples_by_frame.get(frame, {})
        mode = str(index[frame]["mode"].value)
        metric = modes.setdefault(mode, {
            "errors": [], "oracle_errors": [], "opposite_half": 0, "eligible_half": 0,
            "frame_oracle": Counter(), "strong_flips": [], "mixed_oracle_interpolations": 0,
        })
        metric["errors"].append(errors)
        metric["oracle_errors"].append(variant_errors[best])
        metric["opposite_half"] += opposite
        metric["eligible_half"] += int(np.count_nonzero(np.abs(pitch_xy[:, 0]) >= 20))
        metric["frame_oracle"][SIGN_NAMES[best]] += 1
        if best and medians[0] - medians[best] > 20:
            metric["strong_flips"].append(frame)
        rows.append({
            "frame": frame, "mode": mode, "anchors": len(anchors),
            "median_m": float(medians[0]), "median_m_by_orientation": medians.tolist(),
            "oracle_orientation": SIGN_NAMES[best], "opposite_half": opposite,
            "replay_dx_du": float(p[1, 0] - p[0, 0]), "replay_dy_dv": float(p[2, 1] - p[0, 1]),
            "interpolated_between": index[frame].get("interpolated_between"),
            "inlier_count": sample.get("metadata", {}).get("inlier_count"),
            "confident_indices": [k["index"] for k in sample.get("metadata", {}).get("keypoints", [])
                                  if k["is_confident"]],
        })
    by_frame = {row["frame"]: row for row in rows}
    for row in rows:
        anchors = row["interpolated_between"] or []
        endpoints = [by_frame.get(frame) for frame in anchors]
        if len(endpoints) == 2 and all(endpoints):
            modes[row["mode"]]["mixed_oracle_interpolations"] += (
                endpoints[0]["oracle_orientation"] != endpoints[1]["oracle_orientation"]
            )
    return {
        "modes": {name: {"baseline": summary(metric.pop("errors")),
                         "oracle_only": summary(metric.pop("oracle_errors")), **metric}
                  for name, metric in modes.items()},
        "frames": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((BASE / "config.json").read_text())
    results = {
        clip: diagnose_clip(
            BASE / "runs/dataset/valid" / clip / "Labels-GameState.json",
            BASE / "runs/pilot-001" / clip / "outputs/validation/stage_02/calibration.json",
        ) for clip in config["pilot"]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as dest:
        json.dump(results, dest, indent=2, allow_nan=False)
    for clip, result in results.items():
        print(clip, json.dumps({mode: {key: value for key, value in data.items() if key != "strong_flips"}
                               for mode, data in result["modes"].items()}))


if __name__ == "__main__":
    main()
