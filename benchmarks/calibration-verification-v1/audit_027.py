"""Diagnostic-only audit of learned landmark correspondences on SNGS-027."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent / "calibration-repair-v1"
sys.path.insert(0, str(PHASE))
from adapter_audit import centres, labelled_line_fit, pitch_lines, project, render_overlay

Y_SIGN = np.diag([1, -1, 1])


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def median(values):
    return float(np.median(values)) if len(values) else None


def annotation_overlay(target, jpg, record, lines):
    image = cv2.imread(str(jpg))
    if image is None:
        raise RuntimeError(f"Cannot decode {jpg}")
    height, width = image.shape[:2]
    for name, points in lines.items():
        if name in pitch_lines():
            xy = np.array([(p["x"] * width, p["y"] * height) for p in points], np.int32)
            cv2.polylines(image, [xy], False, (70, 225, 75), 3, cv2.LINE_AA)
    colors = {17: (80, 210, 255), 21: (105, 120, 255), 24: (245, 160, 90), 26: (235, 130, 205)}
    shown = [p for p in record["correspondences"] if p["opposite_half"]
             and p["fits_final_matrix_within_10px"] and p["index"] in colors]
    panel_height = 66 + 36 * len(shown)
    cv2.rectangle(image, (0, 0), (640, panel_height), (20, 20, 20), -1)
    cv2.putText(image, f"SNGS-027 frame {record['frame_id'] + 1}  |  Landmark audit",
                (18, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(image, "X in meters   /   Green = independently labeled paint",
                (18, 55), cv2.FONT_HERSHEY_SIMPLEX, .55, (215, 215, 215), 1, cv2.LINE_AA)
    for index, point in enumerate(shown):
        x, y = np.rint(point["pixel"]).astype(int)
        color = colors[point["index"]]
        cv2.circle(image, (x, y), 9, color, -1, cv2.LINE_AA)
        cv2.putText(image, str(point["index"]), (x + 12, y - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, str(point["index"]), (x + 12, y - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2, cv2.LINE_AA)
        note = (f'#{point["index"]}     X {point["worker_world"][0]:+.1f} assigned     /     '
                f'{point["independent_world"][0]:+.1f} line fit')
        cv2.putText(image, note, (18, 86 + 36 * index),
                    cv2.FONT_HERSHEY_SIMPLEX, .63, color, 2, cv2.LINE_AA)
    if not cv2.imwrite(str(target), image):
        raise OSError(f"Cannot write {target}")


def audit(output):
    source = PHASE / "runs/dataset/valid/SNGS-027"
    samples = load(PHASE / "runs/holdout-base/SNGS-027/outputs/validation/stage_02/calibration.json")
    accepted = set(load(PHASE / "runs/fresh-holdout/SNGS-027.diagnostics.json")["accepted_anchors"])
    truth = load(source / "Labels-GameState.json")
    annotation = defaultdict(list)
    for row in truth["annotations"]:
        annotation[row["image_id"]].append(row)
    frames = []
    rows_by_frame = {}
    for row in samples:
        if not row["success"] or row.get("is_interpolated"):
            continue
        frame_id = row["frame_id"]
        image = truth["images"][frame_id]
        if int(Path(image["file_name"]).stem) != frame_id + 1:
            raise ValueError("Misaligned frame index")
        labels = annotation[image["image_id"]]
        marking = next((obj["lines"] for obj in labels if obj["supercategory"] == "pitch"), {})
        independent, names = labelled_line_fit(marking, image["width"], image["height"])
        if independent is None:
            continue
        foot, reference = centres(labels)
        if not len(foot):
            continue
        independent_median = median(np.linalg.norm(project(independent, foot) - reference, axis=1))
        # Ground-plane verification against separate reference box anchors is diagnostic.
        # Publish all interpretable cases with an explicit quality criterion.
        if independent_median >= 3:
            continue
        worker = Y_SIGN @ np.asarray(row["homography_image_to_pitch"])
        case = {"frame_id": frame_id, "image_id": image["image_id"],
                "stage_2a_retained": frame_id in accepted,
                "labeled_line_types": names,
                "baseline_player_median_error_m": median(np.linalg.norm(project(worker, foot) - reference, axis=1)),
                "independent_line_fit_player_median_error_m": independent_median,
                "worker_reported_inliers": row["metadata"]["inlier_count"],
                "worker_fitted_residual_px": row["reprojection_error_px"],
                "correspondences": []}
        for point in row["metadata"]["keypoints"]:
            if not point["is_confident"]:
                continue
            uv = point["image_xy"]
            implied = project(independent, [uv])[0]
            expected = np.asarray(point["pitch_xy"]) * [1, -1]
            if not np.isfinite(implied).all():
                continue
            fitted_uv = project(np.linalg.inv(worker), [expected])[0]
            px = float(np.linalg.norm(fitted_uv - uv))
            case["correspondences"].append({"index": point["index"], "pixel": uv,
                "confidence": point["confidence"], "worker_world": expected.tolist(),
                "independent_world": implied.tolist(), "assignment_error_m": float(np.linalg.norm(implied-expected)),
                "final_matrix_reprojection_error_px": px, "fits_final_matrix_within_10px": px <= 10,
                "opposite_half": bool(abs(expected[0]) >= 20 and abs(implied[0]) >= 20 and expected[0] * implied[0] < 0)})
        rows_by_frame[frame_id] = (source / truth["info"]["im_dir"] / image["file_name"], marking, worker, independent)
        frames.append(case)

    def aggregate(records):
        points = [point for f in records for point in f["correspondences"]]
        close = [p for p in points if p["fits_final_matrix_within_10px"]]
        wrong = [p for p in close if p["opposite_half"]]
        return {"direct_frames": len(records), "confident_correspondences": len(points),
                "close_reprojections": len(close), "opposite_half_close_reprojections": len(wrong),
                "frames_with_opposite_half_close_reprojections": sum(any(p["fits_final_matrix_within_10px"]
                    and p["opposite_half"] for p in row["correspondences"]) for row in records),
                "wrong_end_indices": dict(Counter(p["index"] for p in wrong)),
                "median_error_on_close_reprojections_m": median([p["assignment_error_m"] for p in close])}

    output.mkdir(exist_ok=False, parents=True)
    highlights = [next(f for f in frames if f["frame_id"] == 468)]
    for case in highlights:
        jpg, lines, worker, reference = rows_by_frame[case["frame_id"]]
        name = f"SNGS-027-{case['frame_id'] + 1:06d}"
        annotation_overlay(output / f"{name}-landmarks.jpg", jpg, case, lines)
        render_overlay(output / f"{name}-lines.jpg", jpg, lines, worker, reference)
    report = {"scope": "Cached successful direct model samples with identifiable semantic-line fit and below-3m independent-line median on separately labeled foot anchors.",
              "warning": "The final-matrix pixel threshold is a diagnostic reconstruction, not the archived OpenCV RANSAC mask.",
              "aggregate": aggregate(frames), "phase_2a_retained": aggregate([f for f in frames if f["stage_2a_retained"]]),
              "frames": frames}
    (output / "landmark_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "frames"}, indent=2))
    print(json.dumps(highlights, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "runs/audit-027")
    audit(parser.parse_args().output)
