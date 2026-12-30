"""Independently verify benchmark coordinate and frame contracts.

Semantic pitch fits consume labels for diagnosis only. They never enter the
candidate calibration, tracking, or game-state pipelines.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASE1 = HERE.parent / "cv-baseline-v1"
sys.path[:0] = [str(ROOT), str(PHASE1)]

from replay.gamestate.coordinate_system import project_image_point_to_pitch
from replay.gamestate.reconstructor import GameStateReconstructor
from scoring import encode, pitch, position

HUMANS = {"player", "goalkeeper", "referee", "other"}
REPLAY_TO_GSR = np.diag([1.0, -1.0, 1.0])


def load(path):
    return json.loads(path.read_bytes())


def project(matrix, points):
    columns = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hp = np.column_stack((columns, np.ones(len(columns)))) @ matrix.T
    valid = np.isfinite(hp).all(axis=1) & (np.abs(hp[:, 2]) > 1e-9)
    result = np.full((len(columns), 2), np.nan)
    result[valid] = hp[valid, :2] / hp[valid, 2, None]
    return result


def synthetic_landmarks():
    """Use a separate non-affine GSR camera and hand-signed landmark fixtures."""
    gsr_to_image = np.array([[11, 2, 850], [-1, 8, 490], [0.003, 0.002, 1.0]])
    landmarks = {
        "center": ((0, 0), (0, 0)),
        "far left corner": ((-52.5, -34), (-52.5, 34)),
        "near right corner": ((52.5, 34), (52.5, -34)),
        "far right corner": ((52.5, -34), (52.5, 34)),
        "near left corner": ((-52.5, 34), (-52.5, -34)),
        "left penalty spot": ((-41.5, 0), (-41.5, 0)),
        "far halfway": ((0, -34), (0, 34)),
        "asymmetric interior": ((32, -14), (32, 14)),
    }
    gsr_to_replay = np.linalg.inv(REPLAY_TO_GSR)
    i2p = gsr_to_replay @ np.linalg.inv(gsr_to_image)
    expected = np.asarray([fixture[0] for fixture in landmarks.values()])
    expected_replay = np.asarray([fixture[1] for fixture in landmarks.values()])
    pixel = project(gsr_to_image, expected)
    predictions = []
    for i, (uv, replay_point) in enumerate(zip(pixel, expected_replay, strict=True)):
        x, y, status = project_image_point_to_pitch(tuple(uv), i2p)
        np.testing.assert_allclose([x, y], replay_point, atol=1e-7)
        # Avoid a boundary-status roundoff issue when exercising the format path.
        converted = position({"pitch_x": x, "pitch_y": y, "projection_status": "VALID_ON_PITCH"})
        assert status.value in {"VALID_ON_PITCH", "VALID_OFF_PITCH"}
        exported = encode(f"fixture_{i + 1:06d}", 93, {}, 1.0, xy=converted)
        predictions.append([exported["bbox_pitch"][f"{axis}_bottom_middle"] for axis in ("x", "y")])
    np.testing.assert_allclose(predictions, expected, atol=1e-7)
    wrong_y = float(np.max(np.linalg.norm(expected_replay - expected, axis=1)))
    wrong_direction = float(np.median(np.linalg.norm(project(np.linalg.inv(i2p), pixel) - expected_replay, axis=1)))
    assert wrong_y == 68 and wrong_direction > 100
    assert position({"pitch_x": None, "pitch_y": None, "projection_status": "NO_CALIBRATION"}) is None
    return {
        "landmarks": list(landmarks),
        "max_adapter_error_m": float(np.max(np.linalg.norm(np.asarray(predictions) - expected, axis=1))),
        "omitting_y_sign_max_error_m": wrong_y,
        "wrong_homography_direction_median_error_m": wrong_direction,
        "world_corners_gsr": expected[1:5].tolist(),
    }


def check_alignment(sequence, pilot_clip, labels, images):
    fps = Fraction(str(labels["info"]["frame_rate"]))
    packet_data = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
         "-show_data_hash", "sha256", "-show_entries", "packet=pts_time,data_hash",
         "-of", "csv=p=0", str(pilot_clip / "source.avi")],
        text=True,
    )
    rows = list(csv.reader(packet_data.splitlines()))
    assert len(rows) == len(images) == labels["info"]["seq_length"]
    for frame_id, (image, packet) in enumerate(zip(images, rows, strict=True)):
        assert int(Path(image["file_name"]).stem) == frame_id + 1
        assert image["image_id"].endswith(f"{frame_id + 1:06d}")
        pts, digest = packet
        assert Fraction(pts) == frame_id / fps
        jpg = sequence / labels["info"]["im_dir"] / image["file_name"]
        assert digest.casefold() == "sha256:" + hashlib.sha256(jpg.read_bytes()).hexdigest()
    for relative in ("detections/detections.jsonl", "tracking/tracks.jsonl", "gamestate/game_state.jsonl"):
        with (pilot_clip / "outputs/sample_match" / relative).open(encoding="utf-8") as lines:
            timeline = [(row["frame_id"], row["timestamp_ms"]) for row in map(json.loads, lines)]
        assert timeline == [(i, round(1000 * i / fps)) for i in range(len(images))]
    return {"packets_and_source_image_ids": len(images), "pipeline_timelines_checked": 3}


def pitch_lines():
    """SoccerNet z=0 semantic lines in the annotation's own metric convention."""
    lines = {
        "Side line top": ((-52.5, -34), (52.5, -34)),
        "Side line bottom": ((-52.5, 34), (52.5, 34)),
        "Side line left": ((-52.5, -34), (-52.5, 34)),
        "Side line right": ((52.5, -34), (52.5, 34)),
        "Middle line": ((0, -34), (0, 34)),
    }
    for side, sign in (("left", -1), ("right", 1)):
        goal = sign * 52.5
        for size, depth, half_width in (("Big", 16.5, 20.16), ("Small", 5.5, 9.16)):
            edge = sign * (52.5 - depth)
            lines[f"{size} rect. {side} main"] = ((edge, -half_width), (edge, half_width))
            lines[f"{size} rect. {side} top"] = ((goal, -half_width), (edge, -half_width))
            lines[f"{size} rect. {side} bottom"] = ((goal, half_width), (edge, half_width))
    return lines


def labelled_line_fit(annotation, width, height):
    # Fit independently from semantic field lines. Every constraint enforces a
    # human-annotated pixel point on its named world line. No player box is used.
    pitch_normalizer = np.diag([1 / 52.5, 1 / 34, 1.0])
    image_normalizer = np.array([[2 / width, 0, -1], [0, 2 / height, -1], [0, 0, 1.0]])
    semantic_lines = pitch_lines()
    constraints = []
    used = []
    for name, pixels in annotation.items():
        if name not in semantic_lines or len(pixels) < 2:
            continue
        endpoints = project(pitch_normalizer, semantic_lines[name])
        homogeneous_line = np.cross([*endpoints[0], 1], [*endpoints[1], 1])
        homogeneous_line /= np.linalg.norm(homogeneous_line[:2])
        normalized_pixels = project(image_normalizer, [[p["x"] * width, p["y"] * height] for p in pixels])
        for uv in normalized_pixels:
            constraints.append(np.outer(homogeneous_line, [*uv, 1]).reshape(-1) / np.sqrt(len(pixels)))
        used.append(name)
    if len(constraints) < 9:
        return None, used
    _, singular, vt = np.linalg.svd(constraints, full_matrices=False)
    if singular[-2] < 1e-3 or singular[-1] / singular[-2] > 0.3:
        return None, used
    h = np.linalg.inv(pitch_normalizer) @ vt[-1].reshape(3, 3) @ image_normalizer
    return h, used


def centres(annotations):
    pixels, targets = [], []
    for row in annotations:
        if row["supercategory"] != "object" or row["attributes"]["role"] not in HUMANS:
            continue
        raw, box = row.get("bbox_pitch_raw"), row.get("bbox_image")
        if raw is None or box is None:
            continue
        point = [raw["x_bottom_middle"], raw["y_bottom_middle"]]
        if not np.isfinite(point).all():
            continue
        pixels.append((box["x"] + box["w"] / 2.0, box["y"] + box["h"]))
        targets.append(point)
    return np.asarray(pixels).reshape(-1, 2), np.asarray(targets).reshape(-1, 2)


def error_summary(values):
    data = np.asarray(values)
    data = data[np.isfinite(data)]
    return {"scored": len(data), "median_m": float(np.median(data)) if len(data) else None,
            "p90_m": float(np.percentile(data, 90)) if len(data) else None}


def distance_to_lines(annotation, i2p, width, height):
    residuals = {}
    lines = pitch_lines()
    for name, pixels in annotation.items():
        if name not in lines:
            continue
        a, b = np.asarray(lines[name])
        uv = [[p["x"] * width, p["y"] * height] for p in pixels]
        estimates = project(i2p, uv)
        normal = np.array([b[1] - a[1], a[0] - b[0]])
        residuals[name] = error_summary(np.abs((estimates - a) @ normal) / np.linalg.norm(normal))
    return residuals


def render_overlay(path, jpg, annotation, baseline, reference):
    frame = cv2.imread(str(jpg))
    if frame is None:
        raise ValueError(f"Cannot load {jpg}")
    height, width = frame.shape[:2]
    panels = []
    for name, matrix in (("BASELINE CALIBRATION", baseline), ("FIT TO LABELLED LINES", reference)):
        drawn = frame.copy()
        p2i = np.linalg.inv(matrix)
        for line_name, world in pitch_lines().items():
            points = project(p2i, world)
            if not np.isfinite(points).all() or np.abs(points).max() > 100000:
                continue
            color = (110, 205, 255)
            if line_name == "Side line left":
                color = (255, 130, 65)
            elif line_name == "Side line right":
                color = (55, 90, 255)
            cv2.line(drawn, tuple(np.rint(points[0]).astype(int)), tuple(np.rint(points[1]).astype(int)),
                     color, 4, cv2.LINE_AA)
        for line_name, points in annotation.items():
            if line_name not in pitch_lines():
                continue
            pts = np.rint([[p["x"] * width, p["y"] * height] for p in points]).astype(np.int32)
            cv2.polylines(drawn, [pts], False, (65, 230, 65), 3, cv2.LINE_AA)
        drawn = cv2.resize(drawn, (800, 450), interpolation=cv2.INTER_AREA)
        cv2.rectangle(drawn, (0, 0), (800, 54), (14, 19, 20), -1)
        cv2.putText(drawn, name, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(drawn, "Green: labelled paint  |  Blue: projected left goal line  |  Red: projected right goal line",
                    (14, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (238, 238, 238), 1, cv2.LINE_AA)
        panels.append(drawn)
    assert cv2.imwrite(str(path), np.vstack(panels))


def examine(sequence, pilot_clip, output, totals):
    labels = load(sequence / "Labels-GameState.json")
    images = sorted(labels["images"], key=lambda row: int(Path(row["file_name"]).stem))
    info = labels["info"]
    alignment = check_alignment(sequence, pilot_clip, labels, images)
    calibration_path = pilot_clip / "outputs/validation/stage_02/calibration.json"
    matrix_map = GameStateReconstructor().load_calibration_index(calibration_path, len(images), info["frame_rate"])
    raw_rows = {row["frame_id"]: row for row in load(calibration_path)}
    annotations = defaultdict(list)
    for row in labels["annotations"]:
        annotations[row["image_id"]].append(row)
    modes = defaultdict(lambda: {"counts": Counter(), "errors": []})
    direct_roundtrip = []
    cases = {}
    wanted_one_based = {"SNGS-080": {312, 313}}
    for i, image in enumerate(images):
        if not all(image[key] for key in ("has_labeled_person", "has_labeled_pitch", "has_labeled_camera")):
            continue
        batch = annotations[image["image_id"]]
        uv, ref = centres(batch)
        if not len(uv):
            continue
        data = matrix_map[i]
        mode = data["mode"].value
        if data["homography_i2p"] is None:
            modes[mode]["counts"]["reference_anchors"] += len(uv)
            continue
        gsr_i2p = REPLAY_TO_GSR @ data["homography_i2p"]
        projected = project(gsr_i2p, uv)
        error = np.linalg.norm(projected - ref, axis=1)
        valid = np.isfinite(error)
        opposite_candidates = np.abs(ref[:, 0]) >= 20
        opposite = opposite_candidates & (np.abs(projected[:, 0]) >= 20) & (projected[:, 0] * ref[:, 0] < 0)
        oracle_flipped_x = np.linalg.norm(projected * [-1, 1] - ref, axis=1)
        selected_oracle = oracle_flipped_x if np.nanmedian(oracle_flipped_x) < np.nanmedian(error) else error
        fields = {
            "reference_anchors": len(ref),
            "valid_anchors": int(valid.sum()),
            "end_zone_references": int((opposite_candidates & valid).sum()),
            "opposite_half": int(opposite.sum()),
        }
        for summary in (modes[mode], totals[mode]):
            summary["counts"].update(fields)
            summary["errors"].extend(error[valid])
            summary["oracle_x_errors"].extend(selected_oracle[valid]) if "oracle_x_errors" in summary else None
        if mode == "DIRECT":
            pair = raw_rows[i]
            h_i2p = np.asarray(pair["homography_image_to_pitch"])
            h_p2i = np.asarray(pair["homography_pitch_to_image"])
            direct_roundtrip.extend(np.linalg.norm(project(h_p2i, project(h_i2p, uv)) - uv, axis=1))
        if (i + 1) in wanted_one_based.get(sequence.name, set()):
            lines = next(row["lines"] for row in batch if row["supercategory"] == "pitch")
            width, height = image["width"], image["height"]
            semantic_i2p, names = labelled_line_fit(lines, width, height)
            if semantic_i2p is None:
                raise ValueError(f"Insufficient independent labelled line constraints for {sequence.name} frame {i + 1}")
            independent_test = np.linalg.norm(project(semantic_i2p, uv) - ref, axis=1)
            overlay = output / f"{sequence.name}-{i + 1:06d}-labelled-lines.jpg"
            render_overlay(overlay, sequence / info["im_dir"] / image["file_name"], lines, gsr_i2p, semantic_i2p)
            cases[i + 1] = {
                "source_frame_index": i, "image_id": image["image_id"], "mode": mode,
                "baseline_player_anchor_error": error_summary(error),
                "independent_line_fit_player_anchor_error": error_summary(independent_test),
                "baseline_distance_to_named_paint": distance_to_lines(lines, gsr_i2p, width, height),
                "independent_distance_to_named_paint": distance_to_lines(lines, semantic_i2p, width, height),
                "labelled_lines_used": names, "overlay": overlay.name,
            }
    return {
        "alignment": alignment,
        "direct_matrix_max_inverse_roundtrip_error_px": float(np.max(direct_roundtrip)) if direct_roundtrip else None,
        "modes": {name: {**item["counts"], **error_summary(item["errors"])} for name, item in modes.items()},
        "line_overlay_cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "runs/adapter-audit-001")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run = PHASE1 / "runs"
    config = load(PHASE1 / "config.json")
    totals = defaultdict(lambda: {"counts": Counter(), "errors": [], "oracle_x_errors": []})
    report = {
        "scope": "Frozen GSR pilot only; all label-assisted checks are diagnostic",
        "synthetic": synthetic_landmarks(),
        "clips": {clip: examine(run / "dataset/valid" / clip, run / "pilot-001" / clip, args.output, totals)
                  for clip in config["pilot"]},
        "axes": {"replay_to_gsr": REPLAY_TO_GSR.tolist(), "pitch_length_m": 105, "pitch_width_m": 68},
    }
    report["pooled_camera_mode"] = {
        name: {**item["counts"], **error_summary(item["errors"]),
               "diagnostic_per_frame_x_flip_oracle": error_summary(item["oracle_x_errors"])}
        for name, item in totals.items()
    }
    path = args.output / "adapter_audit.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
