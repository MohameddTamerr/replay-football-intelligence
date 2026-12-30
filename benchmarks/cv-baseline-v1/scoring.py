"""Convert RE:PLAY predictions and score labeled SoccerNet validation sequences."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from runner import git, load, save

ROLES = {"player", "goalkeeper", "referee", "other"}
TEAM_ROLES = {"player", "goalkeeper"}
VALID = {"VALID_ON_PITCH", "VALID_OFF_PITCH"}


def stream(path):
    import json
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def timeline(rows, length, fps):
    if [row["frame_id"] for row in rows] != list(range(length)):
        raise ValueError("Prediction timeline is not contiguous and zero indexed")
    if any(abs(row["timestamp_ms"] - 1000 * i / fps) > 1 for i, row in enumerate(rows)):
        raise ValueError("Prediction timestamps disagree with the official fixed-rate source")
    return rows


def image_box(box, replay=False):
    if replay:
        return (box["x1"], box["y1"], box["x2"] - box["x1"], box["y2"] - box["y1"])
    return tuple(box[key] for key in ("x", "y", "w", "h"))


def pitch(point):
    return float(point[0]), -float(point[1])


def pitch_dict(point):
    # The evaluator requires six keys and only uses the midpoint in Gaussian GS-HOTA.
    # RE:PLAY provides the anchor only, hence a degenerate footprint.
    return {f"{axis}_bottom_{side}": value for axis, value in zip(("x", "y"), point)
            for side in ("left", "middle", "right")}


def position(entity):
    x, y = entity["pitch_x"], entity["pitch_y"]
    if entity["projection_status"] in VALID and x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
        return pitch((x, y))
    return None


def team_sides(frames):
    """Resolve anonymous clusters with predicted goalkeeper evidence, without labels."""
    goalkeepers = defaultdict(list)
    for frame in frames:
        for entity in frame["entities"]:
            team = entity.get("team_label")
            if (entity["class_name"] == "goalkeeper" and not entity["is_predicted"]
                    and team in {"TEAM_A", "TEAM_B"} and position(entity) is not None):
                goalkeepers[team, entity["track_id"]].append(entity["pitch_x"])
    evidence = defaultdict(set)
    for (team, _), values in goalkeepers.items():
        x = float(np.median(values))
        if len(values) >= 10 and abs(x) >= 25:
            evidence[team].add("left" if x < 0 else "right")
    if any(len(sides) > 1 for sides in evidence.values()):
        return {}
    mapping = {team: next(iter(sides)) for team, sides in evidence.items()}
    if len(mapping) == 2 and len(set(mapping.values())) != 2:
        return {}
    if len(mapping) == 1:
        team, side = next(iter(mapping.items()))
        mapping["TEAM_B" if team == "TEAM_A" else "TEAM_A"] = "right" if side == "left" else "left"
    return mapping


def attributes(entity, mapping):
    role = entity.get("class_name")
    jersey = entity.get("jersey_number")
    return {
        "role": role if role in ROLES else None,
        "team": mapping.get(entity.get("team_label")) if role in TEAM_ROLES else None,
        "jersey": str(jersey) if jersey is not None and role in TEAM_ROLES
        and entity.get("jersey_status") == "CONFIDENT" else None,
    }


def encode(image_id, track_id, attrs, confidence, bbox=None, xy=None):
    result = {"image_id": image_id, "track_id": track_id, "category_id": 1,
              "supercategory": "object", "attributes": attrs, "confidence": confidence}
    if bbox is not None:
        result["bbox_image"] = dict(zip(("x", "y", "w", "h"), bbox))
    if xy is not None:
        result["bbox_pitch"] = pitch_dict(xy)
    return result


def iou(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(a[:, None, :2] + a[:, None, 2:],
                                           b[None, :, :2] + b[None, :, 2:])
                              - np.maximum(a[:, None, :2], b[None, :, :2])).prod(axis=2)
    union = a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def match(matrix, threshold=0.5):
    valid = matrix >= threshold
    weight = np.where(valid, min(matrix.shape) + 1 + matrix, 0.0)
    rows, cols = linear_sum_assignment(weight, maximize=True)
    return [(int(a), int(b)) for a, b in zip(rows, cols) if valid[a, b]]


def detection_frame(gt, predictions, threshold):
    """Class-wise confidence ranked matching for AP in a single frame."""
    overlaps = iou([row[1] for row in gt], [row[1] for row in predictions])
    used = set()
    scores = []
    for j in sorted(range(len(predictions)), key=lambda k: -predictions[k][2]):
        role, _, score = predictions[j]
        options = [i for i, (label, _) in enumerate(gt) if label == role and i not in used]
        best = max(options, key=lambda i: overlaps[i, j], default=None)
        hit = best is not None and bool(overlaps[best, j] + 1e-12 >= threshold)
        if hit:
            used.add(best)
        scores.append((role, score, hit))
    return scores


def detection_summary(frames):
    classes = sorted({role for gt, _ in frames for role, _ in gt}
                     | {role for _, predictions in frames for role, _, _ in predictions})
    positives = Counter(role for gt, _ in frames for role, _ in gt)
    results = {role: {"gt": positives[role], "ap": []} for role in classes}
    for step in range(10):
        threshold = (50 + step * 5) / 100
        ranked = defaultdict(list)
        for gt, predictions in frames:
            for role, score, hit in detection_frame(gt, predictions, threshold):
                ranked[role].append((score, hit))
        for role in classes:
            labels = [hit for _, hit in sorted(ranked[role], key=lambda row: -row[0])]
            tp = np.cumsum(labels)
            pr = tp / np.arange(1, len(labels) + 1)
            rec = tp / max(positives[role], 1)
            # Interpolated AP at the 101 standard recall levels.
            ap = float(np.mean([max(pr[rec >= r - 1e-12], default=0.0)
                                for r in np.linspace(0, 1, 101)])) if positives[role] else None
            results[role]["ap"].append(ap)
            if step == 0:
                hits = sum(labels)
                results[role].update({"ap50": ap, "predictions": len(labels), "tp50": hits,
                                      "precision50": ratio(hits, len(labels)),
                                      "recall50": ratio(hits, positives[role])})
    for result in results.values():
        result["ap50_95"] = float(np.mean(result.pop("ap"))) if result["gt"] else None
        if "ap" in result:
            del result["ap"]
    total_matches = sum(row["tp50"] for row in results.values())
    predictions = sum(row["predictions"] for row in results.values())
    targets = sum(positives.values())
    return {"map50": average([v["ap50"] for v in results.values()]),
            "map50_95": average([v["ap50_95"] for v in results.values()]),
            "micro_precision50": ratio(total_matches, predictions),
            "micro_recall50": ratio(total_matches, targets),
            "gt": targets, "predictions": predictions, "tp50": total_matches, "classes": results}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def average(values):
    applicable = [v for v in values if v is not None]
    return float(np.mean(applicable)) if applicable else None


def errors(values, denominator):
    return {"scored": len(values), "reference_count": denominator, "coverage": ratio(len(values), denominator),
            "median_m": float(np.median(values)) if values else None,
            "p90_m": float(np.percentile(values, 90)) if values else None}


def reference_point(row, key="bbox_pitch"):
    box = row.get(key)
    if box and box.get("x_bottom_middle") is not None and box.get("y_bottom_middle") is not None:
        xy = (float(box["x_bottom_middle"]), float(box["y_bottom_middle"]))
        if all(map(math.isfinite, xy)):
            return xy
    return None


def overlay(video, frames, directory):
    directory.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    try:
        for rank, item in enumerate(frames, 1):
            index, message, gt, predictions, world_matches = item
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Failed reading diagnostic frame {index}")
            for boxes, color in ((gt, (80, 225, 80)), (predictions, (50, 130, 255))):
                for x, y, w, h in boxes:
                    cv2.rectangle(image, (round(x), round(y)), (round(x + w), round(y + h)), color, 2)
            cv2.rectangle(image, (0, 0), (image.shape[1], 49), (20, 20, 20), -1)
            cv2.putText(image, f"Frame {index + 1}  GT green  RE:PLAY orange   {message}",
                        (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            stem = f"{rank:02d}-frame-{index+1:06d}"
            if not cv2.imwrite(str(directory / f"{stem}.jpg"), image):
                raise OSError("Cannot write diagnostic overlay")
            if world_matches:
                pitch_overlay(directory / f"{stem}-pitch.png", world_matches, index + 1)
    finally:
        cap.release()


def pitch_overlay(path, matches, frame_number):
    canvas = np.full((605, 900, 3), (28, 44, 37), dtype=np.uint8)
    green, orange, white = (80, 225, 80), (50, 130, 255), (218, 229, 221)

    def pixel(point):
        return round(450 + 6.4 * point[0]), round(309 + 6.4 * point[1])

    cv2.rectangle(canvas, pixel((-52.5, -34)), pixel((52.5, 34)), white, 2)
    cv2.line(canvas, pixel((0, -34)), pixel((0, 34)), white, 1)
    cv2.circle(canvas, pixel((0, 0)), round(9.15 * 6.4), white, 1)
    for side in (-1, 1):
        cv2.rectangle(canvas, pixel((side * 52.5, -20.16)), pixel((side * 36.0, 20.16)), white, 1)
    for target, prediction in matches:
        a, b = pixel(target), pixel(prediction)
        cv2.line(canvas, a, b, (120, 142, 138), 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 5, green, -1, cv2.LINE_AA)
        cv2.circle(canvas, b, 5, orange, -1, cv2.LINE_AA)
    worst = max(math.dist(a, b) for a, b in matches)
    cv2.putText(canvas, f"Frame {frame_number}   {len(matches)} matched positions   max error {worst:.1f} m",
                (28, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.65, white, 2)
    cv2.putText(canvas, "SoccerNet camera-derived reference", (28, 575), cv2.FONT_HERSHEY_SIMPLEX, 0.54, green, 1)
    cv2.putText(canvas, "RE:PLAY", (675, 575), cv2.FONT_HERSHEY_SIMPLEX, 0.54, orange, 1)
    if not cv2.imwrite(str(path), canvas):
        raise OSError("Cannot write pitch diagnostic overlay")


def evaluate_clip(sequence, run, prediction_root, score_dir):
    from replay.gamestate.reconstructor import GameStateReconstructor

    labels = load(sequence / "Labels-GameState.json")
    info = labels["info"]
    length, fps = info["seq_length"], info["frame_rate"]
    images = sorted(labels["images"], key=lambda row: int(Path(row["file_name"]).stem))
    if len(images) != length or len({row["image_id"] for row in images}) != length:
        raise ValueError("Non-bijective SoccerNet frame mapping")
    output = run / "outputs"
    match_root = output / "sample_match"
    detectors = timeline(stream(match_root / "detections/detections.jsonl"), length, fps)
    tracks = timeline(stream(match_root / "tracking/tracks.jsonl"), length, fps)
    states = timeline(stream(match_root / "gamestate/game_state.jsonl"), length, fps)
    matrices = GameStateReconstructor().load_calibration_index(
        output / "validation/stage_02/calibration.json", length, fps
    )
    team_map = team_sides(states)
    gt = defaultdict(list)
    for annotation in labels["annotations"]:
        if annotation["supercategory"] == "object":
            gt[annotation["image_id"]].append(annotation)
    counters = Counter()
    attr_counts = {key: Counter() for key in ("role", "team", "jersey")}
    localization, calibration, unconverted_y = [], [], []
    det_frames, gs_rows, track_rows, diagnostics = [], [], [], []
    joint = Counter()
    raw_calibration_modes = defaultdict(list)
    for i, image in enumerate(images):
        image_id = image["image_id"]
        if not image["has_labeled_person"]:
            continue
        if image["ignore_regions_x"] or image["ignore_regions_y"]:
            raise ValueError("Nonempty ignore regions require a supported scoring policy")
        counters["official_trackeval_labeled_frames"] += image["has_labeled_camera"] and image["has_labeled_pitch"]
        targets = [row for row in gt[image_id] if row.get("bbox_image") is not None]
        refs = [row for row in targets if row["attributes"]["role"] in ROLES]
        all_boxes = [(row["attributes"]["role"], image_box(row["bbox_image"])) for row in targets]
        human_boxes = [image_box(row["bbox_image"]) for row in refs]
        det = [(row["class_name"], image_box(row["bbox"], True), row["confidence"])
               for row in detectors[i]["detections"]]
        det_frames.append((all_boxes, det))
        ball_targets = [box for role, box in all_boxes if role == "ball"]
        if ball_targets:
            balls = [row for row in tracks[i]["tracks"] if row["class_name"] == "ball"]
            ball_matches = match(iou(ball_targets, [image_box(row["bbox"], True) for row in balls]))
            counters.update({"frames_with_annotated_ball_box": 1, "ball_box_references": len(ball_targets),
                             "ball_tracker_frames_with_output": bool(balls), "ball_tracker_box_matches": len(ball_matches),
                             "ball_tracker_inferred_matches": sum(balls[j]["is_predicted"] for _, j in ball_matches)})
        entities = states[i]["entities"]
        entity_boxes = [image_box(row["image_bbox"], True) for row in entities]
        human_det_boxes = [box for role, box, _ in det if role != "ball"]
        detector_matches = dict(match(iou(human_boxes, human_det_boxes)))
        matches = dict(match(iou(human_boxes, entity_boxes)))
        counters.update({"person_labeled_frames": 1, "gt_humans": len(refs),
                         "detection_box_matches": len(detector_matches), "gamestate_box_matches": len(matches)})
        for row in tracks[i]["tracks"]:
            role = row["class_name"]
            if role != "ball":
                attrs = {"role": role if role in ROLES else None, "team": None, "jersey": None}
                track_rows.append(encode(image_id, row["track_id"], attrs, row["confidence"],
                                         bbox=image_box(row["bbox"], True)))
        counters["tracker_inferred_rows"] += sum(row["is_predicted"] for row in tracks[i]["tracks"]
                                                  if row["class_name"] != "ball")
        mode = states[i]["calibration_mode"]
        matrix = matrices[i]["homography_i2p"]
        counters[f"frames_calibration_{mode.lower()}"] += 1
        for entity in entities:
            xy = position(entity)
            counters["gamestate_human_rows"] += 1
            counters["gamestate_inferred_rows"] += entity["is_predicted"]
            if xy is not None:
                gs_rows.append(encode(image_id, entity["track_id"], attributes(entity, team_map),
                                      entity.get("tracking_confidence") or 0.0, xy=xy))
            else:
                counters["gamestate_unprojectable_rows"] += 1
        frame_errors = []
        world_matches = []
        for j, reference in enumerate(refs):
            ref_attrs = reference["attributes"]
            pred = entities[matches[j]] if j in matches else None
            attrs = attributes(pred, team_map) if pred is not None else {}
            if pred is not None and ref_attrs["role"] in TEAM_ROLES:
                label = pred.get("team_label")
                if label in {"TEAM_A", "TEAM_B"} and not attrs["team"]:
                    counters["team_cluster_without_resolved_side"] += 1
                elif label not in {"TEAM_A", "TEAM_B"}:
                    counters["team_cluster_unknown"] += 1
                if not attrs["jersey"]:
                    counters[f"jersey_status_{pred.get('jersey_status', 'UNKNOWN').lower()}"] += 1
            category = ("matched" if pred is not None else "no_gamestate_box")
            joint[f"detected_{j in detector_matches}_{category}"] += 1
            for field, count in attr_counts.items():
                truth = ref_attrs[field]
                if truth is None or truth == "nan":
                    continue
                count["labeled"] += 1
                if pred is None:
                    count["unmatched"] += 1
                    continue
                count["matched"] += 1
                if attrs.get(field) is None:
                    count["unknown"] += 1
                else:
                    count["known"] += 1
                    count["correct"] += str(attrs[field]) == str(truth)
            if not (image["has_labeled_camera"] and image["has_labeled_pitch"]):
                continue
            point = reference_point(reference)
            if point is not None:
                counters["localization_references"] += 1
                xy = position(pred) if pred is not None else None
                if xy is not None:
                    error = math.dist(point, xy)
                    localization.append(error)
                    counters["localization_over_5m"] += error > 5
                    frame_errors.append(error)
                    world_matches.append((point, xy))
            raw_point = reference_point(reference, "bbox_pitch_raw")
            if raw_point is not None:
                counters["calibration_references"] += 1
                counters[f"calibration_references_{mode.lower()}"] += 1
                if matrix is not None:
                    x, y, w, h = human_boxes[j]
                    homogeneous = matrix @ [x + w / 2, y + h, 1]
                    if np.isfinite(homogeneous).all() and abs(homogeneous[2]) > 1e-9:
                        expected = pitch(homogeneous[:2] / homogeneous[2])
                        error = math.dist(raw_point, expected)
                        calibration.append(error)
                        counters["calibration_over_5m"] += error > 5
                        if abs(raw_point[0]) >= 20:
                            counters["calibration_scored_end_zone_reference"] += 1
                            counters["calibration_opposite_end"] += (
                                abs(expected[0]) >= 20 and raw_point[0] * expected[0] < 0
                            )
                        unconverted_y.append(math.dist(raw_point, homogeneous[:2] / homogeneous[2]))
                        raw_calibration_modes[mode.lower()].append(error)
        diagnostics.append((i, len(refs) - len(matches), max(frame_errors, default=None),
                            human_boxes, entity_boxes, world_matches))
    clip = sequence.name
    for variant, predictions in (("gs", gs_rows), ("image", track_rows)):
        save(prediction_root / variant / "SoccerNetGS-valid/replay" / f"{clip}.json",
             {"predictions": predictions})
    selected = {}
    for rows, reason in ((sorted(diagnostics, key=lambda row: -row[1]), "Missed boxes"),
                         (sorted((row for row in diagnostics if row[2] is not None), key=lambda row: -row[2]),
                          "Max localization error")):
        for i, misses, error, truth, pred, world in rows[:4]:
            error_label = f"{error:.1f} m" if error is not None else "unavailable"
            selected.setdefault(i, (i, f"{reason}   missed {misses}   max error {error_label}", truth, pred, world))
    overlay(run / "source.avi", list(selected.values()), score_dir / clip / "overlays")
    return {"counts": counters, "attributes": attr_counts, "joint": joint, "team_side_mapping": team_map,
            "calibration_by_mode": raw_calibration_modes, "calibration": calibration,
            "localization": localization, "unconverted_y": unconverted_y, "det_frames": det_frames,
            "failure_examples": [
                {"source_frame_index": index, "diagnostic": reason,
                 "overlay": f"{clip}/overlays/{rank:02d}-frame-{index+1:06d}.jpg",
                 "pitch_overlay": f"{clip}/overlays/{rank:02d}-frame-{index+1:06d}-pitch.png" if world else None}
                for rank, (index, reason, _, _, world) in enumerate(selected.values(), 1)
            ]}


def summarize(clips):
    counters = sum((clip["counts"] for clip in clips), Counter())
    return {
        "counts": counters,
        "person_box_match_overlap": sum((clip["joint"] for clip in clips), Counter()),
        "detection": detection_summary([frame for clip in clips for frame in clip["det_frames"]]),
        "ball_tracking_2d": {
            "annotated_box_recall_iou50": ratio(counters["ball_tracker_box_matches"], counters["ball_box_references"]),
            "output_frame_coverage": ratio(counters["ball_tracker_frames_with_output"], counters["frames_with_annotated_ball_box"]),
            "inferred_matches": counters["ball_tracker_inferred_matches"],
        },
        "calibration": errors([v for clip in clips for v in clip["calibration"]], counters["calibration_references"]),
        "coordinate_audit": {"median_error_m_if_y_sign_conversion_omitted":
                             errors([v for clip in clips for v in clip["unconverted_y"]],
                                    counters["calibration_references"])["median_m"]},
        "calibration_by_mode": {
            mode: errors([v for clip in clips for v in clip["calibration_by_mode"].get(mode, [])],
                         counters[f"calibration_references_{mode}"])
            for mode in ("direct", "interpolated", "held", "unavailable")
        },
        "localization": errors([v for clip in clips for v in clip["localization"]], counters["localization_references"]),
        "attributes": {key: attribute_summary(sum((clip["attributes"][key] for clip in clips), Counter()))
                       for key in ("role", "team", "jersey")},
    }


def attribute_summary(count):
    return {"counts": {key: count[key] for key in ("labeled", "matched", "unmatched", "known", "unknown", "correct")},
            "accuracy_on_known": ratio(count["correct"], count["known"]),
            "accuracy_on_matches": ratio(count["correct"], count["matched"]),
            "end_to_end_accuracy": ratio(count["correct"], count["labeled"]),
            "unknown_rate_on_matches": ratio(count["unknown"], count["matched"])}


def official(checkout, expected_commit, dataset, predictions, scores, sequences, image=False,
             use_attributes=True, use_teams=True, use_jerseys=True):
    if git(checkout, "rev-parse", "HEAD") != expected_commit or git(checkout, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Official TrackEval checkout does not match frozen commit")
    sys.path.insert(0, str(checkout))
    import trackeval
    if not Path(trackeval.__file__).is_relative_to(checkout):
        raise ValueError("Imported TrackEval from an unexpected location")
    config = {
        "GT_FOLDER": str(dataset), "TRACKERS_FOLDER": str(predictions), "OUTPUT_FOLDER": str(scores),
        "SPLIT_TO_EVAL": "valid", "TRACKER_SUB_FOLDER": "", "TRACKERS_TO_EVAL": ["replay"],
        "SEQ_INFO": dict.fromkeys(sequences), "PRINT_CONFIG": False,
        "USE_ROLES": use_attributes and not image, "USE_TEAMS": use_attributes and use_teams and not image,
        "USE_JERSEY_NUMBERS": use_attributes and use_jerseys and not image,
    }
    if image:
        config.update({"EVAL_SPACE": "image", "EVAL_SIMILARITY_METRIC": "iou"})
    evaluator = trackeval.Evaluator({"USE_PARALLEL": False, "PLOT_CURVES": False, "PRINT_CONFIG": False,
                                     "TIME_PROGRESS": False, "OUTPUT_DETAILED": True, "LOG_ON_ERROR": None,
                                     "PRINT_ONLY_COMBINED": True})
    dataset_adapter = trackeval.datasets.SoccerNetGS(config)
    metrics = [trackeval.metrics.HOTA()]
    if image:
        metrics.extend([trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
                        trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})])
    results, _ = evaluator.evaluate([dataset_adapter], metrics)
    result = {}
    for sequence in [*sequences, "COMBINED_SEQ"]:
        classes = results[dataset_adapter.get_name()]["replay"][sequence]
        person = classes["person"]
        row = {key: float(np.mean(person["HOTA"][key])) for key in
               ("HOTA", "DetA", "AssA", "LocA", "DetPr", "DetRe", "AssPr", "AssRe")}
        row["counts"] = {key: int(person["Count"][key]) for key in ("Dets", "GT_Dets", "IDs", "GT_IDs")}
        if image:
            row.update({"IDF1": float(person["Identity"]["IDF1"]), "IDSW": int(person["CLEAR"]["IDSW"])})
        else:
            metric_key = "GS-HOTA" if use_attributes and use_teams and use_jerseys else "diagnostic_HOTA"
            row[metric_key] = row.pop("HOTA")
        result[sequence] = row
    return result
