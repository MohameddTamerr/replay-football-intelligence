"""Phase 3D 1.2 evidence audit and non-destructive reconciliation experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.scenario.reconciliation import (
    bbox_iou, classify_movement_evidence, duplicate_link_is_safe,
    reconcile_confirmed_duplicate,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project(homography: list[list[float]], point: list[float]) -> np.ndarray:
    matrix = np.asarray(homography, dtype=float)
    value = matrix @ np.array([point[0], point[1], 1.0])
    return value[:2] / value[2]


def crop(frame: np.ndarray, box: dict[str, float] | None) -> np.ndarray | None:
    if frame is None or not box:
        return None
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(box["x1"])), max(0, int(box["y1"]))
    x2, y2 = min(width, int(math.ceil(box["x2"]))), min(height, int(math.ceil(box["y2"])))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def appearance_similarity(image_a: np.ndarray | None, image_b: np.ndarray | None) -> float | None:
    if image_a is None or image_b is None or image_a.size == 0 or image_b.size == 0:
        return None
    def histogram(image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # Torso-weighted central crop reduces grass/background influence.
        h, w = hsv.shape[:2]
        roi = hsv[int(.15*h):max(int(.65*h), int(.15*h)+1), int(.18*w):max(int(.82*w), int(.18*w)+1)]
        hist = cv2.calcHist([roi], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist
    correlation = float(cv2.compareHist(histogram(image_a), histogram(image_b), cv2.HISTCMP_CORREL))
    return max(0.0, min(1.0, (correlation + 1.0) / 2.0))


def read_video_frames(video_path: Path, frame_ids: set[int]) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    frames = {}
    for frame_id in sorted(frame_ids):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, frame = capture.read()
        if ok:
            frames[frame_id] = frame
    capture.release()
    return frames


def entity_map(frame: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {sample["entity_id"]: sample for sample in frame["entities"]}


def duplicate_analysis(scenario: dict[str, Any], candidates: list[dict[str, Any]], video_path: Path) -> list[dict[str, Any]]:
    representative_frames = {int(item["example"]["frame_id"]) for item in candidates}
    video_frames = read_video_frames(video_path, representative_frames)
    catalog = {item["entity_id"]: item for item in scenario["entities"]}
    results = []
    for candidate in candidates:
        entity_a, entity_b = candidate["entity_ids"]
        overlap = []
        for frame in scenario["frames"]:
            samples = entity_map(frame)
            if entity_a in samples and entity_b in samples:
                a, b = samples[entity_a], samples[entity_b]
                overlap.append((frame["frame_id"], a, b))
        ious = [bbox_iou(a.get("image_bbox"), b.get("image_bbox")) for _, a, b in overlap]
        distances = [math.hypot(a["x_m"]-b["x_m"], a["y_m"]-b["y_m"]) for _, a, b in overlap]
        representative_id = int(candidate["example"]["frame_id"])
        representative = next(((a, b) for fid, a, b in overlap if fid == representative_id), None)
        similarities = []
        if representative and representative_id in video_frames:
            score = appearance_similarity(crop(video_frames[representative_id], representative[0].get("image_bbox")), crop(video_frames[representative_id], representative[1].get("image_bbox")))
            if score is not None:
                similarities.append(score)
        same_pixels = sum(iou >= .95 and distance <= .10 for iou, distance in zip(ious, distances)) / len(overlap) if overlap else 0.0
        evidence = {
            "entity_ids": [entity_a, entity_b], "source_track_ids": [catalog[entity_a]["source_track_id"], catalog[entity_b]["source_track_id"]],
            "team_ids": [catalog[entity_a]["team_id"], catalog[entity_b]["team_id"]],
            "team_conflict": catalog[entity_a]["team_id"] != catalog[entity_b]["team_id"],
            "overlap_frames": len(overlap),
            "first_overlap_frame": overlap[0][0] if overlap else None, "last_overlap_frame": overlap[-1][0] if overlap else None,
            "median_bbox_iou": round(float(np.median(ious)), 4) if ious else 0.0,
            "max_bbox_iou": round(max(ious), 4) if ious else 0.0,
            "median_pitch_distance_m": round(float(np.median(distances)), 4) if distances else None,
            "max_pitch_distance_m": round(max(distances), 4) if distances else None,
            "appearance_similarity": round(float(np.mean(similarities)), 4) if similarities else None,
            "appearance_method": "HSV torso histogram on representative source frame; not biometric identity",
            "same_source_pixels_ratio": round(same_pixels, 4),
            "detection_provenance": "unavailable_in_scenario_export",
            "association_history": "unavailable_in_scenario_export",
            "representative_frame": representative_id,
        }
        safe = duplicate_link_is_safe({**evidence, "appearance_similarity": evidence["appearance_similarity"] or 0.0})
        if safe:
            evidence.update({"decision":"A_same_physical_player_duplicate_records", "confidence":"high",
                             "rationale":"sustained near-identical image boxes, pitch coordinates, and source pixels"})
        elif len(overlap) >= 100 and evidence["median_bbox_iou"] <= .05 and evidence["median_pitch_distance_m"] >= 1.5:
            evidence.update({"decision":"B_different_physical_players", "confidence":"high",
                             "rationale":"long simultaneous coexistence with separate image boxes and spatial trajectories"})
        else:
            evidence.update({"decision":"C_evidence_insufficient", "confidence":"medium",
                             "rationale":"proximity/overlap is transient or appearance/provenance evidence is insufficient"})
        results.append(evidence)
    return results


def movement_analysis(scenario: dict[str, Any], video_path: Path, threshold_mps: float = 12.0) -> list[dict[str, Any]]:
    by_track: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for frame in scenario["frames"]:
        for sample in frame["entities"]:
            if sample["observation_state"] == "observed":
                by_track[sample["entity_id"]].append((frame, sample))
    raw_events = []
    for entity_id, points in by_track.items():
        previous_speed = None
        for (frame_a, a), (frame_b, b) in zip(points, points[1:]):
            delta_ms = frame_b["source_timestamp_ms"] - frame_a["source_timestamp_ms"]
            if delta_ms <= 0:
                continue
            distance = math.hypot(b["x_m"]-a["x_m"], b["y_m"]-a["y_m"])
            speed = distance / (delta_ms / 1000)
            acceleration = None if previous_speed is None else (speed - previous_speed) / (delta_ms / 1000)
            previous_speed = speed
            if speed <= threshold_mps:
                continue
            image_displacement = None
            normalized_image_displacement = None
            if a.get("image_anchor_point") and b.get("image_anchor_point"):
                image_displacement = math.hypot(b["image_anchor_point"][0]-a["image_anchor_point"][0], b["image_anchor_point"][1]-a["image_anchor_point"][1])
                heights = [sample["image_bbox"]["y2"]-sample["image_bbox"]["y1"] for sample in (a,b) if sample.get("image_bbox")]
                normalized_image_displacement = image_displacement / max(float(np.mean(heights)), 1.0) if heights else None
            image_component = calibration_component = None
            if frame_a.get("homography_image_to_pitch") and frame_b.get("homography_image_to_pitch") and a.get("image_anchor_point") and b.get("image_anchor_point"):
                pa = project(frame_a["homography_image_to_pitch"], a["image_anchor_point"])
                p_same_h = project(frame_a["homography_image_to_pitch"], b["image_anchor_point"])
                pb = project(frame_b["homography_image_to_pitch"], b["image_anchor_point"])
                image_component = float(np.linalg.norm(p_same_h-pa))
                calibration_component = float(np.linalg.norm(pb-p_same_h))
            raw_events.append({
                "entity_id":entity_id,"from_frame":frame_a["frame_id"],"to_frame":frame_b["frame_id"],"gap_ms":delta_ms,
                "distance_m":round(distance,4),"implied_speed_mps":round(speed,3),
                "acceleration_mps2":round(acceleration,3) if acceleration is not None else None,
                "image_anchor_displacement_px":round(image_displacement,3) if image_displacement is not None else None,
                "normalized_image_displacement_box_heights":round(normalized_image_displacement,3) if normalized_image_displacement is not None else None,
                "image_motion_component_m":round(image_component,4) if image_component is not None else None,
                "homography_change_component_m":round(calibration_component,4) if calibration_component is not None else None,
                "source_detection_ids":[None,None], "source_detection_provenance":"unavailable_in_scenario_export",
            })
    frame_ids = {item["from_frame"] for item in raw_events} | {item["to_frame"] for item in raw_events}
    video_frames = read_video_frames(video_path, frame_ids)
    frame_lookup = {frame["frame_id"]: frame for frame in scenario["frames"]}
    for event in raw_events:
        a = entity_map(frame_lookup[event["from_frame"]])[event["entity_id"]]
        b = entity_map(frame_lookup[event["to_frame"]])[event["entity_id"]]
        similarity = appearance_similarity(crop(video_frames.get(event["from_frame"]), a.get("image_bbox")), crop(video_frames.get(event["to_frame"]), b.get("image_bbox")))
        event["appearance_similarity"] = round(similarity, 4) if similarity is not None else None
        label, confidence = classify_movement_evidence(event)
        event["classification"] = label
        event["classification_confidence"] = confidence
        event["classification_note"] = "heuristic evidence classification; no independent trajectory ground truth"
    return sorted(raw_events, key=lambda item: item["implied_speed_mps"], reverse=True)


def trajectory_metrics(scenario: dict[str, Any], threshold_mps: float = 12.0) -> dict[str, Any]:
    present = sum(len(frame["entities"]) for frame in scenario["frames"])
    slots = len(scenario["frames"]) * len(scenario["entities"])
    anomalies = 0
    for entity in scenario["entities"]:
        samples = []
        for frame in scenario["frames"]:
            sample = next((value for value in frame["entities"] if value["entity_id"] == entity["entity_id"] and value["observation_state"] == "observed"), None)
            if sample:
                samples.append((frame["source_timestamp_ms"], sample))
        for (ta, a), (tb, b) in zip(samples, samples[1:]):
            if tb > ta and math.hypot(b["x_m"]-a["x_m"], b["y_m"]-a["y_m"]) / ((tb-ta)/1000) > threshold_mps:
                anomalies += 1
    return {"entities":len(scenario["entities"]),"samples":present,"slot_coverage_percent":round(100*present/slots,3),"movement_anomalies_over_12mps":anomalies}


def draw_duplicate_sheet(video_path: Path, analyses: list[dict[str, Any]], scenario: dict[str, Any], output: Path) -> None:
    frames = read_video_frames(video_path, {item["representative_frame"] for item in analyses})
    frame_lookup = {frame["frame_id"]: frame for frame in scenario["frames"]}
    tiles = []
    for item in analyses:
        fid = item["representative_frame"]
        image = frames.get(fid)
        if image is None:
            continue
        samples = entity_map(frame_lookup[fid])
        a, b = (samples.get(key) for key in item["entity_ids"])
        if not a or not b:
            continue
        boxes = [a["image_bbox"], b["image_bbox"]]
        x1=max(0,int(min(box["x1"] for box in boxes)-100)); y1=max(0,int(min(box["y1"] for box in boxes)-100))
        x2=min(image.shape[1],int(max(box["x2"] for box in boxes)+100)); y2=min(image.shape[0],int(max(box["y2"] for box in boxes)+100))
        tile=image[y1:y2,x1:x2].copy()
        for sample,color in zip((a,b),((255,190,30),(70,70,255))):
            box=sample["image_bbox"]; p1=(int(box["x1"]-x1),int(box["y1"]-y1)); p2=(int(box["x2"]-x1),int(box["y2"]-y1))
            cv2.rectangle(tile,p1,p2,color,3); cv2.putText(tile,sample["entity_id"],(p1[0],max(20,p1[1]-7)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2,cv2.LINE_AA)
        tile=cv2.resize(tile,(480,260));
        footer=np.zeros((75,480,3),dtype=np.uint8)
        decision = "SAME / DUPLICATE" if item["decision"].startswith("A_") else ("DIFFERENT PLAYERS" if item["decision"].startswith("B_") else "INSUFFICIENT")
        cv2.putText(footer,f"frame {fid} | {decision}",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(190,255,75),1,cv2.LINE_AA)
        cv2.putText(footer,f"IoU med {item['median_bbox_iou']:.2f} | pitch {item['median_pitch_distance_m']:.2f}m | overlap {item['overlap_frames']}f",(10,52),cv2.FONT_HERSHEY_SIMPLEX,.45,(220,230,225),1,cv2.LINE_AA)
        tiles.append(np.vstack([tile,footer]))
    if tiles:
        rows=[np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]
        if len(rows[-1]) != len(rows[0]): rows[-1]=np.hstack([rows[-1],np.zeros_like(tiles[0])])
        output.parent.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(output),np.vstack(rows))


def draw_before_after(original: dict[str, Any], corrected: dict[str, Any], output: Path) -> None:
    canvas=np.full((760,1500,3),(7,17,13),dtype=np.uint8)
    panels=[(original,"ORIGINAL TRACKER RECORDS"),(corrected,"EXPERIMENTAL PROPOSAL")]
    colors=[(255,170,40),(60,80,255),(190,255,60)]
    for panel_index,(scenario,title) in enumerate(panels):
        ox=40+panel_index*750; oy=70; width=680; height=440
        cv2.rectangle(canvas,(ox,oy),(ox+width,oy+height),(80,135,105),2)
        cv2.putText(canvas,title,(ox,40),cv2.FONT_HERSHEY_SIMPLEX,.75,(190,255,60),2,cv2.LINE_AA)
        targets={"track:31","track:32"} if panel_index==0 else {"proposal:physical:31-32"}
        for color_index,entity_id in enumerate(targets):
            previous=None
            for frame in scenario["frames"]:
                sample=next((item for item in frame["entities"] if item["entity_id"]==entity_id),None)
                if not sample: previous=None; continue
                point=(int(ox+(sample["x_m"]+52.5)/105*width),int(oy+(34-sample["y_m"])/68*height))
                if previous: cv2.line(canvas,previous,point,colors[color_index],2)
                previous=point
            cv2.putText(canvas,entity_id,(ox+15,oy+height+35+color_index*25),cv2.FONT_HERSHEY_SIMPLEX,.5,colors[color_index],1,cv2.LINE_AA)
    cv2.putText(canvas,"Proposal retains original tracker IDs in provenance; no production artifact is overwritten.",(40,710),cv2.FONT_HERSHEY_SIMPLEX,.55,(210,225,218),1,cv2.LINE_AA)
    output.parent.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(output),canvas)


def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--scenario",default="viewer/tactical-3d/public/data/sample_match_10s.json")
    parser.add_argument("--diagnostics",default="outputs/validation/video_to_3d/diagnostics.json")
    parser.add_argument("--video",default="data/test/sample_match.mp4")
    parser.add_argument("--output-dir",default="outputs/validation/phase3d12")
    args=parser.parse_args()
    scenario_path,diagnostics_path,video_path=Path(args.scenario),Path(args.diagnostics),Path(args.video)
    output=Path(args.output_dir); output.mkdir(parents=True,exist_ok=True)
    scenario=json.loads(scenario_path.read_text(encoding="utf-8")); diagnostics=json.loads(diagnostics_path.read_text(encoding="utf-8"))
    duplicates=duplicate_analysis(scenario,diagnostics["identity"]["duplicate_identity_candidates"],video_path)
    movements=movement_analysis(scenario,video_path)
    confirmed=[item for item in duplicates if item["decision"].startswith("A_")]
    corrected=scenario
    applied=[]
    for item in confirmed:
        if item["entity_ids"]==["track:31","track:32"] and duplicate_link_is_safe(item):
            corrected=reconcile_confirmed_duplicate(corrected,*item["entity_ids"],proposed_id="proposal:physical:31-32",confidence=.97,
                provenance="phase3d12 sustained duplicate record: bbox/pitch/source-pixel agreement")
            applied.append({"input_entity_ids":item["entity_ids"],"output_entity_id":"proposal:physical:31-32","action":"merged_in_experimental_copy"})
    original_metrics=trajectory_metrics(scenario); corrected_metrics=trajectory_metrics(corrected)
    comparison={"scope":"experimental_non_destructive_no_ground_truth_accuracy_claim","input_sha256":sha256(scenario_path),
        "confirmed_duplicate_pairs":len(confirmed),"corrections_applied":applied,"original":original_metrics,"corrected":corrected_metrics,
        "delta":{"entities":corrected_metrics["entities"]-original_metrics["entities"],"samples":corrected_metrics["samples"]-original_metrics["samples"],
                 "slot_coverage_percentage_points":round(corrected_metrics["slot_coverage_percent"]-original_metrics["slot_coverage_percent"],3),
                 "movement_anomalies":corrected_metrics["movement_anomalies_over_12mps"]-original_metrics["movement_anomalies_over_12mps"]},
        "identity_accuracy_improvement_claimed":False,"potential_regressions":["team conflict for merged proposal is preserved as UNKNOWN","physical identity is only a proposal despite strong duplicate-record evidence"]}
    classification_counts=Counter(item["classification"] for item in movements)
    audit={"schema_version":"replay.phase3d12.audit.v1","inputs":{"scenario":str(scenario_path),"scenario_sha256":sha256(scenario_path),"video":str(video_path),"video_sha256":sha256(video_path)},
        "duplicate_pairs":duplicates,"movement_anomalies":movements,"movement_classification_counts":dict(classification_counts),
        "confirmed_duplicate_pairs":len(confirmed),"tracking_related_count":sum(classification_counts[key] for key in ("identity switch","detection localization error","temporal association error","missing-observation artifact")),
        "calibration_related_count":classification_counts["calibration/projection instability"],
        "unknown_count":classification_counts["unknown"],
        "claims_boundary":"classifications are evidence-based diagnostics without independent player identity or metric-position ground truth"}
    (output/"identity_analysis.json").write_text(json.dumps({"duplicate_pairs":duplicates,"confirmed_count":len(confirmed)},indent=2),encoding="utf-8")
    (output/"movement_errors.json").write_text(json.dumps({"classification_counts":dict(classification_counts),"events":movements},indent=2),encoding="utf-8")
    (output/"original_scenario.json").write_text(json.dumps(scenario,separators=(",",":")),encoding="utf-8")
    (output/"experimental_corrected_scenario.json").write_text(json.dumps(corrected,separators=(",",":")),encoding="utf-8")
    (output/"comparison.json").write_text(json.dumps(comparison,indent=2),encoding="utf-8")
    (output/"audit_summary.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    draw_duplicate_sheet(video_path,duplicates,scenario,output/"visuals"/"duplicate_pair_evidence.png")
    draw_before_after(scenario,corrected,output/"visuals"/"before_after_track31_32.png")
    print(json.dumps({"output_dir":str(output.resolve()),"duplicate_decisions":Counter(item["decision"] for item in duplicates),
        "movement_classifications":classification_counts,"comparison":comparison},indent=2,default=dict))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
