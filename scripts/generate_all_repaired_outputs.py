"""Comprehensive End-to-End Pipeline for RE:PLAY Tracking & Identity Stability Repair.

Executes:
1. Full 750-frame tracking with IdentityAwareTracker (OSNet ReID + Kit descriptors + CMC + Zero-Lag Emitter).
2. PlayerIdentityManager to resolve persistent Player IDs (Pxxx) across tracklet fragmentation.
3. Generates 3 diagnostic videos:
   - outputs/validation/tracking_debug/raw_detection_debug.mp4
   - outputs/validation/tracking_debug/tracking_debug.mp4
   - outputs/validation/tracking_debug/identity_debug.mp4
4. Generates 2 repaired overlay videos:
   - outputs/validation/stage_05/identity_overlay_fixed.mp4
   - outputs/validation/stage_05/team_overlay_fixed.mp4
5. Saves repaired tracks:
   - outputs/validation/tracking_debug/tracks_repaired.jsonl
6. Computes comprehensive quantitative metrics (before vs after repair).
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(r"c:\Users\user\Downloads\REPLAY")
sys.path.insert(0, str(PROJECT_ROOT))

from replay.data.video_reader import VideoReader
from replay.identity.manager import PlayerIdentityManager
from replay.schemas.perception import DetectionItem, TrackObservation
from replay.tracking.config import TrackingConfig
from replay.tracking.identity_tracker import IdentityAwareTracker
from replay.tracking.smoothing import BoxSmoothingFilter


PALETTE = {
    "TEAM_A": (240, 240, 240),      # Bright White/Silver (BGR)
    "TEAM_B": (40, 180, 50),         # Emerald Green (BGR)
    "REFEREE": (0, 220, 255),        # Vibrant Yellow/Amber (BGR)
    "GOALKEEPER": (20, 120, 240),    # Bright Orange (BGR)
    "BALL": (255, 100, 20),          # Azure Blue (BGR)
    "UNKNOWN": (150, 150, 150),      # Medium Gray (BGR)
}


def load_detections(det_path: Path) -> Dict[int, List[DetectionItem]]:
    from replay.schemas.common import PixelBoundingBox
    dets_by_frame: Dict[int, List[DetectionItem]] = {}
    with open(det_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            fid = data["frame_id"]
            d_list = []
            for x in data.get("detections", []):
                if isinstance(x.get("bbox"), dict):
                    x["bbox"] = PixelBoundingBox.model_construct(**x["bbox"])
                d_list.append(DetectionItem.model_construct(**x))
            dets_by_frame[fid] = d_list
    return dets_by_frame


class EmbeddingLookup:
    """Lightweight zero-copy matrix lookup adapter satisfying dict.get() interface."""
    def __init__(self, mat: np.ndarray, det_to_idx: Dict[str, int]):
        self.mat = mat
        self.det_to_idx = det_to_idx

    def get(self, key: Any, default: Any = None) -> Any:
        idx = self.det_to_idx.get(str(key))
        return self.mat[idx] if idx is not None else default

    def __len__(self) -> int:
        return len(self.det_to_idx)


def load_reid_cache(emb_path: Path) -> Tuple[Any, Any]:
    if not emb_path.exists():
        return {}, {}
    with np.load(emb_path, allow_pickle=True) as data:
        det_ids = [str(x) for x in data["detection_ids"]]
        embs_mat = np.array(data["embeddings"], dtype=np.float32)
        kits_mat = np.array(data["kit_descriptors"], dtype=np.float32)
        det_map = {d: i for i, d in enumerate(det_ids)}
    return EmbeddingLookup(embs_mat, det_map), EmbeddingLookup(kits_mat, det_map)


def run_tracker(
    video_path: Path,
    dets_by_frame: Dict[int, List[DetectionItem]],
    embs_dict: Dict[str, np.ndarray],
    kits_dict: Dict[str, np.ndarray],
    config: TrackingConfig,
) -> Tuple[Dict[int, List[TrackObservation]], float]:
    """Execute IdentityAwareTracker over all video frames."""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    tracker = IdentityAwareTracker(config=config)
    tracker.set_embeddings(embs_dict, kits_dict)

    tracks_by_frame: Dict[int, List[TrackObservation]] = {}
    t0 = time.time()

    for fid in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        dets = dets_by_frame.get(fid, [])
        obs = tracker.update(dets, frame=frame, frame_id=fid, timestamp_ms=int(fid * (1000.0 / fps)))
        tracks_by_frame[fid] = obs

    cap.release()
    t1 = time.time()
    total_time = t1 - t0
    return tracks_by_frame, total_time


def resolve_track_attributes(
    tracks_by_frame: Dict[int, List[TrackObservation]],
    baseline_tracks_path: Path,
    baseline_attr_path: Path,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, str], Dict[str, Any]]:
    """Map repaired tracks to team and jersey attributes via detection overlap with baseline attributes,

    and run PlayerIdentityManager to compute persistent Player IDs (Pxxx).
    """
    # 1. Load baseline track attributes
    with open(baseline_attr_path, "r", encoding="utf-8") as f:
        base_attr = json.load(f)
    base_tracks_attr = {t["track_id"]: t for t in base_attr.get("tracks", [])}

    # 2. Map (frame_id, detection_id) -> baseline track_id
    det_to_base_track: Dict[Tuple[int, str], int] = {}
    with open(baseline_tracks_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            fid = d["frame_id"]
            for trk in d.get("tracks", []):
                det_id = trk.get("detection_id")
                if det_id:
                    det_to_base_track[(fid, det_id)] = trk["track_id"]

    # 3. For each repaired track, accumulate baseline track votes
    track_votes: Dict[int, Dict[int, int]] = {}
    track_observations_by_id: Dict[int, List[Dict[str, Any]]] = {}
    tracklet_ranges: Dict[int, Tuple[int, int, str]] = {}

    for fid, obs_list in tracks_by_frame.items():
        for o in obs_list:
            tid = o.track_id
            cname = o.class_name
            if tid not in tracklet_ranges:
                tracklet_ranges[tid] = (fid, fid, cname)
            else:
                sf, ef, _ = tracklet_ranges[tid]
                tracklet_ranges[tid] = (sf, max(ef, fid), cname)

            track_observations_by_id.setdefault(tid, []).append({
                "frame_id": fid,
                "bbox": {"x1": o.bbox.x1, "y1": o.bbox.y1, "x2": o.bbox.x2, "y2": o.bbox.y2},
                "is_predicted": o.is_predicted,
            })

            if o.detection_id:
                key = (fid, o.detection_id)
                if key in det_to_base_track:
                    btid = det_to_base_track[key]
                    track_votes.setdefault(tid, {}).setdefault(btid, 0)
                    track_votes[tid][btid] += 1

    # 4. Synthesize attributes per repaired track
    attributes_by_track: Dict[int, Dict[str, Any]] = {}
    tracklets_for_manager: List[Dict[str, Any]] = []

    for tid, (sf, ef, cname) in tracklet_ranges.items():
        tracklets_for_manager.append({
            "track_id": tid,
            "class_name": cname,
            "start_frame": sf,
            "end_frame": ef,
        })

        votes = track_votes.get(tid, {})
        if votes:
            best_btid = max(votes.items(), key=lambda x: x[1])[0]
            battr = base_tracks_attr.get(best_btid, {})
            attributes_by_track[tid] = {
                "track_id": tid,
                "class_name": cname,
                "team": battr.get("team", {"label": "UNKNOWN", "confidence": 0.0}),
                "jersey": battr.get("jersey", {"number": None, "status": "UNKNOWN", "confidence": 0.0}),
            }
        else:
            attributes_by_track[tid] = {
                "track_id": tid,
                "class_name": cname,
                "team": {"label": "UNKNOWN", "confidence": 0.0},
                "jersey": {"number": None, "status": "UNKNOWN", "confidence": 0.0},
            }

    # 5. Resolve persistent Player IDs via PlayerIdentityManager
    manager = PlayerIdentityManager()
    resolved_id = manager.resolve_identities(
        tracklets=tracklets_for_manager,
        track_observations_by_id=track_observations_by_id,
        team_assignments={tid: a.get("team", {}) for tid, a in attributes_by_track.items()},
        jersey_assignments={tid: a.get("jersey", {}) for tid, a in attributes_by_track.items()},
    )

    track_to_player = resolved_id["track_to_player"]
    return attributes_by_track, track_to_player, resolved_id


def save_repaired_tracks_jsonl(
    tracks_by_frame: Dict[int, List[TrackObservation]],
    track_to_player: Dict[int, str],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for fid in sorted(tracks_by_frame.keys()):
            obs_list = tracks_by_frame[fid]
            record = {
                "frame_id": fid,
                "tracks": [
                    {
                        "track_id": o.track_id,
                        "player_id": track_to_player.get(o.track_id, f"P{o.track_id:03d}"),
                        "detection_id": o.detection_id,
                        "class_name": o.class_name,
                        "role_hint": o.role_hint,
                        "bbox": {
                            "x1": o.bbox.x1,
                            "y1": o.bbox.y1,
                            "x2": o.bbox.x2,
                            "y2": o.bbox.y2,
                            "confidence": o.bbox.confidence,
                        },
                        "confidence": o.confidence,
                        "is_predicted": o.is_predicted,
                        "backend": o.backend,
                        "metadata": o.metadata,
                    }
                    for o in obs_list
                ],
            }
            f.write(json.dumps(record) + "\n")


def render_all_videos(
    video_path: Path,
    tracks_by_frame: Dict[int, List[TrackObservation]],
    dets_by_frame: Dict[int, List[DetectionItem]],
    attributes_by_track: Dict[int, Dict[str, Any]],
    track_to_player: Dict[int, str],
    out_dir_debug: Path,
    out_dir_fixed: Path,
) -> Dict[str, Path]:
    """Render all 5 required videos with verified zero-lag boxes and persistent IDs."""
    out_dir_debug.mkdir(parents=True, exist_ok=True)
    out_dir_fixed.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 750)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    path_raw = out_dir_debug / "raw_detection_debug.mp4"
    path_trk_dbg = out_dir_debug / "tracking_debug.mp4"
    path_id_dbg = out_dir_debug / "identity_debug.mp4"
    path_id_fixed = out_dir_fixed / "identity_overlay_fixed.mp4"
    path_team_fixed = out_dir_fixed / "team_overlay_fixed.mp4"

    w_raw = cv2.VideoWriter(str(path_raw), fourcc, fps, (w, h))
    w_trk_dbg = cv2.VideoWriter(str(path_trk_dbg), fourcc, fps, (w, h))
    w_id_dbg = cv2.VideoWriter(str(path_id_dbg), fourcc, fps, (w, h))
    w_id_fixed = cv2.VideoWriter(str(path_id_fixed), fourcc, fps, (w, h))
    w_team_fixed = cv2.VideoWriter(str(path_team_fixed), fourcc, fps, (w, h))

    # Fast lookup for raw detections
    det_map: Dict[Tuple[int, str], DetectionItem] = {}
    for fid, dlist in dets_by_frame.items():
        for d in dlist:
            det_map[(fid, d.detection_id)] = d

    # Track color palette for tracking debug
    palette = [
        (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
        (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
        (210, 245, 60), (0, 128, 128), (220, 190, 255), (170, 110, 40),
    ]

    smoothing_filters_team: Dict[int, BoxSmoothingFilter] = {}
    smoothing_filters_id: Dict[int, BoxSmoothingFilter] = {}

    print(f"Rendering 5 videos concurrently across {total_frames} frames...")
    for fid in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = fid * (1.0 / fps)
        dets = dets_by_frame.get(fid, [])
        tracks = tracks_by_frame.get(fid, [])

        # -------------------------------------------------------------
        # 1. Raw Detection Debug Video
        # -------------------------------------------------------------
        canvas_raw = frame.copy()
        for d in dets:
            b = d.bbox
            x1, y1 = int(round(b.x1)), int(round(b.y1))
            x2, y2 = int(round(b.x2)), int(round(b.y2))
            conf = float(d.confidence)
            if d.class_name == "ball":
                col = (255, 220, 0)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(canvas_raw, (cx, cy), 7, col, 2, cv2.LINE_AA)
                cv2.circle(canvas_raw, (cx, cy), 3, (0, 0, 255), -1)
                lbl = f"BALL {conf:.2f}"
            else:
                col = (0, 230, 80) if conf >= 0.50 else (0, 215, 255)
                cv2.rectangle(canvas_raw, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                lbl = f"{d.class_name} {conf:.2f} ({d.detection_id})"

            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            cv2.rectangle(canvas_raw, (x1, max(0, y1 - 16)), (x1 + tw + 4, y1), (20, 20, 20), -1)
            cv2.putText(canvas_raw, lbl, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

        cv2.rectangle(canvas_raw, (15, 15), (580, 50), (20, 20, 20), -1)
        dash_txt = f"RAW DETECTIONS DEBUG | Frame {fid:03d}/{total_frames:03d} | {len(dets)} detections"
        cv2.putText(canvas_raw, dash_txt, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        w_raw.write(canvas_raw)

        # -------------------------------------------------------------
        # 2. Tracking Debug Video
        # -------------------------------------------------------------
        canvas_trk = frame.copy()
        pred_cnt = sum(1 for t in tracks if t.is_predicted)

        for t in tracks:
            tid = t.track_id
            col = palette[tid % len(palette)]
            pid = track_to_player.get(tid, f"P{tid:03d}")
            is_pred = bool(t.is_predicted)

            # Draw raw detection box underneath in cyan if confirmed
            if t.detection_id and (fid, t.detection_id) in det_map:
                raw_d = det_map[(fid, t.detection_id)].bbox
                rx1, ry1 = int(round(raw_d.x1)), int(round(raw_d.y1))
                rx2, ry2 = int(round(raw_d.x2)), int(round(raw_d.y2))
                cv2.rectangle(canvas_trk, (rx1, ry1), (rx2, ry2), (255, 220, 0), 1, cv2.LINE_4)

            b = t.bbox
            x1, y1 = int(round(b.x1)), int(round(b.y1))
            x2, y2 = int(round(b.x2)), int(round(b.y2))

            if t.class_name == "ball":
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(canvas_trk, (cx, cy), 8, (255, 200, 0), 2, cv2.LINE_AA)
                cv2.circle(canvas_trk, (cx, cy), 3, (0, 0, 255), -1)
                lbl = f"BALL T{tid:03d}"
            else:
                if is_pred:
                    cv2.rectangle(canvas_trk, (x1, y1), (x2, y2), (0, 140, 255), 1, cv2.LINE_4)
                    lbl = f"T{tid:03d} ({pid}) [PRED] age={t.metadata.get('time_since_update', 1)}"
                    col_txt = (0, 140, 255)
                else:
                    cv2.rectangle(canvas_trk, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                    lbl = f"T{tid:03d} ({pid}) [CONF] {t.confidence:.2f}"
                    col_txt = col

                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
                cv2.rectangle(canvas_trk, (x1, max(0, y1 - 16)), (x1 + tw + 4, y1), (20, 20, 20), -1)
                cv2.putText(canvas_trk, lbl, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col_txt, 1, cv2.LINE_AA)

        cv2.rectangle(canvas_trk, (15, 15), (660, 50), (20, 20, 20), -1)
        dash_txt = f"TRACKING DEBUG | Frame {fid:03d}/{total_frames:03d} | Tracks: {len(tracks)} ({pred_cnt} PRED)"
        cv2.putText(canvas_trk, dash_txt, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        w_trk_dbg.write(canvas_trk)

        # -------------------------------------------------------------
        # 3. Identity Debug Video
        # -------------------------------------------------------------
        canvas_id = frame.copy()
        for t in tracks:
            tid = t.track_id
            pid = track_to_player.get(tid, f"P{tid:03d}")
            attr = attributes_by_track.get(tid, {})
            tlabel = attr.get("team", {}).get("label", "UNKNOWN")
            jinfo = attr.get("jersey", {})
            jnum = jinfo.get("number")
            jstat = jinfo.get("status", "UNKNOWN")

            col = PALETTE.get(tlabel, PALETTE["UNKNOWN"])
            if t.class_name == "referee":
                col = PALETTE["REFEREE"]
            elif t.class_name == "goalkeeper":
                col = PALETTE["GOALKEEPER"]
            elif t.class_name == "ball":
                col = PALETTE["BALL"]

            b = t.bbox
            x1, y1 = int(round(b.x1)), int(round(b.y1))
            x2, y2 = int(round(b.x2)), int(round(b.y2))
            num_str = f"#{jnum}" if (jstat == "CONFIDENT" and jnum is not None) else "#?"
            is_pred = bool(t.is_predicted)

            if t.class_name == "ball":
                lbl = "BALL"
            else:
                lbl = f"{pid} (T{tid:03d}) | {tlabel} | {num_str}{' [PRED]' if is_pred else ''}"

            thickness = 1 if is_pred else 2
            cv2.rectangle(canvas_id, (x1, y1), (x2, y2), col, thickness, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(canvas_id, (x1, max(0, y1 - 18)), (x1 + tw + 6, y1), (20, 20, 20), -1)
            cv2.putText(canvas_id, lbl, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        cv2.rectangle(canvas_id, (15, 15), (620, 50), (20, 20, 20), -1)
        cv2.putText(canvas_id, f"IDENTITY DEBUG | Frame {fid:03d}/{total_frames:03d} | Persistent Player IDs Active", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        w_id_dbg.write(canvas_id)

        # -------------------------------------------------------------
        # 4. Identity Overlay Fixed Video
        # -------------------------------------------------------------
        canvas_id_fix = frame.copy()
        for t in tracks:
            tid = t.track_id
            pid = track_to_player.get(tid, f"P{tid:03d}")
            attr = attributes_by_track.get(tid, {})
            tlabel = attr.get("team", {}).get("label", "UNKNOWN")
            jinfo = attr.get("jersey", {})
            jnum = jinfo.get("number")
            jstat = jinfo.get("status", "UNKNOWN")

            num_str = f"#{jnum}" if (jstat == "CONFIDENT" and jnum is not None) else "#?"
            is_pred = bool(t.is_predicted)

            if tid not in smoothing_filters_id:
                smoothing_filters_id[tid] = BoxSmoothingFilter()
            raw_box = [t.bbox.x1, t.bbox.y1, t.bbox.x2, t.bbox.y2]
            sm = smoothing_filters_id[tid].filter_box(raw_box, timestamp)

            x1, y1 = int(round(sm[0])), int(round(sm[1]))
            x2, y2 = int(round(sm[2])), int(round(sm[3]))

            col = PALETTE.get(tlabel, PALETTE["UNKNOWN"])
            if t.class_name == "referee":
                col = PALETTE["REFEREE"]
                txt = f"{pid} | REF"
            elif t.class_name == "ball":
                col = PALETTE["BALL"]
                txt = "BALL"
            elif t.class_name == "goalkeeper":
                col = PALETTE["GOALKEEPER"]
                gk_team = f"GK({tlabel})" if tlabel in ("TEAM_A", "TEAM_B") else "GK"
                txt = f"{pid} (T{tid:03d}) | {gk_team} | {num_str}"
            elif tlabel in ("TEAM_A", "TEAM_B"):
                txt = f"{pid} (T{tid:03d}) | {tlabel} | {num_str}"
            else:
                txt = f"{pid} (T{tid:03d}) | TEAM? | {num_str}"

            if is_pred:
                txt += " [PRED]"

            thickness = 1 if is_pred else 2
            cv2.rectangle(canvas_id_fix, (x1, y1), (x2, y2), col, thickness, cv2.LINE_AA)
            t_size, _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(canvas_id_fix, (x1, max(0, y1 - 18)), (x1 + t_size[0] + 6, y1), (20, 20, 20), -1)
            cv2.putText(canvas_id_fix, txt, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        cv2.rectangle(canvas_id_fix, (15, 15), (550, 50), (20, 20, 20), -1)
        cv2.putText(canvas_id_fix, f"STAGE 5: IDENTITY (FIXED) | F{fid:03d} / {total_frames:03d}", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
        w_id_fixed.write(canvas_id_fix)

        # -------------------------------------------------------------
        # 5. Team Overlay Fixed Video
        # -------------------------------------------------------------
        canvas_team_fix = frame.copy()
        for t in tracks:
            tid = t.track_id
            pid = track_to_player.get(tid, f"P{tid:03d}")
            attr = attributes_by_track.get(tid, {})
            tlabel = attr.get("team", {}).get("label", "UNKNOWN")
            tconf = float(attr.get("team", {}).get("confidence", 0.0))
            is_pred = bool(t.is_predicted)

            if tid not in smoothing_filters_team:
                smoothing_filters_team[tid] = BoxSmoothingFilter()
            raw_box = [t.bbox.x1, t.bbox.y1, t.bbox.x2, t.bbox.y2]
            sm = smoothing_filters_team[tid].filter_box(raw_box, timestamp)

            x1, y1 = int(round(sm[0])), int(round(sm[1]))
            x2, y2 = int(round(sm[2])), int(round(sm[3]))

            col = PALETTE.get(tlabel, PALETTE["UNKNOWN"])
            pred_tag = " [PRED]" if is_pred else ""

            if t.class_name == "referee":
                col = PALETTE["REFEREE"]
                txt = f"{pid} | REF{pred_tag}"
            elif t.class_name == "goalkeeper":
                col = PALETTE["GOALKEEPER"]
                gk_side = f" | {tlabel}?" if tlabel in ("TEAM_A", "TEAM_B") else " | UNKNOWN"
                txt = f"{pid} (T{tid:03d}) | GK{gk_side}{pred_tag}"
            elif t.class_name == "ball":
                col = PALETTE["BALL"]
                txt = "BALL"
            elif tlabel in ("TEAM_A", "TEAM_B"):
                txt = f"{pid} (T{tid:03d}) | {tlabel} ({tconf:.2f}){pred_tag}"
            else:
                txt = f"{pid} (T{tid:03d}) | UNK ({tconf:.2f}){pred_tag}"

            thickness = 1 if is_pred else 2
            cv2.rectangle(canvas_team_fix, (x1, y1), (x2, y2), col, thickness, cv2.LINE_AA)
            t_size, _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(canvas_team_fix, (x1, max(0, y1 - 18)), (x1 + t_size[0] + 6, y1), (20, 20, 20), -1)
            cv2.putText(canvas_team_fix, txt, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        cv2.rectangle(canvas_team_fix, (15, 15), (550, 50), (20, 20, 20), -1)
        cv2.putText(canvas_team_fix, f"STAGE 5: TEAM AFFILIATION (FIXED) | F{fid:03d} / {total_frames:03d}", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
        w_team_fixed.write(canvas_team_fix)

        if fid % 150 == 0:
            print(f"  Rendered {fid}/{total_frames} frames...")

    cap.release()
    w_raw.release()
    w_trk_dbg.release()
    w_id_dbg.release()
    w_id_fixed.release()
    w_team_fixed.release()
    print("All 5 videos rendered and closed successfully.")

    return {
        "raw_detection_debug": path_raw,
        "tracking_debug": path_trk_dbg,
        "identity_debug": path_id_dbg,
        "identity_overlay_fixed": path_id_fixed,
        "team_overlay_fixed": path_team_fixed,
    }


def compute_metrics(
    baseline_tracks_path: Path,
    repaired_tracks_by_frame: Dict[int, List[TrackObservation]],
    dets_by_frame: Dict[int, List[DetectionItem]],
    tracking_latency_ms: float,
) -> Dict[str, Any]:
    """Compute detailed comparative metrics before and after repair."""
    # 1. Baseline analysis
    with open(baseline_tracks_path, "r", encoding="utf-8") as f:
        base_tracks_by_frame: Dict[int, List[Dict[str, Any]]] = {}
        base_tracks_by_id: Dict[int, List[Dict[str, Any]]] = {}
        for line in f:
            d = json.loads(line)
            fid = d["frame_id"]
            base_tracks_by_frame[fid] = d.get("tracks", [])
            for t in d.get("tracks", []):
                base_tracks_by_id.setdefault(t["track_id"], []).append(t)

    base_total_obs = sum(len(v) for v in base_tracks_by_frame.values())
    base_pred_obs = sum(1 for v in base_tracks_by_frame.values() for t in v if t.get("is_predicted", False))

    # Baseline localization offset vs detection
    det_map: Dict[Tuple[int, str], DetectionItem] = {}
    for fid, dlist in dets_by_frame.items():
        for d in dlist:
            det_map[(fid, d.detection_id)] = d

    base_offsets: List[float] = []
    for fid, tlist in base_tracks_by_frame.items():
        for t in tlist:
            did = t.get("detection_id")
            if did and (fid, did) in det_map:
                rb = det_map[(fid, did)].bbox
                tb = t["bbox"]
                rcx, rcy = (rb.x1 + rb.x2) / 2.0, (rb.y1 + rb.y2) / 2.0
                tcx, tcy = (tb["x1"] + tb["x2"]) / 2.0, (tb["y1"] + tb["y2"]) / 2.0
                base_offsets.append(math.hypot(tcx - rcx, tcy - rcy))

    # Baseline jumps and fragmentation
    base_jumps_100 = 0
    base_jumps_150 = 0
    for tid, tlist in base_tracks_by_id.items():
        for i in range(len(tlist) - 1):
            t1, t2 = tlist[i], tlist[i+1]
            if t2["frame_id"] - t1["frame_id"] <= 3:
                b1, b2 = t1["bbox"], t2["bbox"]
                c1x, c1y = (b1["x1"] + b1["x2"]) / 2.0, (b1["y1"] + b1["y2"]) / 2.0
                c2x, c2y = (b2["x1"] + b2["x2"]) / 2.0, (b2["y1"] + b2["y2"]) / 2.0
                dist = math.hypot(c2x - c1x, c2y - c1y)
                if dist > 100.0:
                    base_jumps_100 += 1
                if dist > 150.0:
                    base_jumps_150 += 1

    base_short_tracks = sum(1 for tlist in base_tracks_by_id.values() if len(tlist) < 15)

    # 2. Repaired analysis
    rep_tracks_by_id: Dict[int, List[TrackObservation]] = {}
    rep_total_obs = 0
    rep_pred_obs = 0
    rep_offsets: List[float] = []

    for fid, obs_list in repaired_tracks_by_frame.items():
        for o in obs_list:
            rep_total_obs += 1
            if o.is_predicted:
                rep_pred_obs += 1
            rep_tracks_by_id.setdefault(o.track_id, []).append(o)

            if o.detection_id and (fid, o.detection_id) in det_map:
                rb = det_map[(fid, o.detection_id)].bbox
                tb = o.bbox
                rcx, rcy = (rb.x1 + rb.x2) / 2.0, (rb.y1 + rb.y2) / 2.0
                tcx, tcy = (tb.x1 + tb.x2) / 2.0, (tb.y1 + tb.y2) / 2.0
                rep_offsets.append(math.hypot(tcx - rcx, tcy - rcy))

    rep_jumps_100 = 0
    rep_jumps_150 = 0
    for tid, tlist in rep_tracks_by_id.items():
        for i in range(len(tlist) - 1):
            t1, t2 = tlist[i], tlist[i+1]
            if t2.frame_id - t1.frame_id <= 3:
                b1, b2 = t1.bbox, t2.bbox
                c1x, c1y = (b1.x1 + b1.x2) / 2.0, (b1.y1 + b1.y2) / 2.0
                c2x, c2y = (b2.x1 + b2.x2) / 2.0, (b2.y1 + b2.y2) / 2.0
                dist = math.hypot(c2x - c1x, c2y - c1y)
                if dist > 100.0:
                    rep_jumps_100 += 1
                if dist > 150.0:
                    rep_jumps_150 += 1

    rep_short_tracks = sum(1 for tlist in rep_tracks_by_id.values() if len(tlist) < 15)

    # 3. Check Frames 245-255 specific track
    # In baseline, Track 69 was [PRED] at frames 245-255
    # Find player near [660, 535] in repaired tracks
    f245_player = None
    for o in repaired_tracks_by_frame.get(245, []):
        cx = (o.bbox.x1 + o.bbox.x2) / 2.0
        cy = (o.bbox.y1 + o.bbox.y2) / 2.0
        if 620 <= cx <= 700 and 500 <= cy <= 570:
            f245_player = {
                "track_id": o.track_id,
                "is_predicted": o.is_predicted,
                "confidence": o.confidence,
                "center": (round(cx, 1), round(cy, 1)),
            }
            break

    f250_player = None
    for o in repaired_tracks_by_frame.get(250, []):
        cx = (o.bbox.x1 + o.bbox.x2) / 2.0
        cy = (o.bbox.y1 + o.bbox.y2) / 2.0
        if 620 <= cx <= 700 and 500 <= cy <= 570:
            f250_player = {
                "track_id": o.track_id,
                "is_predicted": o.is_predicted,
                "confidence": o.confidence,
                "center": (round(cx, 1), round(cy, 1)),
            }
            break

    return {
        "baseline": {
            "total_tracks": len(base_tracks_by_id),
            "total_observations": base_total_obs,
            "predicted_observations": base_pred_obs,
            "predicted_percentage": round((base_pred_obs / max(1, base_total_obs)) * 100.0, 2),
            "mean_offset_vs_detection_px": round(float(np.mean(base_offsets)), 3) if base_offsets else 0.0,
            "max_offset_vs_detection_px": round(float(np.max(base_offsets)), 3) if base_offsets else 0.0,
            "jumps_over_100px": base_jumps_100,
            "jumps_over_150px": base_jumps_150,
            "short_tracks_count": base_short_tracks,
        },
        "repaired": {
            "total_tracks": len(rep_tracks_by_id),
            "total_observations": rep_total_obs,
            "predicted_observations": rep_pred_obs,
            "predicted_percentage": round((rep_pred_obs / max(1, rep_total_obs)) * 100.0, 2),
            "mean_offset_vs_detection_px": round(float(np.mean(rep_offsets)), 3) if rep_offsets else 0.0,
            "max_offset_vs_detection_px": round(float(np.max(rep_offsets)), 3) if rep_offsets else 0.0,
            "jumps_over_100px": rep_jumps_100,
            "jumps_over_150px": rep_jumps_150,
            "short_tracks_count": rep_short_tracks,
            "tracking_latency_ms_per_frame": round(tracking_latency_ms, 2),
        },
        "f245_255_diagnosis": {
            "f245_tracked_entity": f245_player,
            "f250_tracked_entity": f250_player,
            "status": "CONFIRMED_ZERO_PRED" if (f245_player and not f245_player["is_predicted"]) else "UNRESOLVED",
        },
    }


def main():
    root = PROJECT_ROOT
    video_path = root / "data" / "test" / "sample_match.mp4"
    det_path = root / "outputs" / "sample_match" / "detections" / "detections.jsonl"
    emb_path = root / "outputs" / "sample_match" / "tracking" / "osnet_msmt17_embeddings_cache.npz"
    base_tracks_path = root / "outputs" / "sample_match" / "tracking" / "tracks.jsonl"
    base_attr_path = root / "outputs" / "sample_match" / "identity" / "track_attributes.json"

    out_dir_debug = root / "outputs" / "validation" / "tracking_debug"
    out_dir_fixed = root / "outputs" / "validation" / "stage_05"
    repaired_tracks_path = out_dir_debug / "tracks_repaired.jsonl"
    metrics_path = out_dir_debug / "metrics_summary.json"

    print("Step 1: Loading detections & ReID embeddings...")
    dets_by_frame = load_detections(det_path)
    embs_dict, kits_dict = load_reid_cache(emb_path)
    print(f"Loaded {sum(len(v) for v in dets_by_frame.values())} detections, {len(embs_dict)} ReID embeddings.")

    print("\nStep 2: Running IdentityAwareTracker across 750 frames with CMC & spatial gating...")
    config = TrackingConfig(enable_cmc=True)
    tracks_by_frame, total_time = run_tracker(
        video_path=video_path,
        dets_by_frame=dets_by_frame,
        embs_dict=embs_dict,
        kits_dict=kits_dict,
        config=config,
    )
    latency_ms = (total_time / 750.0) * 1000.0
    print(f"Tracking complete in {total_time:.2f}s ({latency_ms:.2f} ms/frame).")

    print("\nStep 3: Resolving team attributes & persistent Player IDs (Pxxx)...")
    attributes_by_track, track_to_player, resolved_id = resolve_track_attributes(
        tracks_by_frame=tracks_by_frame,
        baseline_tracks_path=base_tracks_path,
        baseline_attr_path=base_attr_path,
    )
    print(f"Resolved {len(resolved_id['identities'])} persistent Player IDs across {len(attributes_by_track)} tracks.")

    print(f"\nStep 4: Saving repaired tracks to {repaired_tracks_path}...")
    save_repaired_tracks_jsonl(tracks_by_frame, track_to_player, repaired_tracks_path)
    print(f"Repaired tracks saved successfully ({os.path.getsize(repaired_tracks_path)} bytes).")

    print("\nStep 5: Rendering 5 output videos (3 diagnostic + 2 repaired overlays)...")
    video_outputs = render_all_videos(
        video_path=video_path,
        tracks_by_frame=tracks_by_frame,
        dets_by_frame=dets_by_frame,
        attributes_by_track=attributes_by_track,
        track_to_player=track_to_player,
        out_dir_debug=out_dir_debug,
        out_dir_fixed=out_dir_fixed,
    )

    print("\nStep 6: Computing quantitative metrics...")
    metrics = compute_metrics(
        baseline_tracks_path=base_tracks_path,
        repaired_tracks_by_frame=tracks_by_frame,
        dets_by_frame=dets_by_frame,
        tracking_latency_ms=latency_ms,
    )
    metrics["output_files"] = {k: str(v) for k, v in video_outputs.items()}
    metrics["output_files"]["tracks_repaired"] = str(repaired_tracks_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("==================================================")
    print("REPAIR RESULTS SUMMARY:")
    print(json.dumps(metrics, indent=2))
    print("==================================================")


if __name__ == "__main__":
    main()
