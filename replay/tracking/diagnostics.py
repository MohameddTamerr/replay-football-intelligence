"""Diagnostic visualizer for RE:PLAY tracking and identity stability.

Generates independent diagnostic video streams:
1. raw_detection_debug.mp4  - Visualizes raw YOLO detection boxes and confidences directly.
2. tracking_debug.mp4       - Multi-box debug overlay (Raw Det, Kalman Pred, Final Box, Track ID, Lost Age).
3. identity_debug.mp4       - Persistent identity continuity, Team label, Jersey status, and unifications.
"""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from replay.data.video_reader import VideoReader
from replay.schemas.perception import DetectionItem, TrackObservation
from replay.tracking.smoothing import BoxSmoothingFilter

logger = logging.getLogger(__name__)


def create_raw_detection_debug_video(
    video_reader: VideoReader,
    detections_by_frame: Dict[int, List[DetectionItem]],
    output_path: Path | str,
    total_frames: int = 750,
) -> Path:
    """Render raw_detection_debug.mp4 showing raw detector outputs before tracking."""
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = float(video_reader.fps or 25.0)
    w = int(video_reader.width or 1920)
    h = int(video_reader.height or 1080)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    for fid, vframe in enumerate(video_reader.iter_frames(start_frame=0, end_frame=total_frames)):
        canvas = cv2.cvtColor(vframe.image, cv2.COLOR_RGB2BGR)
        dets = detections_by_frame.get(fid, [])

        for d in dets:
            b = d.bbox
            x1, y1 = int(round(b.x1)), int(round(b.y1))
            x2, y2 = int(round(b.x2)), int(round(b.y2))
            conf = float(d.confidence)

            # High confidence = Green, Low confidence = Yellow, Ball = Cyan
            if d.class_name == "ball":
                col = (255, 220, 0)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(canvas, (cx, cy), 7, col, 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 3, (0, 0, 255), -1)
                lbl = f"BALL {conf:.2f}"
            else:
                col = (0, 230, 80) if conf >= 0.50 else (0, 215, 255)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                lbl = f"{d.class_name} {conf:.2f} ({d.detection_id})"

            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            cv2.rectangle(canvas, (x1, max(0, y1 - 16)), (x1 + tw + 4, y1), (20, 20, 20), -1)
            cv2.putText(canvas, lbl, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

        # Header banner
        cv2.rectangle(canvas, (15, 15), (560, 50), (20, 20, 20), -1)
        dash_txt = f"RAW DETECTIONS DEBUG | Frame {fid:03d}/{total_frames:03d} | {len(dets)} detections"
        cv2.putText(canvas, dash_txt, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(canvas)

    writer.release()
    return out_path


def create_tracking_debug_video(
    video_reader: VideoReader,
    tracks_by_frame: Dict[int, List[TrackObservation]],
    detections_by_frame: Dict[int, List[DetectionItem]],
    output_path: Path | str,
    player_id_map: Optional[Dict[int, str]] = None,
    total_frames: int = 750,
) -> Path:
    """Render tracking_debug.mp4 distinguishing raw detection, Kalman prediction, confirmed tracks, and PRED status."""
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = float(video_reader.fps or 25.0)
    w = int(video_reader.width or 1920)
    h = int(video_reader.height or 1080)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    # Index detections by (frame_id, detection_id)
    det_map: Dict[Tuple[int, str], DetectionItem] = {}
    for fid, dlist in detections_by_frame.items():
        for d in dlist:
            det_map[(fid, d.detection_id)] = d

    # Palette for tracks
    palette = [
        (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
        (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
        (210, 245, 60), (0, 128, 128), (220, 190, 255), (170, 110, 40),
    ]

    for fid, vframe in enumerate(video_reader.iter_frames(start_frame=0, end_frame=total_frames)):
        canvas = cv2.cvtColor(vframe.image, cv2.COLOR_RGB2BGR)
        tracks = tracks_by_frame.get(fid, [])

        for t in tracks:
            tid = t.track_id
            col = palette[tid % len(palette)]
            pid = (player_id_map.get(tid, f"P{tid:03d}") if player_id_map else f"P{tid:03d}")
            is_pred = bool(t.is_predicted)

            # 1. If confirmed detection exists, draw the underlying raw detection box in dashed yellow
            if t.detection_id and (fid, t.detection_id) in det_map:
                raw_d = det_map[(fid, t.detection_id)].bbox
                rx1, ry1 = int(round(raw_d.x1)), int(round(raw_d.y1))
                rx2, ry2 = int(round(raw_d.x2)), int(round(raw_d.y2))
                cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 220, 255), 1, cv2.LINE_4)

            # 2. Draw final tracker box
            b = t.bbox
            x1, y1 = int(round(b.x1)), int(round(b.y1))
            x2, y2 = int(round(b.x2)), int(round(b.y2))

            if t.class_name == "ball":
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(canvas, (cx, cy), 8, (255, 200, 0), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 3, (0, 0, 255), -1)
                lbl = f"BALL T{tid:03d}"
            else:
                if is_pred:
                    # Predicted box: dashed / thinner border in warning color (Orange/Red)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 140, 255), 1, cv2.LINE_4)
                    lbl = f"T{tid:03d} ({pid}) [PRED] age={t.metadata.get('time_since_update', 1)}"
                    col_txt = (0, 140, 255)
                else:
                    # Confirmed box: solid 2px border
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                    lbl = f"T{tid:03d} ({pid}) [CONF] {t.confidence:.2f}"
                    col_txt = col

                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
                cv2.rectangle(canvas, (x1, max(0, y1 - 16)), (x1 + tw + 4, y1), (20, 20, 20), -1)
                cv2.putText(canvas, lbl, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col_txt, 1, cv2.LINE_AA)

        # Header banner
        cv2.rectangle(canvas, (15, 15), (660, 50), (20, 20, 20), -1)
        pred_cnt = sum(1 for t in tracks if t.is_predicted)
        dash_txt = f"TRACKING DEBUG | Frame {fid:03d}/{total_frames:03d} | Tracks: {len(tracks)} ({pred_cnt} PRED)"
        cv2.putText(canvas, dash_txt, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(canvas)

    writer.release()
    return out_path


def create_identity_debug_video(
    video_reader: VideoReader,
    tracks_by_frame: Dict[int, List[TrackObservation]],
    player_id_map: Dict[int, str],
    attributes_by_track: Dict[int, Dict[str, Any]],
    output_path: Path | str,
    total_frames: int = 750,
) -> Path:
    """Render identity_debug.mp4 displaying persistent Player IDs, team membership, and jersey numbers."""
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = float(video_reader.fps or 25.0)
    w = int(video_reader.width or 1920)
    h = int(video_reader.height or 1080)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    team_colors = {
        "TEAM_A": (240, 240, 240),
        "TEAM_B": (40, 180, 50),
        "REFEREE": (0, 220, 255),
        "GOALKEEPER": (20, 120, 240),
        "BALL": (255, 100, 20),
        "UNKNOWN": (150, 150, 150),
    }

    for fid, vframe in enumerate(video_reader.iter_frames(start_frame=0, end_frame=total_frames)):
        canvas = cv2.cvtColor(vframe.image, cv2.COLOR_RGB2BGR)
        tracks = tracks_by_frame.get(fid, [])

        for t in tracks:
            tid = t.track_id
            pid = player_id_map.get(tid, f"P{tid:03d}")
            attr = attributes_by_track.get(tid, {})
            tinfo = attr.get("team", {})
            tlabel = tinfo.get("label", "UNKNOWN")
            jinfo = attr.get("jersey", {})
            jnum = jinfo.get("number")
            jstat = jinfo.get("status", "UNKNOWN")

            col = team_colors.get(tlabel, team_colors["UNKNOWN"])
            if t.class_name == "referee":
                col = team_colors["REFEREE"]
            elif t.class_name == "goalkeeper":
                col = team_colors["GOALKEEPER"]
            elif t.class_name == "ball":
                col = team_colors["BALL"]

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
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thickness, cv2.LINE_AA)

            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(canvas, (x1, max(0, y1 - 18)), (x1 + tw + 6, y1), (20, 20, 20), -1)
            cv2.putText(canvas, lbl, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        # Header banner
        cv2.rectangle(canvas, (15, 15), (600, 50), (20, 20, 20), -1)
        dash_txt = f"IDENTITY DEBUG | Frame {fid:03d}/{total_frames:03d} | Persistent Player IDs Active"
        cv2.putText(canvas, dash_txt, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(canvas)

    writer.release()
    return out_path
