"""Visual validation renderers for object detection overlays, contact sheets, and ball montages."""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from replay.core.exceptions import ReplayError
from replay.data.video_reader import VideoReader
from replay.schemas.common import PixelBoundingBox
from replay.schemas.perception import DetectionItem

logger = logging.getLogger(__name__)

COLOR_MAP = {
    "player": (0, 230, 255),       # Cyan / Electric Yellow-Cyan
    "goalkeeper": (0, 140, 255),   # Vibrant Orange
    "referee": (0, 255, 255),      # Bright Yellow
    "ball": (255, 0, 255),         # Vivid Magenta / Hot Pink
    "sports_person": (0, 210, 255),
    "other_person": (180, 180, 180),
    "unknown": (160, 160, 160),
}


def draw_detection_overlay(
    image_bgr: np.ndarray,
    detections: List[DetectionItem],
    frame_id: int = 0,
    timestamp_ms: int = 0,
    backend: str = "FootballYOLODetector",
    draw_labels: bool = True,
    draw_banner: bool = True,
) -> np.ndarray:
    """Draw bounding boxes and class/confidence labels onto a broadcast image frame."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]

    person_count = 0
    ball_count = 0

    for det in detections:
        c_name = det.class_name.lower()
        color = COLOR_MAP.get(c_name, (200, 200, 200))
        conf = det.confidence

        # Extract coordinates
        if isinstance(det.bbox, PixelBoundingBox):
            x1, y1, x2, y2 = det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2
        else:
            x1, y1, x2, y2 = det.bbox.x1 * w, det.bbox.y1 * h, det.bbox.x2 * w, det.bbox.y2 * h

        ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

        # Clamp
        ix1 = max(0, min(w - 1, ix1))
        iy1 = max(0, min(h - 1, iy1))
        ix2 = max(0, min(w - 1, ix2))
        iy2 = max(0, min(h - 1, iy2))

        if ix2 <= ix1 or iy2 <= iy1:
            continue

        if c_name == "ball":
            ball_count += 1
            # Special ball marker: crisp rectangle + bullseye crosshair
            cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, 2, cv2.LINE_AA)
            cx, cy = (ix1 + ix2) // 2, (iy1 + iy2) // 2
            r = max(6, int(round(max(ix2 - ix1, iy2 - iy1) * 0.75)))
            cv2.circle(canvas, (cx, cy), r, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), r + 3, color, 1, cv2.LINE_AA)
        else:
            person_count += 1
            # Bounding box with corner accents
            cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, 2, cv2.LINE_AA)
            corner_len = min(12, min((ix2 - ix1) // 3, (iy2 - iy1) // 3))
            if corner_len > 3:
                # Top-left corner
                cv2.line(canvas, (ix1, iy1), (ix1 + corner_len, iy1), (255, 255, 255), 2)
                cv2.line(canvas, (ix1, iy1), (ix1, iy1 + corner_len), (255, 255, 255), 2)
                # Bottom-right corner
                cv2.line(canvas, (ix2, iy2), (ix2 - corner_len, iy2), (255, 255, 255), 2)
                cv2.line(canvas, (ix2, iy2), (ix2, iy2 - corner_len), (255, 255, 255), 2)

        # Label tag
        if draw_labels:
            label_text = f"{c_name} {conf:.2f}"
            font_scale = 0.42 * (w / 1920.0)
            font_scale = max(0.35, min(0.65, font_scale))
            (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

            tag_y1 = max(0, iy1 - th - 6)
            tag_y2 = iy1
            tag_x1 = ix1
            tag_x2 = min(w, ix1 + tw + 6)

            cv2.rectangle(canvas, (tag_x1, tag_y1), (tag_x2, tag_y2), (25, 25, 25), -1)
            cv2.putText(
                canvas,
                label_text,
                (tag_x1 + 3, tag_y2 - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                1,
                cv2.LINE_AA,
            )

    if draw_banner:
        banner_h = max(36, int(round(h * 0.045)))
        cv2.rectangle(canvas, (0, 0), (w, banner_h), (20, 20, 20), -1)
        ball_status = f"DETECTED ({ball_count})" if ball_count > 0 else "NOT DETECTED"
        ball_color = (255, 0, 255) if ball_count > 0 else (120, 120, 120)

        banner_text_1 = f"Frame {frame_id:05d} | {timestamp_ms}ms ({timestamp_ms/1000.0:.2f}s) | Persons: {person_count} | Ball: "
        (tw1, _), _ = cv2.getTextSize(banner_text_1, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)

        cv2.putText(canvas, banner_text_1, (12, banner_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, ball_status, (12 + tw1, banner_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ball_color, 2, cv2.LINE_AA)

        backend_text = f"{backend} [NO TRACK IDS]"
        (tb_w, _), _ = cv2.getTextSize(backend_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        cv2.putText(canvas, backend_text, (w - tb_w - 15, banner_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 255), 1, cv2.LINE_AA)

    return canvas


def create_detection_contact_sheet(
    video_reader: VideoReader,
    detections_by_frame: Dict[int, List[DetectionItem]],
    output_path: Path | str,
    fractions: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 0.95),
    target_width_per_tile: int = 640,
) -> Path:
    """Generate multi-panel contact sheet across video at normalized timestamps."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    tiles: List[np.ndarray] = []
    dur_ms = video_reader.duration_ms

    for frac in fractions:
        t_ms = int(round(frac * dur_ms))
        vf = video_reader.get_frame_by_timestamp(t_ms)
        f_id = vf.frame_id
        dets = detections_by_frame.get(f_id, [])

        img_bgr = cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR)
        overlaid = draw_detection_overlay(img_bgr, dets, frame_id=f_id, timestamp_ms=vf.timestamp_ms)

        # Scale tile
        scale = target_width_per_tile / max(1, overlaid.shape[1])
        th = int(round(overlaid.shape[0] * scale))
        tile = cv2.resize(overlaid, (target_width_per_tile, th), interpolation=cv2.INTER_AREA)

        # Add percentage badge
        pct_label = f"[{int(round(frac * 100))}%] Frame {f_id:04d} ({vf.timestamp_ms}ms)"
        cv2.rectangle(tile, (0, tile.shape[0] - 28), (tile.shape[1], tile.shape[0]), (15, 15, 15), -1)
        cv2.putText(tile, pct_label, (10, tile.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 255), 1, cv2.LINE_AA)

        tiles.append(tile)

    if not tiles:
        raise ReplayError("Failed to extract tiles for detection contact sheet")

    sep = np.zeros((tiles[0].shape[0], 6, 3), dtype=np.uint8)
    sep[:] = (80, 80, 80)

    combined_tiles = []
    for i, t in enumerate(tiles):
        combined_tiles.append(t)
        if i < len(tiles) - 1:
            combined_tiles.append(sep)

    final_sheet = np.hstack(combined_tiles)
    success = cv2.imwrite(str(out), final_sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise ReplayError(f"Failed to write detection contact sheet to {out}")

    return out


def create_ball_detection_montage(
    video_reader: VideoReader,
    detections_by_frame: Dict[int, List[DetectionItem]],
    output_path: Path | str,
    max_samples: int = 12,
    crop_size: int = 180,
) -> Path:
    """Generate visual validation montage highlighting ball detections and zoomed crops."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Collect frames with ball detections
    ball_frames: List[Tuple[int, DetectionItem]] = []
    for f_id in sorted(detections_by_frame.keys()):
        for det in detections_by_frame[f_id]:
            if det.class_name.lower() == "ball":
                ball_frames.append((f_id, det))
                break

    if not ball_frames:
        # Generate explicit NO BALL DETECTIONS image to prevent false validation passes
        canvas = np.zeros((400, 1000, 3), dtype=np.uint8)
        canvas[:] = (20, 20, 30)
        cv2.putText(canvas, "NO BALL DETECTIONS", (250, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, "Detector failed to find any football instances across sampled frames", (160, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imwrite(str(out), canvas)
        return out

    # Sample evenly across the detected ball frames
    n = len(ball_frames)
    indices = np.linspace(0, n - 1, min(max_samples, n), dtype=int)
    selected_samples = [ball_frames[idx] for idx in indices]

    rows: List[np.ndarray] = []
    for f_id, det in selected_samples:
        vf = video_reader.get_frame_by_index(f_id)
        img_bgr = cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR)
        h, w = img_bgr.shape[:2]

        if isinstance(det.bbox, PixelBoundingBox):
            bx1, by1, bx2, by2 = det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2
        else:
            bx1, by1, bx2, by2 = det.bbox.x1 * w, det.bbox.y1 * h, det.bbox.x2 * w, det.bbox.y2 * h

        cx, cy = int(round((bx1 + bx2) / 2.0)), int(round((by1 + by2) / 2.0))

        # Panel A: Scaled overview with ball targeting ring
        overview = img_bgr.copy()
        cv2.circle(overview, (cx, cy), 32, (255, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(overview, (cx, cy), 16, (255, 255, 255), 2, cv2.LINE_AA)
        overview_small = cv2.resize(overview, (480, 270), interpolation=cv2.INTER_AREA)

        # Panel B: High-res zoomed crop around the ball
        half_crop = crop_size // 2
        crop_x1 = max(0, min(w - crop_size, cx - half_crop))
        crop_y1 = max(0, min(h - crop_size, cy - half_crop))
        crop = img_bgr[crop_y1 : crop_y1 + crop_size, crop_x1 : crop_x1 + crop_size].copy()

        # Draw local ball box on crop
        local_x1 = int(round(bx1 - crop_x1))
        local_y1 = int(round(by1 - crop_y1))
        local_x2 = int(round(bx2 - crop_x1))
        local_y2 = int(round(by2 - crop_y1))
        cv2.rectangle(crop, (local_x1, local_y1), (local_x2, local_y2), (255, 0, 255), 2, cv2.LINE_AA)
        crop_zoom = cv2.resize(crop, (270, 270), interpolation=cv2.INTER_NEAREST)

        # Info panel
        info_panel = np.full((270, 250, 3), (25, 25, 25), dtype=np.uint8)
        cv2.putText(info_panel, f"Frame {f_id:05d}", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(info_panel, f"Time: {vf.timestamp_ms}ms", (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(info_panel, f"Conf: {det.confidence:.3f}", (15, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 255), 2, cv2.LINE_AA)
        bw, bh = int(round(bx2 - bx1)), int(round(by2 - by1))
        cv2.putText(info_panel, f"BBox: {bw}x{bh} px", (15, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(info_panel, f"Center: ({cx}, {cy})", (15, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1, cv2.LINE_AA)

        # Stack row: Overview (480) + Zoom (270) + Info (250) = 1000 width
        row = np.hstack([overview_small, crop_zoom, info_panel])
        rows.append(row)

    row_sep = np.zeros((4, rows[0].shape[1], 3), dtype=np.uint8)
    row_sep[:] = (80, 80, 80)

    combined_rows = []
    for i, r in enumerate(rows):
        combined_rows.append(r)
        if i < len(rows) - 1:
            combined_rows.append(row_sep)

    montage = np.vstack(combined_rows)
    cv2.imwrite(str(out), montage, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


def create_ball_low_confidence_montage(
    video_reader: VideoReader,
    debug_balls: List[Dict[str, Any]],
    output_path: Path | str,
    max_samples: int = 8,
    crop_size: int = 160,
) -> Path:
    """Generate montage of borderline ball candidates (0.05 <= conf < 0.15) for missed-ball debugging."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if not debug_balls:
        canvas = np.full((300, 800, 3), (25, 25, 25), dtype=np.uint8)
        cv2.putText(canvas, "NO LOW-CONFIDENCE BALL CANDIDATES FOUND", (80, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out), canvas)
        return out

    n = len(debug_balls)
    indices = np.linspace(0, n - 1, min(max_samples, n), dtype=int)
    samples = [debug_balls[idx] for idx in indices]

    panels = []
    for s in samples:
        f_id = s["frame_id"]
        conf = s["confidence"]
        bx1, by1, bx2, by2 = s["bbox"]
        vf = video_reader.get_frame_by_index(f_id)
        img_bgr = cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR)
        h, w = img_bgr.shape[:2]

        cx, cy = int(round((bx1 + bx2) / 2.0)), int(round((by1 + by2) / 2.0))
        half_crop = crop_size // 2
        crop_x1 = max(0, min(w - crop_size, cx - half_crop))
        crop_y1 = max(0, min(h - crop_size, cy - half_crop))
        crop = img_bgr[crop_y1 : crop_y1 + crop_size, crop_x1 : crop_x1 + crop_size].copy()

        cv2.rectangle(
            crop,
            (int(round(bx1 - crop_x1)), int(round(by1 - crop_y1))),
            (int(round(bx2 - crop_x1)), int(round(by2 - crop_y1))),
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
        crop_resized = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_AREA)

        # Label
        cv2.rectangle(crop_resized, (0, 0), (200, 28), (20, 20, 20), -1)
        cv2.putText(crop_resized, f"f{f_id} conf={conf:.2f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1, cv2.LINE_AA)
        panels.append(crop_resized)

    # Grid of panels
    row1 = np.hstack(panels[:min(4, len(panels))])
    if len(panels) > 4:
        row2 = np.hstack(panels[4:8])
        montage = np.vstack([row1, row2])
    else:
        montage = row1

    cv2.imwrite(str(out), montage, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out


def create_crowded_scene_montage(
    video_reader: VideoReader,
    detections_by_frame: Dict[int, List[DetectionItem]],
    output_path: Path | str,
    max_samples: int = 6,
) -> Path:
    """Generate montage from crowded frames (tackles, corners) to inspect occlusion handling."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Sort frames by person detection count descending
    frame_counts = []
    for f_id, dets in detections_by_frame.items():
        person_count = sum(1 for d in dets if d.class_name.lower() in ("player", "goalkeeper", "referee", "sports_person"))
        frame_counts.append((person_count, f_id))

    frame_counts.sort(reverse=True, key=lambda x: x[0])
    top_frames = [f_id for _, f_id in frame_counts[:max_samples]]

    tiles = []
    for f_id in top_frames:
        vf = video_reader.get_frame_by_index(f_id)
        img_bgr = cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR)
        dets = detections_by_frame.get(f_id, [])

        overlaid = draw_detection_overlay(img_bgr, dets, frame_id=f_id, timestamp_ms=vf.timestamp_ms)
        tile = cv2.resize(overlaid, (640, 360), interpolation=cv2.INTER_AREA)
        tiles.append(tile)

    if not tiles:
        canvas = np.zeros((300, 600, 3), dtype=np.uint8)
        cv2.imwrite(str(out), canvas)
        return out

    # 2 rows x 3 cols if 6 samples
    if len(tiles) >= 6:
        row1 = np.hstack(tiles[:3])
        row2 = np.hstack(tiles[3:6])
        grid = np.vstack([row1, row2])
    else:
        grid = np.hstack(tiles)

    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


def create_detection_overlay_video(
    video_reader: VideoReader,
    detections_by_frame: Dict[int, List[DetectionItem]],
    output_path: Path | str,
    backend_name: str = "FootballYOLODetector",
) -> Tuple[Path, Dict[str, Any]]:
    """Render full continuous 30-second broadcast overlay video with bounding boxes and labels."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    w = video_reader.width
    h = video_reader.height
    fps = video_reader.fps

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (w, h))

    written_frames = 0
    for vf in video_reader.iter_frames(step=1):
        written_frames += 1
        img_bgr = cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR)
        dets = detections_by_frame.get(vf.frame_id, [])

        overlaid = draw_detection_overlay(
            img_bgr,
            dets,
            frame_id=vf.frame_id,
            timestamp_ms=vf.timestamp_ms,
            backend=backend_name,
        )
        writer.write(overlaid)

    writer.release()

    cap = cv2.VideoCapture(str(out))
    out_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    cap.release()

    out_dur = out_frames / max(1.0, out_fps)
    src_dur = float(video_reader.duration_seconds) if hasattr(video_reader, "duration_seconds") else float(video_reader.frame_count / max(1.0, video_reader.fps))

    verification = {
        "output_path": str(out),
        "frame_count": out_frames,
        "fps": round(out_fps, 2),
        "duration_seconds": round(out_dur, 2),
        "source_duration_seconds": round(src_dur, 2),
        "duration_matches": abs(out_dur - src_dur) <= 1.0,
    }

    return out, verification
