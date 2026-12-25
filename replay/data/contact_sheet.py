"""Visual validation contact sheet generator for sampled video frames."""

from __future__ import annotations
from pathlib import Path
from typing import List, Sequence, Tuple, Optional
import cv2
import numpy as np
from replay.core.exceptions import ReplayError
from replay.data.frame import VideoFrame
from replay.data.video_reader import VideoReader


def create_annotated_frame(
    vf: VideoFrame,
    target_width: int = 400,
    pct: Optional[float] = None,
) -> np.ndarray:
    """Create a scaled BGR image frame with text overlay indicating actual frame ID and timestamp.
    
    Draws the ACTUAL decoded frame_id and timestamp_ms from VideoFrame.
    """
    scale = target_width / max(1, vf.width)
    target_height = int(round(vf.height * scale))

    # Resize image
    bgr = cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR)
    resized = cv2.resize(bgr, (target_width, target_height), interpolation=cv2.INTER_AREA)

    # Add dark banner at the top for readable text
    banner_height = max(26, int(round(target_height * 0.14)))
    cv2.rectangle(resized, (0, 0), (target_width, banner_height), (20, 20, 20), -1)

    pct_prefix = f"[{int(round(pct * 100))}%] " if pct is not None else ""
    label = f"{pct_prefix}Frame {vf.frame_id:05d} | {vf.timestamp_ms}ms ({vf.timestamp_ms / 1000.0:.2f}s)"

    # Compute font scale to fit inside tile width
    font_scale = 0.50 * (target_width / 400.0)
    font_scale = max(0.25, min(0.65, font_scale))
    thickness = 1

    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    while text_size[0] > (target_width - 8) and font_scale > 0.22:
        font_scale -= 0.02
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

    y_pos = int(round((banner_height + text_size[1]) / 2.0))
    cv2.putText(
        resized,
        label,
        (6, y_pos),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    return resized


def sample_contact_sheet_frames(
    reader: VideoReader,
    sample_fractions: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 0.95),
) -> List[Tuple[float, VideoFrame]]:
    """Sample frames at normalized positions across the entire video duration.
    
    For each requested position:
    1. Calculate target timestamp across the full source duration.
    2. Seek/decode closest valid frame via VideoReader.
    3. Return actual decoded VideoFrame containing actual frame ID and timestamp.
    """
    duration_ms = reader.duration_ms
    total_frames = reader.frame_count or (int(round((duration_ms / 1000.0) * reader.fps)) if duration_ms > 0 else 1)
    if total_frames <= 0:
        total_frames = 1

    sampled: List[Tuple[float, VideoFrame]] = []
    for frac in sample_fractions:
        frac = max(0.0, min(1.0, float(frac)))
        if duration_ms > 0:
            target_ms = int(round(frac * duration_ms))
            vf = reader.get_frame_by_timestamp(target_ms)
        else:
            target_frame_id = int(round(frac * max(0, total_frames - 1)))
            vf = reader.get_frame_by_index(target_frame_id)
        sampled.append((frac, vf))

    return sampled


def generate_contact_sheet(
    reader: VideoReader,
    output_path: Path | str,
    target_width_per_tile: int = 400,
    sample_fractions: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 0.95),
) -> Path:
    """Generate a multi-panel visual contact sheet sampled across the duration of a video.
    
    Sample Points:
        - 0% (Start)
        - 25% (First quarter)
        - 50% (Midpoint)
        - 75% (Third quarter)
        - 95% (Near conclusion)
    """
    sampled = sample_contact_sheet_frames(reader, sample_fractions=sample_fractions)
    tiles = []
    for frac, vf in sampled:
        try:
            tile = create_annotated_frame(vf, target_width=target_width_per_tile, pct=frac)
            tiles.append(tile)
        except Exception:
            # Fallback to black tile with error note
            tile_h = int(target_width_per_tile * (reader.height / max(1, reader.width)))
            black = np.zeros((tile_h, target_width_per_tile, 3), dtype=np.uint8)
            cv2.putText(
                black,
                f"Frame {vf.frame_id} (Error)",
                (20, tile_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )
            tiles.append(black)

    if not tiles:
        raise ReplayError("Failed to extract any valid frames for contact sheet")

    # Combine tiles horizontally
    if len(tiles) <= 1:
        combined = tiles[0]
    elif len(tiles) <= 3:
        combined = np.hstack(tiles)
    else:
        # Subtle vertical separator between tiles
        sep = np.zeros((tiles[0].shape[0], 4, 3), dtype=np.uint8)
        sep[:] = (80, 80, 80)
        h_tiles = []
        for i, t in enumerate(tiles):
            h_tiles.append(t)
            if i < len(tiles) - 1:
                h_tiles.append(sep)
        combined = np.hstack(h_tiles)

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(out), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ReplayError(f"Failed to write contact sheet image: {out}")

    return out
