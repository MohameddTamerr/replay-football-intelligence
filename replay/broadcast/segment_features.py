"""Feature extraction and representative frame sampling for broadcast segments.

Extracts multi-signal evidence per segment:
- Representative time-based frame sampling (3-8 frames per segment)
- Pitch visibility / green coverage
- Player entity count and distribution
- Camera scale estimation (WIDE / MEDIUM / CLOSE_UP)
- Ball candidate evidence
- Motion statistics
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.schemas import BroadcastSegment, CameraScale

logger = logging.getLogger("broadcast.segment_features")


def sample_representative_frames(
    start_frame: int,
    end_frame: int,
    fps: float,
    min_samples: int = 3,
    max_samples: int = 8,
    interval_seconds: float = 1.0,
) -> List[int]:
    """Sample bounded representative frame indices based on semantic time duration."""
    total_frames = end_frame - start_frame + 1
    if total_frames <= 0:
        return []
    if total_frames <= min_samples:
        return list(range(start_frame, end_frame + 1))

    duration_s = total_frames / max(fps, 1.0)
    desired_count = int(round(duration_s / interval_seconds)) + 1
    target_count = max(min_samples, min(max_samples, desired_count))
    target_count = min(target_count, total_frames)

    if target_count == 1:
        return [start_frame + total_frames // 2]

    step = (total_frames - 1) / float(target_count - 1)
    sampled = [int(round(start_frame + i * step)) for i in range(target_count)]
    # Ensure strictly unique and sorted
    unique_sampled = sorted(list(set(sampled)))
    return unique_sampled


def compute_pitch_green_mask(bgr_image: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute football pitch green mask and coverage ratio in HSV color space."""
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    # Football pitch grass range (Hue: 35-85, Saturation: 35-255, Value: 35-255)
    lower_green = np.array([35, 35, 35], dtype=np.uint8)
    upper_green = np.array([85, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_green, upper_green)

    total_pixels = bgr_image.shape[0] * bgr_image.shape[1]
    green_pixels = cv2.countNonZero(mask)
    coverage = float(green_pixels / max(1, total_pixels))
    return mask, coverage


def estimate_frame_entities_and_scale(
    frame: np.ndarray,
    pitch_mask: np.ndarray,
    pitch_coverage: float,
) -> Tuple[int, CameraScale, Dict[str, Any]]:
    """Estimate player counts and camera scale from pitch region contours."""
    h, w = frame.shape[:2]

    # If pitch coverage is very low, camera is likely a close-up, crowd, or graphic
    if pitch_coverage < 0.15:
        return 0, CameraScale.CLOSE_UP, {"estimated_players": 0, "mean_player_height_ratio": 0.0}

    # Clean pitch mask with morphological operations to isolate player blobs on the pitch
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    pitch_clean = cv2.morphologyEx(pitch_mask, cv2.MORPH_CLOSE, kernel)

    # Invert pitch to find non-pitch blobs situated inside the pitch boundary
    non_pitch = cv2.bitwise_not(pitch_clean)

    # Find contours inside non-pitch regions
    contours, _ = cv2.findContours(non_pitch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_player_boxes = []
    min_area = (h * w) * 0.00005  # minimum plausible player blob size
    max_area = (h * w) * 0.05    # maximum player blob size (above this is background/border)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area < area < max_area:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            aspect = bh / float(max(1, bw))
            # Typical standing/running football player aspect ratio: 1.2 to 4.5
            if 1.1 < aspect < 5.0 and bh > 12:
                valid_player_boxes.append((bx, by, bw, bh))

    num_players = len(valid_player_boxes)

    if not valid_player_boxes:
        if pitch_coverage > 0.40:
            scale = CameraScale.WIDE
        else:
            scale = CameraScale.MEDIUM
        return 0, scale, {"estimated_players": 0, "mean_player_height_ratio": 0.0}

    mean_h_ratio = float(np.mean([box[3] / float(h) for box in valid_player_boxes]))

    # Camera scale determination
    if mean_h_ratio > 0.35:
        scale = CameraScale.CLOSE_UP
    elif mean_h_ratio > 0.16 or pitch_coverage < 0.35:
        scale = CameraScale.MEDIUM
    else:
        scale = CameraScale.WIDE

    details = {
        "estimated_players": num_players,
        "mean_player_height_ratio": round(mean_h_ratio, 4),
    }
    return num_players, scale, details


def extract_segment_features(
    video_path: Union[str, Path],
    segment: BroadcastSegment,
    config: Optional[BroadcastConfig] = None,
    upstream_gamestate: Optional[Dict[int, Dict[str, Any]]] = None,
) -> BroadcastSegment:
    """Extract multi-signal broadcast features across representative sampled frames."""
    cfg = config or BroadcastConfig()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Could not open video for feature extraction: %s", video_path)
        return segment

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    # 1. Sample representative frames
    sampled_frames = sample_representative_frames(
        start_frame=segment.start_frame,
        end_frame=segment.end_frame,
        fps=fps,
        min_samples=cfg.min_sampled_frames,
        max_samples=cfg.max_sampled_frames,
        interval_seconds=cfg.sample_interval_seconds,
    )
    segment.sampled_frames = sampled_frames

    pitch_coverages: List[float] = []
    player_counts: List[int] = []
    camera_scales: List[CameraScale] = []
    ball_evidences: List[bool] = []
    player_details_list: List[Dict[str, Any]] = []

    for fid in sampled_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # 1. Pitch visibility
        _, cov = compute_pitch_green_mask(frame)
        pitch_coverages.append(cov)

        # 2. Player count and scale (reuse upstream GameState if available, else visual analysis)
        if upstream_gamestate and fid in upstream_gamestate:
            gs = upstream_gamestate[fid]
            entities = gs.get("entities", [])
            p_cnt = len(entities)
            scale = CameraScale.WIDE if cov > 0.35 else CameraScale.MEDIUM
            det = {"estimated_players": p_cnt, "source": "upstream_gamestate"}
            b_ev = bool(gs.get("ball", {}).get("is_detected", False))
        else:
            mask, cov = compute_pitch_green_mask(frame)
            p_cnt, scale, det = estimate_frame_entities_and_scale(frame, mask, cov)
            b_ev = False  # without detector, conservative ball evidence

        player_counts.append(p_cnt)
        camera_scales.append(scale)
        ball_evidences.append(b_ev)
        player_details_list.append(det)

    cap.release()

    # 3. Aggregate segment-level metrics
    if pitch_coverages:
        mean_pitch = float(np.mean(pitch_coverages))
        segment.pitch_visibility_score = round(mean_pitch, 4)
    else:
        segment.pitch_visibility_score = 0.0

    mean_players = float(np.mean(player_counts)) if player_counts else 0.0
    segment.player_count_summary = {
        "mean_players": round(mean_players, 2),
        "max_players": max(player_counts, default=0),
        "min_players": min(player_counts, default=0),
        "samples_evaluated": len(player_counts),
    }

    # Majority vote on camera scale
    if camera_scales:
        scale_votes = {s: camera_scales.count(s) for s in set(camera_scales)}
        dominant_scale = max(scale_votes.items(), key=lambda x: x[1])[0]
        segment.camera_scale = dominant_scale
    else:
        segment.camera_scale = CameraScale.UNKNOWN

    segment.ball_evidence_summary = {
        "ball_observed_samples": sum(1 for b in ball_evidences if b),
        "samples_evaluated": len(ball_evidences),
    }

    return segment
