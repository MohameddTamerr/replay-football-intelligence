"""Deterministic timestamp and frame index conversion utilities."""

from __future__ import annotations
import math


def _round_half_up(val: float) -> int:
    """Standard arithmetic rounding (round half up): 0.5 rounds up to 1."""
    return int(math.floor(val + 0.5))


def frame_to_timestamp(frame_id: int, fps: float) -> int:
    """Convert a 0-indexed frame index to presentation timestamp in milliseconds.
    
    Rounding Strategy:
        Uses standard mathematical round-half-up:
            ms = round_half_up((frame_id * 1000.0) / fps)
        
    Args:
        frame_id: 0-indexed integer frame number (e.g. 0 is the first frame).
        fps: Frame rate in frames per second (e.g. 25.0, 29.97, 59.94).
        
    Returns:
        Presentation timestamp in integer milliseconds (>= 0).
    """
    if frame_id < 0:
        raise ValueError(f"frame_id must be non-negative, got {frame_id}")
    if fps <= 0.0:
        raise ValueError(f"fps must be strictly positive, got {fps}")

    return _round_half_up((frame_id * 1000.0) / fps)


def timestamp_to_frame(timestamp_ms: int, fps: float) -> int:
    """Convert a presentation timestamp in milliseconds to the nearest 0-indexed frame index.
    
    Rounding Strategy:
        Calculates theoretical frame position:
            frame_float = (timestamp_ms * fps) / 1000.0
        and rounds to nearest integer using standard round-half-up:
            frame_id = max(0, round_half_up(frame_float))
        
    Args:
        timestamp_ms: Presentation timestamp in milliseconds (>= 0).
        fps: Frame rate in frames per second (e.g. 25.0, 29.97, 59.94).
        
    Returns:
        0-indexed integer frame number.
    """
    if timestamp_ms < 0:
        raise ValueError(f"timestamp_ms must be non-negative, got {timestamp_ms}")
    if fps <= 0.0:
        raise ValueError(f"fps must be strictly positive, got {fps}")

    frame_float = (timestamp_ms * fps) / 1000.0
    return max(0, _round_half_up(frame_float))

