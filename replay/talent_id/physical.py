"""Physical performance metrics from RE:PLAY tracking data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from replay.talent_id.player_window import PlayerWindow


SPRINT_THRESH_MS = 7.0
HI_RUN_THRESH_MS = 5.5
COD_ANGLE_DEG = 45.0
MAX_REALISTIC_MS = 12.0


@dataclass
class PhysicalMetrics:
    """Physical performance metrics for one player and time window."""

    max_speed: float
    avg_speed: float
    peak_acceleration: float
    peak_deceleration: float
    sprint_count: int
    sprint_distance_m: float
    high_intensity_distance_m: float
    total_distance_m: float
    change_of_direction_count: int
    work_rate: float
    confidence: float


def compute_physical(window: PlayerWindow) -> PhysicalMetrics:
    """Compute speed, distance, acceleration, and direction-change metrics."""
    tracks = sorted(window.tracks, key=lambda track: track.frame_id)

    if len(tracks) < 3:
        return _empty()

    positions = np.array(
        [[track.pitch_x, track.pitch_y] for track in tracks],
        dtype=float,
    )
    frames = np.array([track.frame_id for track in tracks], dtype=float)
    dt = np.diff(frames) / window.fps

    displacements = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    speeds = np.where(dt > 0, displacements / dt, 0.0)
    speeds = np.clip(speeds, 0.0, MAX_REALISTIC_MS)

    acc_dt = np.clip(dt[1:], 0.01, None)
    acceleration = np.clip(np.diff(speeds) / acc_dt, -15.0, 15.0)

    sprint_mask = speeds >= SPRINT_THRESH_MS
    high_intensity_mask = speeds >= HI_RUN_THRESH_MS
    sprint_runs = int(np.sum(np.diff(sprint_mask.astype(int)) == 1))

    total_distance = float(displacements.sum())
    sprint_distance = float(displacements[sprint_mask].sum())
    high_intensity_distance = float(displacements[high_intensity_mask].sum())
    confidence = min(1.0, window.visible_ratio * min(1.0, len(tracks) / 20.0))

    return PhysicalMetrics(
        max_speed=float(speeds.max()),
        avg_speed=float(speeds.mean()),
        peak_acceleration=float(acceleration.max()) if len(acceleration) else 0.0,
        peak_deceleration=float(abs(acceleration.min())) if len(acceleration) else 0.0,
        sprint_count=sprint_runs,
        sprint_distance_m=sprint_distance,
        high_intensity_distance_m=high_intensity_distance,
        total_distance_m=total_distance,
        change_of_direction_count=_count_cod(positions),
        work_rate=total_distance / max(window.duration_seconds, 1.0),
        confidence=float(confidence),
    )


def _count_cod(positions: np.ndarray) -> int:
    """Count direction changes above the configured angle threshold."""
    if len(positions) < 3:
        return 0

    vectors = np.diff(positions, axis=0)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms < 0.1, 0.1, norms)
    unit_vectors = vectors / norms
    dots = np.clip(
        (unit_vectors[:-1] * unit_vectors[1:]).sum(axis=1),
        -1.0,
        1.0,
    )
    angles = np.degrees(np.arccos(dots))
    return int((angles > COD_ANGLE_DEG).sum())


def _empty() -> PhysicalMetrics:
    """Return zero-valued metrics when a window lacks enough tracks."""
    return PhysicalMetrics(
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        0.0,
        0.0,
        0.0,
        0,
        0.0,
        0.0,
    )
