"""Per-player data containers for Talent ID feature extraction.

Detection, pose, and tactical stages append observations to a
``PlayerWindow``. The feature extractor can then aggregate the observations
for one time window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class TrackPoint:
    """One frame observation for a tracked player."""

    frame_id: int
    pitch_x: float
    pitch_y: float
    bbox: Tuple[float, float, float, float]
    confidence: float


@dataclass
class BallEvent:
    """A ball-interaction event attributed to a player."""

    frame_id: int
    event_type: str
    player_id: int
    outcome: str
    ball_speed_ms: float
    under_pressure: bool
    distance_m: float
    error_m: float


@dataclass
class PoseFrame:
    """RTMPose keypoints for one player at one sampled frame."""

    frame_id: int
    keypoints: np.ndarray
    scores: np.ndarray


@dataclass
class TacticalFrame:
    """Per-frame tactical state for one player."""

    frame_id: int
    pressure_received: float
    in_passing_lane: bool
    support_distance_m: float
    space_created_m2: float
    defensive_line_dist_m: float


@dataclass
class PlayerWindow:
    """All observations for one player over an aggregation window."""

    player_id: int
    role: Optional[str]
    team_id: int
    window_start_frame: int
    window_end_frame: int
    fps: float

    tracks: List[TrackPoint] = field(default_factory=list)
    ball_events: List[BallEvent] = field(default_factory=list)
    pose_frames: List[PoseFrame] = field(default_factory=list)
    tactical_frames: List[TacticalFrame] = field(default_factory=list)

    @property
    def visible_ratio(self) -> float:
        """Fraction of window frames where the player was detected."""
        total = max(self.window_end_frame - self.window_start_frame + 1, 1)
        return len(self.tracks) / total

    @property
    def duration_seconds(self) -> float:
        """Duration of the window in seconds."""
        return (self.window_end_frame - self.window_start_frame) / max(self.fps, 1.0)
