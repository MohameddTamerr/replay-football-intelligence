"""Dedicated football trajectory tracker and temporal false-positive filter.

Football dynamics differ fundamentally from human bodies:
- Small visual diameter (~10-20 pixels)
- Fast acceleration and sudden velocity changes
- Frequent detector misses during high-speed motion blur
- Sporadic false positives on white footwear and pitch line intersections

BallTracker maintains a single dominant physical ball trajectory, rejects
isolated spatial outliers, and bridges short occlusion/blur gaps with
physically bounded constant-velocity extrapolation.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional
import numpy as np

from replay.schemas.common import PixelBoundingBox
from replay.schemas.perception import DetectionItem, TrackObservation


class BallTracker:
    """Specialized tracker for the football entity."""

    def __init__(
        self,
        max_velocity_px: float = 200.0,    # Max plausible displacement per frame (~35 m/s at 25fps)
        max_missing_frames: int = 10,       # Max consecutive missing frames to extrapolate
        velocity_decay: float = 0.95,      # Aerodynamic drag factor
        track_id: int = 1,                 # Standard canonical ball track ID
        backend_name: str = "physics_ball_tracker",
    ):
        self.max_velocity_px = max_velocity_px
        self.max_missing_frames = max_missing_frames
        self.velocity_decay = velocity_decay
        self.track_id = track_id
        self.backend_name = backend_name

        # State: [cx, cy, vx, vy]
        self.cx: Optional[float] = None
        self.cy: Optional[float] = None
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.radius_x: float = 7.0
        self.radius_y: float = 7.0

        self.last_detected_frame: int = -1
        self.missing_frames: int = 0
        self.history: List[tuple[float, float]] = []
        self.total_observations: int = 0
        self.detected_observations: int = 0
        self.predicted_observations: int = 0

    def reset(self) -> None:
        """Reset ball tracker state."""
        self.cx = None
        self.cy = None
        self.vx = 0.0
        self.vy = 0.0
        self.radius_x = 7.0
        self.radius_y = 7.0
        self.last_detected_frame = -1
        self.missing_frames = 0
        self.history = []
        self.total_observations = 0
        self.detected_observations = 0
        self.predicted_observations = 0

    def update(
        self,
        ball_detections: List[DetectionItem],
        frame_id: int,
        timestamp_ms: int,
    ) -> Optional[TrackObservation]:
        """Update ball state with candidate ball detections in the current frame."""
        # 1. No existing active track: initialize if high confidence candidate exists
        if self.cx is None or self.missing_frames > self.max_missing_frames:
            if not ball_detections:
                self.missing_frames += 1
                return None

            # Pick highest confidence candidate
            best_det = max(ball_detections, key=lambda d: d.confidence)
            bbox = best_det.bbox
            self.cx = (bbox.x1 + bbox.x2) / 2.0
            self.cy = (bbox.y1 + bbox.y2) / 2.0
            self.radius_x = max(4.0, (bbox.x2 - bbox.x1) / 2.0)
            self.radius_y = max(4.0, (bbox.y2 - bbox.y1) / 2.0)
            self.vx = 0.0
            self.vy = 0.0
            self.missing_frames = 0
            self.last_detected_frame = frame_id
            self.history.append((self.cx, self.cy))
            self.total_observations += 1
            self.detected_observations += 1

            p_box = PixelBoundingBox(
                x1=round(bbox.x1, 2),
                y1=round(bbox.y1, 2),
                x2=round(bbox.x2, 2),
                y2=round(bbox.y2, 2),
                confidence=best_det.confidence,
            )
            return TrackObservation(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                track_id=self.track_id,
                detection_id=best_det.detection_id,
                class_name="ball",
                role_hint="ball",
                bbox=p_box,
                confidence=round(best_det.confidence, 4),
                is_predicted=False,
                backend=self.backend_name,
                metadata={"speed_px": 0.0},
            )

        # 2. Existing track active: predict expected position
        pred_cx = self.cx + self.vx
        pred_cy = self.cy + self.vy

        # 3. Associate with best candidate detection
        best_candidate: Optional[DetectionItem] = None
        min_dist = float("inf")

        for d in ball_detections:
            cand_cx = (d.bbox.x1 + d.bbox.x2) / 2.0
            cand_cy = (d.bbox.y1 + d.bbox.y2) / 2.0
            dist = math.hypot(cand_cx - pred_cx, cand_cy - pred_cy)

            # Plausibility threshold: cannot exceed max velocity + tolerance
            allowed_dist = self.max_velocity_px * max(1, self.missing_frames + 1)
            if dist <= allowed_dist and dist < min_dist:
                min_dist = dist
                best_candidate = d

        # 4. If matching detection found, update state
        if best_candidate is not None:
            new_cx = (best_candidate.bbox.x1 + best_candidate.bbox.x2) / 2.0
            new_cy = (best_candidate.bbox.y1 + best_candidate.bbox.y2) / 2.0

            # Instantaneous velocity smoothed with previous velocity
            dt = max(1, frame_id - self.last_detected_frame)
            inst_vx = (new_cx - self.cx) / float(dt)
            inst_vy = (new_cy - self.cy) / float(dt)

            self.vx = 0.6 * self.vx + 0.4 * inst_vx
            self.vy = 0.6 * self.vy + 0.4 * inst_vy
            self.cx = new_cx
            self.cy = new_cy
            self.radius_x = max(4.0, (best_candidate.bbox.x2 - best_candidate.bbox.x1) / 2.0)
            self.radius_y = max(4.0, (best_candidate.bbox.y2 - best_candidate.bbox.y1) / 2.0)
            self.missing_frames = 0
            self.last_detected_frame = frame_id
            self.history.append((self.cx, self.cy))
            self.total_observations += 1
            self.detected_observations += 1

            speed = round(math.hypot(self.vx, self.vy), 2)
            p_box = PixelBoundingBox(
                x1=round(best_candidate.bbox.x1, 2),
                y1=round(best_candidate.bbox.y1, 2),
                x2=round(best_candidate.bbox.x2, 2),
                y2=round(best_candidate.bbox.y2, 2),
                confidence=best_candidate.confidence,
            )
            return TrackObservation(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                track_id=self.track_id,
                detection_id=best_candidate.detection_id,
                class_name="ball",
                role_hint="ball",
                bbox=p_box,
                confidence=round(best_candidate.confidence, 4),
                is_predicted=False,
                backend=self.backend_name,
                metadata={"speed_px": speed, "match_dist": round(min_dist, 2)},
            )

        # 5. Missed detection: extrapolate if within max_missing_frames
        self.missing_frames += 1
        if self.missing_frames <= self.max_missing_frames:
            self.cx = pred_cx
            self.cy = pred_cy
            self.vx *= self.velocity_decay
            self.vy *= self.velocity_decay
            self.history.append((self.cx, self.cy))
            self.total_observations += 1
            self.predicted_observations += 1

            x1_val = round(max(0.0, self.cx - self.radius_x), 2)
            y1_val = round(max(0.0, self.cy - self.radius_y), 2)
            x2_val = round(max(x1_val + 1.0, self.cx + self.radius_x), 2)
            y2_val = round(max(y1_val + 1.0, self.cy + self.radius_y), 2)
            p_box = PixelBoundingBox(
                x1=x1_val,
                y1=y1_val,
                x2=x2_val,
                y2=y2_val,
                confidence=0.5,
            )
            speed = round(math.hypot(self.vx, self.vy), 2)
            return TrackObservation(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                track_id=self.track_id,
                detection_id=None,
                class_name="ball",
                role_hint="ball",
                bbox=p_box,
                confidence=0.5,
                is_predicted=True,  # Extrapolated motion prediction
                backend=self.backend_name,
                metadata={"speed_px": speed, "extrapolated_frames": self.missing_frames},
            )

        return None
