"""Baseline A: Lightweight motion and IoU association tracker (ByteTrack baseline).

Pure-Python, CPU-safe implementation. Associates detections in two stages:
1. High-confidence detections against active tracks using Kalman prediction & IoU.
2. Low-confidence detections against remaining unmatched tracks to recover occluded/blurred entities.
Never recycles track IDs.
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional
import numpy as np

from replay.schemas.common import PixelBoundingBox
from replay.schemas.perception import DetectionItem, TrackObservation
from replay.tracking.base import BaseTracker
from replay.tracking.kalman import KalmanBoxTracker
from replay.tracking.matching import box_iou_matrix, is_class_compatible, linear_assignment

logger = logging.getLogger(__name__)


class STrack:
    """Internal state representation for a single tracked visual entity."""

    def __init__(self, detection: DetectionItem, track_id: int):
        self.track_id = track_id
        self.class_name = detection.class_name
        self.role_hint = detection.role_hint
        
        xyxy = detection.bbox.to_xyxy() if hasattr(detection.bbox, "to_xyxy") else [
            detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2
        ]
        self.kalman = KalmanBoxTracker(xyxy)
        self.state = "tentative"  # tentative, tracked, lost, removed
        self.is_activated = False
        self.score = detection.confidence
        self.tracklet_len = 0
        self.start_frame = detection.frame_id
        self.frame_id = detection.frame_id
        self.time_since_update = 0
        self.detection_id = detection.detection_id
        self.metadata = dict(detection.metadata)

    @property
    def end_frame(self) -> int:
        return self.frame_id

    def predict(self) -> list[float]:
        """Predict next bounding box using Kalman filter."""
        return self.kalman.predict()

    def update(self, detection: DetectionItem, frame_id: int) -> None:
        """Update track with new detection."""
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.time_since_update = 0
        self.score = detection.confidence
        self.detection_id = detection.detection_id
        
        # Update class if role hint is more specific (e.g. goalkeeper over player)
        if detection.class_name in ("goalkeeper", "referee") and self.class_name == "player":
            self.class_name = detection.class_name
        if detection.role_hint:
            self.role_hint = detection.role_hint

        xyxy = detection.bbox.to_xyxy() if hasattr(detection.bbox, "to_xyxy") else [
            detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2
        ]
        self.kalman.update(xyxy)
        self.state = "tracked"
        self.is_activated = True

    def mark_lost(self) -> None:
        self.state = "lost"

    def mark_removed(self) -> None:
        self.state = "removed"

    def get_bbox(self) -> list[float]:
        return self.kalman.get_state()


class ByteTrackBaseline(BaseTracker):
    """Baseline A: Motion and IoU multi-object tracker."""

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.15,
        match_thresh: float = 0.7,
        match_thresh_second: float = 0.5,
        max_age_frames: int = 30,
        min_hits: int = 2,
        backend_name: str = "bytetrack_baseline",
    ):
        super().__init__(backend_name=backend_name)
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.match_thresh_second = match_thresh_second
        self.max_age_frames = max_age_frames
        self.min_hits = min_hits

        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []
        self.removed_stracks: List[STrack] = []
        self._next_id: int = 1
        self.frame_id: int = 0

    def init_tracker(self, config: Optional[Dict[str, Any]] = None) -> None:
        if config:
            self.high_thresh = config.get("high_thresh", self.high_thresh)
            self.low_thresh = config.get("low_thresh", self.low_thresh)
            self.match_thresh = config.get("match_thresh", self.match_thresh)
            self.match_thresh_second = config.get("match_thresh_second", self.match_thresh_second)
            self.max_age_frames = config.get("max_age_frames", self.max_age_frames)
            self.min_hits = config.get("min_hits", self.min_hits)
        self.reset()

    def reset(self) -> None:
        """Reset internal track pools and ID counter."""
        self.tracked_stracks = []
        self.lost_stracks = []
        self.removed_stracks = []
        self._next_id = 1
        self.frame_id = 0

    def _get_next_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def update(
        self,
        detections: List[DetectionItem],
        frame: Optional[Any] = None,
        frame_id: int = 0,
        timestamp_ms: int = 0,
    ) -> List[TrackObservation]:
        """Update tracker state with new frame detections."""
        self.frame_id = frame_id

        # 1. Split detections into high and low confidence
        dets_first: List[DetectionItem] = []
        dets_second: List[DetectionItem] = []

        for det in detections:
            # Ball is handled separately by BallTracker
            if det.class_name == "ball":
                continue
            if det.confidence >= self.high_thresh:
                dets_first.append(det)
            elif det.confidence >= self.low_thresh:
                dets_second.append(det)

        # 2. Predict current locations of existing tracks
        for s in self.tracked_stracks:
            s.predict()
        for s in self.lost_stracks:
            s.predict()

        # Combine tracked and lost tracks as candidates
        track_pool = self.tracked_stracks + self.lost_stracks

        # 3. Stage 1: Associate high-confidence detections with track pool
        matched_tracks_1: List[STrack] = []
        unmatched_tracks_1: List[STrack] = []
        unmatched_dets_1: List[DetectionItem] = []

        if len(track_pool) > 0 and len(dets_first) > 0:
            track_boxes = [s.get_bbox() for s in track_pool]
            det_boxes = [
                d.bbox.to_xyxy() if hasattr(d.bbox, "to_xyxy") else [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]
                for d in dets_first
            ]
            ious = box_iou_matrix(track_boxes, det_boxes)
            # Cost is 1 - IoU
            cost_matrix = 1.0 - ious

            # Class compatibility gating
            for ti, s in enumerate(track_pool):
                for di, d in enumerate(dets_first):
                    if not is_class_compatible(s.class_name, d.class_name):
                        cost_matrix[ti, di] = 1.0  # infinite distance

            matches, u_tracks, u_dets = linear_assignment(cost_matrix, thresh=1.0 - self.match_thresh)

            for ti, di in matches:
                s = track_pool[ti]
                d = dets_first[di]
                s.update(d, frame_id)
                matched_tracks_1.append(s)

            unmatched_tracks_1 = [track_pool[i] for i in u_tracks]
            unmatched_dets_1 = [dets_first[i] for i in u_dets]
        else:
            unmatched_tracks_1 = list(track_pool)
            unmatched_dets_1 = list(dets_first)

        # 4. Stage 2: Associate low-confidence detections with remaining active tracks
        unmatched_active_tracks = [s for s in unmatched_tracks_1 if s.state == "tracked"]
        matched_tracks_2: List[STrack] = []
        unmatched_tracks_2: List[STrack] = []

        if len(unmatched_active_tracks) > 0 and len(dets_second) > 0:
            track_boxes = [s.get_bbox() for s in unmatched_active_tracks]
            det_boxes = [
                d.bbox.to_xyxy() if hasattr(d.bbox, "to_xyxy") else [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]
                for d in dets_second
            ]
            ious = box_iou_matrix(track_boxes, det_boxes)
            cost_matrix = 1.0 - ious

            for ti, s in enumerate(unmatched_active_tracks):
                for di, d in enumerate(dets_second):
                    if not is_class_compatible(s.class_name, d.class_name):
                        cost_matrix[ti, di] = 1.0

            matches, u_tracks, _ = linear_assignment(cost_matrix, thresh=1.0 - self.match_thresh_second)

            for ti, di in matches:
                s = unmatched_active_tracks[ti]
                d = dets_second[di]
                s.update(d, frame_id)
                matched_tracks_2.append(s)

            unmatched_tracks_2 = [unmatched_active_tracks[i] for i in u_tracks]
        else:
            unmatched_tracks_2 = list(unmatched_active_tracks)

        # 5. Handle lost and removed tracks
        # Remaining tracks from pool that weren't matched in Stage 1 or Stage 2
        matched_ids = {s.track_id for s in matched_tracks_1 + matched_tracks_2}
        all_unmatched = [s for s in track_pool if s.track_id not in matched_ids]

        new_lost: List[STrack] = []
        new_removed: List[STrack] = []

        for s in all_unmatched:
            s.time_since_update += 1
            if s.time_since_update > self.max_age_frames:
                s.mark_removed()
                new_removed.append(s)
            else:
                s.mark_lost()
                new_lost.append(s)

        # 6. Initialize new tracks from unmatched high-confidence detections
        new_stracks: List[STrack] = []
        for d in unmatched_dets_1:
            tid = self._get_next_id()
            s = STrack(d, track_id=tid)
            if self.min_hits <= 1:
                s.state = "tracked"
                s.is_activated = True
            new_stracks.append(s)

        # Update track pools
        self.tracked_stracks = [s for s in matched_tracks_1 + matched_tracks_2 if s.state == "tracked"]
        # Add newly activated tracks
        for s in new_stracks:
            if s.is_activated:
                self.tracked_stracks.append(s)
            else:
                # Add to lost/tentative until confirmed
                new_lost.append(s)

        self.lost_stracks = new_lost
        self.removed_stracks.extend(new_removed)

        # 7. Build canonical TrackObservation outputs
        observations: List[TrackObservation] = []
        
        # Include confirmed active tracks (detected this frame)
        for s in self.tracked_stracks:
            if not s.is_activated:
                continue
            box = s.get_bbox()
            is_pred = (s.time_since_update > 0)
            x1 = max(0.0, float(box[0]))
            y1 = max(0.0, float(box[1]))
            x2 = max(x1 + 2.0, float(box[2]))
            y2 = max(y1 + 2.0, float(box[3]))
            p_box = PixelBoundingBox(
                x1=round(x1, 2),
                y1=round(y1, 2),
                x2=round(x2, 2),
                y2=round(y2, 2),
                confidence=float(s.score),
            )
            obs = TrackObservation(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                track_id=s.track_id,
                detection_id=s.detection_id if not is_pred else None,
                class_name=s.class_name,
                role_hint=s.role_hint,
                bbox=p_box,
                confidence=round(float(s.score), 4),
                is_predicted=is_pred,
                backend=self.backend_name,
                metadata={
                    "track_age": s.tracklet_len,
                    "time_since_update": s.time_since_update,
                    "state": s.state,
                },
            )
            observations.append(obs)

        # Also extrapolate active tracks lost recently for smooth visualization if within gap limit
        for s in self.lost_stracks:
            if s.is_activated and 0 < s.time_since_update <= 5:
                box = s.get_bbox()
                if float(box[2]) <= 1.0 or float(box[3]) <= 1.0:
                    continue
                x1 = max(0.0, float(box[0]))
                y1 = max(0.0, float(box[1]))
                x2 = max(x1 + 2.0, float(box[2]))
                y2 = max(y1 + 2.0, float(box[3]))
                p_box = PixelBoundingBox(
                    x1=round(x1, 2),
                    y1=round(y1, 2),
                    x2=round(x2, 2),
                    y2=round(y2, 2),
                    confidence=max(0.1, round(float(s.score) * 0.9, 4)),
                )
                obs = TrackObservation(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    track_id=s.track_id,
                    detection_id=None,
                    class_name=s.class_name,
                    role_hint=s.role_hint,
                    bbox=p_box,
                    confidence=max(0.1, round(float(s.score) * 0.9, 4)),
                    is_predicted=True,  # Explicitly flagged as motion prediction
                    backend=self.backend_name,
                    metadata={
                        "track_age": s.tracklet_len,
                        "time_since_update": s.time_since_update,
                        "state": "lost_extrapolated",
                    },
                )
                observations.append(obs)

        # Sort observations by track_id for deterministic outputs
        observations.sort(key=lambda o: o.track_id)
        return observations
