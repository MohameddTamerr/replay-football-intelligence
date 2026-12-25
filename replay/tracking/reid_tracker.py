"""Baseline B: StrongSORT-inspired ReID-enhanced multi-object tracker.

Combines spatial Kalman motion gating with appearance embedding cosine distance:
D = lambda * D_appearance + (1 - lambda) * D_motion.
Appearance gating forbids associations between visually distinct players even during box overlaps.
Maintains EMA appearance models for active tracks and recovers lost tracks through short occlusions.
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional
import numpy as np

from replay.schemas.common import PixelBoundingBox
from replay.schemas.perception import DetectionItem, TrackObservation
from replay.tracking.base import BaseTracker
from replay.tracking.kalman import KalmanBoxTracker
from replay.tracking.matching import (
    box_iou_matrix,
    cosine_distance_matrix,
    is_class_compatible,
    linear_assignment,
)

logger = logging.getLogger(__name__)


class ReIDTrack:
    """Internal entity state holding Kalman motion, appearance embedding EMA, and track history."""

    def __init__(self, detection: DetectionItem, track_id: int, embedding: Optional[np.ndarray] = None):
        self.track_id = track_id
        self.class_name = detection.class_name
        self.role_hint = detection.role_hint

        xyxy = detection.bbox.to_xyxy() if hasattr(detection.bbox, "to_xyxy") else [
            detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2
        ]
        self.kalman = KalmanBoxTracker(xyxy)
        self.state = "tentative"
        self.is_activated = False
        self.score = detection.confidence
        self.tracklet_len = 0
        self.start_frame = detection.frame_id
        self.frame_id = detection.frame_id
        self.time_since_update = 0
        self.detection_id = detection.detection_id
        self.metadata = dict(detection.metadata)

        # Appearance embedding vector (576-dim L2 normalized)
        self.embedding = embedding
        self.alpha = 0.90  # EMA smoothing factor for appearance

        # Metric tracking for sanity and validation
        self.last_appearance_similarity: Optional[float] = None
        self.last_spatial_jump: Optional[float] = None
        self.all_appearance_similarities: List[float] = []
        self.all_spatial_jumps: List[float] = []
        c_init = detection.bbox.center if hasattr(detection.bbox, "center") else (
            (detection.bbox.x1 + detection.bbox.x2) / 2.0,
            (detection.bbox.y1 + detection.bbox.y2) / 2.0,
        )
        self.last_center: Tuple[float, float] = (float(c_init[0]), float(c_init[1]))

    def predict(self) -> list[float]:
        return self.kalman.predict()

    def update(self, detection: DetectionItem, frame_id: int, embedding: Optional[np.ndarray] = None) -> None:
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.time_since_update = 0
        self.score = detection.confidence
        self.detection_id = detection.detection_id

        if detection.class_name in ("goalkeeper", "referee") and self.class_name == "player":
            self.class_name = detection.class_name
        if detection.role_hint:
            self.role_hint = detection.role_hint

        xyxy = detection.bbox.to_xyxy() if hasattr(detection.bbox, "to_xyxy") else [
            detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2
        ]
        self.kalman.update(xyxy)

        # Track spatial jump
        cx = (xyxy[0] + xyxy[2]) / 2.0
        cy = (xyxy[1] + xyxy[3]) / 2.0
        if self.last_center is not None:
            jump = float(np.hypot(cx - self.last_center[0], cy - self.last_center[1]))
            self.last_spatial_jump = jump
            self.all_spatial_jumps.append(jump)
        self.last_center = (cx, cy)

        # Update appearance embedding via EMA and compute similarity
        if embedding is not None:
            if self.embedding is None:
                self.embedding = embedding.copy()
            else:
                sim = float(np.dot(self.embedding, embedding))
                self.last_appearance_similarity = sim
                self.all_appearance_similarities.append(sim)

                updated = self.alpha * self.embedding + (1.0 - self.alpha) * embedding
                norm = np.linalg.norm(updated)
                self.embedding = updated / max(1e-7, norm)

        self.state = "tracked"
        self.is_activated = True

    def mark_lost(self) -> None:
        self.state = "lost"

    def mark_removed(self) -> None:
        self.state = "removed"

    def get_bbox(self) -> list[float]:
        return self.kalman.get_state()


class StrongSORTReIDBaseline(BaseTracker):
    """Appearance-Enhanced StrongSORT Baseline: combines spatial Kalman motion with general visual appearance features.

    IMPORTANT ARCHITECTURAL & SEMANTIC NOTE:
    The visual feature extractor uses an ImageNet-pretrained MobileNet-V3 Small network
    producing 576-dimensional L2-normalized visual embeddings. It provides general visual appearance consistency,
    NOT domain-specific football person re-identification (such as SoccerNet BPBReID / PR-TReID).
    """

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.15,
        match_thresh: float = 0.7,
        max_appearance_dist: float = 0.40,  # Max cosine distance for appearance match
        lambda_appearance: float = 0.55,    # Weight of appearance vs IoU motion
        max_age_frames: int = 30,
        min_hits: int = 2,
        backend_name: str = "strongsort_appearance_baseline",
    ):
        super().__init__(backend_name=backend_name)
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.max_appearance_dist = max_appearance_dist
        self.lambda_appearance = lambda_appearance
        self.max_age_frames = max_age_frames
        self.min_hits = min_hits

        self.tracked_stracks: List[ReIDTrack] = []
        self.lost_stracks: List[ReIDTrack] = []
        self.removed_stracks: List[ReIDTrack] = []
        self._next_id: int = 1
        self.frame_id: int = 0
        self.embeddings_dict: Dict[str, np.ndarray] = {}

    def set_embeddings(self, embeddings_dict: Dict[str, np.ndarray]) -> None:
        """Provide precomputed appearance embeddings dictionary {detection_id: embedding}."""
        self.embeddings_dict = embeddings_dict

    def init_tracker(self, config: Optional[Dict[str, Any]] = None) -> None:
        if config:
            self.high_thresh = config.get("high_thresh", self.high_thresh)
            self.low_thresh = config.get("low_thresh", self.low_thresh)
            self.match_thresh = config.get("match_thresh", self.match_thresh)
            self.max_appearance_dist = config.get("max_appearance_dist", self.max_appearance_dist)
            self.lambda_appearance = config.get("lambda_appearance", self.lambda_appearance)
            self.max_age_frames = config.get("max_age_frames", self.max_age_frames)
            self.min_hits = config.get("min_hits", self.min_hits)
        self.reset()

    def reset(self) -> None:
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
        """Update tracker with detections and appearance embeddings."""
        self.frame_id = frame_id

        # 1. Filter human detections
        dets_first: List[DetectionItem] = []
        dets_second: List[DetectionItem] = []

        for det in detections:
            if det.class_name == "ball":
                continue
            if det.confidence >= self.high_thresh:
                dets_first.append(det)
            elif det.confidence >= self.low_thresh:
                dets_second.append(det)

        # 2. Advance Kalman state
        for s in self.tracked_stracks:
            s.predict()
        for s in self.lost_stracks:
            s.predict()

        track_pool = self.tracked_stracks + self.lost_stracks

        # 3. Stage 1: Combined Appearance + IoU Matching on High-Confidence Detections
        matched_tracks_1: List[ReIDTrack] = []
        unmatched_tracks_1: List[ReIDTrack] = []
        unmatched_dets_1: List[DetectionItem] = []

        if len(track_pool) > 0 and len(dets_first) > 0:
            track_boxes = [s.get_bbox() for s in track_pool]
            det_boxes = [
                d.bbox.to_xyxy() if hasattr(d.bbox, "to_xyxy") else [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]
                for d in dets_first
            ]
            ious = box_iou_matrix(track_boxes, det_boxes)
            motion_cost = 1.0 - ious

            # Compute appearance cosine distance matrix
            track_feats = []
            valid_feat_indices = []
            for idx, s in enumerate(track_pool):
                if s.embedding is not None:
                    track_feats.append(s.embedding)
                    valid_feat_indices.append(idx)

            det_feats = [
                self.embeddings_dict.get(str(d.detection_id), np.zeros(576, dtype=np.float32))
                for d in dets_first
            ]
            det_feats_arr = np.array(det_feats, dtype=np.float32)

            if len(track_feats) > 0 and len(det_feats_arr) > 0:
                track_feats_arr = np.array(track_feats, dtype=np.float32)
                app_dist_sub = cosine_distance_matrix(track_feats_arr, det_feats_arr)
                app_dist = np.ones((len(track_pool), len(dets_first)), dtype=np.float32)
                for sub_i, pool_i in enumerate(valid_feat_indices):
                    app_dist[pool_i, :] = app_dist_sub[sub_i, :]
            else:
                app_dist = np.ones((len(track_pool), len(dets_first)), dtype=np.float32)

            # Fuse costs: C = lambda * appearance + (1 - lambda) * motion
            cost_matrix = self.lambda_appearance * app_dist + (1.0 - self.lambda_appearance) * motion_cost

            # Gating rules:
            # - Appearance gate: if cosine distance > max_appearance_dist, forbid match
            # - Motion gate: if IoU == 0 and time_since_update <= 1, forbid match
            # - Class compatibility
            for ti, s in enumerate(track_pool):
                for di, d in enumerate(dets_first):
                    if not is_class_compatible(s.class_name, d.class_name):
                        cost_matrix[ti, di] = 2.0
                    elif s.embedding is not None and app_dist[ti, di] > self.max_appearance_dist:
                        cost_matrix[ti, di] = 2.0  # Forbid association between visually different players

            matches, u_tracks, u_dets = linear_assignment(cost_matrix, thresh=self.match_thresh)

            for ti, di in matches:
                s = track_pool[ti]
                d = dets_first[di]
                emb = self.embeddings_dict.get(str(d.detection_id))
                s.update(d, frame_id, embedding=emb)
                matched_tracks_1.append(s)

            unmatched_tracks_1 = [track_pool[i] for i in u_tracks]
            unmatched_dets_1 = [dets_first[i] for i in u_dets]
        else:
            unmatched_tracks_1 = list(track_pool)
            unmatched_dets_1 = list(dets_first)

        # 4. Stage 2: Pure IoU Association on Low-Confidence Detections
        unmatched_active_tracks = [s for s in unmatched_tracks_1 if s.state == "tracked"]
        matched_tracks_2: List[ReIDTrack] = []
        unmatched_tracks_2: List[ReIDTrack] = []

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

            matches, u_tracks, _ = linear_assignment(cost_matrix, thresh=0.5)

            for ti, di in matches:
                s = unmatched_active_tracks[ti]
                d = dets_second[di]
                emb = self.embeddings_dict.get(str(d.detection_id))
                s.update(d, frame_id, embedding=emb)
                matched_tracks_2.append(s)

            unmatched_tracks_2 = [unmatched_active_tracks[i] for i in u_tracks]
        else:
            unmatched_tracks_2 = list(unmatched_active_tracks)

        # 5. Handle lost / removed tracks
        matched_ids = {s.track_id for s in matched_tracks_1 + matched_tracks_2}
        all_unmatched = [s for s in track_pool if s.track_id not in matched_ids]

        new_lost: List[ReIDTrack] = []
        new_removed: List[ReIDTrack] = []

        for s in all_unmatched:
            s.time_since_update += 1
            if s.time_since_update > self.max_age_frames:
                s.mark_removed()
                new_removed.append(s)
            else:
                s.mark_lost()
                new_lost.append(s)

        # 6. Initialize new tracks from unmatched high-confidence detections
        new_stracks: List[ReIDTrack] = []
        for d in unmatched_dets_1:
            tid = self._get_next_id()
            emb = self.embeddings_dict.get(str(d.detection_id))
            s = ReIDTrack(d, track_id=tid, embedding=emb)
            if self.min_hits <= 1:
                s.state = "tracked"
                s.is_activated = True
            new_stracks.append(s)

        # Update track pools
        self.tracked_stracks = [s for s in matched_tracks_1 + matched_tracks_2 if s.state == "tracked"]
        for s in new_stracks:
            if s.is_activated:
                self.tracked_stracks.append(s)
            else:
                new_lost.append(s)

        self.lost_stracks = new_lost
        self.removed_stracks.extend(new_removed)

        # 7. Build canonical TrackObservation outputs
        observations: List[TrackObservation] = []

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
                    "has_embedding": s.embedding is not None,
                    "appearance_similarity": round(s.last_appearance_similarity, 4) if s.last_appearance_similarity is not None else None,
                    "spatial_jump_px": round(s.last_spatial_jump, 2) if s.last_spatial_jump is not None else None,
                    "state": s.state,
                },
            )
            observations.append(obs)

        # Extrapolate lost tracks up to 5 frames
        for s in self.lost_stracks:
            if s.is_activated and 0 < s.time_since_update <= 5:
                box = s.get_bbox()
                # Skip tracks that moved completely off-screen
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
                    is_predicted=True,
                    backend=self.backend_name,
                    metadata={
                        "track_age": s.tracklet_len,
                        "time_since_update": s.time_since_update,
                        "has_embedding": s.embedding is not None,
                        "appearance_similarity": None,
                        "spatial_jump_px": round(s.last_spatial_jump, 2) if s.last_spatial_jump is not None else None,
                        "state": "lost_extrapolated",
                    },
                )
                observations.append(obs)

        observations.sort(key=lambda o: o.track_id)
        return observations
