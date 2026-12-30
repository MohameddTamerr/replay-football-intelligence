"""Baseline C: Identity-Aware Multi-Object Tracker integrating OSNet MSMT17 ReID,

kit color consistency, and Stage 2 pitch-coordinate physical motion gating.
"""

from __future__ import annotations
import collections
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from replay.schemas.common import PixelBoundingBox
from replay.schemas.perception import DetectionItem, TrackObservation
from replay.tracking.base import BaseTracker
from replay.tracking.cmc import CameraMotionCompensator
from replay.tracking.config import TrackingConfig
from replay.tracking.kalman import KalmanBoxTracker
from replay.tracking.kit_descriptor import bhattacharyya_distance
from replay.tracking.matching import box_iou_matrix, is_class_compatible, linear_assignment
from replay.tracking.pitch_gating import PitchMotionGater


class IdentityTrack:
    """Track representation maintaining spatial Kalman state, specialized OSNet ReID,

    kit color histogram, and pitch coordinates.
    """

    def __init__(
        self,
        detection: DetectionItem,
        track_id: int,
        reid_embedding: Optional[np.ndarray] = None,
        kit_descriptor: Optional[np.ndarray] = None,
        pitch_pos: Optional[Tuple[float, float]] = None,
    ):
        self.track_id = track_id
        self.class_name = detection.class_name
        self.role_hint = detection.role_hint
        xyxy = detection.bbox.to_xyxy() if hasattr(detection.bbox, "to_xyxy") else [
            detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2
        ]
        self.kalman = KalmanBoxTracker(xyxy)
        self.last_detection_bbox: Optional[list[float]] = list(xyxy)
        self.player_id: Optional[str] = None
        self.state = "tentative"
        self.is_activated = False
        self.score = detection.confidence
        self.tracklet_len = 0
        self.start_frame = detection.frame_id
        self.frame_id = detection.frame_id
        self.time_since_update = 0
        self.detection_id = detection.detection_id
        self.metadata = dict(detection.metadata)

        # Specialized ReID embedding (512-dim L2 normalized)
        self.reid_embedding = reid_embedding.copy() if reid_embedding is not None else None
        # Kit color descriptor (32-dim normalized torso color histogram)
        self.kit_descriptor = kit_descriptor.copy() if kit_descriptor is not None else None
        # Pitch coordinates (meters)
        self.pitch_pos = pitch_pos

        self.alpha_reid = 0.90
        self.alpha_kit = 0.90

        # Diagnostics and sanity metrics
        self.appearance_similarities: List[float] = []
        self.kit_distances: List[float] = []
        self.spatial_jumps_px: List[float] = []
        self.pitch_jumps_m: List[float] = []
        self.last_appearance_similarity: Optional[float] = None
        self.last_kit_distance: Optional[float] = None
        self.last_spatial_jump: Optional[float] = None

        cx = (xyxy[0] + xyxy[2]) / 2.0
        cy = (xyxy[1] + xyxy[3]) / 2.0
        self.last_center = (float(cx), float(cy))

        # Role consensus voting with spatial goalkeeper gating
        self.class_votes = collections.Counter()
        initial_role = detection.class_name
        # Spatial Rule: Only allow goalkeeper if physically in goal zone (|X| >= 32m)
        if initial_role == "goalkeeper" and pitch_pos is not None and abs(pitch_pos[0]) < 32.0:
            initial_role = "player"
            self.class_name = "player"
        self.class_votes[initial_role] += 2

    def get_velocity(self) -> Tuple[float, float]:
        """Return Kalman velocity (vx, vy) in pixels/frame."""
        return (float(self.kalman.x[4, 0]), float(self.kalman.x[5, 0]))

    def predict(self) -> list[float]:
        return self.kalman.predict()

    def update(
        self,
        detection: DetectionItem,
        frame_id: int,
        reid_embedding: Optional[np.ndarray] = None,
        kit_descriptor: Optional[np.ndarray] = None,
        pitch_pos: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.time_since_update = 0
        self.score = detection.confidence
        self.detection_id = detection.detection_id

        # Spatial Goalkeeper Rule: Outfield player in midfield can NEVER flip to goalkeeper!
        is_in_goal_zone = (pitch_pos is not None and abs(pitch_pos[0]) >= 32.0)
        det_cls = detection.class_name
        if det_cls == "goalkeeper":
            if is_in_goal_zone:
                self.class_votes["goalkeeper"] += 2
            else:
                self.class_votes["player"] += 3
        elif det_cls == "referee":
            self.class_votes["referee"] += 2
        else:
            self.class_votes["player"] += 2

        top_class = self.class_votes.most_common(1)[0][0]
        if top_class == "goalkeeper" and not is_in_goal_zone:
            self.class_name = "player"
        else:
            self.class_name = top_class

        if detection.role_hint:
            self.role_hint = detection.role_hint

        xyxy = detection.bbox.to_xyxy() if hasattr(detection.bbox, "to_xyxy") else [
            detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2
        ]
        self.kalman.update(xyxy)
        self.last_detection_bbox = list(xyxy)

        # Image-space jump
        cx = (xyxy[0] + xyxy[2]) / 2.0
        cy = (xyxy[1] + xyxy[3]) / 2.0
        if self.last_center is not None:
            jump = float(np.hypot(cx - self.last_center[0], cy - self.last_center[1]))
            self.last_spatial_jump = jump
            self.spatial_jumps_px.append(jump)
        self.last_center = (cx, cy)

        # Pitch-space jump
        if pitch_pos is not None and self.pitch_pos is not None:
            p_jump = float(np.hypot(pitch_pos[0] - self.pitch_pos[0], pitch_pos[1] - self.pitch_pos[1]))
            self.pitch_jumps_m.append(p_jump)
        if pitch_pos is not None:
            self.pitch_pos = pitch_pos

        # Update specialized ReID embedding
        if reid_embedding is not None:
            if self.reid_embedding is None:
                self.reid_embedding = reid_embedding.copy()
            else:
                sim = float(np.dot(self.reid_embedding, reid_embedding))
                self.last_appearance_similarity = sim
                self.appearance_similarities.append(sim)

                updated = self.alpha_reid * self.reid_embedding + (1.0 - self.alpha_reid) * reid_embedding
                norm = np.linalg.norm(updated)
                self.reid_embedding = updated / max(1e-7, norm)

        # Update kit color descriptor
        if kit_descriptor is not None:
            if self.kit_descriptor is None:
                self.kit_descriptor = kit_descriptor.copy()
            else:
                k_dist = bhattacharyya_distance(self.kit_descriptor, kit_descriptor)
                self.last_kit_distance = k_dist
                self.kit_distances.append(k_dist)

                updated_k = self.alpha_kit * self.kit_descriptor + (1.0 - self.alpha_kit) * kit_descriptor
                sum_k = np.sum(updated_k)
                self.kit_descriptor = updated_k / max(1e-6, sum_k)

        self.state = "tracked"
        self.is_activated = True

    def mark_lost(self) -> None:
        self.state = "lost"

    def mark_removed(self) -> None:
        self.state = "removed"

    def get_bbox(self) -> list[float]:
        if self.time_since_update == 0 and self.last_detection_bbox is not None:
            return list(self.last_detection_bbox)
        return self.kalman.get_state()


class IdentityAwareTracker(BaseTracker):
    """Baseline C: High-fidelity identity tracker with specialized ReID, kit consistency, and pitch motion gating."""

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.15,
        max_reid_dist: float = 0.40,
        max_kit_dist: float = 0.35,          # Hard kit color mismatch threshold (e.g. green vs white)
        max_pitch_jump_m: float = 2.5,       # Hard physical pitch displacement gate (meters/frame)
        max_spatial_jump_px: float = 120.0,  # Image-space maximum displacement per frame (pixels)
        weight_motion: float = 0.30,
        weight_reid: float = 0.45,
        weight_kit: float = 0.25,
        max_age_frames: int = 40,
        reid_gallery_max_age_frames: int = 150,
        extrapolate_lost_frames: int = 3,
        min_hits: int = 2,
        calibration_path: Optional[str] = None,
        backend_name: str = "identity_aware_tracker",
        config: Optional[TrackingConfig] = None,
    ):
        super().__init__(backend_name=backend_name)
        if config is not None:
            self.config = config
            self.high_thresh = config.high_thresh
            self.low_thresh = config.low_thresh
            self.max_reid_dist = config.max_reid_dist
            self.max_kit_dist = config.max_kit_dist
            self.max_pitch_jump_m = config.max_pitch_jump_m
            self.max_spatial_jump_px = config.max_spatial_jump_px
            self.w_motion = config.weight_motion
            self.w_reid = config.weight_reid
            self.w_kit = config.weight_kit
            self.max_age_frames = config.max_age_frames
            self.reid_gallery_max_age_frames = config.reid_gallery_max_age_frames
            self.extrapolate_lost_frames = config.extrapolate_lost_frames
            self.min_hits = config.min_hits
        else:
            self.config = TrackingConfig(
                high_thresh=high_thresh,
                low_thresh=low_thresh,
                max_reid_dist=max_reid_dist,
                max_kit_dist=max_kit_dist,
                max_pitch_jump_m=max_pitch_jump_m,
                max_spatial_jump_px=max_spatial_jump_px,
                weight_motion=weight_motion,
                weight_reid=weight_reid,
                weight_kit=weight_kit,
                max_age_frames=max_age_frames,
                reid_gallery_max_age_frames=reid_gallery_max_age_frames,
                extrapolate_lost_frames=extrapolate_lost_frames,
                min_hits=min_hits,
            )
            self.high_thresh = high_thresh
            self.low_thresh = low_thresh
            self.max_reid_dist = max_reid_dist
            self.max_kit_dist = max_kit_dist
            self.max_pitch_jump_m = max_pitch_jump_m
            self.max_spatial_jump_px = max_spatial_jump_px
            self.w_motion = weight_motion
            self.w_reid = weight_reid
            self.w_kit = weight_kit
            self.max_age_frames = max_age_frames
            self.reid_gallery_max_age_frames = reid_gallery_max_age_frames
            self.extrapolate_lost_frames = extrapolate_lost_frames
            self.min_hits = min_hits

        self.cmc = CameraMotionCompensator(max_features=self.config.cmc_max_features)
        self.pitch_gater = PitchMotionGater(
            calibration_json_path=calibration_path,
            max_jump_meters_per_frame=self.max_pitch_jump_m,
        )

        self.tracked_stracks: List[IdentityTrack] = []
        self.lost_stracks: List[IdentityTrack] = []
        self.removed_stracks: List[IdentityTrack] = []
        self._next_id: int = 2
        self.frame_id: int = 0
        self.embeddings_dict: Dict[str, np.ndarray] = {}
        self.kit_descriptors_dict: Dict[str, np.ndarray] = {}

    def _get_next_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def set_embeddings(
        self,
        embeddings_dict: Dict[str, np.ndarray],
        kit_descriptors_dict: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """Inject pre-extracted specialized ReID vectors and kit color descriptors."""
        self.embeddings_dict = embeddings_dict
        if kit_descriptors_dict:
            self.kit_descriptors_dict = kit_descriptors_dict

    def init_tracker(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize tracker configuration."""
        if config:
            self.high_thresh = config.get("high_thresh", self.high_thresh)
            self.low_thresh = config.get("low_thresh", self.low_thresh)
            self.max_reid_dist = config.get("max_reid_dist", self.max_reid_dist)
            self.max_kit_dist = config.get("max_kit_dist", self.max_kit_dist)
            self.max_pitch_jump_m = config.get("max_pitch_jump_m", self.max_pitch_jump_m)
            self.max_spatial_jump_px = config.get("max_spatial_jump_px", self.max_spatial_jump_px)

    def reset(self) -> None:
        self.tracked_stracks = []
        self.lost_stracks = []
        self.removed_stracks = []
        self._next_id = 2
        self.frame_id = 0
        self.cmc.reset()

    def update(
        self,
        detections: List[DetectionItem],
        frame: Optional[Any] = None,
        frame_id: int = 0,
        timestamp_ms: int = 0,
        homography_i2p: Optional[np.ndarray] = None,
    ) -> List[TrackObservation]:
        """Process one frame with multi-cue cost, camera motion compensation, and strict gating."""
        self.frame_id = frame_id

        # Split high and low confidence detections
        dets_first: List[DetectionItem] = []
        dets_second: List[DetectionItem] = []
        for d in detections:
            if d.confidence >= self.high_thresh:
                dets_first.append(d)
            elif d.confidence >= self.low_thresh:
                dets_second.append(d)

        # Camera Motion Compensation (CMC) using sub-millisecond homography if available
        M = self.cmc.compute_motion(curr_frame=frame, h_i2p_curr=homography_i2p)
        if self.config.enable_cmc and M is not None:
            for s in self.tracked_stracks:
                s.kalman.apply_camera_motion(M)
            for s in self.lost_stracks:
                s.kalman.apply_camera_motion(M)

        # Kalman predict all active and lost tracks
        for s in self.tracked_stracks:
            s.predict()
        for s in self.lost_stracks:
            s.predict()

        track_pool = [s for s in self.tracked_stracks if s.state == "tracked"] + self.lost_stracks

        # Project candidate detections to pitch coordinates
        dets_pitch: Dict[str, Optional[Tuple[float, float]]] = {}
        for d in dets_first + dets_second:
            dets_pitch[d.detection_id] = self.pitch_gater.project_bottom_center_to_pitch(d.bbox, frame_id)

        # -------------------------------------------------------------------------
        # 1. Multi-Cue Association on High-Confidence Detections
        # -------------------------------------------------------------------------
        matched_tracks_1: List[IdentityTrack] = []
        unmatched_tracks_1: List[IdentityTrack] = []
        unmatched_dets_1: List[DetectionItem] = []

        if len(track_pool) > 0 and len(dets_first) > 0:
            # Use Kalman-predicted boxes for the current frame to account for movement and camera motion
            track_boxes = [s.kalman.get_state() for s in track_pool]
            det_boxes = [
                d.bbox.to_xyxy() if hasattr(d.bbox, "to_xyxy") else [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]
                for d in dets_first
            ]
            ious = box_iou_matrix(track_boxes, det_boxes)
            cost_motion = 1.0 - ious

            n_t = len(track_pool)
            n_d = len(dets_first)
            cost_matrix = np.ones((n_t, n_d), dtype=np.float32)

            for ti, s in enumerate(track_pool):
                for di, d in enumerate(dets_first):
                    # Hard Gate 1: Class Compatibility (players/GK compatible, referee isolated, ball separate)
                    if not is_class_compatible(s.class_name, d.class_name):
                        cost_matrix[ti, di] = 1.0
                        continue

                    # Hard Gate 1b: Goalkeeper Spatial Confinement
                    # A goalkeeper can NEVER teleport to midfield, and an outfield player in midfield cannot teleport to goal!
                    d_pitch = dets_pitch.get(d.detection_id)
                    previous_pitch = (s.pitch_pos if self.pitch_gater.allows_pitch_association(s.frame_id, frame_id)
                                      else None)
                    if s.class_name == "goalkeeper":
                        if d_pitch is not None and abs(d_pitch[0]) < 28.0:
                            cost_matrix[ti, di] = 1.0
                            continue
                    elif s.class_name == "player":
                        if previous_pitch is not None and abs(previous_pitch[0]) < 25.0:
                            if d_pitch is not None and abs(d_pitch[0]) >= 34.0:
                                cost_matrix[ti, di] = 1.0
                                continue

                    # Hard Gate 2: Kit Color Compatibility (Prevents Green <-> White identity swap)
                    det_kit = self.kit_descriptors_dict.get(str(d.detection_id))
                    kit_dist = 0.0
                    if s.kit_descriptor is not None and det_kit is not None:
                        kit_dist = bhattacharyya_distance(s.kit_descriptor, det_kit)
                        if kit_dist > self.max_kit_dist:
                            # FORBIDDEN MATCH: cross-team identity swap completely rejected!
                            cost_matrix[ti, di] = 1.0
                            continue

                    # Hard Gate 3: Pitch-Coordinate Physical Feasibility
                    frame_gap = max(1, frame_id - s.frame_id)
                    if not self.pitch_gater.is_displacement_physically_possible(previous_pitch, d_pitch, frame_gap=frame_gap):
                        # FORBIDDEN MATCH: physically impossible teleportation rejected!
                        cost_matrix[ti, di] = 1.0
                        continue

                    # Hard Gate 4: Image-Space Spatial Displacement Gate
                    # Prevents impossible cross-pitch teleportation when IoU is zero
                    cx_t = (track_boxes[ti][0] + track_boxes[ti][2]) / 2.0
                    cy_t = (track_boxes[ti][1] + track_boxes[ti][3]) / 2.0
                    cx_d = (det_boxes[di][0] + det_boxes[di][2]) / 2.0
                    cy_d = (det_boxes[di][1] + det_boxes[di][3]) / 2.0
                    dist_px = float(np.hypot(cx_d - cx_t, cy_d - cy_t))

                    max_allowed_px = self.max_spatial_jump_px * math.sqrt(frame_gap)
                    if cost_motion[ti, di] >= 0.99 and dist_px > max_allowed_px:
                        cost_matrix[ti, di] = 1.0
                        continue

                    # Directional Motion Momentum (Anti-Swap Gate for crossing players)
                    vx, vy = s.get_velocity()
                    speed = math.hypot(vx, vy)
                    dx = cx_d - s.last_center[0]
                    dy = cy_d - s.last_center[1]
                    disp = math.hypot(dx, dy)

                    motion_dir_penalty = 0.0
                    if speed >= 1.2 and disp >= 2.0:
                        cos_theta = (vx * dx + vy * dy) / (speed * disp)
                        if cos_theta < -0.15:
                            # Candidate requires unnatural 180-degree momentum reversal!
                            # Heavily penalize to prevent cross-track swapping when two players cross paths
                            motion_dir_penalty = 0.45 * abs(cos_theta)
                        elif cos_theta > 0.45:
                            # Candidate continues along the player's true velocity trajectory
                            motion_dir_penalty = -0.08

                    dist_to_kalman = math.hypot(cx_d - cx_t, cy_d - cy_t)
                    if dist_to_kalman < 14.0:
                        motion_dir_penalty -= 0.05

                    # Multi-Cue Fusion Cost
                    c_mot = float(cost_motion[ti, di])
                    c_reid = 0.5
                    det_emb = self.embeddings_dict.get(str(d.detection_id))
                    has_reid = (s.reid_embedding is not None and det_emb is not None)
                    has_kit = (s.kit_descriptor is not None and det_kit is not None)

                    if has_reid and has_kit:
                        cos_sim = float(np.dot(s.reid_embedding, det_emb))
                        c_reid = max(0.0, min(1.0, (1.0 - cos_sim) / 2.0))
                        if c_reid > self.max_reid_dist:
                            cost_matrix[ti, di] = 1.0
                            continue
                        fused_cost = (
                            self.w_motion * c_mot
                            + self.w_reid * c_reid
                            + self.w_kit * kit_dist
                            + motion_dir_penalty
                        )
                    elif has_kit:
                        # Normalize motion and kit weights when ReID vector is absent
                        w_tot = self.w_motion + self.w_kit
                        w_m = self.w_motion / w_tot
                        w_k = self.w_kit / w_tot
                        fused_cost = w_m * c_mot + w_k * kit_dist + motion_dir_penalty
                    else:
                        fused_cost = c_mot + motion_dir_penalty

                    cost_matrix[ti, di] = max(0.0, min(1.0, fused_cost))

            # Linear assignment with threshold
            matches, u_tracks, u_dets = linear_assignment(cost_matrix, thresh=0.65)

            for ti, di in matches:
                s = track_pool[ti]
                d = dets_first[di]
                emb = self.embeddings_dict.get(str(d.detection_id))
                kit = self.kit_descriptors_dict.get(str(d.detection_id))
                p_pos = dets_pitch.get(d.detection_id)
                s.update(d, frame_id, reid_embedding=emb, kit_descriptor=kit, pitch_pos=p_pos)
                matched_tracks_1.append(s)

            unmatched_tracks_1 = [track_pool[i] for i in u_tracks]
            unmatched_dets_1 = [dets_first[i] for i in u_dets]
        else:
            unmatched_tracks_1 = list(track_pool)
            unmatched_dets_1 = list(dets_first)

        # -------------------------------------------------------------------------
        # 2. Stage 2: Association on Low-Confidence Detections with Kit Gating
        # -------------------------------------------------------------------------
        unmatched_active_tracks = [s for s in unmatched_tracks_1 if s.state == "tracked"]
        matched_tracks_2: List[IdentityTrack] = []
        unmatched_tracks_2: List[IdentityTrack] = []

        if len(unmatched_active_tracks) > 0 and len(dets_second) > 0:
            track_boxes = [s.kalman.get_state() for s in unmatched_active_tracks]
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
                        continue

                    # Goalkeeper spatial confinement in stage 2
                    d_pitch = dets_pitch.get(d.detection_id)
                    if s.class_name == "goalkeeper" and d_pitch is not None and abs(d_pitch[0]) < 30.0:
                        cost_matrix[ti, di] = 1.0
                        continue

                    # Enforce kit gating even on low confidence detections
                    det_kit = self.kit_descriptors_dict.get(str(d.detection_id))
                    if s.kit_descriptor is not None and det_kit is not None:
                        if bhattacharyya_distance(s.kit_descriptor, det_kit) > self.max_kit_dist:
                            cost_matrix[ti, di] = 1.0
                            continue

                    # Enforce spatial jump constraint on low confidence detections
                    cx_t = (track_boxes[ti][0] + track_boxes[ti][2]) / 2.0
                    cy_t = (track_boxes[ti][1] + track_boxes[ti][3]) / 2.0
                    cx_d = (det_boxes[di][0] + det_boxes[di][2]) / 2.0
                    cy_d = (det_boxes[di][1] + det_boxes[di][3]) / 2.0
                    dist_px = float(np.hypot(cx_d - cx_t, cy_d - cy_t))
                    if dist_px > self.max_spatial_jump_px:
                        cost_matrix[ti, di] = 1.0
                        continue

            matches, u_tracks, _ = linear_assignment(cost_matrix, thresh=0.50)

            for ti, di in matches:
                s = unmatched_active_tracks[ti]
                d = dets_second[di]
                emb = self.embeddings_dict.get(str(d.detection_id))
                kit = self.kit_descriptors_dict.get(str(d.detection_id))
                p_pos = dets_pitch.get(d.detection_id)
                s.update(d, frame_id, reid_embedding=emb, kit_descriptor=kit, pitch_pos=p_pos)
                matched_tracks_2.append(s)

            unmatched_tracks_2 = [unmatched_active_tracks[i] for i in u_tracks]
        else:
            unmatched_tracks_2 = list(unmatched_active_tracks)

        # -------------------------------------------------------------------------
        # 3. Track Lifecycle Management
        # -------------------------------------------------------------------------
        matched_ids = {s.track_id for s in matched_tracks_1 + matched_tracks_2}
        all_unmatched = [s for s in track_pool if s.track_id not in matched_ids]

        new_lost: List[IdentityTrack] = []
        new_removed: List[IdentityTrack] = []

        for s in all_unmatched:
            s.time_since_update += 1
            if s.time_since_update > self.reid_gallery_max_age_frames:
                s.mark_removed()
                new_removed.append(s)
            else:
                s.mark_lost()
                new_lost.append(s)

        # 4. Initialize New Tracks from High-Confidence Unmatched Detections
        new_stracks: List[IdentityTrack] = []
        for d in unmatched_dets_1:
            d_box = d.bbox.to_xyxy() if hasattr(d.bbox, "to_xyxy") else [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]
            d_cx = (d_box[0] + d_box[2]) / 2.0
            d_cy = (d_box[1] + d_box[3]) / 2.0
            d_area = max(1.0, (d_box[2] - d_box[0]) * (d_box[3] - d_box[1]))

            # Reject candidate if it overlaps with an active or recent track (preventing duplicate tracks on same person)
            is_dup = False
            pool_check = matched_tracks_1 + matched_tracks_2 + [l for l in self.lost_stracks if l.time_since_update <= 15]
            for s in pool_check:
                s_box = s.kalman.get_state()
                s_cx = (s_box[0] + s_box[2]) / 2.0
                s_cy = (s_box[1] + s_box[3]) / 2.0
                if math.hypot(d_cx - s_cx, d_cy - s_cy) < 28.0:
                    is_dup = True
                    break
                ix1 = max(d_box[0], s_box[0])
                iy1 = max(d_box[1], s_box[1])
                ix2 = min(d_box[2], s_box[2])
                iy2 = min(d_box[3], s_box[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    s_area = max(1.0, (s_box[2] - s_box[0]) * (s_box[3] - s_box[1]))
                    if (inter_area / min(d_area, s_area)) > 0.40:
                        is_dup = True
                        break
            if is_dup:
                continue

            # Limit total active tracks to real pitch capacity (22 players + officials)
            if len(self.tracked_stracks) >= 24:
                continue

            tid = self._get_next_id()
            emb = self.embeddings_dict.get(str(d.detection_id))
            kit = self.kit_descriptors_dict.get(str(d.detection_id))
            p_pos = dets_pitch.get(d.detection_id)
            tr = IdentityTrack(
                detection=d,
                track_id=tid,
                reid_embedding=emb,
                kit_descriptor=kit,
                pitch_pos=p_pos,
            )
            # Initial frames (0-5): immediate activation for pitch players
            # Subsequent frames: require high confidence (>= 0.65) for immediate activation
            if frame_id <= 5 or d.confidence >= 0.65:
                tr.is_activated = True
                tr.state = "tracked"
            new_stracks.append(tr)

        # Update track pools
        self.tracked_stracks = [s for s in matched_tracks_1 + matched_tracks_2 if s.state == "tracked"]
        for s in new_stracks:
            if s.is_activated:
                self.tracked_stracks.append(s)
            else:
                new_lost.append(s)

        self.lost_stracks = new_lost
        self.removed_stracks.extend(new_removed)

        # -------------------------------------------------------------------------
        # 5. Output Canonical TrackObservations
        # -------------------------------------------------------------------------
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
                    "player_id": s.player_id or f"P{s.track_id:03d}",
                    "has_reid": s.reid_embedding is not None,
                    "has_kit": s.kit_descriptor is not None,
                    "appearance_similarity": round(s.last_appearance_similarity, 4) if s.last_appearance_similarity is not None else None,
                    "kit_distance": round(s.last_kit_distance, 4) if s.last_kit_distance is not None else None,
                    "spatial_jump_px": round(s.last_spatial_jump, 2) if s.last_spatial_jump is not None else None,
                    "pitch_pos": [round(s.pitch_pos[0], 2), round(s.pitch_pos[1], 2)] if s.pitch_pos else None,
                    "state": s.state,
                },
            )
            observations.append(obs)

        # Extrapolate lost tracks up to extrapolate_lost_frames (default 3 frames)
        for s in self.lost_stracks:
            if s.is_activated and 0 < s.time_since_update <= self.extrapolate_lost_frames:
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
                    is_predicted=True,
                    backend=self.backend_name,
                    metadata={
                        "track_age": s.tracklet_len,
                        "time_since_update": s.time_since_update,
                        "player_id": s.player_id or f"P{s.track_id:03d}",
                        "has_reid": s.reid_embedding is not None,
                        "has_kit": s.kit_descriptor is not None,
                        "appearance_similarity": None,
                        "kit_distance": None,
                        "spatial_jump_px": round(s.last_spatial_jump, 2) if s.last_spatial_jump is not None else None,
                        "pitch_pos": [round(s.pitch_pos[0], 2), round(s.pitch_pos[1], 2)] if s.pitch_pos else None,
                        "state": "lost_extrapolated",
                    },
                )
                observations.append(obs)

        observations.sort(key=lambda o: o.track_id)
        return observations
