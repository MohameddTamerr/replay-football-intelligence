"""Football-aware event identity verification for broadcast replays.

Verifies that high-DINOv2 similarity candidate pairs depict the same physical
football event, distinguishing true replays from generic stadium/pitch appearance.

Enforces:
1. Static Background Suppression:
   Identifies and suppresses inliers on static pitch lines, grass, and advertising boards.
   Requires verified correspondence on dynamic player/foreground regions.
2. Player-Configuration Fingerprint:
   Extracts player centroids and compares 2D spatial distribution and clustering.
3. Motion Consistency:
   Verifies sequence-level movement pattern and action progression direction.
4. Multi-Signal Event Identity Score:
   Provides distinct auditable signals: scene_similarity, temporal_alignment,
   dynamic_region_similarity, player_configuration_similarity, motion_consistency,
   static_background_match_ratio, ball_action_consistency, clock_consistency.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.schemas import BroadcastSegment

logger = logging.getLogger("broadcast.local_verifier")


@dataclass
class FramePairVerification:
    """Verification metric for a single matched frame pair."""
    candidate_frame: int
    source_frame: int
    passed: bool
    good_matches_count: int
    total_inliers: int
    dynamic_inliers: int
    static_inliers: int
    static_background_ratio: float
    inlier_ratio: float
    player_configuration_similarity: float
    rejection_reason: Optional[str] = None

    @property
    def inlier_count(self) -> int:
        """Alias for total_inliers."""
        return self.total_inliers


@dataclass
class ReplayVerificationResult:
    """Comprehensive football-aware second-stage verification outcome."""
    candidate_segment_id: str
    source_segment_id: str
    verification_status: str  # "CONFIRMED_REPLAY", "REJECTED_FALSE_MATCH", "AMBIGUOUS_CANDIDATE"
    is_confirmed: bool

    # Auditable multi-signal scores
    scene_similarity: float = 0.0
    temporal_alignment: float = 0.0
    dynamic_region_similarity: float = 0.0
    player_configuration_similarity: float = 0.0
    motion_consistency: float = 0.0
    static_background_match_ratio: float = 1.0
    dynamic_inlier_count: int = 0
    total_inliers: int = 0
    ball_action_consistency: Optional[float] = None
    clock_consistency: Optional[float] = None

    verified_pairs_count: int = 0
    total_pairs_tested: int = 0
    pair_details: List[FramePairVerification] = field(default_factory=list)
    rejection_reason: Optional[str] = None
    evidence_provenance: Dict[str, Any] = field(default_factory=dict)


def extract_players_and_foreground_mask(
    frame: np.ndarray,
) -> Tuple[List[Tuple[int, int, int, int, int, int]], np.ndarray, np.ndarray]:
    """Detect player blobs and build dynamic foreground mask within active pitch area.

    Returns:
        (players, player_mask, pitch_mask)
        where players is a list of (bx, by, bw, bh, cx, cy).
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 35, 35], dtype=np.uint8)
    upper_green = np.array([85, 255, 255], dtype=np.uint8)
    pitch_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Spatial bounds: exclude stands/ads at top 18% and ticker at bottom 6%
    pitch_mask[:int(h * 0.18), :] = 0
    pitch_mask[int(h * 0.94):, :] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    pitch_clean = cv2.morphologyEx(pitch_mask, cv2.MORPH_CLOSE, kernel)
    non_pitch = cv2.bitwise_not(pitch_clean)
    non_pitch[:int(h * 0.18), :] = 0
    non_pitch[int(h * 0.94):, :] = 0

    contours, _ = cv2.findContours(non_pitch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    players = []
    min_area = (h * w) * 0.00005
    max_area = (h * w) * 0.04

    player_mask = np.zeros((h, w), dtype=np.uint8)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area < area < max_area:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            aspect = bh / float(max(1, bw))
            if 1.1 < aspect < 5.0 and bh > 12:
                cx, cy = bx + bw // 2, by + bh // 2
                players.append((bx, by, bw, bh, cx, cy))
                # Dilate player bbox slightly to include jersey/limbs
                cv2.rectangle(
                    player_mask,
                    (max(0, bx - 6), max(0, by - 6)),
                    (min(w, bx + bw + 6), min(h, by + bh + 6)),
                    255,
                    -1,
                )

    return players, player_mask, pitch_mask


def compute_player_configuration_similarity(
    players_cand: List[Tuple[int, int, int, int, int, int]],
    players_src: List[Tuple[int, int, int, int, int, int]],
    frame_shape: Tuple[int, int],
) -> float:
    """Compare 2D spatial arrangement of player centroids across active pitch area."""
    h, w = frame_shape[:2]
    if not players_cand and not players_src:
        return 1.0
    if not players_cand or not players_src:
        return 0.0

    # 4x4 spatial density grid over play area
    grid_c = np.zeros((4, 4), dtype=np.float32)
    grid_s = np.zeros((4, 4), dtype=np.float32)

    play_h = h * 0.76  # from 0.18*h to 0.94*h

    for p in players_cand:
        gx = min(3, max(0, int((p[4] / float(w)) * 4)))
        gy = min(3, max(0, int(((p[5] - h * 0.18) / float(play_h)) * 4)))
        grid_c[gy, gx] += 1.0

    for p in players_src:
        gx = min(3, max(0, int((p[4] / float(w)) * 4)))
        gy = min(3, max(0, int(((p[5] - h * 0.18) / float(play_h)) * 4)))
        grid_s[gy, gx] += 1.0

    sum_c = np.sum(grid_c)
    sum_s = np.sum(grid_s)
    v_c = (grid_c / max(1.0, sum_c)).flatten()
    v_s = (grid_s / max(1.0, sum_s)).flatten()

    norm_c = np.linalg.norm(v_c)
    norm_s = np.linalg.norm(v_s)
    spatial_sim = float(np.dot(v_c, v_s) / (norm_c * norm_s)) if (norm_c > 0 and norm_s > 0) else 0.0

    # Player count ratio agreement
    count_c = len(players_cand)
    count_s = len(players_src)
    count_ratio = min(count_c, count_s) / float(max(1, max(count_c, count_s)))

    # Composite configuration similarity [0.0, 1.0]
    config_sim = round(0.70 * spatial_sim + 0.30 * count_ratio, 4)
    return config_sim


class LocalFeatureVerifier:
    """Football-aware event identity verifier enforcing dynamic content gates."""

    def __init__(
        self,
        config: Optional[BroadcastConfig] = None,
        min_dynamic_inliers: int = 8,
        max_static_background_ratio: float = 0.65,
        min_player_config_sim: float = 0.70,
        min_motion_consistency: float = 0.50,
        min_ordered_verified_pairs: int = 2,
    ):
        self.config = config or BroadcastConfig()
        self.min_dynamic_inliers = min_dynamic_inliers
        self.max_static_background_ratio = max_static_background_ratio
        self.min_player_config_sim = min_player_config_sim
        self.min_motion_consistency = min_motion_consistency
        self.min_ordered_verified_pairs = min_ordered_verified_pairs

    @staticmethod
    def create_spatial_guard_mask(height: int, width: int) -> np.ndarray:
        """Create mask isolating active play area, excluding stadium stands and tickers."""
        mask = np.zeros((height, width), dtype=np.uint8)
        y_start = int(height * 0.18)
        y_end = int(height * 0.94)
        x_start = int(width * 0.04)
        x_end = int(width * 0.96)
        mask[y_start:y_end, x_start:x_end] = 255
        return mask

    def verify_frame_pair(
        self,
        frame_cand: np.ndarray,
        frame_src: np.ndarray,
        cand_fid: int = 0,
        src_fid: int = 0,
    ) -> FramePairVerification:
        """Verify dynamic visual and player correspondence between two frames."""
        h, w = frame_cand.shape[:2]
        play_mask = self.create_spatial_guard_mask(h, w)

        # 1. Extract players and foreground masks
        p_cand, pmask_cand, _ = extract_players_and_foreground_mask(frame_cand)
        p_src, pmask_src, _ = extract_players_and_foreground_mask(frame_src)

        player_config_sim = compute_player_configuration_similarity(p_cand, p_src, (h, w))

        # 2. Local feature matching in active play area
        sift = cv2.SIFT_create(nfeatures=1000)
        kp_cand, des_cand = sift.detectAndCompute(frame_cand, play_mask)
        kp_src, des_src = sift.detectAndCompute(frame_src, play_mask)

        if des_cand is None or des_src is None or len(des_cand) < 15 or len(des_src) < 15:
            return FramePairVerification(
                candidate_frame=cand_fid,
                source_frame=src_fid,
                passed=False,
                good_matches_count=0,
                total_inliers=0,
                dynamic_inliers=0,
                static_inliers=0,
                static_background_ratio=1.0,
                inlier_ratio=0.0,
                player_configuration_similarity=player_config_sim,
                rejection_reason="Insufficient keypoints in play area",
            )

        bf = cv2.BFMatcher(cv2.NORM_L2)
        matches = bf.knnMatch(des_cand, des_src, k=2)
        good = [
            m for pair in matches if len(pair) == 2
            for m, n in [pair] if m.distance < 0.75 * n.distance
        ]

        if len(good) < 10:
            return FramePairVerification(
                candidate_frame=cand_fid,
                source_frame=src_fid,
                passed=False,
                good_matches_count=len(good),
                total_inliers=0,
                dynamic_inliers=0,
                static_inliers=0,
                static_background_ratio=1.0,
                inlier_ratio=0.0,
                player_configuration_similarity=player_config_sim,
                rejection_reason=f"Too few good SIFT matches ({len(good)} < 10)",
            )

        src_pts = np.float32([kp_cand[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_src[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 12.0)
        if inlier_mask is None:
            return FramePairVerification(
                candidate_frame=cand_fid,
                source_frame=src_fid,
                passed=False,
                good_matches_count=len(good),
                total_inliers=0,
                dynamic_inliers=0,
                static_inliers=0,
                static_background_ratio=1.0,
                inlier_ratio=0.0,
                player_configuration_similarity=player_config_sim,
                rejection_reason="Homography estimation failed",
            )

        inliers = [good[i] for i in range(len(good)) if inlier_mask[i][0] == 1]
        total_inliers = len(inliers)
        inlier_ratio = total_inliers / float(max(1, len(good)))

        # 3. Classify inliers into dynamic (player/foreground) vs static (pitch lines / grass)
        dynamic_inliers = 0
        static_inliers = 0
        for m in inliers:
            pt = kp_cand[m.queryIdx].pt
            x, y = int(pt[0]), int(pt[1])
            if 0 <= y < h and 0 <= x < w and pmask_cand[y, x] > 0:
                dynamic_inliers += 1
            else:
                static_inliers += 1

        static_bg_ratio = static_inliers / float(max(1, total_inliers))

        # Dynamic football verification conditions:
        # A) Sufficient inliers on actual player/foreground regions
        # B) Static background (pitch lines/ads) must not dominate
        # C) Player configuration similarity must meet minimum threshold
        has_dynamic_inliers = (dynamic_inliers >= self.min_dynamic_inliers)
        not_dominated_by_static = (static_bg_ratio <= self.max_static_background_ratio)
        has_config_match = (player_config_sim >= self.min_player_config_sim)

        passed = (has_dynamic_inliers and not_dominated_by_static and has_config_match)

        rejection = None
        if not passed:
            reasons = []
            if not has_dynamic_inliers:
                reasons.append(f"dynamic inliers ({dynamic_inliers} < {self.min_dynamic_inliers})")
            if not not_dominated_by_static:
                reasons.append(f"static background ratio ({static_bg_ratio:.2f} > {self.max_static_background_ratio:.2f})")
            if not has_config_match:
                reasons.append(f"player configuration similarity ({player_config_sim:.2f} < {self.min_player_config_sim:.2f})")
            rejection = "Failed dynamic verification: " + ", ".join(reasons)

        return FramePairVerification(
            candidate_frame=cand_fid,
            source_frame=src_fid,
            passed=passed,
            good_matches_count=len(good),
            total_inliers=total_inliers,
            dynamic_inliers=dynamic_inliers,
            static_inliers=static_inliers,
            static_background_ratio=round(static_bg_ratio, 4),
            inlier_ratio=round(inlier_ratio, 4),
            player_configuration_similarity=player_config_sim,
            rejection_reason=rejection,
        )

    def verify_replay_sequence(
        self,
        video_path: Union[str, Path],
        candidate_segment: BroadcastSegment,
        source_segment: BroadcastSegment,
        matched_frame_pairs: List[Tuple[int, int]],
        scene_similarity: float = 0.0,
        temporal_alignment: float = 0.0,
    ) -> ReplayVerificationResult:
        """Evaluate football-aware event identity across matched frame sequence."""
        if not matched_frame_pairs:
            return ReplayVerificationResult(
                candidate_segment_id=candidate_segment.segment_id,
                source_segment_id=source_segment.segment_id,
                verification_status="REJECTED_FALSE_MATCH",
                is_confirmed=False,
                rejection_reason="No candidate frame pairs to verify",
            )

        # Multi-frame sequence progression requirement
        source_fids = [sf for _, sf in matched_frame_pairs]
        unique_source_fids = sorted(list(set(source_fids)))
        if len(unique_source_fids) < 2:
            return ReplayVerificationResult(
                candidate_segment_id=candidate_segment.segment_id,
                source_segment_id=source_segment.segment_id,
                verification_status="REJECTED_FALSE_MATCH",
                is_confirmed=False,
                total_pairs_tested=len(matched_frame_pairs),
                rejection_reason="Single-frame match collapse: matched frames do not advance in time",
            )

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning("Could not open video for local verification: %s", video_path)
            return ReplayVerificationResult(
                candidate_segment_id=candidate_segment.segment_id,
                source_segment_id=source_segment.segment_id,
                verification_status="AMBIGUOUS_CANDIDATE",
                is_confirmed=False,
                total_pairs_tested=len(matched_frame_pairs),
                rejection_reason="Video open failed during verification",
            )

        pair_results: List[FramePairVerification] = []
        verified_pairs: List[Tuple[int, int]] = []

        cand_player_centroids: List[Tuple[float, float]] = []
        src_player_centroids: List[Tuple[float, float]] = []

        try:
            for cf, sf in matched_frame_pairs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, cf)
                ret_c, f_c = cap.read()
                cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
                ret_s, f_s = cap.read()

                if not ret_c or not ret_s:
                    pair_results.append(
                        FramePairVerification(
                            candidate_frame=cf,
                            source_frame=sf,
                            passed=False,
                            good_matches_count=0,
                            total_inliers=0,
                            dynamic_inliers=0,
                            static_inliers=0,
                            static_background_ratio=1.0,
                            inlier_ratio=0.0,
                            player_configuration_similarity=0.0,
                            rejection_reason="Frame read failure",
                        )
                    )
                    continue

                pair_res = self.verify_frame_pair(f_c, f_s, cand_fid=cf, src_fid=sf)
                pair_results.append(pair_res)
                if pair_res.passed:
                    verified_pairs.append((cf, sf))

                # Track centroid progression for motion consistency
                p_c, _, _ = extract_players_and_foreground_mask(f_c)
                p_s, _, _ = extract_players_and_foreground_mask(f_s)
                if p_c:
                    cand_player_centroids.append((float(np.mean([p[4] for p in p_c])), float(np.mean([p[5] for p in p_c]))))
                if p_s:
                    src_player_centroids.append((float(np.mean([p[4] for p in p_s])), float(np.mean([p[5] for p in p_s]))))

        finally:
            cap.release()

        # Motion consistency analysis
        motion_consistency = 0.50
        if len(cand_player_centroids) >= 2 and len(src_player_centroids) >= 2:
            disp_c = np.array(cand_player_centroids[-1]) - np.array(cand_player_centroids[0])
            disp_s = np.array(src_player_centroids[-1]) - np.array(src_player_centroids[0])
            norm_c = np.linalg.norm(disp_c)
            norm_s = np.linalg.norm(disp_s)
            if norm_c > 15.0 and norm_s > 15.0:
                dot = float(np.dot(disp_c, disp_s) / (norm_c * norm_s))
                motion_consistency = max(0.0, dot)
            else:
                # Static play / set piece
                motion_consistency = 0.80

        total_tested = len(pair_results)
        dynamic_inliers_list = [p.dynamic_inliers for p in pair_results]
        total_inliers_list = [p.total_inliers for p in pair_results]
        static_ratios = [p.static_background_ratio for p in pair_results]
        config_sims = [p.player_configuration_similarity for p in pair_results]

        mean_dyn_inliers = float(np.mean(dynamic_inliers_list)) if dynamic_inliers_list else 0.0
        mean_tot_inliers = float(np.mean(total_inliers_list)) if total_inliers_list else 0.0
        mean_static_ratio = float(np.mean(static_ratios)) if static_ratios else 1.0
        mean_config_sim = float(np.mean(config_sims)) if config_sims else 0.0

        # Temporal ordering check on verified pairs
        distinct_sources = set(sf for _, sf in verified_pairs)
        is_temporally_ordered = False
        if len(verified_pairs) >= self.min_ordered_verified_pairs and len(distinct_sources) >= 2:
            sorted_by_cand = sorted(verified_pairs, key=lambda x: x[0])
            src_steps = [sorted_by_cand[i+1][1] - sorted_by_cand[i][1] for i in range(len(sorted_by_cand)-1)]
            if all(step >= 0 for step in src_steps) and any(step > 0 for step in src_steps):
                is_temporally_ordered = True

        # Multi-signal evidence provenance dictionary
        provenance = {
            "scene_similarity": round(scene_similarity, 4),
            "temporal_alignment": round(temporal_alignment, 4),
            "player_configuration_similarity": round(mean_config_sim, 4),
            "motion_consistency": round(motion_consistency, 4),
            "static_background_match_ratio": round(mean_static_ratio, 4),
            "dynamic_inlier_count": int(round(mean_dyn_inliers)),
            "total_inlier_count": int(round(mean_tot_inliers)),
            "ball_action_evidence": "UNAVAILABLE",
            "clock_evidence": "UNAVAILABLE",
            "verified_pairs_count": len(verified_pairs),
            "total_pairs_tested": total_tested,
        }

        # Final Replay Policy Decision:
        # Replay may be CONFIRMED ONLY when multiple independent dynamic-football signals agree!
        if (
            is_temporally_ordered
            and mean_dyn_inliers >= self.min_dynamic_inliers
            and mean_static_ratio <= self.max_static_background_ratio
            and mean_config_sim >= self.min_player_config_sim
            and motion_consistency >= self.min_motion_consistency
        ):
            status = "CONFIRMED_REPLAY"
            is_confirmed = True
            rejection = None
        elif scene_similarity >= 0.75 and (mean_dyn_inliers >= 3 or mean_config_sim >= 0.50):
            # Borderline visual signals without strict dynamic confirmation -> AMBIGUOUS_CANDIDATE
            status = "AMBIGUOUS_CANDIDATE"
            is_confirmed = False
            rejection = (
                f"Suggestive scene similarity ({scene_similarity:.2f}) but failed dynamic verification gate "
                f"(dynamic inliers: {mean_dyn_inliers:.1f} < {self.min_dynamic_inliers}, "
                f"static ratio: {mean_static_ratio:.2f} > {self.max_static_background_ratio:.2f})"
            )
        else:
            status = "REJECTED_FALSE_MATCH"
            is_confirmed = False
            rejection = (
                f"Dominated by static background (static ratio {mean_static_ratio:.2f}) "
                f"with insufficient dynamic player inliers ({mean_dyn_inliers:.1f} < {self.min_dynamic_inliers})"
            )

        return ReplayVerificationResult(
            candidate_segment_id=candidate_segment.segment_id,
            source_segment_id=source_segment.segment_id,
            verification_status=status,
            is_confirmed=is_confirmed,
            scene_similarity=round(scene_similarity, 4),
            temporal_alignment=round(temporal_alignment, 4),
            dynamic_region_similarity=round(mean_dyn_inliers / float(max(1, mean_tot_inliers)), 4),
            player_configuration_similarity=round(mean_config_sim, 4),
            motion_consistency=round(motion_consistency, 4),
            static_background_match_ratio=round(mean_static_ratio, 4),
            dynamic_inlier_count=int(round(mean_dyn_inliers)),
            total_inliers=int(round(mean_tot_inliers)),
            ball_action_consistency=None,
            clock_consistency=None,
            verified_pairs_count=len(verified_pairs),
            total_pairs_tested=total_tested,
            pair_details=pair_results,
            rejection_reason=rejection,
            evidence_provenance=provenance,
        )
