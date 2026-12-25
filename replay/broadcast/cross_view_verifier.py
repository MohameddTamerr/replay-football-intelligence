"""View-aware replay verification and cross-view event identity.

Enforces view compatibility and the Evidence Applicability Contract:
1. Distinguishes:
   - SUPPORTED: Signal affirmatively supports event identity.
   - CONTRADICTED: Signal affirmatively contradicts event identity.
   - UNAVAILABLE: Signal cannot be computed from available data.
   - INCOMPARABLE: Signal is physically or geometrically incomparable across differing camera views.
     (Crucial rule: INCOMPARABLE evidence must NEVER be treated as negative/contradictory evidence).
2. Classifies camera views into:
   - WIDE: High broadcast tactical view showing pitch expanse.
   - MEDIUM: Mid-range view (e.g. penalty area or tight player cluster).
   - CLOSE_UP: Single player, referee, or tight crop.
   - EXTREME_CLOSE_UP: Tight facial/feet/torso crop.
   - GOAL_CAMERA: Behind/inside goal net or goal-mouth action angle.
   - ALTERNATE_ANGLE: Low-angle pitch level, reverse sideline, or alternate attack camera.
   - UNKNOWN_VIEW: Fallback.
3. Determines view_pair_type (e.g. WIDE_TO_WIDE, WIDE_TO_ALTERNATE_ANGLE, WIDE_TO_CLOSE_UP).
4. For cross-view pairs, activates the dedicated Cross-View Event Identity branch:
   - Partial sequence temporal alignment (Subsequence DTW)
   - Event semantic sequence similarity
   - Dynamic foreground / kit appearance consistency
   - Broadcast replay stinger context prior
   - Speed robustness (slow-motion estimation)
"""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
from pydantic import BaseModel, Field

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.local_verifier import (
    LocalFeatureVerifier,
    ReplayVerificationResult,
    extract_players_and_foreground_mask,
)
from replay.broadcast.schemas import BroadcastSegment, BroadcastSegmentType
from replay.broadcast.temporal_matcher import compute_cosine_similarity_matrix

logger = logging.getLogger("broadcast.cross_view_verifier")


class CameraViewType(str, Enum):
    """Camera view classification for broadcast football."""
    WIDE = "WIDE"
    MEDIUM = "MEDIUM"
    CLOSE_UP = "CLOSE_UP"
    EXTREME_CLOSE_UP = "EXTREME_CLOSE_UP"
    GOAL_CAMERA = "GOAL_CAMERA"
    ALTERNATE_ANGLE = "ALTERNATE_ANGLE"
    UNKNOWN_VIEW = "UNKNOWN_VIEW"


class ViewPairType(str, Enum):
    """Pairwise camera view relationship between candidate and source."""
    WIDE_TO_WIDE = "WIDE_TO_WIDE"
    WIDE_TO_MEDIUM = "WIDE_TO_MEDIUM"
    WIDE_TO_CLOSE_UP = "WIDE_TO_CLOSE_UP"
    WIDE_TO_ALTERNATE_ANGLE = "WIDE_TO_ALTERNATE_ANGLE"
    WIDE_TO_GOAL_CAMERA = "WIDE_TO_GOAL_CAMERA"
    CLOSE_UP_TO_CLOSE_UP = "CLOSE_UP_TO_CLOSE_UP"
    MEDIUM_TO_MEDIUM = "MEDIUM_TO_MEDIUM"
    UNKNOWN_PAIR = "UNKNOWN_PAIR"


class EvidenceStatus(str, Enum):
    """Applicability status for an evidence family."""
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNAVAILABLE = "UNAVAILABLE"
    INCOMPARABLE = "INCOMPARABLE"


class EvidenceFamilyRecord(BaseModel):
    """Evidence record for a single replay verification family."""
    status: EvidenceStatus
    score: Optional[float] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    reason: str = ""


class CrossViewVerificationResult(BaseModel):
    """Complete auditable record for view-aware replay verification."""
    candidate_segment_id: str
    source_segment_id: str
    candidate_view_type: CameraViewType
    source_view_type: CameraViewType
    view_pair_type: ViewPairType

    scene_similarity: float
    temporal_alignment_score: float
    partial_alignment_score: float
    estimated_speed_factor: float
    event_semantic_similarity: float
    dynamic_foreground_similarity: float

    player_configuration: EvidenceFamilyRecord
    motion_consistency: EvidenceFamilyRecord
    ball_action_consistency: EvidenceFamilyRecord
    broadcast_context: EvidenceFamilyRecord
    static_background_evidence: EvidenceFamilyRecord

    supporting_signal_count: int
    contradicting_signal_count: int
    incomparable_signal_count: int

    final_status: str  # CONFIRMED_REPLAY, AMBIGUOUS_CANDIDATE, REJECTED_FALSE_MATCH
    final_confidence: float
    decision_reasons: List[str] = Field(default_factory=list)
    evidence_provenance: Dict[str, Any] = Field(default_factory=dict)


def subsequence_dtw(
    embeddings_candidate: np.ndarray,
    embeddings_source: np.ndarray,
) -> Dict[str, Any]:
    """Align candidate sequence to an arbitrary optimal subsequence of the source.

    Allows matching when the candidate replay depicts only a phase (e.g. shot + goal)
    of a longer live source sequence (build-up + pass + shot + goal + celebration).

    Returns:
        {
            "partial_alignment_score": float,
            "warping_path": List[Tuple[int, int]],
            "source_range": Tuple[int, int],
            "estimated_speed_factor": float,
            "mean_subsequence_similarity": float,
        }
    """
    m = len(embeddings_candidate)
    n = len(embeddings_source)
    if m == 0 or n == 0:
        return {
            "partial_alignment_score": 0.0,
            "warping_path": [],
            "source_range": (0, 0),
            "estimated_speed_factor": 1.0,
            "mean_subsequence_similarity": 0.0,
        }

    sim = compute_cosine_similarity_matrix(embeddings_candidate, embeddings_source)
    dist = 1.0 - sim

    # Subsequence DTW cost table: free start along row 0 in source sequence
    cost = np.full((m, n), np.inf, dtype=np.float32)
    cost[0, :] = dist[0, :]

    for i in range(1, m):
        for j in range(n):
            c_prev = cost[i - 1, j]  # insertion (candidate stretch)
            if j > 0:
                c_prev = min(c_prev, cost[i, j - 1], cost[i - 1, j - 1])
            cost[i, j] = dist[i, j] + c_prev

    # Find optimal end point in row m - 1
    best_j = int(np.argmin(cost[m - 1, :]))
    curr_i, curr_j = m - 1, best_j
    path = [(curr_i, curr_j)]

    while curr_i > 0:
        candidates = [(cost[curr_i - 1, curr_j], (curr_i - 1, curr_j))]
        if curr_j > 0:
            candidates.append((cost[curr_i, curr_j - 1], (curr_i, curr_j - 1)))
            candidates.append((cost[curr_i - 1, curr_j - 1], (curr_i - 1, curr_j - 1)))
        candidates.sort(key=lambda x: x[0])
        curr_i, curr_j = candidates[0][1]
        path.append((curr_i, curr_j))

    path.reverse()
    path_sims = [float(sim[pi, pj]) for pi, pj in path]
    mean_sim = float(np.mean(path_sims))

    start_src = path[0][1]
    end_src = path[-1][1]
    src_span = max(0, end_src - start_src)
    unique_src = len(set(pj for _, pj in path))
    speed_factor = round(float(src_span + 1) / float(m), 2)

    # Multi-frame sequence progression requirement:
    # Source frames must advance over time, not collapse into a single frame
    if unique_src < 2 or src_span < 1:
        partial_score = round(mean_sim * 0.40, 4)
    else:
        partial_score = round(mean_sim, 4)

    return {
        "partial_alignment_score": partial_score,
        "warping_path": path,
        "source_range": (start_src, end_src),
        "estimated_speed_factor": speed_factor,
        "mean_subsequence_similarity": round(mean_sim, 4),
    }


def classify_camera_view(
    segment: BroadcastSegment,
    video_path: Optional[Union[str, Path]] = None,
) -> CameraViewType:
    """Determine camera view category for a broadcast segment."""
    # Fast path from pre-extracted segment properties if video not provided
    if not video_path or not Path(video_path).is_file():
        if getattr(segment, "camera_scale", None) == "ALTERNATE_ANGLE":
            return CameraViewType.ALTERNATE_ANGLE
        p_count = segment.player_count_summary.get("mean_players", 0.0)
        h_ratio = segment.player_count_summary.get("mean_player_height_ratio", 0.0)
        if h_ratio > 0.25:
            return CameraViewType.CLOSE_UP
        if segment.pitch_visibility_score >= 0.45 and 0.08 <= h_ratio <= 0.25 and p_count <= 6.0:
            return CameraViewType.ALTERNATE_ANGLE
        if segment.pitch_visibility_score >= 0.55 and p_count >= 8:
            return CameraViewType.WIDE
        if segment.pitch_visibility_score >= 0.40:
            return CameraViewType.MEDIUM
        if segment.segment_type == BroadcastSegmentType.LIVE_PLAY:
            return CameraViewType.WIDE
        if segment.pitch_visibility_score < 0.15:
            return CameraViewType.UNKNOWN_VIEW
        return CameraViewType.UNKNOWN_VIEW

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened() or not segment.sampled_frames:
        return CameraViewType.UNKNOWN_VIEW

    pitch_covs = []
    stand_covs = []
    line_slopes = []
    player_heights = []
    player_counts = []
    net_scores = []

    try:
        for fid in segment.sampled_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ret, frame = cap.read()
            if not ret:
                continue
            h, w = frame.shape[:2]

            # 1. Pitch coverage
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            p_mask = cv2.inRange(hsv, np.array([35, 35, 35]), np.array([85, 255, 255]))
            pitch_cov = np.sum(p_mask > 0) / float(h * w)
            pitch_covs.append(pitch_cov)

            # 2. Stand coverage in top 30%
            s_cov = np.sum(p_mask[:int(h * 0.30), :] == 0) / float(int(h * 0.30) * w)
            stand_covs.append(s_cov)

            # 3. Line angles
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 80, minLineLength=60, maxLineGap=10)
            if lines is not None:
                for l in lines:
                    x1, y1, x2, y2 = l[0]
                    angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                    if 10 < angle < 80:
                        line_slopes.append(angle)

            # 4. Net pattern
            white_net = (gray > 175) & (p_mask == 0)
            net_scores.append(np.sum(white_net) / float(h * w))

            # 5. Players in active play area
            players, _, _ = extract_players_and_foreground_mask(frame)
            if players:
                player_counts.append(len(players))
                player_heights.extend([p[3] / float(h) for p in players])
            else:
                player_counts.append(0)
    finally:
        cap.release()

    mean_pitch = float(np.mean(pitch_covs)) if pitch_covs else 0.0
    mean_stand = float(np.mean(stand_covs)) if stand_covs else 0.0
    mean_slope = float(np.mean(line_slopes)) if line_slopes else 0.0
    mean_pc = float(np.mean(player_counts)) if player_counts else 0.0
    p90_h = float(np.percentile(player_heights, 90)) if player_heights else 0.0
    p50_h = float(np.median(player_heights)) if player_heights else 0.0
    max_net = float(np.max(net_scores)) if net_scores else 0.0

    # Decision tree:
    if mean_pitch < 0.12 and p90_h < 0.10:
        return CameraViewType.UNKNOWN_VIEW
    if max_net > 0.08 and mean_pitch < 0.35:
        return CameraViewType.GOAL_CAMERA
    if p50_h > 0.30 or p90_h > 0.45:
        return CameraViewType.EXTREME_CLOSE_UP
    if p50_h > 0.15 or p90_h > 0.25 or (mean_pitch < 0.35 and mean_pc <= 3):
        return CameraViewType.CLOSE_UP
    # Standard tactical WIDE view: broad pitch expanse with many small players OR canonical stands perspective
    if mean_pitch >= 0.50 and p50_h < 0.08 and (mean_pc >= 7.0 or (mean_stand >= 0.70 and mean_pc >= 4.0)):
        return CameraViewType.WIDE
    # Alternate angle check: pitch line slope deviates significantly from canonical ~14-17° wide broadcast
    if (mean_slope > 25.0 or (mean_slope < 8.0 and mean_slope > 0.0)) and mean_pitch >= 0.40 and mean_pc < 7.0:
        return CameraViewType.ALTERNATE_ANGLE
    if mean_pitch >= 0.50 and p50_h < 0.075 and p90_h < 0.12 and mean_pc >= 5:
        return CameraViewType.WIDE
    if p90_h >= 0.10 or mean_pitch >= 0.35:
        return CameraViewType.MEDIUM
    return CameraViewType.UNKNOWN_VIEW


def determine_view_pair_type(
    cand_view: CameraViewType,
    src_view: CameraViewType,
) -> ViewPairType:
    """Map candidate and source view classifications into a pair type."""
    if src_view == CameraViewType.WIDE:
        if cand_view == CameraViewType.WIDE:
            return ViewPairType.WIDE_TO_WIDE
        elif cand_view == CameraViewType.MEDIUM:
            return ViewPairType.WIDE_TO_MEDIUM
        elif cand_view == CameraViewType.ALTERNATE_ANGLE:
            return ViewPairType.WIDE_TO_ALTERNATE_ANGLE
        elif cand_view in (CameraViewType.CLOSE_UP, CameraViewType.EXTREME_CLOSE_UP):
            return ViewPairType.WIDE_TO_CLOSE_UP
        elif cand_view == CameraViewType.GOAL_CAMERA:
            return ViewPairType.WIDE_TO_GOAL_CAMERA
    elif src_view == CameraViewType.CLOSE_UP and cand_view == CameraViewType.CLOSE_UP:
        return ViewPairType.CLOSE_UP_TO_CLOSE_UP
    elif src_view == CameraViewType.MEDIUM and cand_view == CameraViewType.MEDIUM:
        return ViewPairType.MEDIUM_TO_MEDIUM

    return ViewPairType.UNKNOWN_PAIR


def extract_dynamic_foreground_similarity(
    video_path: Union[str, Path],
    cand_segment: BroadcastSegment,
    src_segment: BroadcastSegment,
) -> float:
    """Compute dynamic player kit / foreground color distribution agreement."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.50

    def extract_histograms(fids: List[int]) -> List[np.ndarray]:
        hists = []
        for fid in fids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ret, frame = cap.read()
            if not ret:
                continue
            players, pmask, _ = extract_players_and_foreground_mask(frame)
            if players and np.sum(pmask) > 100:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], pmask, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
                hists.append(hist)
        return hists

    try:
        cand_hists = extract_histograms(cand_segment.sampled_frames)
        src_hists = extract_histograms(src_segment.sampled_frames)
    finally:
        cap.release()

    if not cand_hists or not src_hists:
        return 0.50

    corrs = []
    for h_c in cand_hists:
        for h_s in src_hists:
            corr = cv2.compareHist(h_c, h_s, cv2.HISTCMP_CORREL)
            corrs.append(max(0.0, corr))

    return round(float(np.mean(corrs)), 4) if corrs else 0.50


def evaluate_broadcast_context_prior(
    cand_segment: BroadcastSegment,
    all_segments: Optional[List[BroadcastSegment]] = None,
) -> EvidenceFamilyRecord:
    """Evaluate broadcast structure (e.g. preceding stinger transition)."""
    if all_segments:
        # Check if immediately preceded by a graphic or stinger segment (short duration < 2.5s, non-pitch)
        cand_idx = next((i for i, s in enumerate(all_segments) if s.segment_id == cand_segment.segment_id), -1)
        if cand_idx > 0:
            prev_seg = all_segments[cand_idx - 1]
            if prev_seg.duration_seconds < 2.5 and (
                prev_seg.pitch_visibility_score < 0.15 or prev_seg.segment_type == BroadcastSegmentType.NON_PLAY
            ):
                return EvidenceFamilyRecord(
                    status=EvidenceStatus.SUPPORTED,
                    score=0.85,
                    confidence=0.80,
                    reason=f"Candidate directly preceded by replay graphic/stinger transition ({prev_seg.segment_id})",
                )
        return EvidenceFamilyRecord(
            status=EvidenceStatus.UNAVAILABLE,
            score=0.0,
            confidence=0.0,
            reason="No definitive broadcast stinger transition preceding candidate segment",
        )

    # Unit test fallback when all_segments is not provided
    if cand_segment.camera_cut_before:
        return EvidenceFamilyRecord(
            status=EvidenceStatus.SUPPORTED,
            score=0.65,
            confidence=0.55,
            reason="Candidate segment is bounded by broadcast camera cut",
        )

    return EvidenceFamilyRecord(
        status=EvidenceStatus.UNAVAILABLE,
        score=0.0,
        confidence=0.0,
        reason="No definitive broadcast stinger transition preceding candidate segment",
    )


class ViewAwareReplayVerifier:
    """Comprehensive football replay verifier supporting both wide and cross-view footage."""

    def __init__(
        self,
        config: Optional[BroadcastConfig] = None,
        local_verifier: Optional[LocalFeatureVerifier] = None,
    ):
        self.config = config or BroadcastConfig()
        self.local_verifier = local_verifier or LocalFeatureVerifier(self.config)

    def verify_pair(
        self,
        video_path: Union[str, Path],
        candidate_segment: BroadcastSegment,
        source_segment: BroadcastSegment,
        candidate_embeddings: np.ndarray,
        source_embeddings: np.ndarray,
        all_segments: Optional[List[BroadcastSegment]] = None,
    ) -> CrossViewVerificationResult:
        """Run view-aware replay verification on a candidate-source pair."""
        # 1. Classify camera views and view pair type
        cand_view = classify_camera_view(candidate_segment, video_path)
        src_view = classify_camera_view(source_segment, video_path)
        view_pair = determine_view_pair_type(cand_view, src_view)

        # 2. Sequence temporal alignment: both global and subsequence DTW
        from replay.broadcast.temporal_matcher import align_embedding_sequences
        global_align = align_embedding_sequences(
            embeddings_candidate=candidate_embeddings,
            embeddings_source=source_embeddings,
            similarity_threshold=self.config.embedding_similarity_threshold,
        )
        sub_align = subsequence_dtw(candidate_embeddings, source_embeddings)

        scene_sim = float(global_align["visual_similarity"])
        global_dtw = float(global_align["temporal_alignment_score"])
        partial_dtw = float(sub_align["partial_alignment_score"])
        speed_factor = float(sub_align["estimated_speed_factor"])

        # 3. Dynamic geometric verification (local feature verifier)
        # Map matched relative frame indices to absolute video frame IDs
        matched_pairs = global_align["matched_frame_pairs"]
        abs_matched_pairs: List[Tuple[int, int]] = []
        for ci, si in matched_pairs:
            if ci < len(candidate_segment.sampled_frames) and si < len(source_segment.sampled_frames):
                abs_matched_pairs.append(
                    (candidate_segment.sampled_frames[ci], source_segment.sampled_frames[si])
                )

        geom_res: ReplayVerificationResult = self.local_verifier.verify_replay_sequence(
            video_path=video_path,
            candidate_segment=candidate_segment,
            source_segment=source_segment,
            matched_frame_pairs=abs_matched_pairs,
            scene_similarity=scene_sim,
            temporal_alignment=global_dtw,
        )

        # 4. Dynamic foreground kit color correlation
        fg_sim = extract_dynamic_foreground_similarity(video_path, candidate_segment, source_segment)

        # 5. Broadcast context prior
        bcast_rec = evaluate_broadcast_context_prior(candidate_segment, all_segments)

        # 6. Apply Evidence Applicability Contract per signal
        # Family: player_configuration
        if view_pair == ViewPairType.WIDE_TO_WIDE:
            cfg_sim = geom_res.player_configuration_similarity
            min_cfg = self.local_verifier.min_player_config_sim
            if cfg_sim >= min_cfg:
                player_cfg_rec = EvidenceFamilyRecord(
                    status=EvidenceStatus.SUPPORTED,
                    score=cfg_sim,
                    confidence=0.85,
                    reason=f"Player configuration matched on wide pitch ({cfg_sim:.2f} >= {min_cfg:.2f})",
                )
            elif cfg_sim < 0.45:
                player_cfg_rec = EvidenceFamilyRecord(
                    status=EvidenceStatus.CONTRADICTED,
                    score=cfg_sim,
                    confidence=0.80,
                    reason=f"Player configuration contradicts on wide pitch ({cfg_sim:.2f} < 0.45)",
                )
            else:
                player_cfg_rec = EvidenceFamilyRecord(
                    status=EvidenceStatus.UNAVAILABLE,
                    score=cfg_sim,
                    confidence=0.50,
                    reason=f"Player configuration similarity borderline ({cfg_sim:.2f})",
                )
        else:
            player_cfg_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.INCOMPARABLE,
                score=geom_res.player_configuration_similarity,
                confidence=0.90,
                reason=f"Cross-view pair ({view_pair.value}): 2D planar pitch player distribution is incomparable across different camera angles/scales",
            )

        # Family: motion_consistency
        if view_pair == ViewPairType.WIDE_TO_WIDE:
            mot_sim = geom_res.motion_consistency
            min_mot = self.local_verifier.min_motion_consistency
            if mot_sim >= min_mot:
                mot_rec = EvidenceFamilyRecord(
                    status=EvidenceStatus.SUPPORTED,
                    score=mot_sim,
                    confidence=0.80,
                    reason=f"Player centroid motion direction consistent ({mot_sim:.2f} >= {min_mot:.2f})",
                )
            else:
                mot_rec = EvidenceFamilyRecord(
                    status=EvidenceStatus.CONTRADICTED,
                    score=mot_sim,
                    confidence=0.75,
                    reason=f"Player centroid motion progression does not match ({mot_sim:.2f} < {min_mot:.2f})",
                )
        else:
            mot_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.INCOMPARABLE,
                score=geom_res.motion_consistency,
                confidence=0.85,
                reason=f"Cross-view pair ({view_pair.value}): Image-plane motion trajectories cannot be directly compared across different camera pans/zooms",
            )

        # Family: static_background_evidence
        if view_pair == ViewPairType.WIDE_TO_WIDE:
            static_r = geom_res.static_background_match_ratio
            dyn_inl = geom_res.dynamic_inlier_count
            max_stat = self.local_verifier.max_static_background_ratio
            min_dyn = self.local_verifier.min_dynamic_inliers
            if static_r <= max_stat and dyn_inl >= min_dyn:
                static_bg_rec = EvidenceFamilyRecord(
                    status=EvidenceStatus.SUPPORTED,
                    score=static_r,
                    confidence=0.85,
                    reason=f"Dynamic player correspondences dominate static background (static {static_r:.2f}, dyn {dyn_inl})",
                )
            elif static_r > 0.80 and dyn_inl < 3:
                static_bg_rec = EvidenceFamilyRecord(
                    status=EvidenceStatus.CONTRADICTED,
                    score=static_r,
                    confidence=0.85,
                    reason=f"Matches dominated by static stadium background (static ratio {static_r:.2f} > 0.80, dyn inliers {dyn_inl})",
                )
            else:
                static_bg_rec = EvidenceFamilyRecord(
                    status=EvidenceStatus.UNAVAILABLE,
                    score=static_r,
                    confidence=0.50,
                    reason=f"Static background ratio inconclusive ({static_r:.2f})",
                )
        else:
            static_bg_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.INCOMPARABLE,
                score=geom_res.static_background_match_ratio,
                confidence=0.85,
                reason=f"Cross-view pair ({view_pair.value}): Planar homography of pitch background lines is invalid across different camera perspectives",
            )

        # Family: event_semantic_similarity
        event_sem_sim = max(scene_sim, partial_dtw)
        if event_sem_sim >= 0.80:
            event_sem_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.SUPPORTED,
                score=event_sem_sim,
                confidence=0.90,
                reason=f"Strong event semantic sequence similarity ({event_sem_sim:.3f} >= 0.80)",
            )
        elif event_sem_sim < 0.65:
            event_sem_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.CONTRADICTED,
                score=event_sem_sim,
                confidence=0.80,
                reason=f"Low event semantic sequence similarity ({event_sem_sim:.3f} < 0.65)",
            )
        else:
            event_sem_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.UNAVAILABLE,
                score=event_sem_sim,
                confidence=0.50,
                reason=f"Borderline event semantic sequence similarity ({event_sem_sim:.3f})",
            )

        # Family: temporal_alignment (partial sequence action phase)
        if partial_dtw >= 0.80:
            temp_align_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.SUPPORTED,
                score=partial_dtw,
                confidence=0.90,
                reason=f"Subsequence DTW aligns action phase with score {partial_dtw:.3f}",
            )
        elif partial_dtw < 0.60:
            temp_align_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.CONTRADICTED,
                score=partial_dtw,
                confidence=0.80,
                reason=f"Subsequence alignment score insufficient ({partial_dtw:.3f} < 0.60)",
            )
        else:
            temp_align_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.UNAVAILABLE,
                score=partial_dtw,
                confidence=0.50,
                reason=f"Subsequence alignment score inconclusive ({partial_dtw:.3f})",
            )

        # Family: dynamic_foreground (kit appearance)
        if fg_sim >= 0.70:
            fg_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.SUPPORTED,
                score=fg_sim,
                confidence=0.85,
                reason=f"Consistent dynamic player kit appearance ({fg_sim:.2f} >= 0.70)",
            )
        elif fg_sim < 0.40:
            fg_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.CONTRADICTED,
                score=fg_sim,
                confidence=0.80,
                reason=f"Dynamic player kit colors contradict ({fg_sim:.2f} < 0.40)",
            )
        else:
            fg_rec = EvidenceFamilyRecord(
                status=EvidenceStatus.UNAVAILABLE,
                score=fg_sim,
                confidence=0.50,
                reason=f"Dynamic foreground kit similarity inconclusive ({fg_sim:.2f})",
            )

        # Family: ball_action_consistency
        ball_rec = EvidenceFamilyRecord(
            status=EvidenceStatus.UNAVAILABLE,
            score=None,
            confidence=0.0,
            reason="Ball tracking progression not available for this segment",
        )

        # Count signals
        evidence_records = [
            player_cfg_rec,
            mot_rec,
            static_bg_rec,
            event_sem_rec,
            temp_align_rec,
            fg_rec,
            bcast_rec,
            ball_rec,
        ]
        supporting_count = sum(1 for r in evidence_records if r.status == EvidenceStatus.SUPPORTED)
        contradicting_count = sum(1 for r in evidence_records if r.status == EvidenceStatus.CONTRADICTED)
        incomparable_count = sum(1 for r in evidence_records if r.status == EvidenceStatus.INCOMPARABLE)

        # Decision Policy:
        decision_reasons: List[str] = []
        final_confidence = 0.50

        if view_pair in (
            ViewPairType.WIDE_TO_WIDE,
            ViewPairType.WIDE_TO_MEDIUM,
            ViewPairType.MEDIUM_TO_MEDIUM,
            ViewPairType.UNKNOWN_PAIR,
        ):
            # Full geometric gate enforced for wide/medium and unknown pairs
            if geom_res.is_confirmed:
                final_status = "CONFIRMED_REPLAY"
                final_confidence = 0.90
                decision_reasons.append(f"{view_pair.value}: All dynamic player geometric and motion gates passed")
            elif geom_res.verification_status == "AMBIGUOUS_CANDIDATE":
                final_status = "AMBIGUOUS_CANDIDATE"
                final_confidence = 0.60
                decision_reasons.append(geom_res.rejection_reason or f"{view_pair.value}: Failed dynamic geometric gate")
            else:
                final_status = "REJECTED_FALSE_MATCH"
                final_confidence = 0.85
                decision_reasons.append(geom_res.rejection_reason or f"{view_pair.value}: Contradicted by static background")
        else:
            # Dedicated Cross-View Branch
            # Key principle: Incomparable signals (player_cfg, motion, static_bg) do NOT contradict!
            if contradicting_count > 0:
                final_status = "REJECTED_FALSE_MATCH"
                final_confidence = 0.85
                decision_reasons.append(f"Cross-view pair has {contradicting_count} contradicting signals")
            elif (
                event_sem_rec.status == EvidenceStatus.SUPPORTED
                and temp_align_rec.status == EvidenceStatus.SUPPORTED
                and (fg_rec.status == EvidenceStatus.SUPPORTED or bcast_rec.status == EvidenceStatus.SUPPORTED)
                and supporting_count >= 3
            ):
                final_status = "CONFIRMED_REPLAY"
                final_confidence = round(0.5 * event_sem_sim + 0.5 * partial_dtw, 4)
                decision_reasons.append(
                    f"Cross-view replay confirmed: Strong event semantic ({event_sem_sim:.2f}) and "
                    f"subsequence alignment ({partial_dtw:.2f}) across {view_pair.value} "
                    f"supported by {supporting_count} independent signals (0 contradictions)"
                )
            elif event_sem_sim >= 0.75:
                final_status = "AMBIGUOUS_CANDIDATE"
                final_confidence = 0.60
                decision_reasons.append(
                    f"Suggestive cross-view visual similarity ({event_sem_sim:.2f}) but insufficient supporting signals ({supporting_count} < 3)"
                )
            else:
                final_status = "REJECTED_FALSE_MATCH"
                final_confidence = 0.80
                decision_reasons.append(
                    f"Cross-view candidate rejected due to insufficient event semantic similarity ({event_sem_sim:.2f})"
                )

        provenance = {
            "candidate_segment_id": candidate_segment.segment_id,
            "source_segment_id": source_segment.segment_id,
            "candidate_view_type": cand_view.value,
            "source_view_type": src_view.value,
            "view_pair_type": view_pair.value,
            "scene_similarity": round(scene_sim, 4),
            "temporal_alignment_score": round(global_dtw, 4),
            "partial_alignment_score": round(partial_dtw, 4),
            "estimated_speed_factor": speed_factor,
            "event_semantic_similarity": round(event_sem_sim, 4),
            "dynamic_foreground_similarity": fg_sim,
            "player_configuration": player_cfg_rec.model_dump(),
            "motion_consistency": mot_rec.model_dump(),
            "static_background_evidence": static_bg_rec.model_dump(),
            "event_semantics": event_sem_rec.model_dump(),
            "temporal_alignment": temp_align_rec.model_dump(),
            "broadcast_context": bcast_rec.model_dump(),
            "ball_action_consistency": ball_rec.model_dump(),
            "supporting_signal_count": supporting_count,
            "contradicting_signal_count": contradicting_count,
            "incomparable_signal_count": incomparable_count,
            "final_status": final_status,
            "final_confidence": final_confidence,
            "decision_reasons": decision_reasons,
        }

        return CrossViewVerificationResult(
            candidate_segment_id=candidate_segment.segment_id,
            source_segment_id=source_segment.segment_id,
            candidate_view_type=cand_view,
            source_view_type=src_view,
            view_pair_type=view_pair,
            scene_similarity=round(scene_sim, 4),
            temporal_alignment_score=round(global_dtw, 4),
            partial_alignment_score=round(partial_dtw, 4),
            estimated_speed_factor=speed_factor,
            event_semantic_similarity=round(event_sem_sim, 4),
            dynamic_foreground_similarity=fg_sim,
            player_configuration=player_cfg_rec,
            motion_consistency=mot_rec,
            ball_action_consistency=ball_rec,
            broadcast_context=bcast_rec,
            static_background_evidence=static_bg_rec,
            supporting_signal_count=supporting_count,
            contradicting_signal_count=contradicting_count,
            incomparable_signal_count=incomparable_count,
            final_status=final_status,
            final_confidence=final_confidence,
            decision_reasons=decision_reasons,
            evidence_provenance=provenance,
        )
