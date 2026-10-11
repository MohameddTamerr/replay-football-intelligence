"""Replay detection and visual similarity matching across broadcast segments.

Identifies television replays via a two-stage verification architecture:
Stage 1: DINOv2 multi-frame visual embedding retrieval & DTW temporal sequence alignment.
Stage 2: Local feature visual correspondence verification with Spatial Degeneracy Guard.

Enforces strict separation between base segment classification and replay verification:
- Strong LIVE_PLAY evidence is preserved and NEVER downgraded to UNKNOWN solely due to borderline replay similarity.
- REPLAY is assigned ONLY when both Stage 1 and Stage 2 verification gates are satisfied.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from replay.broadcast.ai_bridge import AIBridge
from replay.broadcast.config import BroadcastConfig
from replay.broadcast.cross_view_verifier import ViewAwareReplayVerifier
from replay.broadcast.local_verifier import LocalFeatureVerifier
from replay.broadcast.schemas import (
    BroadcastSegment,
    BroadcastSegmentType,
    ReplayLink,
)
from replay.broadcast.temporal_matcher import align_embedding_sequences

logger = logging.getLogger("broadcast.replay_matcher")


class ReplayMatcher:
    """Manages two-stage replay candidate matching and verification."""

    def __init__(
        self,
        config: Optional[BroadcastConfig] = None,
        ai_bridge: Optional[AIBridge] = None,
        local_verifier: Optional[LocalFeatureVerifier] = None,
        cross_view_verifier: Optional[ViewAwareReplayVerifier] = None,
    ):
        self.config = config or BroadcastConfig()
        self.ai_bridge = ai_bridge or AIBridge(self.config)
        self.local_verifier = local_verifier or LocalFeatureVerifier(self.config)
        self.cross_view_verifier = cross_view_verifier or ViewAwareReplayVerifier(self.config, local_verifier=self.local_verifier)
        self._embeddings_cache: Dict[str, np.ndarray] = {}

    def extract_segment_embeddings(
        self,
        video_path: Union[str, Path],
        segment: BroadcastSegment,
    ) -> Optional[np.ndarray]:
        """Extract and cache visual embeddings for a segment's representative frames."""
        if segment.segment_id in self._embeddings_cache:
            return self._embeddings_cache[segment.segment_id]

        if not self.ai_bridge.is_available:
            return None

        embs = self.ai_bridge.extract_frame_embeddings(video_path, segment.sampled_frames)
        if embs is not None and len(embs) > 0:
            self._embeddings_cache[segment.segment_id] = embs
            return embs
        return None

    def match_segment_against_history(
        self,
        video_path: Union[str, Path],
        current_segment: BroadcastSegment,
        prior_segments: List[BroadcastSegment],
    ) -> Tuple[BroadcastSegment, Optional[ReplayLink]]:
        """Compare candidate segment against prior LIVE_PLAY segments in history window.

        Returns:
            (updated_current_segment, replay_link_or_candidate)
        """
        # If AI embedding extraction is unavailable, safely skip replay detection
        if not self.ai_bridge.is_available:
            return current_segment, None

        curr_embs = self.extract_segment_embeddings(video_path, current_segment)
        if curr_embs is None or len(curr_embs) < 2:
            return current_segment, None

        # Filter candidate source segments: must be prior LIVE_PLAY within temporal window
        now_t = current_segment.start_time_seconds
        lookback = self.config.replay_history_duration_seconds

        candidate_sources: List[BroadcastSegment] = []
        for p in prior_segments:
            if p.segment_id == current_segment.segment_id:
                continue
            if p.segment_type == BroadcastSegmentType.LIVE_PLAY:
                # Must be strictly earlier in time and within history window
                if 0 <= (now_t - p.start_time_seconds) <= lookback:
                    candidate_sources.append(p)

        if not candidate_sources:
            return current_segment, None

        best_link: Optional[ReplayLink] = None
        best_score = -1.0
        candidate_links: List[ReplayLink] = []

        v_path = Path(video_path)
        video_exists = v_path.exists()

        for src_seg in candidate_sources:
            src_embs = self.extract_segment_embeddings(video_path, src_seg)
            if src_embs is None or len(src_embs) < 2:
                continue

            # Stage 1: DINOv2 DTW Sequence Alignment
            align_res = align_embedding_sequences(
                embeddings_candidate=curr_embs,
                embeddings_source=src_embs,
                similarity_threshold=self.config.embedding_similarity_threshold,
            )

            c_score = align_res["combined_score"]
            matched_pairs = align_res["matched_frame_pairs"]

            # Map matched relative frame indices to absolute video frame IDs
            abs_matched_pairs: List[Tuple[int, int]] = []
            for ci, si in matched_pairs:
                if ci < len(current_segment.sampled_frames) and si < len(src_seg.sampled_frames):
                    abs_matched_pairs.append(
                        (current_segment.sampled_frames[ci], src_seg.sampled_frames[si])
                    )

            # Stage 1 gate
            stage1_passed = (
                c_score >= self.config.combined_replay_threshold
                and len(matched_pairs) >= self.config.min_matched_frames_replay
            )

            # Stage 2: Second-Stage Football-Aware Event Identity Verification
            is_confirmed = False
            verification_status = "REJECTED_FALSE_MATCH"
            local_inlier_count = 0
            dynamic_inlier_count = 0
            local_inlier_ratio = 0.0
            static_background_ratio = 1.0
            player_config_sim = 0.0
            motion_consistency = 0.0
            rejection_reason = None
            evidence_provenance: Dict[str, Any] = {}

            ambiguous_threshold = self.config.combined_replay_threshold - 0.15

            if c_score >= ambiguous_threshold and len(matched_pairs) >= 1:
                # View-aware replay verification supporting both wide and cross-view footage
                cross_view_res = self.cross_view_verifier.verify_pair(
                    video_path=video_path,
                    candidate_segment=current_segment,
                    source_segment=src_seg,
                    candidate_embeddings=curr_embs,
                    source_embeddings=src_embs,
                    all_segments=prior_segments + [current_segment],
                )

                is_confirmed = (cross_view_res.final_status == "CONFIRMED_REPLAY")
                verification_status = cross_view_res.final_status
                replay_confidence = cross_view_res.final_confidence
                rejection_reason = "; ".join(cross_view_res.decision_reasons) if not is_confirmed else None
                evidence_provenance = cross_view_res.evidence_provenance

                local_inlier_count = evidence_provenance.get("total_inlier_count", 0)
                dynamic_inlier_count = evidence_provenance.get("dynamic_inlier_count", 0)
                local_inlier_ratio = evidence_provenance.get("dynamic_region_similarity", 0.0)
                static_background_ratio = evidence_provenance.get("static_background_match_ratio", 1.0)
                player_config_sim = evidence_provenance.get("player_configuration_similarity", 0.0)
                motion_consistency = evidence_provenance.get("motion_consistency_score", 0.0)
                speed_factor = cross_view_res.estimated_speed_factor

                link = ReplayLink(
                    replay_segment_id=current_segment.segment_id,
                    source_segment_id=src_seg.segment_id,
                    visual_similarity=align_res["visual_similarity"],
                    temporal_alignment_score=align_res["temporal_alignment_score"],
                    combined_replay_score=c_score,
                    matched_frame_pairs=abs_matched_pairs,
                    alignment_path=align_res["warping_path"],
                    relative_speed=speed_factor,
                    replay_confidence=replay_confidence,
                    is_confirmed=is_confirmed,
                    verification_status=verification_status,
                    local_inlier_count=local_inlier_count,
                    dynamic_inlier_count=dynamic_inlier_count,
                    local_inlier_ratio=local_inlier_ratio,
                    static_background_match_ratio=static_background_ratio,
                    player_configuration_similarity=player_config_sim,
                    motion_consistency=motion_consistency,
                    rejection_reason=rejection_reason,
                    evidence_provenance=evidence_provenance,
                    # Detailed Section 16 Output Schema fields
                    candidate_view_type=cross_view_res.candidate_view_type.value,
                    source_view_type=cross_view_res.source_view_type.value,
                    view_pair_type=cross_view_res.view_pair_type.value,
                    scene_similarity=cross_view_res.scene_similarity,
                    partial_alignment_score=cross_view_res.partial_alignment_score,
                    estimated_speed_factor=cross_view_res.estimated_speed_factor,
                    event_semantic_similarity=cross_view_res.event_semantic_similarity,
                    dynamic_foreground_similarity=cross_view_res.dynamic_foreground_similarity,
                    player_configuration=cross_view_res.player_configuration.model_dump(),
                    ball_action_consistency=cross_view_res.ball_action_consistency.score,
                    ball_action_consistency_evidence=cross_view_res.ball_action_consistency.model_dump(),
                    broadcast_context=cross_view_res.broadcast_context.model_dump(),
                    static_background_evidence=cross_view_res.static_background_evidence.model_dump(),
                    supporting_signal_count=cross_view_res.supporting_signal_count,
                    contradicting_signal_count=cross_view_res.contradicting_signal_count,
                    incomparable_signal_count=cross_view_res.incomparable_signal_count,
                    final_status=cross_view_res.final_status,
                    final_confidence=cross_view_res.final_confidence,
                    decision_reasons=cross_view_res.decision_reasons,
                )
            else:
                verification_status = "REJECTED_FALSE_MATCH"
                rejection_reason = f"Low visual similarity ({c_score:.2f})"
                link = ReplayLink(
                    replay_segment_id=current_segment.segment_id,
                    source_segment_id=src_seg.segment_id,
                    visual_similarity=align_res["visual_similarity"],
                    temporal_alignment_score=align_res["temporal_alignment_score"],
                    combined_replay_score=c_score,
                    matched_frame_pairs=abs_matched_pairs,
                    alignment_path=align_res["warping_path"],
                    relative_speed=align_res["relative_speed"],
                    replay_confidence=c_score,
                    is_confirmed=False,
                    verification_status=verification_status,
                    local_inlier_count=0,
                    dynamic_inlier_count=0,
                    local_inlier_ratio=0.0,
                    static_background_match_ratio=1.0,
                    player_configuration_similarity=0.0,
                    motion_consistency=0.0,
                    rejection_reason=rejection_reason,
                    evidence_provenance={},
                )

            candidate_links.append(link)

            # Prioritize confirmed replays by score; if none confirmed, prioritize highest candidate score
            if is_confirmed and (best_link is None or not best_link.is_confirmed or c_score > best_score):
                best_score = c_score
                best_link = link
            elif best_link is None or (not best_link.is_confirmed and c_score > best_score):
                best_score = c_score
                best_link = link

        if best_link is None:
            return current_segment, None

        # 1. Confirmed Replay: both Stage 1 and Stage 2 passed
        if best_link.is_confirmed:
            current_segment.segment_type = BroadcastSegmentType.REPLAY
            current_segment.replay_of_segment_id = best_link.source_segment_id
            current_segment.replay_confidence = best_link.replay_confidence
            current_segment.analysis_eligible = False
            current_segment.classification_reasons.append(
                f"Confirmed visual sequence replay of {best_link.source_segment_id} "
                f"(score {best_link.combined_replay_score:.2f}, inliers {best_link.local_inlier_count})"
            )
            logger.info(
                "Confirmed REPLAY: %s is replay of %s (score %.2f, inliers %d)",
                current_segment.segment_id,
                best_link.source_segment_id,
                best_link.combined_replay_score,
                best_link.local_inlier_count,
            )
            return current_segment, best_link

        # 2. Borderline / Suggestive / Rejected Candidates
        # State Policy Contract:
        # A possible/rejected replay hypothesis MUST NOT override strong independent LIVE_PLAY evidence.
        ambiguous_threshold = self.config.combined_replay_threshold - 0.15
        if best_link.combined_replay_score >= ambiguous_threshold:
            current_segment.possible_replay = True
            current_segment.replay_confidence = best_link.replay_confidence

            # PRESERVE BASE CLASSIFICATION:
            if current_segment.segment_type == BroadcastSegmentType.LIVE_PLAY:
                # Strong LIVE_PLAY evidence is preserved; analysis_eligible remains True!
                current_segment.classification_reasons.append(
                    f"Suggestive replay candidate {best_link.source_segment_id} (score {best_link.combined_replay_score:.2f}) "
                    f"rejected by 2nd-stage verification ({best_link.rejection_reason or 'local features'}); "
                    f"independent LIVE_PLAY preserved"
                )
            elif current_segment.segment_type == BroadcastSegmentType.UNKNOWN:
                current_segment.classification_reasons.append(
                    f"Borderline replay candidate {best_link.source_segment_id} "
                    f"({best_link.rejection_reason or 'unconfirmed'})"
                )

            return current_segment, best_link

        return current_segment, None
