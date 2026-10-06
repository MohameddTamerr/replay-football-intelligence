"""Stage 5 Jersey Number Recognition & Tracklet Evidence Aggregator.

Baseline B: Football-Aware Back-Torso ROI Localization, Preprocessing Enhancement,
and Strict Temporal Consensus Voting.
- Multi-factor candidate crop scoring with back-side orientation prioritization.
- Precision upper/mid-back ROI cropping (isolates number region from shorts, boots, turf, sponsor boards).
- Bilateral denoising + CLAHE luminance contrast enhancement + unsharp masking.
- Strict digit normalization (1-99 integer domain, penalized letter substitutions).
- Audited conflict logic resolving ambiguous/competing evidence to null.
- Strict prevention of single-frame false certainty.
- Explicit status tracking: CONFIDENT, LOW_CONFIDENCE, UNKNOWN, CONFLICTING.
"""

from __future__ import annotations
import math
import re
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from replay.schemas.identity import (
    AlternativeJerseyCandidate,
    JerseyEvidenceItem,
    JerseyRecognition,
)


class JerseyCropQualityEvaluator:
    """Scores candidate player crops to select the highest-utility frames for OCR."""

    def __init__(
        self,
        min_crop_height: int = 55,
        min_laplacian_var: float = 20.0,
    ):
        self.min_crop_height = min_crop_height
        self.min_laplacian_var = min_laplacian_var

    def evaluate_crop(
        self,
        crop_bgr: np.ndarray,
        bbox_dict: Dict[str, Any],
        motion_speed_px: float = 0.0,
        velocity_vector: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, str, Tuple[int, int, int, int]]:
        """Compute crop quality score, orientation hint, and number ROI coordinates.
        
        Args:
            crop_bgr: BGR image crop of a detected person.
            bbox_dict: Bounding box dictionary (x1, y1, x2, y2).
            motion_speed_px: Estimated motion speed in pixels between frames.
            velocity_vector: Optional (vx, vy) estimated velocity vector in pixels/frame.
            
        Returns:
            Tuple of (quality_score in [0.0, 1.0], orientation_hint, roi_box (y1, y2, x1, x2)).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return 0.0, "unknown", (0, 0, 0, 0)

        h, w = crop_bgr.shape[:2]
        if h < self.min_crop_height or w < 16:
            return 0.0, "unknown", (0, 0, 0, 0)

        # Aspect ratio score: human standing/running upright typically has aspect ratio H/W in [1.5, 3.5]
        aspect = float(h) / max(1.0, float(w))
        if aspect < 1.0 or aspect > 4.5:
            aspect_score = 0.3
        elif 1.4 <= aspect <= 3.2:
            aspect_score = 1.0
        else:
            aspect_score = 0.7

        # Resolution score (higher is better, saturates around height 120px)
        res_score = min(1.0, float(h) / 120.0)

        # Sharpness score via Laplacian variance
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp_score = min(1.0, lap_var / 120.0)

        # Motion blur penalty
        motion_penalty = max(0.0, min(0.35, motion_speed_px / 40.0))

        # Orientation classification
        orientation_hint = "unknown"
        orient_multiplier = 0.85

        # Cue 1: Motion direction vector (if running away from camera, back is exposed)
        if velocity_vector is not None:
            vx, vy = velocity_vector
            if vy < -1.5 and abs(vy) > 0.8 * abs(vx):
                orientation_hint = "back"
                orient_multiplier = 1.6
            elif vy > 1.8 and abs(vy) > 0.8 * abs(vx):
                orientation_hint = "front"
                orient_multiplier = 0.4
            elif abs(vx) > 2.5:
                orientation_hint = "side"
                orient_multiplier = 0.65

        # Cue 2: Upper head region skin-tone analysis (refines Cue 1)
        upper_head = crop_bgr[:int(h * 0.25), :]
        if upper_head.size > 0:
            hsv_head = cv2.cvtColor(upper_head, cv2.COLOR_BGR2HSV)
            # Skin tone range in HSV
            skin_mask = cv2.inRange(
                hsv_head,
                np.array([0, 30, 60], dtype=np.uint8),
                np.array([25, 180, 255], dtype=np.uint8)
            )
            skin_ratio = float(cv2.countNonZero(skin_mask)) / float(upper_head.shape[0] * upper_head.shape[1])
            if skin_ratio > 0.16:
                orientation_hint = "front"
                orient_multiplier = 0.35  # Penalize front-facing crops (numbers are on the back)
            elif skin_ratio < 0.04 and orientation_hint != "front":
                orientation_hint = "back"
                orient_multiplier = 1.8   # Boost back-facing crops

        # Combined quality score weighted by orientation
        base_quality = (0.40 * res_score + 0.35 * sharp_score + 0.25 * aspect_score) * (1.0 - motion_penalty)
        quality = base_quality * orient_multiplier
        quality_score = float(np.clip(quality, 0.0, 1.0))

        # Precision Back-Torso Number Region ROI
        # Upper/mid-back region: Y: 14% to 65% of crop height, X: 16% to 84% of crop width
        roi_y1 = max(0, int(round(h * 0.14)))
        roi_y2 = min(h, int(round(h * 0.65)))
        roi_x1 = max(0, int(round(w * 0.16)))
        roi_x2 = min(w, int(round(w * 0.84)))

        return quality_score, orientation_hint, (roi_y1, roi_y2, roi_x1, roi_x2)


def extract_and_enhance_roi(crop_bgr: np.ndarray, roi_box: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
    """Extract back-torso number ROI and apply bilateral denoising + CLAHE + unsharp sharpening."""
    h, w = crop_bgr.shape[:2]
    if roi_box is not None:
        y1, y2, x1, x2 = roi_box
        roi = crop_bgr[y1:y2, x1:x2]
    else:
        roi = crop_bgr[int(h * 0.14):int(h * 0.65), int(w * 0.16):int(w * 0.84)]

    if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 8:
        roi = crop_bgr

    # 1. Bilateral filter to smooth fabric texture while preserving digit stroke edges
    denoised = cv2.bilateralFilter(roi, 5, 40, 40)

    # 2. CLAHE on L channel of LAB color space
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_enh = clahe.apply(l)
    lab_enh = cv2.merge([l_enh, a, b])
    enhanced = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2BGR)

    # 3. Unsharp mask
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    unsharp = cv2.addWeighted(enhanced, 1.35, gaussian, -0.35, 0)

    # 4. Upscale by 3x with cubic interpolation for text detector
    th, tw = unsharp.shape[:2]
    scale = max(2.5, min(4.0, 150.0 / max(1.0, float(th))))
    scaled = cv2.resize(unsharp, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return scaled


class JerseyDigitNormalizer:
    """Strictly normalizes and validates recognized football jersey numbers."""

    # Plausible character substitution map with penalty
    SUBSTITUTIONS = {
        "O": ("0", 0.60),
        "D": ("0", 0.55),
        "I": ("1", 0.70),
        "L": ("1", 0.60),
        "Z": ("2", 0.65),
        "B": ("8", 0.60),
        "S": ("5", 0.65),
        "G": ("6", 0.60),
    }

    @classmethod
    def normalize(
        cls,
        raw_text: str,
        base_confidence: float,
        partial_digit_warning: bool = False,
    ) -> Tuple[Optional[int], float]:
        """Normalize raw OCR string into integer jersey number (1-99).
        
        Args:
            raw_text: Raw string returned by OCR engine.
            base_confidence: Initial OCR confidence.
            partial_digit_warning: If True, indicates multi-digit geometry where only 1 digit was recognized.
            
        Returns:
            Tuple of (normalized_integer or None, adjusted_confidence).
        """
        if not raw_text or not raw_text.strip():
            return None, 0.0

        cleaned = raw_text.strip().upper()
        adj_conf = base_confidence

        if partial_digit_warning:
            # Penalize partial single-digit reads on wide multi-digit bounding boxes
            adj_conf = round(base_confidence * 0.35, 3)

        # Check for direct digits
        digit_match = re.search(r"\b(\d{1,2})\b", cleaned)
        if digit_match:
            num = int(digit_match.group(1))
            if 1 <= num <= 99:
                return num, adj_conf

        # Attempt penalized character substitution only if string is exactly 1-2 chars
        if 1 <= len(cleaned) <= 2:
            substituted_chars = []
            penalty_factor = 1.0
            for char in cleaned:
                if char.isdigit():
                    substituted_chars.append(char)
                elif char in cls.SUBSTITUTIONS:
                    sub_char, factor = cls.SUBSTITUTIONS[char]
                    substituted_chars.append(sub_char)
                    penalty_factor *= factor
                else:
                    return None, 0.0

            cand_str = "".join(substituted_chars)
            if cand_str.isdigit():
                num = int(cand_str)
                if 1 <= num <= 99:
                    return num, round(adj_conf * penalty_factor, 3)

        return None, 0.0


class JerseyTrackletAggregator:
    """Aggregates frame-level jersey evidence across a tracklet using weighted consensus voting."""

    def __init__(
        self,
        min_confident_votes: float = 2.0,
        min_confident_frames: int = 2,
        min_temporal_spacing: int = 3,
        confident_share_threshold: float = 0.75,
        conflicting_margin_threshold: float = 0.35,
    ):
        self.min_confident_votes = min_confident_votes
        self.min_confident_frames = min_confident_frames
        self.min_temporal_spacing = min_temporal_spacing
        self.confident_share_threshold = confident_share_threshold
        self.conflicting_margin_threshold = conflicting_margin_threshold

    def aggregate(
        self,
        evidence_items: List[JerseyEvidenceItem],
    ) -> JerseyRecognition:
        """Aggregate evidence items for a single tracklet into a consensus decision.
        
        Args:
            evidence_items: List of frame-level OCR observations for this track.
            
        Returns:
            JerseyRecognition object with consensus number, confidence, status, and alternatives.
        """
        valid_items = [item for item in evidence_items if item.normalized_number is not None]

        if not valid_items:
            return JerseyRecognition(
                number=None,
                confidence=0.0,
                status="UNKNOWN",
                evidence_count=len(evidence_items),
                supporting_frame_count=0,
                contradicting_frame_count=0,
                weighted_vote=0.0,
                best_quality_score=0.0,
                median_ocr_confidence=0.0,
                alternatives=[],
                metadata={"reason": "no_valid_digit_detections"}
            )

        # Tally weighted votes by candidate number
        candidate_votes: Dict[int, float] = {}
        candidate_counts: Dict[int, int] = {}
        candidate_confs: Dict[int, List[float]] = {}
        candidate_quals: Dict[int, List[float]] = {}
        candidate_fids: Dict[int, List[int]] = {}

        total_weight = 0.0
        for item in valid_items:
            num = item.normalized_number
            w = item.vote_weight
            candidate_votes[num] = candidate_votes.get(num, 0.0) + w
            candidate_counts[num] = candidate_counts.get(num, 0) + 1
            candidate_confs.setdefault(num, []).append(item.ocr_confidence)
            candidate_quals.setdefault(num, []).append(item.crop_quality)
            candidate_fids.setdefault(num, []).append(item.frame_id)
            total_weight += w

        if total_weight < 1e-6:
            return JerseyRecognition(
                number=None,
                confidence=0.0,
                status="UNKNOWN",
                evidence_count=len(evidence_items),
                supporting_frame_count=0,
                contradicting_frame_count=0,
                weighted_vote=0.0,
                best_quality_score=0.0,
                median_ocr_confidence=0.0,
                alternatives=[],
                metadata={"reason": "zero_weight_votes"}
            )

        # Rank candidates by total weighted votes
        sorted_candidates = sorted(
            candidate_votes.items(),
            key=lambda x: x[1],
            reverse=True
        )

        alternatives = [
            AlternativeJerseyCandidate(
                number=num,
                weighted_votes=round(w, 3),
                vote_share=round(w / total_weight, 3),
                observation_count=candidate_counts[num]
            )
            for num, w in sorted_candidates
        ]

        leader_num, leader_votes = sorted_candidates[0]
        leader_share = leader_votes / total_weight
        leader_obs_count = candidate_counts[leader_num]
        leader_mean_conf = float(np.mean(candidate_confs[leader_num]))
        leader_median_conf = float(np.median(candidate_confs[leader_num]))
        leader_best_qual = float(np.max(candidate_quals[leader_num]))
        contradicting_count = sum(cnt for num, cnt in candidate_counts.items() if num != leader_num)

        # Compute independent supporting frames with minimum temporal spacing
        all_leader_fids = sorted(list(set(candidate_fids[leader_num])))
        independent_fids: List[int] = []
        for fid in all_leader_fids:
            if not independent_fids or (fid - independent_fids[-1]) >= self.min_temporal_spacing:
                independent_fids.append(fid)

        temporal_spacings = [
            independent_fids[i] - independent_fids[i - 1]
            for i in range(1, len(independent_fids))
        ]

        # Check for partial digit warnings on leader observations
        leader_partial_warnings = sum(
            1 for item in valid_items
            if item.normalized_number == leader_num
            and item.metadata.get("partial_digit_warning", False)
        )

        # -------------------------------------------------------------
        # AUDITED CONFLICT LOGIC (Fixes T149 issue: #1 vs #4, #4)
        # -------------------------------------------------------------
        if len(sorted_candidates) > 1:
            runner_up_num, runner_up_votes = sorted_candidates[1]
            runner_up_count = candidate_counts[runner_up_num]
            vote_gap = leader_votes - runner_up_votes
            relative_gap = vote_gap / max(1e-6, leader_votes)

            # Trigger CONFLICTING if:
            # 1. Runner up has >= 35% of leader's votes (close contest)
            # 2. OR Runner up has more observation frames than leader (e.g. T149: #4 had 2 obs vs #1 had 1 obs)
            # 3. OR Neither candidate has a dominant share (leader_share < 0.70)
            is_conflict = (
                relative_gap < self.conflicting_margin_threshold
                or (runner_up_count >= leader_obs_count and leader_obs_count == 1)
                or (leader_share < 0.68 and runner_up_votes > 0.25)
            )

            if is_conflict:
                return JerseyRecognition(
                    number=None,  # Conflict resolves honestly to null!
                    confidence=round(leader_mean_conf * 0.4, 3),
                    status="CONFLICTING",
                    evidence_count=len(evidence_items),
                    supporting_frame_count=leader_obs_count,
                    contradicting_frame_count=contradicting_count,
                    weighted_vote=round(leader_votes, 3),
                    best_quality_score=round(leader_best_qual, 3),
                    median_ocr_confidence=round(leader_median_conf, 3),
                    alternatives=alternatives,
                    metadata={
                        "conflict_reason": f"Ambiguous votes: #{leader_num} ({leader_obs_count} obs, {leader_votes:.2f}w) vs #{runner_up_num} ({runner_up_count} obs, {runner_up_votes:.2f}w)",
                        "competing_number": runner_up_num,
                        "competing_votes": round(runner_up_votes, 3),
                        "leader_votes": round(leader_votes, 3),
                        "independent_supporting_frames": independent_fids,
                        "temporal_spacings": temporal_spacings,
                    }
                )

        # -------------------------------------------------------------
        # SINGLE-FRAME FALSE CERTAINTY PREVENTION (Fixes T110, T121, T160, T184)
        # -------------------------------------------------------------
        if leader_obs_count == 1:
            if leader_mean_conf < 0.85 or leader_votes < 1.0 or leader_best_qual < 0.60:
                return JerseyRecognition(
                    number=None,  # Honest null for unverified single-frame detection
                    confidence=round(leader_mean_conf * 0.3, 3),
                    status="UNKNOWN",
                    evidence_count=len(evidence_items),
                    supporting_frame_count=1,
                    contradicting_frame_count=contradicting_count,
                    weighted_vote=round(leader_votes, 3),
                    best_quality_score=round(leader_best_qual, 3),
                    median_ocr_confidence=round(leader_median_conf, 3),
                    alternatives=alternatives,
                    metadata={"reason": "single_frame_isolated_unverified_detection"}
                )
            else:
                # Strong single frame: remain LOW_CONFIDENCE with number = null (non-confident policy)
                return JerseyRecognition(
                    number=None,  # Non-confident output has number = null
                    confidence=round(leader_mean_conf * 0.5, 3),
                    status="LOW_CONFIDENCE",
                    evidence_count=len(evidence_items),
                    supporting_frame_count=1,
                    contradicting_frame_count=contradicting_count,
                    weighted_vote=round(leader_votes, 3),
                    best_quality_score=round(leader_best_qual, 3),
                    median_ocr_confidence=round(leader_median_conf, 3),
                    alternatives=alternatives,
                    metadata={"reason": "high_confidence_single_frame_unconfirmed", "candidate_number": leader_num}
                )

        # -------------------------------------------------------------
        # STRICT MULTI-FRAME CONSENSUS POLICY (Section 5)
        # -------------------------------------------------------------
        # Requirements for CONFIDENT:
        # - at least 2 independent supporting frames (spacing >= 3 frames)
        # - same normalized number
        # - no strong conflicting candidate (contradicting_count == 0 or runner up votes < 0.2)
        # - no partial digit warnings compromising the consensus
        # - sufficient aggregate weighted vote and confidence
        has_temporal_independence = len(independent_fids) >= self.min_confident_frames
        no_conflicting_candidate = (contradicting_count == 0 or (len(sorted_candidates) > 1 and sorted_candidates[1][1] < 0.20))
        no_severe_partial_warnings = (leader_partial_warnings == 0)

        if (
            has_temporal_independence
            and leader_obs_count >= self.min_confident_frames
            and leader_votes >= self.min_confident_votes
            and leader_share >= self.confident_share_threshold
            and leader_mean_conf >= 0.65
            and no_conflicting_candidate
            and no_severe_partial_warnings
        ):
            status = "CONFIDENT"
            final_conf = min(0.98, max(0.65, leader_mean_conf * (0.8 + 0.2 * min(1.0, leader_votes / 3.0))))
            final_num = leader_num
        elif leader_votes >= 0.9 and leader_share >= 0.50:
            status = "LOW_CONFIDENCE"
            final_conf = round(leader_mean_conf * 0.6, 3)
            final_num = None  # Non-confident output MUST have number = null!
        else:
            status = "UNKNOWN"
            final_conf = 0.0
            final_num = None  # Non-confident output MUST have number = null!

        return JerseyRecognition(
            number=final_num,
            confidence=round(final_conf, 3),
            status=status,
            evidence_count=len(evidence_items),
            supporting_frame_count=leader_obs_count,
            contradicting_frame_count=contradicting_count,
            weighted_vote=round(leader_votes, 3),
            best_quality_score=round(leader_best_qual, 3),
            median_ocr_confidence=round(leader_median_conf, 3),
            alternatives=alternatives,
            metadata={
                "leader_weighted_votes": round(leader_votes, 3),
                "leader_vote_share": round(leader_share, 3),
                "leader_obs_count": leader_obs_count,
                "independent_supporting_frame_count": len(independent_fids),
                "independent_supporting_frames": independent_fids,
                "temporal_spacings": temporal_spacings,
                "partial_digit_warnings": leader_partial_warnings,
                "downgrade_reason": (
                    None if status == "CONFIDENT" else
                    "insufficient_temporal_independence" if not has_temporal_independence else
                    "competing_candidate_detected" if not no_conflicting_candidate else
                    "partial_digit_warning" if not no_severe_partial_warnings else
                    "insufficient_evidence"
                )
            }
        )
