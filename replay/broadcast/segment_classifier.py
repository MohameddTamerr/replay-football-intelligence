"""Conservative hybrid classifier for broadcast segments.

Categorizes broadcast segments into:
- LIVE_PLAY: high pitch coverage, tactical camera scale, visible players (analysis_eligible = True)
- NON_PLAY: close-up, crowd, bench, graphic, or non-pitch view (analysis_eligible = False)
- UNKNOWN: conflicting, sparse, or ambiguous evidence (analysis_eligible = False)

Note: REPLAY classification is determined subsequently via temporal sequence matching.
"""

from __future__ import annotations

import logging
from typing import List, Optional
from replay.broadcast.config import BroadcastConfig
from replay.broadcast.schemas import (
    BroadcastSegment,
    BroadcastSegmentType,
    CameraScale,
    NonPlayReason,
)

logger = logging.getLogger("broadcast.segment_classifier")


def classify_broadcast_segment(
    segment: BroadcastSegment,
    config: Optional[BroadcastConfig] = None,
) -> BroadcastSegment:
    """Classify broadcast segment using conservative multi-signal evidence."""
    cfg = config or BroadcastConfig()

    pitch_cov = segment.pitch_visibility_score
    player_summary = segment.player_count_summary
    mean_players = player_summary.get("mean_players", 0.0)
    max_players = player_summary.get("max_players", 0)
    scale = segment.camera_scale

    reasons: List[str] = []

    # 1. Clear NON_PLAY conditions
    # A) Extremely low pitch coverage (crowd, bench, studio, full-screen graphics)
    if pitch_cov < cfg.max_pitch_coverage_non_play:
        reasons.append(f"Pitch coverage {pitch_cov:.2f} < non-play threshold {cfg.max_pitch_coverage_non_play:.2f}")
        segment.segment_type = BroadcastSegmentType.NON_PLAY
        segment.classification_confidence = round(min(1.0, 1.0 - pitch_cov), 3)
        segment.classification_reasons = reasons
        segment.analysis_eligible = False
        segment.non_play_reason = NonPlayReason.LOW_PITCH_COVERAGE.value
        return segment

    # B) Close-up framing with single or zero players on pitch view
    if scale == CameraScale.CLOSE_UP and max_players <= 2:
        reasons.append("Close-up camera scale with <= 2 players detected")
        segment.segment_type = BroadcastSegmentType.NON_PLAY
        segment.classification_confidence = 0.85
        segment.classification_reasons = reasons
        segment.analysis_eligible = False
        segment.non_play_reason = NonPlayReason.CLOSE_UP.value
        return segment

    # 2. Strong LIVE_PLAY conditions
    # Tactical wide view with substantial pitch visibility and multiple players
    has_good_pitch = pitch_cov >= cfg.min_pitch_coverage_live
    has_tactical_scale = scale in (CameraScale.WIDE, CameraScale.MEDIUM)
    has_multiple_players = (mean_players >= cfg.min_players_live) or (max_players >= cfg.min_players_live + 1)

    if has_good_pitch and has_tactical_scale and has_multiple_players:
        reasons.append(f"Pitch coverage {pitch_cov:.2f} >= {cfg.min_pitch_coverage_live:.2f}")
        reasons.append(f"Tactical camera scale: {scale.value}")
        reasons.append(f"Mean player count {mean_players:.1f} >= {cfg.min_players_live}")
        
        # Confidence score derived from evidence strength
        pitch_conf = min(1.0, pitch_cov / 0.60)
        player_conf = min(1.0, mean_players / 10.0)
        confidence = round(0.5 * pitch_conf + 0.5 * player_conf, 3)

        segment.segment_type = BroadcastSegmentType.LIVE_PLAY
        segment.classification_confidence = max(0.70, confidence)
        segment.classification_reasons = reasons
        segment.analysis_eligible = True
        segment.non_play_reason = None
        return segment

    # 3. Edge-cases & Moderate evidence
    # Good pitch coverage and tactical scale, but sparse players (e.g. ball in corner, keeper alone, goal kick)
    # Ball absence is NOT automatic NON_PLAY, but if player count is moderate (2-3), might be live or unknown
    if has_good_pitch and has_tactical_scale and (max_players >= 2):
        if pitch_cov >= 0.50:
            reasons.append(f"Extensive pitch view {pitch_cov:.2f} with sparse tactical players ({max_players})")
            segment.segment_type = BroadcastSegmentType.LIVE_PLAY
            segment.classification_confidence = 0.68
            segment.classification_reasons = reasons
            segment.analysis_eligible = True
            segment.non_play_reason = None
            return segment

    # 4. Ambiguous / Conflicting evidence -> UNKNOWN
    # Section 11: "UNKNOWN is REQUIRED. If evidence is insufficient or conflicting: segment_type = UNKNOWN.
    # Do NOT force LIVE_PLAY or NON_PLAY. UNKNOWN must preserve uncertainty."
    reasons.append("Conflicting or borderline multi-signal evidence between pitch coverage, scale, and player count")
    segment.segment_type = BroadcastSegmentType.UNKNOWN
    segment.classification_confidence = 0.50
    segment.classification_reasons = reasons
    segment.analysis_eligible = False
    segment.non_play_reason = None
    return segment
