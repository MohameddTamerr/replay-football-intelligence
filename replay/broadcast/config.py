"""Configuration for Broadcast Segment Filter V1.

All operational thresholds are defined explicitly here with clear documentation
of name, meaning, units, default values, and engineering rationale.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class BroadcastConfig(BaseModel):
    """Provisional V1 engineering thresholds for broadcast segmentation and replay filtering."""
    model_config = ConfigDict(extra="allow")

    # -------------------------------------------------------------------------
    # 1. Camera Cut / Shot Detection
    # -------------------------------------------------------------------------
    cut_threshold: float = Field(
        default=27.0,
        description="HSV color-difference delta threshold for detecting a hard camera cut. "
                    "Meaning: Frame-to-frame delta in normalized HSV color space (0-100 scale). "
                    "Units: HSV delta score. Default: 27.0. "
                    "Rationale: Matches PySceneDetect ContentDetector default benchmark for sports broadcast footage.",
    )
    min_scene_len_frames: int = Field(
        default=15,
        description="Minimum number of frames between successive camera cuts. "
                    "Meaning: Minimum shot duration. Units: frames. Default: 15. "
                    "Rationale: Suppresses single-frame optical strobe or momentary flash artifacts.",
    )
    min_scene_len_seconds: float = Field(
        default=0.60,
        description="Minimum semantic duration in seconds between successive shot transitions. "
                    "Units: seconds. Default: 0.60. Converted to frames using actual video FPS.",
    )
    merge_tolerance_seconds: float = Field(
        default=0.35,
        description="Temporal merge tolerance window in seconds for multi-detector fusion. "
                    "Units: seconds. Default: 0.35. Converted to frames using actual video FPS.",
    )
    adaptive_window_seconds: float = Field(
        default=0.40,
        description="Temporal half-window radius in seconds for local median adaptive comparison. "
                    "Units: seconds. Default: 0.40. Converted to frames using actual video FPS.",
    )
    dissolve_window_seconds: float = Field(
        default=0.32,
        description="Temporal window span in seconds for multi-frame cross-dissolve detection. "
                    "Units: seconds. Default: 0.32. Converted to frames using actual video FPS.",
    )
    continuity_veto_enabled: bool = Field(
        default=True,
        description="Enable continuity veto to reject false soft transitions on continuous football footage.",
    )
    continuity_span_seconds: float = Field(
        default=0.35,
        description="Temporal window radius in seconds across candidate boundary to evaluate scene continuity. "
                    "Units: seconds. Default: 0.35.",
    )
    continuity_hist_veto_threshold: float = Field(
        default=0.20,
        description="3D color histogram distance threshold below which pre- and post-window frames represent the same continuous scene.",
    )
    continuity_ncc_veto_threshold: float = Field(
        default=0.55,
        description="Normalized cross-correlation threshold indicating structural scene continuity across the window.",
    )
    continuity_perm_v_threshold: float = Field(
        default=5.0,
        description="Maximum permanent luminance shift allowed across the candidate window to be deemed a transient fluctuation.",
    )

    # -------------------------------------------------------------------------
    # 2. Representative Frame Sampling
    # -------------------------------------------------------------------------
    min_sampled_frames: int = Field(
        default=3,
        description="Minimum representative frames to sample per segment. "
                    "Meaning: Floor on sampled frame count. Units: count. Default: 3. "
                    "Rationale: Ensures beginning, middle, and end context even for short shots.",
    )
    max_sampled_frames: int = Field(
        default=8,
        description="Maximum representative frames to sample per segment. "
                    "Meaning: Ceiling on sampled frame count. Units: count. Default: 8. "
                    "Rationale: Keeps feature extraction and embedding memory bounded.",
    )
    sample_interval_seconds: float = Field(
        default=1.0,
        description="Target temporal interval between representative frame samples. "
                    "Meaning: Semantic sample period. Units: seconds. Default: 1.0. "
                    "Rationale: Captures tactical state evolution without redundant adjacent frames.",
    )

    # -------------------------------------------------------------------------
    # 3. Pitch & Player Multi-Signal Evidence Thresholds
    # -------------------------------------------------------------------------
    min_pitch_coverage_live: float = Field(
        default=0.35,
        description="Minimum pitch green fraction required for high-confidence LIVE_PLAY. "
                    "Meaning: Ratio of green pitch pixels to total frame pixels. Units: fraction [0.0, 1.0]. Default: 0.35. "
                    "Rationale: Wide broadcast cameras typically show 40%-80% pitch; below 35% strongly indicates zoom or non-pitch.",
    )
    max_pitch_coverage_non_play: float = Field(
        default=0.15,
        description="Upper pitch green fraction below which segment is classified as NON_PLAY. "
                    "Meaning: Maximum pitch green for non-pitch footage. Units: fraction [0.0, 1.0]. Default: 0.15. "
                    "Rationale: Crowd, bench, and studio shots generally have < 15% green.",
    )
    min_players_live: int = Field(
        default=4,
        description="Minimum visible football players for high-confidence LIVE_PLAY. "
                    "Meaning: Detected player count. Units: count. Default: 4. "
                    "Rationale: Tactical live play requires a visible cluster of outfield players; close-ups show 1-2.",
    )

    # -------------------------------------------------------------------------
    # 4. Replay Candidate Matching & DINOv2 Visual Similarity
    # -------------------------------------------------------------------------
    replay_history_duration_seconds: float = Field(
        default=180.0,
        description="Temporal lookback window to search for source LIVE_PLAY segments. "
                    "Meaning: Maximum elapsed time between live event and broadcast replay. Units: seconds. Default: 180.0 (3 minutes). "
                    "Rationale: Television replays in football typically air within 1-3 minutes of the original live action.",
    )
    embedding_similarity_threshold: float = Field(
        default=0.82,
        description="Cosine similarity threshold for individual frame embeddings. "
                    "Meaning: Minimum DINOv2 cosine similarity. Units: score [0.0, 1.0]. Default: 0.82. "
                    "Rationale: DINOv2 feature representations of the same action sequence show > 0.82 similarity under similar lighting.",
    )
    temporal_alignment_threshold: float = Field(
        default=0.75,
        description="Minimum normalized DTW sequence alignment score. "
                    "Meaning: Order-preserving monotonic path match quality. Units: score [0.0, 1.0]. Default: 0.75. "
                    "Rationale: Multi-frame sequence consistency required to distinguish replay from accidental static frame similarity.",
    )
    min_matched_frames_replay: int = Field(
        default=2,
        description="Minimum matching frame pairs required to confirm a replay. "
                    "Meaning: Multi-frame confirmation requirement. Units: count. Default: 2. "
                    "Rationale: Prevents a single lucky frame match from falsely declaring an entire segment as REPLAY.",
    )
    combined_replay_threshold: float = Field(
        default=0.80,
        description="Composite score threshold to confirm a segment as REPLAY. "
                    "Meaning: Combined visual similarity and temporal alignment. Units: score [0.0, 1.0]. Default: 0.80. "
                    "Rationale: Strict conservative bar before discarding broadcast footage from tactical analysis.",
    )
    unknown_margin: float = Field(
        default=0.10,
        description="Confidence margin around decision boundary that triggers UNKNOWN classification. "
                    "Meaning: Uncertainty safety band. Units: delta score. Default: 0.10. "
                    "Rationale: Preserves uncertainty when evidence is ambiguous or borderline.",
    )

    # -------------------------------------------------------------------------
    # 5. DINOv2 Subprocess / Model Configuration
    # -------------------------------------------------------------------------
    dinov2_model_id: str = Field(
        default="facebook/dinov2-small",
        description="Standard lightweight DINOv2 pretrained model. "
                    "Meaning: Model identifier. Architecture: ViT-S/14, 384 embedding dim, Apache 2.0 license. "
                    "Rationale: Smallest standard DINOv2 variant, optimal for local inference without heavy resource usage.",
    )
    dinov2_worker_script: Optional[str] = Field(
        default=None,
        description="Path to isolated DINOv2 worker python script for external process execution.",
    )
    external_python_path: Optional[str] = Field(
        default=None,
        description="Path to external Python interpreter containing PyTorch/CUDA if separate from main environment.",
    )

    def get_hash(self) -> str:
        """Deterministic hash of current configuration values."""
        payload = json.dumps(self.model_dump(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
