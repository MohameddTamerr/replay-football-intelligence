"""Canonical Pydantic v2 schemas for Broadcast Segment Filter V1.

Identifies which parts of a football broadcast should enter the tactical RE:PLAY pipeline:
- LIVE_PLAY: broadcast pitch view suitable for tactical analysis (analysis_eligible = True)
- REPLAY: television replay of earlier play (analysis_eligible = False)
- NON_PLAY: close-up, crowd, bench, studio, graphic, etc. (analysis_eligible = False)
- UNKNOWN: ambiguous or conflicting evidence (analysis_eligible = False)
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field


class BroadcastSegmentType(str, Enum):
    """Canonical classification for broadcast footage segments."""
    LIVE_PLAY = "LIVE_PLAY"
    REPLAY = "REPLAY"
    NON_PLAY = "NON_PLAY"
    UNKNOWN = "UNKNOWN"


class CameraScale(str, Enum):
    """Estimated scale / view framing of camera."""
    WIDE = "WIDE"            # Tactical / standard high broadcast view showing pitch expanse
    MEDIUM = "MEDIUM"        # Mid-range view (e.g., penalty area or small cluster of players)
    CLOSE_UP = "CLOSE_UP"    # Single player, coach, referee or tight crop
    UNKNOWN = "UNKNOWN"


class NonPlayReason(str, Enum):
    """Optional descriptive reason underneath NON_PLAY."""
    LOW_PITCH_COVERAGE = "LOW_PITCH_COVERAGE"
    CLOSE_UP = "CLOSE_UP"
    FULL_SCREEN_GRAPHIC = "FULL_SCREEN_GRAPHIC"
    STUDIO_OR_CROWD = "STUDIO_OR_CROWD"
    BENCH = "BENCH"
    CELEBRATION = "CELEBRATION"
    INSUFFICIENT_PLAYERS = "INSUFFICIENT_PLAYERS"
    OTHER = "OTHER"


class CameraCut(BaseModel):
    """A detected camera cut or major shot transition boundary."""
    model_config = ConfigDict(extra="allow")

    cut_id: str = Field(..., description="Unique cut identifier, e.g. cut_0001")
    frame_id: int = Field(..., ge=0, description="Frame index where the cut occurs (first frame of new shot)")
    timestamp_seconds: float = Field(..., ge=0.0, description="Presentation timestamp in seconds")
    cut_type: str = Field("HARD_CUT", description="Type of cut: HARD_CUT, DISSOLVE, CLIP_BOUNDARY")
    score: float = Field(..., ge=0.0, description="Detection metric / delta score at cut frame")
    details: Dict[str, Any] = Field(default_factory=dict, description="Diagnostic details")


class ReplayLink(BaseModel):
    """Verified or candidate link connecting a REPLAY segment to its source LIVE_PLAY segment."""
    model_config = ConfigDict(extra="allow")

    replay_segment_id: str = Field(..., description="ID of the candidate/confirmed REPLAY segment")
    source_segment_id: str = Field(..., description="ID of the earlier LIVE_PLAY source segment")
    visual_similarity: float = Field(..., ge=0.0, le=1.0, description="Mean/peak visual embedding cosine similarity")
    temporal_alignment_score: float = Field(..., ge=0.0, le=1.0, description="DTW sequence temporal alignment score")
    combined_replay_score: float = Field(..., ge=0.0, le=1.0, description="Weighted composite replay score")
    matched_frame_pairs: List[Tuple[int, int]] = Field(default_factory=list, description="Pairs of (replay_f, source_f)")
    alignment_path: List[Tuple[int, int]] = Field(default_factory=list, description="DTW warping path indices")
    relative_speed: float = Field(1.0, description="Estimated replay playback speed relative to live (e.g. 0.5 for 2x slow-mo)")
    replay_confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in replay match")
    is_confirmed: bool = Field(False, description="True if score exceeds confirmed replay threshold")
    verification_status: str = Field("CONFIRMED_REPLAY", description="CONFIRMED_REPLAY, REJECTED_FALSE_MATCH, or AMBIGUOUS_CANDIDATE")
    local_inlier_count: int = Field(0, description="Total SIFT inliers in play area")
    dynamic_inlier_count: int = Field(0, description="SIFT inliers on dynamic player/foreground regions")
    local_inlier_ratio: float = Field(0.0, description="Mean or peak SIFT inlier ratio in play area")
    static_background_match_ratio: float = Field(0.0, description="Fraction of inliers falling on static background")
    player_configuration_similarity: float = Field(0.0, description="Player spatial distribution similarity [0.0, 1.0]")
    motion_consistency: float = Field(0.0, description="Sequence motion progression consistency [0.0, 1.0]")
    ball_action_consistency: Optional[float] = Field(None, description="Ball progression consistency if available")
    clock_consistency: Optional[float] = Field(None, description="Scoreboard match clock consistency if available")
    rejection_reason: Optional[str] = Field(None, description="Detailed rationale if rejected or ambiguous")
    evidence_provenance: Dict[str, Any] = Field(default_factory=dict, description="Detailed signal breakdown provenance")


class BroadcastSegment(BaseModel):
    """Canonical broadcast segment bounded by camera cuts or clip boundaries."""
    model_config = ConfigDict(extra="allow")

    segment_id: str = Field(..., description="Unique segment identifier, e.g. seg_000, seg_001")
    start_frame: int = Field(..., ge=0, description="First frame of segment (0-indexed, inclusive)")
    end_frame: int = Field(..., ge=0, description="Last frame of segment (0-indexed, inclusive)")
    start_time_seconds: float = Field(..., ge=0.0, description="Start timestamp in seconds")
    end_time_seconds: float = Field(..., ge=0.0, description="End timestamp in seconds")
    duration_seconds: float = Field(..., ge=0.0, description="Segment duration in seconds")

    segment_type: BroadcastSegmentType = Field(..., description="Canonical classification: LIVE_PLAY, REPLAY, NON_PLAY, UNKNOWN")
    classification_confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score [0.0, 1.0]")
    classification_reasons: List[str] = Field(default_factory=list, description="Auditable reasons supporting classification")
    analysis_eligible: bool = Field(..., description="True ONLY for LIVE_PLAY; False for REPLAY, NON_PLAY, UNKNOWN")

    # Multi-signal feature summaries
    pitch_visibility_score: float = Field(0.0, ge=0.0, le=1.0, description="Estimated pitch green fraction [0.0, 1.0]")
    player_count_summary: Dict[str, Any] = Field(default_factory=dict, description="Summary of visible player counts")
    ball_evidence_summary: Dict[str, Any] = Field(default_factory=dict, description="Summary of ball evidence")
    camera_scale: CameraScale = Field(CameraScale.UNKNOWN, description="Estimated camera framing: WIDE, MEDIUM, CLOSE_UP")
    non_play_reason: Optional[str] = Field(None, description="Optional descriptive non-play rationale")

    # Cut & Downstream orchestration semantics
    camera_cut_before: bool = Field(False, description="True if segment begins with a camera cut")
    camera_cut_after: bool = Field(False, description="True if segment ends with a camera cut")
    requires_recalibration: bool = Field(False, description="True if downstream pitch calibration must reset")
    local_tracking_boundary: bool = Field(False, description="True if downstream player tracking continuity must reset")

    # Replay fields
    possible_replay: bool = Field(False, description="True if segment has suggestive replay evidence")
    replay_of_segment_id: Optional[str] = Field(None, description="ID of source LIVE_PLAY segment if confirmed replay")
    replay_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Replay match confidence")

    # Frame sampling provenance
    sampled_frames: List[int] = Field(default_factory=list, description="Representative frame IDs inspected for features")
    provenance: Dict[str, Any] = Field(default_factory=dict, description="Pipeline version and provenance metadata")


class BroadcastRunMetadata(BaseModel):
    """Complete execution metadata for broadcast segment filtering run."""
    model_config = ConfigDict(extra="allow")

    video_path: str = Field(..., description="Source video path")
    video_hash: Optional[str] = Field(None, description="SHA256 or identifier of source video")
    frame_count: int = Field(..., ge=0, description="Total frames processed")
    fps: float = Field(..., gt=0.0, description="Video framerate")
    duration: float = Field(..., ge=0.0, description="Total video duration in seconds")
    resolution: Tuple[int, int] = Field(..., description="Video resolution (width, height)")

    number_of_cuts: int = Field(..., ge=0, description="Total camera cuts detected")
    number_of_segments: int = Field(..., ge=0, description="Total broadcast segments emitted")
    live_play_count: int = Field(..., ge=0, description="Count of LIVE_PLAY segments")
    replay_count: int = Field(..., ge=0, description="Count of REPLAY segments")
    non_play_count: int = Field(..., ge=0, description="Count of NON_PLAY segments")
    unknown_count: int = Field(..., ge=0, description="Count of UNKNOWN segments")

    analysis_eligible_duration_seconds: float = Field(..., ge=0.0, description="Total eligible LIVE_PLAY duration in seconds")
    excluded_duration_seconds: float = Field(..., ge=0.0, description="Total excluded duration in seconds")

    confirmed_replay_segments: int = Field(0, ge=0, description="Count of confirmed REPLAY segments")
    confirmed_canonical_links: int = Field(0, ge=0, description="Count of confirmed canonical replay links")
    candidate_links: int = Field(0, ge=0, description="Count of ambiguous/candidate replay links")
    rejected_false_matches: int = Field(0, ge=0, description="Count of rejected false replay matches")

    replay_detection_availability: str = Field(..., description="AVAILABLE, DEGRADED, or UNAVAILABLE")
    dinov2_model_identifier: Optional[str] = Field(None, description="DINOv2 model identifier if visual embeddings used")
    runtime_breakdown: Dict[str, float] = Field(default_factory=dict, description="Runtimes in seconds per sub-task")
    configuration_hash: str = Field(..., description="Hash of the BroadcastConfig applied")
