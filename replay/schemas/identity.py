"""Canonical schemas for Stage 5 — Team Affiliation & Jersey Number Recognition."""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class TeamAffiliation(BaseModel):
    """Track-level team affiliation decision."""
    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., description="Canonical team label: TEAM_A, TEAM_B, REFEREE, UNKNOWN")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence of team assignment")
    method: str = Field(..., description="Classification method identifier (e.g. kmeans_torso_hsv, spatial_proximity)")
    evidence_count: int = Field(..., ge=0, description="Number of observation frames used for feature extraction")
    raw_cluster_id: Optional[int] = Field(None, description="Internal cluster index before canonical orientation mapping")
    feature_quality: float = Field(default=1.0, ge=0.0, le=1.0, description="Mean quality score of aggregated torso features")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AlternativeJerseyCandidate(BaseModel):
    """Alternative jersey candidate vote summary."""
    model_config = ConfigDict(extra="forbid")

    number: int = Field(..., ge=1, le=99)
    weighted_votes: float = Field(..., ge=0.0)
    vote_share: float = Field(..., ge=0.0, le=1.0)
    observation_count: int = Field(..., ge=1)


class JerseyRecognition(BaseModel):
    """Track-level jersey number recognition result."""
    model_config = ConfigDict(extra="forbid")

    number: Optional[int] = Field(None, ge=1, le=99, description="Recognized jersey number (1-99) or null if unknown")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence of winning jersey number")
    status: str = Field(
        ...,
        description="Recognition status: CONFIDENT, LOW_CONFIDENCE, UNKNOWN, CONFLICTING"
    )
    evidence_count: int = Field(..., ge=0, description="Total number of OCR observations for this track")
    supporting_frame_count: int = Field(default=0, ge=0, description="Number of independent frames voting for winning number")
    contradicting_frame_count: int = Field(default=0, ge=0, description="Number of frames voting for different numbers")
    weighted_vote: float = Field(default=0.0, ge=0.0, description="Total accumulated weighted vote for winning number")
    best_quality_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Highest visual quality score among supporting frames")
    median_ocr_confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Median raw OCR confidence across supporting frames")
    alternatives: List[AlternativeJerseyCandidate] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TrackAttributes(BaseModel):
    """Canonical track identity attributes enriching Stage 4 tracklets."""
    model_config = ConfigDict(extra="forbid")

    track_id: int = Field(..., ge=1, description="Persistent visual track ID matching Stage 4 canonical track")
    player_id: Optional[str] = Field(None, description="Persistent player identity (e.g. P007)")
    class_name: str = Field(..., description="Canonical entity class: player, goalkeeper, referee, ball")
    team: TeamAffiliation = Field(..., description="Team affiliation decision")
    jersey: JerseyRecognition = Field(..., description="Jersey recognition decision")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class JerseyEvidenceItem(BaseModel):
    """Frame-level OCR evidence observation for an entity crop."""
    model_config = ConfigDict(extra="forbid")

    track_id: int = Field(..., ge=1)
    frame_id: int = Field(..., ge=0)
    timestamp_ms: int = Field(default=0, ge=0)
    crop_path: Optional[str] = Field(None, description="Optional path to cached crop image")
    raw_ocr_text: str = Field(..., description="Raw text returned by OCR engine")
    normalized_number: Optional[int] = Field(None, ge=1, le=99, description="Validated integer 1-99 or null")
    ocr_confidence: float = Field(..., ge=0.0, le=1.0)
    crop_quality: float = Field(..., ge=0.0, le=1.0, description="Sharpness, size, and aspect quality score")
    orientation_hint: str = Field("unknown", description="Orientation estimate: front, back, side, unknown")
    vote_weight: float = Field(default=0.0, ge=0.0, description="Effective weight contributed to tracklet vote")
    metadata: Dict[str, Any] = Field(default_factory=dict)
