"""Portable RE:PLAY tactical scenario schema."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class ObservationState(str, Enum):
    OBSERVED = "observed"
    INFERRED = "inferred"


class ScenarioEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity_id: str
    source_track_id: int
    display_name: str
    role: str
    team_id: str
    identity_kind: str = "tracker_identity_not_roster_identity"
    team_provenance: str
    original_tracker_ids: list[int] = Field(default_factory=list)
    proposed_physical_player_id: Optional[str] = None
    identity_confidence: Optional[float] = Field(None, ge=0, le=1)
    identity_provenance: Optional[str] = None


class ScenarioEntitySample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity_id: str
    x_m: float
    y_m: float
    z_m: float = 0.0
    velocity_x_mps: Optional[float] = None
    velocity_y_mps: Optional[float] = None
    speed_mps: Optional[float] = Field(None, ge=0)
    observation_state: ObservationState
    source_confidence: Optional[float] = Field(None, ge=0, le=1)
    source_frame_id: int
    image_bbox: Optional[dict[str, float]] = None
    image_anchor_point: Optional[list[float]] = None
    projection_status: Optional[str] = None
    original_entity_id: Optional[str] = None
    reconciliation_status: Optional[str] = None


class ScenarioBallSample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x_m: float
    y_m: float
    z_m: float = Field(0.0, ge=0)
    velocity_x_mps: Optional[float] = None
    velocity_y_mps: Optional[float] = None
    velocity_z_mps: Optional[float] = None
    observation_state: ObservationState
    source_confidence: Optional[float] = Field(None, ge=0, le=1)
    ground_plane_assumption: bool = True
    image_bbox: Optional[dict[str, float]] = None
    image_center: Optional[list[float]] = None
    reliability_state: Optional[str] = None
    reliability_provenance: dict[str, Any] = Field(default_factory=dict)
    airborne_ground_position_unverified: bool = False


class ScenarioRejectedBallCandidate(BaseModel):
    """Detector-backed candidate retained after experimental rejection."""

    model_config = ConfigDict(extra="forbid")
    candidate_id: str
    reliability_state: str = "REJECTED_FALSE_POSITIVE"
    source_confidence: Optional[float] = Field(None, ge=0, le=1)
    image_bbox: Optional[dict[str, float]] = None
    image_center: Optional[list[float]] = None
    projected_x_m: Optional[float] = None
    projected_y_m: Optional[float] = None
    rejection_reasons: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)


class ScenarioRejectedObservation(BaseModel):
    """Image-space evidence excluded from the 3D reconstruction."""

    model_config = ConfigDict(extra="forbid")
    source_track_id: Optional[int] = None
    entity_id: Optional[str] = None
    role: Optional[str] = None
    image_bbox: Optional[dict[str, float]] = None
    image_anchor_point: Optional[list[float]] = None
    projected_x_m: Optional[float] = None
    projected_y_m: Optional[float] = None
    projection_status: str
    reason: str


class ScenarioFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frame_id: int
    source_timestamp_ms: int
    scenario_time_ms: int = Field(..., ge=0)
    shot_id: Optional[str] = None
    entities: list[ScenarioEntitySample] = Field(default_factory=list)
    ball: Optional[ScenarioBallSample] = None
    ball_reliability_state: Optional[str] = None
    missing_entity_ids: list[str] = Field(default_factory=list)
    rejected_source_entities: int = 0
    rejected_observations: list[ScenarioRejectedObservation] = Field(default_factory=list)
    rejected_ball_candidates: list[ScenarioRejectedBallCandidate] = Field(default_factory=list)
    calibration_status: str = "not_reported"
    homography_image_to_pitch: Optional[list[list[float]]] = None


class TacticalScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = "replay.tactical-scenario.v1"
    scenario_id: str
    title: str
    data_kind: str
    duration_ms: int = Field(..., gt=0)
    nominal_fps: float = Field(..., gt=0)
    coordinate_system: dict[str, Any]
    pitch: dict[str, Any]
    interpolation_policy: dict[str, Any]
    source: dict[str, Any]
    entities: list[ScenarioEntity]
    frames: list[ScenarioFrame]
    validation: dict[str, Any] = Field(default_factory=dict)
