"""GameState canonical schema (Pitch-Coordinate Football Ground Truth & Reconstruction)."""

from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field
from replay.schemas.common import BoundingBox, EntityRole, PixelBoundingBox, TeamSide
from replay.schemas.perception import CameraParameters


class CalibrationMode(str, Enum):
    """Provenance mode of the frame-level camera calibration / homography."""
    DIRECT = "DIRECT"
    INTERPOLATED = "INTERPOLATED"
    HELD = "HELD"
    UNAVAILABLE = "UNAVAILABLE"


class ProjectionStatus(str, Enum):
    """Spatial validity and field boundary status of a pitch coordinate projection."""
    VALID_ON_PITCH = "VALID_ON_PITCH"
    VALID_OFF_PITCH = "VALID_OFF_PITCH"
    OUTLIER = "OUTLIER"
    NO_CALIBRATION = "NO_CALIBRATION"
    INVALID_HOMOGRAPHY = "INVALID_HOMOGRAPHY"


class EntityState(BaseModel):
    """Reconstructed spatial and identity state of a tracked human entity in a single frame."""
    model_config = ConfigDict(extra="allow")

    track_id: int = Field(..., description="Anonymous persistent tracklet identifier")
    track_label: str = Field(..., description="Canonical formatted track label (e.g., 'T034')")
    class_name: str = Field(..., description="Entity classification: 'player', 'goalkeeper', 'referee'")
    role_hint: str = Field(..., description="Role hint from upstream detector / tracker")
    team_label: Optional[str] = Field(None, description="Approved Stage 5 team affiliation: 'TEAM_A', 'TEAM_B', 'UNKNOWN', or None")
    team_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of team affiliation")

    jersey_number: Optional[int] = Field(None, ge=1, le=99, description="Jersey number if and only if CONFIDENT in Stage 5, else None")
    jersey_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of jersey number recognition")
    jersey_status: str = Field("UNKNOWN", description="Stage 5 jersey status: 'CONFIDENT', 'LOW_CONFIDENCE', 'UNKNOWN', 'CONFLICTING'")

    player_id: Optional[str] = Field(None, description="Persistent match-specific player identity (e.g., 'P034')")
    team_id: Optional[str] = Field(None, description="Persistent canonical team identity (e.g., 'TEAM_A')")
    identity_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of persistent player identity")

    image_bbox: PixelBoundingBox = Field(..., description="Image bounding box in pixel coordinates")
    image_anchor_point: Tuple[float, float] = Field(..., description="Foot / ground contact anchor (u, v) = ((x1+x2)/2, y2)")

    pitch_x: Optional[float] = Field(None, description="Metric pitch length X coordinate (meters), center-origin [-52.5, +52.5]")
    pitch_y: Optional[float] = Field(None, description="Metric pitch width Y coordinate (meters), center-origin [-34.0, +34.0]")

    pitch_position_raw: Optional[Tuple[float, float]] = Field(None, description="Unfiltered raw homography projection [X, Y] in meters")
    pitch_position_filtered: Optional[Tuple[float, float]] = Field(None, description="Conservatively filtered trajectory position [X, Y] in meters")

    projection_status: ProjectionStatus = Field(ProjectionStatus.VALID_ON_PITCH, description="Projection geometric classification")
    projection_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Heuristic projection quality/confidence")

    is_predicted: bool = Field(False, description="True if position is temporal tracking prediction, False if directly detected")
    detection_id: Optional[str] = Field(None, description="Reference to upstream Stage 3 detection if observed, else None")

    tracker_active: bool = Field(True, description="True if active in Stage 4 multi-object tracker")
    continuity_eligible: bool = Field(True, description="True if short predicted state eligible for temporal continuity / interpolation")
    tactical_analysis_eligible: bool = Field(True, description="True if eligible for instantaneous tactical calculations (default: OBSERVED humans only)")
    analysis_eligible: bool = Field(True, description="Backwards compatible alias for tactical_analysis_eligible")
    lifecycle_state: str = Field("OBSERVED", description="Lifecycle state: 'OBSERVED', 'PREDICTED_SHORT_GAP', 'PREDICTED_STALE'")
    prediction_age_frames: int = Field(0, ge=0, description="Consecutive frames entity has been in predicted state (0 if observed)")

    tracking_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of tracking association")
    source_provenance: Dict[str, Any] = Field(default_factory=dict, description="Traceability metadata pointing to upstream stages")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Descriptive metrics and diagnostic flags (e.g., speed, flags)")


class BallState(BaseModel):
    """State of the match ball in image and metric pitch space.
    
    CRITICAL SEMANTIC NOTE:
    Planar pitch homography assumes ground-plane turf contact (Z = 0).
    A football in flight will project distortedly onto the planar pitch.
    This projection represents an approximate ground-plane contact, NOT true 3D position.
    """
    model_config = ConfigDict(extra="allow")

    track_id: Optional[int] = Field(1, description="Ball tracklet identifier")
    bbox: Optional[BoundingBox] = Field(None, description="Image bounding box in source frame")
    image_center: Optional[Tuple[float, float]] = Field(None, description="Image center (u, v) = ((x1+x2)/2, (y1+y2)/2)")

    pitch_x: Optional[float] = Field(None, description="Metric pitch length X projection (meters)")
    pitch_y: Optional[float] = Field(None, description="Metric pitch width Y projection (meters)")
    pitch_z: Optional[float] = Field(default=0.0, ge=0.0, description="Turf height approximation (0.0 m in Stage 6)")

    is_predicted: bool = Field(False, description="True if tracking Kalman prediction, False if directly detected")
    detection_id: Optional[str] = Field(None, description="Upstream detection ID if directly observed")
    source: str = Field("DETECTED", description="Ball observation source: DETECTED, TRACKED_OPTICAL_FLOW, PREDICTED_KALMAN, INTERPOLATED, UNKNOWN")
    motion_state: str = Field("FLOOR", description="Vertical flight state: FLOOR, AIR, UNCERTAIN, UNKNOWN")
    motion_state_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of motion state")
    elevation_method: str = Field("KINEMATIC_INFERENCE", description="Method used for elevation estimation: KINEMATIC_INFERENCE, NONE, UNKNOWN")
    elevation_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of 3D elevation approximation")

    projection_status: ProjectionStatus = Field(ProjectionStatus.VALID_ON_PITCH, description="Planar projection validity")
    ground_plane_assumption: bool = Field(True, description="Always True: explicitly documents that projection assumes Z=0 turf plane")
    is_in_flight: bool = Field(False, description="Historical flight indicator flag")

    velocity_x: Optional[float] = Field(None, description="Planar velocity X in m/s")
    velocity_y: Optional[float] = Field(None, description="Planar velocity Y in m/s")
    velocity_z: Optional[float] = Field(None, description="Vertical velocity Z in m/s")

    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Detection or tracking confidence")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Descriptive provenance and speed metadata")


class GameStateFrame(BaseModel):
    """Canonical frame-level reconstructed game state fusing calibration, tracking, team, and jersey attributes."""
    model_config = ConfigDict(extra="allow")

    schema_version: str = Field("2.0.0", description="Schema specification version")
    frame_id: int = Field(..., ge=0, description="Video frame index (0-indexed)")
    timestamp_ms: int = Field(..., ge=0, description="Video presentation timestamp in milliseconds")
    shot_id: Optional[int] = Field(None, description="Broadcast shot/camera cut boundary identifier")

    calibration_status: str = Field("VALID", description="Calibration usability: 'VALID', 'INVALID', 'UNAVAILABLE'")
    calibration_source: str = Field("learned_yolo_pitch_baseline", description="Approved Stage 2 calibration source backend")
    calibration_mode: CalibrationMode = Field(CalibrationMode.DIRECT, description="Calibration provenance: DIRECT, INTERPOLATED, HELD, UNAVAILABLE")
    calibration_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Calibration confidence score")

    entities: List[EntityState] = Field(default_factory=list, description="All tracked human entities present in this frame")
    ball: Optional[BallState] = Field(None, description="Tracked match ball state and ground-plane projection")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Frame-level summary and diagnostic metadata")


class TrajectoryPoint(BaseModel):
    """Time-series point for an entity's reconstructed pitch trajectory."""
    model_config = ConfigDict(extra="allow")

    frame_id: int
    timestamp_ms: int
    pitch_x_raw: Optional[float] = None
    pitch_y_raw: Optional[float] = None
    pitch_x_filtered: Optional[float] = None
    pitch_y_filtered: Optional[float] = None
    projection_status: ProjectionStatus = ProjectionStatus.VALID_ON_PITCH
    is_predicted: bool = False
    speed_mps: Optional[float] = None
    flags: List[str] = Field(default_factory=list)


# --- Legacy / Backwards Compatibility Schemas for Existing Tests ---

class PlayerState(BaseModel):
    """Ground-truth physical state of a player on the metric pitch (legacy compatibility)."""
    model_config = ConfigDict(extra="forbid")

    track_id: int = Field(..., description="Persistent tracklet identifier")
    player_id: Optional[str] = Field(None, description="Unique roster player identity if resolved")
    team_id: Optional[str] = Field(None, description="Team identifier (e.g., 'arsenal', 'chelsea')")
    team_side: Optional[TeamSide] = Field(None, description="Team side relative to match: home, away, referee")
    jersey_number: Optional[int] = Field(None, ge=1, le=99, description="Recognized jersey number")
    role: EntityRole = Field(EntityRole.PLAYER, description="Player on-pitch role")
    bbox: Optional[BoundingBox] = Field(None, description="Image bounding box in source frame")
    pitch_x: Optional[float] = Field(None, description="Pitch length coordinate in meters [-52.5, +52.5]")
    pitch_y: Optional[float] = Field(None, description="Pitch width coordinate in meters [-34.0, +34.0]")
    velocity_x: Optional[float] = Field(None, description="Velocity along X in m/s")
    velocity_y: Optional[float] = Field(None, description="Velocity along Y in m/s")
    speed: Optional[float] = Field(None, ge=0.0, description="Scalar speed in m/s")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Confidence of state estimate")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PossessionInfo(BaseModel):
    """Possession attribution and game phase at this frame timestamp."""
    model_config = ConfigDict(extra="forbid")

    controlling_team_id: Optional[str] = Field(None, description="Identifier of the team currently in possession")
    controlling_player_track_id: Optional[int] = Field(None, description="Track ID of the player currently on the ball")
    state: str = Field("open_play", description="State: open_play, set_piece, loose_ball, out_of_play")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Confidence of possession attribution")


class EventContext(BaseModel):
    """Discrete match event active at or near this frame timestamp."""
    model_config = ConfigDict(extra="forbid")

    event_type: Optional[str] = Field(None, description="Event: pass, shot, tackle, turnover, foul, clearance")
    team_id: Optional[str] = Field(None, description="Team initiating or involved in the event")
    actor_track_id: Optional[int] = Field(None, description="Track ID of primary actor")
    target_track_id: Optional[int] = Field(None, description="Track ID of targeted player/recipient")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence of event detection")


class GameState(BaseModel):
    """Canonical ground truth state of the match at a specific frame timestamp (legacy compatibility)."""
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field("2.0.0", description="Schema specification version")
    match_id: str = Field(..., description="Match identifier")
    clip_id: str = Field(..., description="Clip identifier")
    frame_id: int = Field(..., ge=0, description="Monotonically increasing frame index")
    timestamp_ms: int = Field(..., ge=0, description="Video timestamp in milliseconds")
    camera: CameraParameters = Field(default_factory=CameraParameters)
    players: List[PlayerState] = Field(default_factory=list)
    ball: BallState = Field(default_factory=BallState)
    possession: PossessionInfo = Field(default_factory=PossessionInfo)
    event_context: Optional[EventContext] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

