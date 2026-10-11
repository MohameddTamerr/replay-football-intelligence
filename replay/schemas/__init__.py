"""Canonical Pydantic v2 schemas for RE:PLAY."""

from replay.schemas.common import (
    BoundingBox,
    EntityRole,
    PitchPoint,
    PixelBoundingBox,
    TeamSide,
    Velocity2D,
    Velocity3D,
)
from replay.schemas.calibration import CalibrationResult
from replay.schemas.perception import (
    CameraParameters,
    DetectionItem,
    PerceptionState,
    TrackedEntity,
    TrackObservation,
    Tracklet,
)
from replay.schemas.gamestate import (
    BallState,
    CalibrationMode,
    EntityState,
    EventContext,
    GameState,
    GameStateFrame,
    PlayerState,
    PossessionInfo,
    ProjectionStatus,
    TrajectoryPoint,
)
from replay.schemas.tactical import (
    ActionActorAttribution,
    ActorAttributionStatus,
    AttackDirection,
    AttackDirectionInfo,
    CoverageQuality,
    EventTacticalSnapshot,
    GlobalTacticalFeatures,
    PassingLane,
    PassingLaneFeatures,
    PassingLaneQuality,
    PersistentIdentityStatus,
    PersistentPlayerIdentity,
    PlayerIdentityMap,
    PlayerTacticalFeatures,
    PressureFeatures,
    PressureQuality,
    TacticalFrame,
    TacticalState,
    TacticalUncertaintyReason,
    TeamShape,
    TeamShapeFeatures,
)
from replay.schemas.decision import (
    AlternativeDecision,
    DecisionAssessment,
)
from replay.schemas.identity import (
    AlternativeJerseyCandidate,
    JerseyEvidenceItem,
    JerseyRecognition,
    TeamAffiliation,
    TrackAttributes,
)
from replay.schemas.possession import (
    BallTrajectoryPoint,
    DistanceZone,
    PossessionEvidence,
    PossessionSegment,
    PossessionState,
    PossessionStateType,
    TrajectoryQuality,
    TransitionType,
    UncertaintyReason,
)
from replay.schemas.video import VideoMetadata

__all__ = [
    # Common
    "BoundingBox",
    "EntityRole",
    "PitchPoint",
    "PixelBoundingBox",
    "TeamSide",
    "Velocity2D",
    "Velocity3D",
    # Possession & Trajectory (Stage 8)
    "BallTrajectoryPoint",
    "DistanceZone",
    "PossessionEvidence",
    "PossessionSegment",
    "PossessionState",
    "PossessionStateType",
    "TrajectoryQuality",
    "TransitionType",
    "UncertaintyReason",
    # Perception / Calibration
    "CalibrationResult",
    "CameraParameters",
    "DetectionItem",
    "PerceptionState",
    "TrackedEntity",
    "TrackObservation",
    "Tracklet",
    # GameState
    "BallState",
    "CalibrationMode",
    "EntityState",
    "EventContext",
    "GameState",
    "GameStateFrame",
    "PlayerState",
    "PossessionInfo",
    "ProjectionStatus",
    "TrajectoryPoint",
    # Tactical
    "PassingLane",
    "TacticalState",
    "TeamShape",
    # Decision
    "AlternativeDecision",
    "DecisionAssessment",
    # Identity
    "AlternativeJerseyCandidate",
    "JerseyEvidenceItem",
    "JerseyRecognition",
    "TeamAffiliation",
    "TrackAttributes",
    # Video
    "VideoMetadata",
]
