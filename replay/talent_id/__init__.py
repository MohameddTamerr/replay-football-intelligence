"""RE:PLAY Talent ID — live practice player assessment.

Pipeline (on top of existing RE:PLAY stages):
  Camera / practice video
    → YOLO detection + tracking / OSNet (existing)
    → RTMPose movement features (adapter; stub until worker wired)
    → pitch calibration + ball/tactical/decision features (existing)
    → live feature vectors
    → rule-weighted / XGBoost Talent ID scores
    → strengths, weak spots, role-aware recommendations
"""

from replay.talent_id.config import TalentIDConfig
from replay.talent_id.live import (
    LiveTalentIDSession,
    run_talent_id_pipeline,
    run_talent_id_video,
)
from replay.talent_id.physical import PhysicalMetrics, compute_physical
from replay.talent_id.pose_features import PoseMetrics, compute_pose_features
from replay.talent_id.role_profiles import (
    ROLE_PROFILES,
    RoleProfile,
    best_fitting_role,
    get_profile,
)
from replay.talent_id.extractor import FeatureVector, extract_features
from replay.talent_id.player_window import (
    BallEvent,
    PlayerWindow,
    PoseFrame,
    TacticalFrame,
    TrackPoint,
)
from replay.talent_id.technical import TechnicalMetrics, compute_technical
from replay.talent_id.schemas import (
    LivePlayerCard,
    LiveSessionSnapshot,
    PlayingPosition,
    PlayerFeatureVector,
    TalentDimension,
    TalentRecommendation,
)

__all__ = [
    "TalentIDConfig",
    "LiveTalentIDSession",
    "run_talent_id_pipeline",
    "run_talent_id_video",
    "PhysicalMetrics",
    "compute_physical",
    "PoseMetrics",
    "compute_pose_features",
    "RoleProfile",
    "ROLE_PROFILES",
    "get_profile",
    "best_fitting_role",
    "FeatureVector",
    "extract_features",
    "TechnicalMetrics",
    "compute_technical",
    "TrackPoint",
    "BallEvent",
    "PoseFrame",
    "TacticalFrame",
    "PlayerWindow",
    "LivePlayerCard",
    "LiveSessionSnapshot",
    "PlayingPosition",
    "PlayerFeatureVector",
    "TalentDimension",
    "TalentRecommendation",
]
