"""Tracking module, abstract interfaces, and baselines."""

from replay.tracking.base import BaseTracker
from replay.tracking.bytetrack import ByteTrackBaseline
from replay.tracking.ball_tracker import BallTracker
from replay.tracking.enhanced_ball_tracker import EnhancedBallTracker
from replay.tracking.identity_tracker import IdentityAwareTracker
from replay.tracking.kit_descriptor import KitDescriptorExtractor, bhattacharyya_distance
from replay.tracking.pitch_gating import PitchMotionGater
from replay.tracking.reid_extractor import ReIDFeatureExtractor
from replay.tracking.reid_tracker import StrongSORTReIDBaseline
from replay.tracking.runner import TrackingSequenceRunner

__all__ = [
    "BaseTracker",
    "ByteTrackBaseline",
    "BallTracker",
    "EnhancedBallTracker",
    "IdentityAwareTracker",
    "KitDescriptorExtractor",
    "PitchMotionGater",
    "ReIDFeatureExtractor",
    "StrongSORTReIDBaseline",
    "TrackingSequenceRunner",
]
