"""RE:PLAY — Broadcast Segment Filter V1.

Identifies eligible LIVE football segments for tactical analysis while filtering
out non-play footage (close-ups, crowd, bench, graphics) and television replays.
"""

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.schemas import (
    BroadcastRunMetadata,
    BroadcastSegment,
    BroadcastSegmentType,
    CameraCut,
    CameraScale,
    NonPlayReason,
    ReplayLink,
)
from replay.broadcast.shot_detector import detect_camera_cuts
from replay.broadcast.segment_features import extract_segment_features, sample_representative_frames
from replay.broadcast.segment_classifier import classify_broadcast_segment
from replay.broadcast.temporal_matcher import align_embedding_sequences
from replay.broadcast.replay_matcher import ReplayMatcher
from replay.broadcast.state_machine import BroadcastStateMachine
from replay.broadcast.ai_bridge import AIBridge
from replay.broadcast.runner import run_broadcast_segment_filter
from replay.broadcast.visualizer import BroadcastVisualizer

__all__ = [
    "BroadcastConfig",
    "BroadcastSegment",
    "BroadcastSegmentType",
    "CameraCut",
    "CameraScale",
    "NonPlayReason",
    "ReplayLink",
    "BroadcastRunMetadata",
    "detect_camera_cuts",
    "extract_segment_features",
    "sample_representative_frames",
    "classify_broadcast_segment",
    "align_embedding_sequences",
    "ReplayMatcher",
    "BroadcastStateMachine",
    "AIBridge",
    "run_broadcast_segment_filter",
    "BroadcastVisualizer",
]
