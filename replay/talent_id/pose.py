"""Pose estimation adapters for live Talent ID (RTMPose preferred)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from replay.talent_id.schemas import PoseFrameFeatures

logger = logging.getLogger("talent_id.pose")


class BasePoseEstimator(ABC):
    """Pluggable pose backend — mirrors RE:PLAY BaseDetector/BaseTracker pattern."""

    backend_name: str = "base"

    @abstractmethod
    def check_availability(self) -> Tuple[bool, str, Dict[str, Any]]:
        """Return (ok, reason, diagnostics)."""

    @abstractmethod
    def estimate_frame(
        self,
        frame: Any,
        tracks: List[Dict[str, Any]],
        frame_id: int,
        timestamp_ms: int,
    ) -> List[PoseFrameFeatures]:
        """Estimate pose features for tracked players in one frame.

        ``tracks`` items should include at least ``track_id`` and optional
        ``image_bbox`` / ``pitch_x`` / ``pitch_y``.
        """


class StubPoseEstimator(BasePoseEstimator):
    """No-op pose backend used until RTMPose worker is installed.

    Emits empty/unavailable pose features so the live pipeline can run end-to-end
    on tracking + tactical signals alone.
    """

    backend_name = "stub"

    def check_availability(self) -> Tuple[bool, str, Dict[str, Any]]:
        return True, "Stub pose backend always available", {"backend": self.backend_name}

    def estimate_frame(
        self,
        frame: Any,
        tracks: List[Dict[str, Any]],
        frame_id: int,
        timestamp_ms: int,
    ) -> List[PoseFrameFeatures]:
        results: List[PoseFrameFeatures] = []
        for track in tracks:
            tid = track.get("track_id")
            if tid is None:
                continue
            results.append(
                PoseFrameFeatures(
                    track_id=int(tid),
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    keypoints_available=False,
                    confidence=0.0,
                )
            )
        return results


class RTMPoseEstimator(BasePoseEstimator):
    """RTMPose adapter (subprocess / external env — not loaded in core yet).

    Wire to ``external/replay-pose`` when weights and worker are available.
    Until then ``check_availability`` reports unavailable and callers should
    fall back to ``StubPoseEstimator``.
    """

    backend_name = "rtmpose"

    def __init__(
        self,
        python_path: Optional[str] = None,
        worker_script: Optional[str] = None,
        weights_path: Optional[str] = None,
        device: str = "cuda",
    ):
        self.python_path = python_path
        self.worker_script = worker_script
        self.weights_path = weights_path
        self.device = device

    def check_availability(self) -> Tuple[bool, str, Dict[str, Any]]:
        # Intentionally conservative: RTMPose worker is a follow-up integration.
        return (
            False,
            "RTMPose worker not wired yet — use stub or install external/replay-pose",
            {
                "backend": self.backend_name,
                "python_path": self.python_path,
                "worker_script": self.worker_script,
                "weights_path": self.weights_path,
            },
        )

    def estimate_frame(
        self,
        frame: Any,
        tracks: List[Dict[str, Any]],
        frame_id: int,
        timestamp_ms: int,
    ) -> List[PoseFrameFeatures]:
        ok, reason, _ = self.check_availability()
        if not ok:
            logger.debug("RTMPose unavailable (%s); returning empty pose features", reason)
            return StubPoseEstimator().estimate_frame(frame, tracks, frame_id, timestamp_ms)
        raise NotImplementedError("RTMPose frame inference worker not implemented yet")


def build_pose_estimator(backend: str = "stub", **kwargs: Any) -> BasePoseEstimator:
    """Factory for pose backends."""
    name = (backend or "stub").lower()
    if name in {"stub", "none", "off"}:
        return StubPoseEstimator()
    if name in {"rtmpose", "rtm"}:
        est = RTMPoseEstimator(**kwargs)
        ok, reason, _ = est.check_availability()
        if not ok:
            logger.warning("Falling back to stub pose: %s", reason)
            return StubPoseEstimator()
        return est
    raise ValueError(f"Unknown pose backend: {backend}")
