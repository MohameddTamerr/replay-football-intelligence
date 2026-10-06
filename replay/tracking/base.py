"""Abstract interface for multi-object tracking (MOT) backends."""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from replay.schemas.perception import DetectionItem, TrackObservation, TrackedEntity


class BaseTracker(ABC):
    """Abstract interface contract for multi-object tracking and association.
    
    Implementations (such as ByteTrack, StrongSORT, or ReIDTracker) must inherit
    from this class and return standardized TrackObservation instances.
    """

    def __init__(self, backend_name: str = "base"):
        self.backend_name = backend_name

    @abstractmethod
    def init_tracker(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize tracker parameters (e.g. Kalman settings, thresholds)."""
        pass

    @abstractmethod
    def update(
        self,
        detections: List[DetectionItem],
        frame: Optional[Any] = None,
        frame_id: int = 0,
        timestamp_ms: int = 0,
    ) -> List[TrackObservation]:
        """Update tracker state with new detections for a frame.
        
        Args:
            detections: List of DetectionItem instances in this frame.
            frame: Optional RGB frame array for appearance feature extraction (ReID).
            frame_id: Current frame number.
            timestamp_ms: Current presentation timestamp in milliseconds.
            
        Returns:
            List of TrackObservation instances with persistent track IDs.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Clear active tracks and reset state for a new video clip or shot cut."""
        pass

