"""Abstract interface for football entity detection backends."""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, List, Optional
from replay.schemas.perception import DetectionItem


class BaseDetector(ABC):
    """Abstract interface contract for entity detectors (players, referees, ball).
    
    Implementations (such as Ultralytics, TrackLab, or RT-DETR) must inherit from
    this class and return standardized DetectionItem instances.
    """

    def __init__(self, backend_name: str = "base"):
        self.backend_name = backend_name
        self.is_loaded: bool = False

    @abstractmethod
    def load_model(self, weights_path: Optional[str] = None, device: str = "cpu") -> None:
        """Load model weights and allocate memory on the target device."""
        pass

    @abstractmethod
    def detect_frame(self, frame: Any, frame_id: int = 0) -> List[DetectionItem]:
        """Run detection on a single RGB frame (typically a NumPy array)."""
        pass

    def detect_batch(self, frames: List[Any], start_frame_id: int = 0) -> List[List[DetectionItem]]:
        """Run detection across a batch of frames.
        
        Default fallback implementation loops through detect_frame.
        Backends can override for high-efficiency batched tensor inference.
        """
        results = []
        for i, frame in enumerate(frames):
            results.append(self.detect_frame(frame, frame_id=start_frame_id + i))
        return results

    @abstractmethod
    def unload_model(self) -> None:
        """Release weights and trigger GPU memory deallocation."""
        pass
