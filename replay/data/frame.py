"""In-memory VideoFrame data contract for frame-level image buffers."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Tuple
import numpy as np


@dataclass(frozen=True)
class VideoFrame:
    """In-memory representation of a single decoded video frame.
    
    CRITICAL ARCHITECTURAL NOTE:
    This class is strictly an in-memory execution contract. The raw NumPy `image`
    array is NEVER serialized into JSON or disk manifests.
    """
    frame_id: int
    timestamp_ms: int
    image: np.ndarray  # RGB color format (H, W, 3)
    width: int
    height: int
    source_path: str

    @property
    def shape(self) -> Tuple[int, int, int]:
        """(height, width, channels) shape of the frame buffer."""
        return self.image.shape

    @property
    def aspect_ratio(self) -> float:
        """Aspect ratio (width / height)."""
        return self.width / max(1, self.height)

    @property
    def image_rgb(self) -> np.ndarray:
        """RGB image array buffer (alias to .image)."""
        return self.image

    def __repr__(self) -> str:
        return (
            f"VideoFrame(frame_id={self.frame_id}, "
            f"timestamp_ms={self.timestamp_ms}ms, "
            f"resolution={self.width}x{self.height}, "
            f"source='{self.source_path}')"
        )
