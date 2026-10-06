"""Deterministic, memory-safe video frame reader and iterator."""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Generator, Optional
import cv2
import numpy as np
from replay.core.exceptions import ReplayError
from replay.data.frame import VideoFrame
from replay.data.metadata_extractor import probe_video_metadata
from replay.data.timestamps import frame_to_timestamp, timestamp_to_frame
from replay.schemas.video import VideoMetadata

logger = logging.getLogger(__name__)


class VideoReader:
    """Memory-safe OpenCV video reader supporting sequential iteration, frame/timestamp seeking.
    
    CRITICAL PERFORMANCE & RESOURCE GUARANTEES:
    - Never loads an entire video into system RAM.
    - Yields transient VideoFrame objects.
    - VideoCapture native OS handles are strictly released upon context exit.
    """

    def __init__(self, video_path: Path | str, metadata: Optional[VideoMetadata] = None):
        self.path = Path(video_path).resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"Video file does not exist: {self.path}")

        self.metadata: VideoMetadata = metadata or probe_video_metadata(self.path)
        self._cap: Optional[cv2.VideoCapture] = None

    def _get_cap(self) -> cv2.VideoCapture:
        """Lazily initialize and return active OpenCV VideoCapture handle."""
        if self._cap is None or not self._cap.isOpened():
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise ReplayError(f"OpenCV could not open video: {self.path}")
        return self._cap

    def __enter__(self) -> VideoReader:
        self._get_cap()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying OpenCV VideoCapture resources."""
        if self._cap is not None:
            if self._cap.isOpened():
                self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        return self.metadata.fps

    @property
    def width(self) -> int:
        return self.metadata.width

    @property
    def height(self) -> int:
        return self.metadata.height

    @property
    def frame_count(self) -> Optional[int]:
        return self.metadata.frame_count

    @property
    def duration_ms(self) -> int:
        return self.metadata.duration_ms

    @property
    def duration_seconds(self) -> float:
        return self.metadata.duration_seconds

    def get_frame_by_index(self, frame_id: int) -> VideoFrame:
        """Retrieve a specific frame by its 0-indexed integer ID.
        
        Raises:
            ValueError: If frame_id < 0.
            IndexError: If frame_id is beyond known video bounds or decode fails.
        """
        if frame_id < 0:
            raise ValueError(f"frame_id must be non-negative, got {frame_id}")

        if self.frame_count is not None and frame_id >= self.frame_count:
            raise IndexError(
                f"Requested frame_id {frame_id} exceeds video frame count ({self.frame_count})"
            )

        cap = self._get_cap()
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_id))

        ret, bgr_frame = cap.read()
        if not ret or bgr_frame is None:
            raise IndexError(f"Failed to decode frame at index {frame_id} from {self.path.name}")

        # In OpenCV, after cap.read(), CAP_PROP_POS_FRAMES points to the next frame.
        # The index of the frame actually decoded is pos_after - 1.
        pos_after = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        actual_frame_id = pos_after if pos_after >= 0 else frame_id

        # Convert OpenCV standard BGR to RE:PLAY standard RGB
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        timestamp = frame_to_timestamp(actual_frame_id, self.fps)

        return VideoFrame(
            frame_id=actual_frame_id,
            timestamp_ms=timestamp,
            image=rgb_frame,
            width=self.width,
            height=self.height,
            source_path=str(self.path),
        )

    def get_frame_by_timestamp(self, timestamp_ms: int) -> VideoFrame:
        """Retrieve the nearest decoded frame for a given presentation timestamp in milliseconds.
        
        Rounding Strategy:
            Uses `timestamp_to_frame(timestamp_ms, fps)` which rounds half-up to
            the nearest frame index, ensuring deterministic timestamp lookup.
        """
        if timestamp_ms < 0:
            raise ValueError(f"timestamp_ms must be non-negative, got {timestamp_ms}")

        frame_id = timestamp_to_frame(timestamp_ms, self.fps)
        if self.frame_count is not None and self.frame_count > 0:
            frame_id = min(frame_id, self.frame_count - 1)
        return self.get_frame_by_index(frame_id)

    def iter_frames(
        self,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
        sample_fps: Optional[float] = None,
    ) -> Generator[VideoFrame, None, None]:
        """Stream frames sequentially with optional stride or target sampling framerate.
        
        Args:
            start_frame: Initial frame index (>= 0).
            end_frame: Exclusive upper frame boundary, or None to read to end.
            step: Stride between frames (default 1).
            sample_fps: If provided, computes an effective stride matching target FPS.
        """
        if start_frame < 0:
            raise ValueError(f"start_frame must be non-negative, got {start_frame}")

        effective_step = step
        if sample_fps is not None and sample_fps > 0.0:
            effective_step = max(1, int(round(self.fps / sample_fps)))

        cap = self._get_cap()
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))

        current_idx = start_frame
        while True:
            if end_frame is not None and current_idx >= end_frame:
                break

            ret, bgr_frame = cap.read()
            if not ret or bgr_frame is None:
                break

            # Only yield when index matches step stride
            if (current_idx - start_frame) % effective_step == 0:
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                timestamp = frame_to_timestamp(current_idx, self.fps)
                yield VideoFrame(
                    frame_id=current_idx,
                    timestamp_ms=timestamp,
                    image=rgb_frame,
                    width=self.width,
                    height=self.height,
                    source_path=str(self.path),
                )

            current_idx += 1

    def extract_frame(
        self,
        frame_id: Optional[int] = None,
        timestamp_ms: Optional[int] = None,
        output_path: Optional[Path | str] = None,
    ) -> Path:
        """Extract a single frame by index or timestamp and save as an image (JPG/PNG)."""
        if frame_id is not None:
            vf = self.get_frame_by_index(frame_id)
        elif timestamp_ms is not None:
            vf = self.get_frame_by_timestamp(timestamp_ms)
        else:
            raise ValueError("Either frame_id or timestamp_ms must be provided")

        if output_path is None:
            out_file = Path(f"frame_{vf.frame_id}_{vf.timestamp_ms}ms.jpg")
        else:
            out_file = Path(output_path)

        out_file.parent.mkdir(parents=True, exist_ok=True)

        # Convert back from RGB to BGR for cv2.imwrite
        bgr = cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR)
        success = cv2.imwrite(str(out_file), bgr)
        if not success:
            raise ReplayError(f"Failed to write extracted frame to {out_file}")

        return out_file.resolve()
