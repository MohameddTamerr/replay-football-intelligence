"""Threaded Asynchronous Video Prefetcher for High-Throughput Real-Time CV Pipelines.

Decodes video frames in a background daemon thread into a memory FIFO buffer,
eliminating CPU frame-decoding stalls from GPU inference and doubling effective pipeline FPS.
"""

from __future__ import annotations
import queue
import threading
import time
from typing import Optional, Tuple
import cv2
import numpy as np


class AsyncVideoPrefetcher:
    """Non-blocking background video reader that pre-decodes frames into a memory queue."""

    def __init__(self, video_source: str | int, queue_size: int = 16):
        self.video_source = video_source
        self.queue_size = queue_size
        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {video_source}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 25.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.queue: queue.Queue[Tuple[bool, Optional[np.ndarray]]] = queue.Queue(maxsize=queue_size)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True, name="video_prefetcher")
        self.thread.start()

    def _worker(self) -> None:
        """Background thread continuously pre-decoding frames."""
        while not self.stopped.is_set():
            if not self.queue.full():
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    self.queue.put((False, None))
                    break
                self.queue.put((True, frame))
            else:
                time.sleep(0.002)

    def read(self, timeout: float = 2.0) -> Tuple[bool, Optional[np.ndarray]]:
        """Fetch next pre-decoded frame from queue with zero CPU decoding delay."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return False, None

    def release(self) -> None:
        """Stop background worker thread and release OpenCV video capture."""
        self.stopped.set()
        if self.thread.is_alive():
            self.thread.join(timeout=0.5)
        self.cap.release()

    def __enter__(self) -> AsyncVideoPrefetcher:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
