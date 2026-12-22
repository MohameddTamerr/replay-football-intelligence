"""Asynchronous Real-Time Jersey Number Recognition and Permanent Identity Locking.

Runs OCR on back-torso player crops in a non-blocking background queue using
CLAHE luminance enhancement, bicubic upscaling, and temporal consensus voting.
"""

from __future__ import annotations
import collections
from concurrent.futures import ThreadPoolExecutor
import logging
from typing import Any, Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

logger = logging.getLogger("live_jersey_ocr")

_GLOBAL_READER = None


def get_ocr_reader(gpu: bool = True):
    global _GLOBAL_READER
    if _GLOBAL_READER is None:
        try:
            import easyocr
            _GLOBAL_READER = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        except Exception as e:
            logger.warning(f"EasyOCR reader init failed: {e}")
            _GLOBAL_READER = False
    return _GLOBAL_READER if _GLOBAL_READER is not False else None


class AsyncJerseyRecognizer:
    """Non-blocking real-time jersey number reader with temporal voting and identity locking."""

    def __init__(
        self,
        use_gpu: bool = False,
        min_crop_height: int = 32,
        confidence_threshold: float = 0.35,
        required_votes_to_lock: int = 3,
    ):
        self.use_gpu = use_gpu
        self.min_crop_height = min_crop_height
        self.confidence_threshold = confidence_threshold
        self.required_votes_to_lock = required_votes_to_lock

        # Single background worker to keep GPU/CPU footprint tiny
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jersey_ocr")

        # Track state
        self.locked_numbers: Dict[int, str] = {}
        self.track_votes: Dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
        self.pending_tracks: Set[int] = set()
        self.track_attempts: collections.Counter = collections.Counter()
        self.max_attempts_per_track: int = 20

    def get_locked_number(self, track_id: int) -> Optional[str]:
        """Return permanently locked jersey number for track if identified."""
        return self.locked_numbers.get(track_id)

    def submit_crop_if_eligible(
        self,
        track_id: int,
        crop_bgr: np.ndarray,
    ) -> None:
        """Submit player crop to asynchronous background OCR worker if eligible."""
        if track_id in self.locked_numbers:
            return
        if track_id in self.pending_tracks:
            return
        if self.track_attempts[track_id] >= self.max_attempts_per_track:
            return
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < self.min_crop_height:
            return

        self.pending_tracks.add(track_id)
        self.track_attempts[track_id] += 1

        crop_copy = crop_bgr.copy()
        future = self.executor.submit(self._process_crop_worker, track_id, crop_copy)
        future.add_done_callback(lambda f: self.pending_tracks.discard(track_id))

    def _process_crop_worker(self, track_id: int, crop_bgr: np.ndarray) -> None:
        """Background worker: enhances back-torso and performs digit recognition."""
        try:
            import torch
            torch.set_num_threads(1)
            enhanced_roi = extract_and_enhance_back_torso(crop_bgr)
            if enhanced_roi is None:
                return

            reader = get_ocr_reader(gpu=self.use_gpu)
            recognized_digit: Optional[str] = None
            conf_val: float = 0.0

            if reader is not None:
                results = reader.readtext(
                    enhanced_roi,
                    allowlist="0123456789",
                    text_threshold=0.30,
                    low_text=0.20,
                    link_threshold=0.20,
                    detail=1,
                )
                for bbox, text, conf in results:
                    clean = text.strip()
                    if clean.isdigit() and len(clean) in (1, 2) and float(conf) >= self.confidence_threshold:
                        num = int(clean)
                        if 1 <= num <= 99:
                            recognized_digit = str(num)
                            conf_val = float(conf)
                            break

            if recognized_digit is not None:
                self._record_vote(track_id, recognized_digit, conf_val)

        except Exception as e:
            logger.debug(f"Async OCR worker error for track {track_id}: {e}")

    def _record_vote(self, track_id: int, digit_str: str, conf: float) -> None:
        """Vote tallying and permanent lock evaluation with uniqueness check."""
        if track_id in self.locked_numbers:
            return

        # Suppress single-digit '1' unless high confidence (fabric crease artifact)
        if digit_str == "1" and conf < 0.70:
            return

        # Prevent duplicate locked numbers across different tracks
        already_locked = {num: tid for tid, num in self.locked_numbers.items()}
        if digit_str in already_locked and already_locked[digit_str] != track_id:
            return

        self.track_votes[track_id][digit_str] += 1
        count = self.track_votes[track_id][digit_str]

        # Immediate lock on high confidence (>= 0.82) or 2 consistent votes
        if count >= 2 or conf >= 0.82:
            self.locked_numbers[track_id] = digit_str
            logger.info(f"[JERSEY LOCKED] Track T{track_id:02d} -> #{digit_str} (Conf: {conf:.2f}, Votes: {count})")

    def close(self) -> None:
        """Gracefully shutdown background worker threads."""
        self.executor.shutdown(wait=False)


def extract_and_enhance_back_torso(crop_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Isolate back-torso number region with 3x cubic upscale + bilateral filter + CLAHE contrast."""
    h, w = crop_bgr.shape[:2]
    if h < 20 or w < 12:
        return None

    # Mid-torso ROI
    y1 = max(0, int(round(h * 0.14)))
    y2 = min(h, int(round(h * 0.65)))
    x1 = max(0, int(round(w * 0.16)))
    x2 = min(w, int(round(w * 0.84)))

    roi = crop_bgr[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 8:
        return None

    # 3x Bicubic upscale for OCR clarity
    upscaled = cv2.resize(roi, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)

    # Bilateral smoothing + CLAHE contrast enhancement
    denoised = cv2.bilateralFilter(upscaled, d=7, sigmaColor=50, sigmaSpace=50)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))
    l_enhanced = clahe.apply(l)
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    return enhanced
