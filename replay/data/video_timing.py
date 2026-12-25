"""Authoritative video timing helpers for downstream stages.

Stage 1's ``VideoMetadata`` artifact is preferred.  A canonical frame
timestamp is the fallback for legacy frozen artifacts that pre-date a
metadata path, so downstream code never needs a clip-specific frame count.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional


@dataclass(frozen=True)
class VideoTiming:
    frame_count: int
    fps: float
    duration_seconds: float
    width: Optional[int] = None
    height: Optional[int] = None

    @property
    def last_frame_id(self) -> int:
        return max(0, self.frame_count - 1)

    def frames_for_seconds(self, seconds: float) -> int:
        """Convert a semantic duration to frames, retaining 25 FPS behavior."""
        return max(1, int(round(seconds * self.fps)))

    def timestamp_ms(self, frame_id: int) -> int:
        return int(round(frame_id * 1000.0 / self.fps))


def resolve_video_timing(
    metadata_path: Optional[str | Path],
    frame_records: Iterable[Mapping[str, Any]],
) -> VideoTiming:
    """Load Stage-1 metadata, or derive a backwards-compatible legacy fallback.

    The fallback uses canonical record IDs/timestamps only; it never assumes a
    750-frame source.  Production callers should supply the Stage-1 artifact.
    """
    if metadata_path:
        path = Path(metadata_path)
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            count = int(raw.get("frame_count") or 0)
            fps = float(raw["fps"])
            if count > 0 and fps > 0:
                duration_ms = int(raw.get("duration_ms") or round(count * 1000.0 / fps))
                return VideoTiming(count, fps, duration_ms / 1000.0, raw.get("width"), raw.get("height"))

    records = list(frame_records)
    frame_ids = [int(r["frame_id"]) for r in records if r.get("frame_id") is not None]
    if not frame_ids:
        return VideoTiming(1, 25.0, 0.04)
    count = max(frame_ids) + 1
    timed = [(int(r["frame_id"]), int(r["timestamp_ms"])) for r in records if r.get("frame_id") is not None and r.get("timestamp_ms") is not None]
    if len(timed) >= 2:
        timed.sort()
        deltas = [(t2 - t1) / (f2 - f1) for (f1, t1), (f2, t2) in zip(timed, timed[1:]) if f2 > f1 and t2 > t1]
        if deltas:
            fps = 1000.0 / (sum(deltas) / len(deltas))
            return VideoTiming(count, fps, count / fps)
    return VideoTiming(count, 25.0, count / 25.0)
