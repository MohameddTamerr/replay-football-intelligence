"""Authoritative video container and stream metadata extraction."""

from __future__ import annotations
import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import cv2
from replay.core.exceptions import ReplayError
from replay.data.ffmpeg import find_ffprobe, probe_file
from replay.schemas.video import VideoMetadata

logger = logging.getLogger(__name__)


def compute_video_fingerprint(file_path: Path, max_full_hash_bytes: int = 100 * 1024 * 1024) -> str:
    """Compute a deterministic content hash or fast sparse fingerprint for large videos.
    
    Strategy:
    - Files <= 100MB: Full SHA-256 hash.
    - Files > 100MB: Fast multi-chunk fingerprint (SHA-256 over file size + first 2MB + middle 2MB + last 2MB)
      prefixed with 'fp256:' so operators are clearly informed it is a fast content fingerprint.
    """
    file_size = file_path.stat().st_size
    sha = hashlib.sha256()

    if file_size <= max_full_hash_bytes:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha.update(chunk)
        return sha.hexdigest()

    # Fast sparse fingerprint for large broadcast matches
    sha.update(f"filesize:{file_size}".encode("utf-8"))
    chunk_size = 2 * 1024 * 1024  # 2MB

    with open(file_path, "rb") as f:
        # 1. Beginning
        sha.update(f.read(chunk_size))
        # 2. Middle
        if file_size > 2 * chunk_size:
            f.seek(file_size // 2)
            sha.update(f.read(chunk_size))
        # 3. End
        if file_size > chunk_size:
            f.seek(max(0, file_size - chunk_size))
            sha.update(f.read(chunk_size))

    return f"fp256_{sha.hexdigest()[:16]}"


def generate_match_id(source_path: Path, source_hash: str) -> str:
    """Generate a collision-resistant match ID from sanitized file stem and source hash prefix."""
    stem = source_path.stem
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", stem).strip("_").lower()
    if not sanitized:
        sanitized = "match"
    # Take 8 hex chars from hash
    hash_tag = source_hash.replace("fp256_", "")[:8]
    return f"{sanitized}_{hash_tag}"


def _parse_rational_fps(fps_str: str) -> Tuple[float, Optional[int], Optional[int]]:
    """Parse rational fps string like '25/1' or '30000/1001' into float and components."""
    if not fps_str or fps_str == "0/0":
        return 25.0, 25, 1

    if "/" in fps_str:
        try:
            num_str, den_str = fps_str.split("/")
            num, den = int(num_str), int(den_str)
            if den > 0:
                return round(num / den, 3), num, den
        except Exception:
            pass

    try:
        val = float(fps_str)
        return round(val, 3), None, None
    except Exception:
        return 25.0, 25, 1


def extract_metadata_ffprobe(video_path: Path) -> VideoMetadata:
    """Extract authoritative container metadata using ffprobe JSON output."""
    raw = probe_file(video_path)
    streams = raw.get("streams", [])
    format_info = raw.get("format", {})

    video_stream: Optional[Dict[str, Any]] = None
    audio_stream: Optional[Dict[str, Any]] = None

    for s in streams:
        if s.get("codec_type") == "video" and video_stream is None:
            video_stream = s
        elif s.get("codec_type") == "audio" and audio_stream is None:
            audio_stream = s

    if not video_stream:
        raise ReplayError(f"No video stream found in file: {video_path}")

    # Resolution
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    if width <= 0 or height <= 0:
        raise ReplayError(f"Invalid video resolution: {width}x{height}")

    # Framerate
    r_frame_rate = video_stream.get("r_frame_rate", "25/1")
    avg_frame_rate = video_stream.get("avg_frame_rate", r_frame_rate)
    fps, num, den = _parse_rational_fps(r_frame_rate or avg_frame_rate)

    # Frame count
    nb_frames = None
    if "nb_frames" in video_stream and video_stream["nb_frames"].isdigit():
        nb_frames = int(video_stream["nb_frames"])

    # Duration
    duration_s = None
    if "duration" in video_stream:
        try:
            duration_s = float(video_stream["duration"])
        except ValueError:
            pass
    if duration_s is None and "duration" in format_info:
        try:
            duration_s = float(format_info["duration"])
        except ValueError:
            pass

    if duration_s is not None and duration_s > 0:
        duration_ms = int(round(duration_s * 1000.0))
    elif nb_frames and fps > 0:
        duration_ms = int(round((nb_frames * 1000.0) / fps))
    else:
        duration_ms = 0

    if nb_frames is None and duration_ms > 0 and fps > 0:
        nb_frames = int(round((duration_ms / 1000.0) * fps))

    # Variable frame rate detection
    is_vfr = False
    if r_frame_rate and avg_frame_rate and r_frame_rate != avg_frame_rate:
        fps_r, _, _ = _parse_rational_fps(r_frame_rate)
        fps_avg, _, _ = _parse_rational_fps(avg_frame_rate)
        if abs(fps_r - fps_avg) > 0.05:
            is_vfr = True

    # Codecs and container
    video_codec = video_stream.get("codec_name", "unknown")
    audio_codec = audio_stream.get("codec_name") if audio_stream else None
    container_format = format_info.get("format_name", video_path.suffix.lstrip("."))

    # Rotation
    rotation = 0
    side_data_list = video_stream.get("side_data_list", [])
    for sd in side_data_list:
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if "tags" in video_stream and "rotate" in video_stream["tags"]:
        try:
            rotation = int(video_stream["tags"]["rotate"])
        except ValueError:
            pass

    creation_time = None
    tags = format_info.get("tags", {})
    if "creation_time" in tags:
        creation_time = tags["creation_time"]

    file_size = video_path.stat().st_size
    source_hash = compute_video_fingerprint(video_path)
    match_id = generate_match_id(video_path, source_hash)

    return VideoMetadata(
        match_id=match_id,
        source_path=str(video_path.resolve()),
        file_name=video_path.name,
        file_size_bytes=file_size,
        container_format=container_format,
        video_codec=video_codec,
        audio_codec=audio_codec,
        width=width,
        height=height,
        fps=fps,
        fps_numerator=num,
        fps_denominator=den,
        frame_count=nb_frames,
        duration_ms=duration_ms,
        has_audio=audio_stream is not None,
        variable_frame_rate=is_vfr,
        rotation=rotation,
        creation_time=creation_time,
        metadata_backend="ffprobe",
        source_hash=source_hash,
    )


def extract_metadata_opencv(video_path: Path) -> VideoMetadata:
    """Fallback metadata extraction using OpenCV VideoCapture."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ReplayError(f"OpenCV could not open video file: {video_path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0.0:
            fps = 25.0

        if width <= 0 or height <= 0:
            raise ReplayError(f"OpenCV reported invalid dimensions ({width}x{height}) for {video_path}")

        duration_ms = 0
        if frame_count > 0 and fps > 0:
            duration_ms = int(round((frame_count * 1000.0) / fps))

        file_size = video_path.stat().st_size
        source_hash = compute_video_fingerprint(video_path)
        match_id = generate_match_id(video_path, source_hash)

        return VideoMetadata(
            match_id=match_id,
            source_path=str(video_path.resolve()),
            file_name=video_path.name,
            file_size_bytes=file_size,
            container_format=video_path.suffix.lstrip(".").lower(),
            video_codec="unknown",
            audio_codec=None,
            width=width,
            height=height,
            fps=round(fps, 3),
            frame_count=frame_count if frame_count > 0 else None,
            duration_ms=duration_ms,
            has_audio=False,  # OpenCV cannot inspect audio streams
            variable_frame_rate=False,
            metadata_backend="opencv_fallback",
            source_hash=source_hash,
        )
    finally:
        cap.release()


def probe_video_metadata(video_path: Path | str) -> VideoMetadata:
    """Extract metadata for a video file, preferring ffprobe and falling back to OpenCV."""
    path = Path(video_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file does not exist: {path}")

    # Check if ffprobe is available
    if find_ffprobe() is not None:
        try:
            return extract_metadata_ffprobe(path)
        except Exception as e:
            logger.warning(f"ffprobe metadata extraction failed for {path}: {e}. Falling back to OpenCV.")

    return extract_metadata_opencv(path)
