"""Precise and fast video sub-clip extraction using FFmpeg with OpenCV fallback."""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional
from replay.core.exceptions import ReplayError
from replay.core.subprocess_runner import run_command
from replay.data.ffmpeg import find_ffmpeg, FFmpegNotFoundError

logger = logging.getLogger(__name__)


def extract_clip_ffmpeg(
    source_path: Path,
    start_ms: int,
    end_ms: int,
    output_path: Path,
    mode: str = "accurate",
    overwrite: bool = True,
) -> Path:
    """Extract a sub-clip using FFmpeg.
    
    Modes:
        - 'accurate': Re-encodes using H.264/AAC for frame-accurate cut boundaries.
        - 'fast': Uses stream copy (-c copy) without re-encoding; cuts at nearest keyframes.
    """
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        raise FFmpegNotFoundError("ffmpeg")

    start_sec = f"{start_ms / 1000.0:.3f}"
    duration_sec = f"{(end_ms - start_ms) / 1000.0:.3f}"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(ffmpeg_bin), "-y" if overwrite else "-n"]

    if mode == "fast":
        # Fast keyframe-based stream copy
        cmd.extend([
            "-ss", start_sec,
            "-i", str(source_path),
            "-t", duration_sec,
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            str(output_path),
        ])
    else:
        # Accurate re-encoding
        cmd.extend([
            "-ss", start_sec,
            "-i", str(source_path),
            "-t", duration_sec,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "22",
            "-c:a", "aac",
            "-avoid_negative_ts", "make_zero",
            str(output_path),
        ])

    res = run_command(cmd, timeout_seconds=120, check=True)
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise ReplayError(
            f"FFmpeg completed but output clip is empty or missing: {output_path} (stderr: {res.stderr})"
        )

    return output_path


def extract_clip_opencv(
    source_path: Path,
    start_ms: int,
    end_ms: int,
    output_path: Path,
) -> Path:
    """OpenCV-based fallback clip extractor when FFmpeg is not available."""
    import cv2
    from replay.data.timestamps import timestamp_to_frame

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ReplayError(f"OpenCV could not open video: {source_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        start_frame = timestamp_to_frame(start_ms, fps)
        end_frame = timestamp_to_frame(end_ms, fps)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
        curr = start_frame
        while curr <= end_frame:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            writer.write(frame)
            curr += 1

        writer.release()
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise ReplayError(f"OpenCV clip extraction produced empty file: {output_path}")
        return output_path
    finally:
        cap.release()


def extract_clip(
    source: Path | str,
    start_ms: int,
    end_ms: int,
    output_path: Path | str,
    mode: str = "accurate",
    overwrite: bool = True,
) -> Path:
    """Extract a video sub-clip given start and end timestamps in milliseconds.
    
    Args:
        source: Path to source video file.
        start_ms: Cut start in milliseconds (>= 0).
        end_ms: Cut end in milliseconds (> start_ms).
        output_path: Destination path for extracted MP4.
        mode: 'accurate' (default, re-encoded) or 'fast' (stream copy).
        overwrite: Overwrite destination file if it exists.
    """
    src = Path(source).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source video does not exist: {src}")

    if start_ms < 0:
        raise ValueError(f"start_ms must be non-negative, got {start_ms}")
    if end_ms <= start_ms:
        raise ValueError(f"end_ms ({end_ms}) must be strictly greater than start_ms ({start_ms})")

    out = Path(output_path).resolve()

    if find_ffmpeg() is not None:
        try:
            return extract_clip_ffmpeg(src, start_ms, end_ms, out, mode=mode, overwrite=overwrite)
        except Exception as e:
            logger.warning(f"FFmpeg clip extraction failed ({e}); attempting OpenCV fallback.")

    return extract_clip_opencv(src, start_ms, end_ms, out)
