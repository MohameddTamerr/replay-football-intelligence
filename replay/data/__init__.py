"""Data ingestion, video decoding, and clip extraction interfaces."""

from replay.data.clip_extractor import extract_clip
from replay.data.contact_sheet import generate_contact_sheet, sample_contact_sheet_frames
from replay.data.ffmpeg import find_ffmpeg, find_ffprobe, get_ffmpeg_status
from replay.data.frame import VideoFrame
from replay.data.metadata_extractor import (
    compute_video_fingerprint,
    generate_match_id,
    probe_video_metadata,
)
from replay.data.timestamps import frame_to_timestamp, timestamp_to_frame
from replay.data.video_reader import VideoReader
from replay.data.ingestion_stage import VideoIngestionStage
from replay.schemas.video import VideoMetadata

__all__ = [
    "VideoReader",
    "VideoFrame",
    "VideoMetadata",
    "VideoIngestionStage",
    "extract_clip",
    "generate_contact_sheet",
    "sample_contact_sheet_frames",
    "frame_to_timestamp",
    "timestamp_to_frame",
    "probe_video_metadata",
    "compute_video_fingerprint",
    "generate_match_id",
    "find_ffmpeg",
    "find_ffprobe",
    "get_ffmpeg_status",
]
