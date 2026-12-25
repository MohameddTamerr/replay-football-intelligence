"""Video metadata canonical schema."""

from __future__ import annotations
from typing import Any, Dict, Optional
from pydantic import BaseModel, ConfigDict, Field


class VideoMetadata(BaseModel):
    """Authoritative container and stream metadata for a video file."""
    model_config = ConfigDict(extra="ignore")

    schema_version: str = Field("2.0.0", description="Schema specification version")
    match_id: str = Field(..., description="Unique match identifier derived from file stem and fingerprint")
    source_path: str = Field(..., description="Absolute or relative file path to source video")
    file_name: str = Field(..., description="Base filename of the video")
    file_size_bytes: int = Field(..., ge=0, description="Size of the file on disk in bytes")
    container_format: str = Field(..., description="Format/container name (e.g. mov,mp4,m4a,3gp,3g2,mj2)")
    video_codec: str = Field(..., description="Video stream codec (e.g. h264, hevc, vp9)")
    audio_codec: Optional[str] = Field(None, description="Audio stream codec if present (e.g. aac, mp3)")
    width: int = Field(..., gt=0, description="Coded video width in pixels")
    height: int = Field(..., gt=0, description="Coded video height in pixels")
    fps: float = Field(..., gt=0.0, description="Calculated frame rate in frames per second")
    fps_numerator: Optional[int] = Field(None, description="Rational framerate numerator (e.g. 25, 30000)")
    fps_denominator: Optional[int] = Field(None, description="Rational framerate denominator (e.g. 1, 1001)")
    frame_count: Optional[int] = Field(None, ge=0, description="Total number of video frames if known")
    duration_ms: int = Field(..., ge=0, description="Total duration in milliseconds")
    has_audio: bool = Field(False, description="True if an audio stream is detected")
    variable_frame_rate: bool = Field(False, description="True if variable frame rate (VFR) was detected")
    rotation: Optional[int] = Field(0, description="Display rotation metadata in degrees")
    creation_time: Optional[str] = Field(None, description="Media creation timestamp metadata if available")
    metadata_backend: str = Field("ffprobe", description="Extraction backend: ffprobe or opencv fallback")
    source_hash: str = Field(..., description="Cryptographic SHA-256 or fast content fingerprint of the video")
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        """Duration in seconds."""
        return self.duration_ms / 1000.0

    @property
    def resolution_str(self) -> str:
        """Formatted resolution string (e.g. '1920x1080')."""
        return f"{self.width}x{self.height}"
