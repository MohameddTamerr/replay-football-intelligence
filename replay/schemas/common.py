"""Common geometric primitives and enumerations for RE:PLAY schemas."""

from __future__ import annotations
import math
from enum import Enum
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class EntityRole(str, Enum):
    PLAYER = "player"
    GOALKEEPER = "goalkeeper"
    REFEREE = "referee"
    BALL = "ball"
    OTHER = "other"
    UNKNOWN = "unknown"


class TeamSide(str, Enum):
    HOME = "home"
    AWAY = "away"
    REFEREE = "referee"
    UNKNOWN = "unknown"


class BoundingBox(BaseModel):
    """Normalized image-plane bounding box [0.0, 1.0]."""
    model_config = ConfigDict(extra="forbid")

    x1: float = Field(..., description="Top-left X normalized [0.0, 1.0]")
    y1: float = Field(..., description="Top-left Y normalized [0.0, 1.0]")
    x2: float = Field(..., description="Bottom-right X normalized [0.0, 1.0]")
    y2: float = Field(..., description="Bottom-right Y normalized [0.0, 1.0]")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Detection confidence")

    @model_validator(mode="after")
    def validate_coordinates(self) -> BoundingBox:
        if not (0.0 <= self.x1 <= 1.0):
            raise ValueError(f"x1 ({self.x1}) must be between 0.0 and 1.0")
        if not (0.0 <= self.y1 <= 1.0):
            raise ValueError(f"y1 ({self.y1}) must be between 0.0 and 1.0")
        if not (0.0 <= self.x2 <= 1.0):
            raise ValueError(f"x2 ({self.x2}) must be between 0.0 and 1.0")
        if not (0.0 <= self.y2 <= 1.0):
            raise ValueError(f"y2 ({self.y2}) must be between 0.0 and 1.0")
        if self.x1 >= self.x2:
            raise ValueError(f"x1 ({self.x1}) must be strictly less than x2 ({self.x2})")
        if self.y1 >= self.y2:
            raise ValueError(f"y1 ({self.y1}) must be strictly less than y2 ({self.y2})")
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Player foot-contact reference point."""
        return ((self.x1 + self.x2) / 2.0, self.y2)


class PixelBoundingBox(BaseModel):
    """Source image pixel bounding box [x1, y1, x2, y2] in absolute coordinates [0, W] x [0, H]."""
    model_config = ConfigDict(extra="forbid")

    x1: float = Field(..., ge=0.0, description="Top-left X coordinate in source pixels")
    y1: float = Field(..., ge=0.0, description="Top-left Y coordinate in source pixels")
    x2: float = Field(..., ge=0.0, description="Bottom-right X coordinate in source pixels")
    y2: float = Field(..., ge=0.0, description="Bottom-right Y coordinate in source pixels")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Detection confidence")

    @model_validator(mode="after")
    def validate_coordinates(self) -> PixelBoundingBox:
        if self.x1 < 0.0:
            raise ValueError(f"x1 ({self.x1}) must be non-negative")
        if self.y1 < 0.0:
            raise ValueError(f"y1 ({self.y1}) must be non-negative")
        if self.x1 >= self.x2:
            raise ValueError(f"x1 ({self.x1}) must be strictly less than x2 ({self.x2})")
        if self.y1 >= self.y2:
            raise ValueError(f"y1 ({self.y1}) must be strictly less than y2 ({self.y2})")
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Player foot-contact reference point."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def to_xyxy(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    def is_within_bounds(self, image_width: int, image_height: int) -> bool:
        """Check if box coordinates fall entirely within [0, image_width] x [0, image_height]."""
        return 0.0 <= self.x1 and self.x2 <= float(image_width) and 0.0 <= self.y1 and self.y2 <= float(image_height)

    def to_normalized(self, image_width: int, image_height: int) -> BoundingBox:
        """Convert absolute pixel coordinates to normalized [0, 1] BoundingBox."""
        if image_width <= 0 or image_height <= 0:
            raise ValueError(f"Invalid image dimensions: {image_width}x{image_height}")
        return BoundingBox(
            x1=max(0.0, min(1.0, self.x1 / float(image_width))),
            y1=max(0.0, min(1.0, self.y1 / float(image_height))),
            x2=max(0.0, min(1.0, self.x2 / float(image_width))),
            y2=max(0.0, min(1.0, self.y2 / float(image_height))),
            confidence=self.confidence,
        )


class PitchPoint(BaseModel):
    """Metric point on the pitch in meters relative to center spot origin (0, 0)."""
    model_config = ConfigDict(extra="forbid")

    x: float = Field(..., description="Pitch length coordinate in meters (nominally [-52.5, +52.5])")
    y: float = Field(..., description="Pitch width coordinate in meters (nominally [-34.0, +34.0])")
    z: float = Field(default=0.0, ge=0.0, description="Height in meters above turf surface [0.0, 30.0]")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Localization confidence")


class Velocity2D(BaseModel):
    """2D velocity vector in meters per second."""
    model_config = ConfigDict(extra="forbid")

    vx: float = Field(..., description="Velocity along X axis in m/s")
    vy: float = Field(..., description="Velocity along Y axis in m/s")
    speed: Optional[float] = Field(None, ge=0.0, description="Scalar speed in m/s (auto-computed if None)")

    @model_validator(mode="after")
    def compute_speed(self) -> Velocity2D:
        if self.speed is None:
            self.speed = math.sqrt(self.vx * self.vx + self.vy * self.vy)
        return self

    @property
    def speed_kmh(self) -> float:
        return (self.speed or 0.0) * 3.6


class Velocity3D(BaseModel):
    """3D velocity vector in meters per second."""
    model_config = ConfigDict(extra="forbid")

    vx: float = Field(..., description="Velocity along X axis in m/s")
    vy: float = Field(..., description="Velocity along Y axis in m/s")
    vz: float = Field(..., description="Velocity along Z axis in m/s")
    speed: Optional[float] = Field(None, ge=0.0, description="Scalar 3D speed in m/s (auto-computed if None)")

    @model_validator(mode="after")
    def compute_speed(self) -> Velocity3D:
        if self.speed is None:
            self.speed = math.sqrt(self.vx * self.vx + self.vy * self.vy + self.vz * self.vz)
        return self
