"""TacticalState canonical schema (Tactical features and spatial metrics)."""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field
from replay.schemas.common import TeamSide


class PassingLane(BaseModel):
    """Evaluated passing option between ball carrier and a teammate."""
    model_config = ConfigDict(extra="forbid")

    source_track_id: int = Field(..., description="Track ID of the player currently in possession")
    target_track_id: int = Field(..., description="Track ID of the candidate pass recipient")
    openness: float = Field(..., ge=0.0, le=1.0, description="Spatial openness of the lane [0.0 = blocked, 1.0 = clear]")
    interception_risk: float = Field(..., ge=0.0, le=1.0, description="Probability of interception by nearest defender")
    projected_xt_gain: Optional[float] = Field(None, description="Projected Expected Threat delta from completed pass")


class TeamShape(BaseModel):
    """Spatial formation metrics of outfield players on a team."""
    model_config = ConfigDict(extra="forbid")

    centroid_x: float = Field(..., description="Geometric center X coordinate of outfield players in meters")
    centroid_y: float = Field(..., description="Geometric center Y coordinate of outfield players in meters")
    width: float = Field(..., ge=0.0, description="Horizontal spread between widest outfield players in meters")
    length: float = Field(..., ge=0.0, description="Vertical spread from deepest defender to highest attacker in meters")
    defensive_line_height: Optional[float] = Field(None, description="X coordinate of the deepest outfield defender")
    compactness: Optional[float] = Field(None, ge=0.0, description="Convex hull area or compactness index")


class TacticalState(BaseModel):
    """High-level tactical features and spatial metrics for a single frame."""
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field("2.0.0", description="Schema specification version")
    match_id: str = Field(..., description="Match identifier")
    frame_id: int = Field(..., ge=0, description="Frame index")
    timestamp_ms: int = Field(..., ge=0, description="Video timestamp in milliseconds")
    possession_team: Optional[TeamSide] = Field(None, description="Team currently in control")
    pressure_on_ball_carrier: float = Field(0.0, ge=0.0, le=1.0, description="Spatial pressure on ball carrier [0.0, 1.0]")
    pitch_control_map_id: Optional[str] = Field(None, description="Identifier of associated pitch control surface grid")
    passing_lanes: List[PassingLane] = Field(default_factory=list)
    home_shape: Optional[TeamShape] = None
    away_shape: Optional[TeamShape] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
