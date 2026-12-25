"""Request contracts of the local API. Unknown fields are rejected, not ignored."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

Camera = Literal["tactical", "third", "first"]
Interface = Literal["ui-a", "ui-b"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionState(_Strict):
    """What a reviewer had open. Everything here survives a refresh and a UI switch."""

    timestamp_ms: int = Field(0, ge=0)
    selected_track_id: Optional[int] = Field(None, ge=0)
    selected_event_id: Optional[str] = Field(None, max_length=80)
    camera: Camera = "tactical"
    route: Optional[str] = Field(None, max_length=80)
    overlays: Dict[str, bool] = Field(default_factory=dict)

    @field_validator("overlays")
    @classmethod
    def _few_overlays(cls, value: Dict[str, bool]) -> Dict[str, bool]:
        if len(value) > 20 or any(len(key) > 40 for key in value):
            raise ValueError("too many overlay flags")
        return value


class SessionCreate(_Strict):
    match_id: str = Field(..., min_length=1, max_length=120)
    title: Optional[str] = Field(None, max_length=120)
    interface: Interface = "ui-a"


class SessionPatch(_Strict):
    """Partial update. `version` is the version the client last read."""

    version: int = Field(..., ge=1)
    title: Optional[str] = Field(None, min_length=1, max_length=120)
    status: Optional[Literal["active", "archived"]] = None
    match_id: Optional[str] = Field(None, min_length=1, max_length=120)
    interface: Optional[Interface] = None
    state: Optional[Dict[str, Any]] = None


class AnnotationCreate(_Strict):
    timestamp_ms: int = Field(..., ge=0)
    text: str = Field(..., min_length=1, max_length=2000)
    track_id: Optional[int] = Field(None, ge=0)
    event_id: Optional[str] = Field(None, max_length=80)
    author: str = Field("Coach", min_length=1, max_length=120)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a note needs some text")
        return value.strip()


class AnnotationPatch(_Strict):
    text: str = Field(..., min_length=1, max_length=2000)


class ReviewPut(_Strict):
    """A coach's verdict on a flagged moment. Until one exists it is a candidate."""

    verdict: Literal["confirmed", "rejected", "needs_evidence"]
    note: str = Field("", max_length=2000)
    author: str = Field("Coach", min_length=1, max_length=120)


class MatchPatch(_Strict):
    title: Optional[str] = Field(None, min_length=1, max_length=120)
    team: Optional[str] = Field(None, max_length=80)
    competition: Optional[str] = Field(None, max_length=80)


class WorkspacePut(_Strict):
    version: int = Field(..., ge=0, description="0 creates the document")
    value: Dict[str, Any]


def merge_state(current: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """Merge a partial state and validate the result as a whole."""
    merged = {**current, **patch}
    if "overlays" in patch and isinstance(patch["overlays"], dict):
        merged["overlays"] = {**current.get("overlays", {}), **patch["overlays"]}
    return SessionState(**merged).model_dump()


__all__: List[str] = [
    "AnnotationCreate", "AnnotationPatch", "MatchPatch", "ReviewPut", "SessionCreate",
    "SessionPatch", "SessionState", "WorkspacePut", "merge_state",
]
