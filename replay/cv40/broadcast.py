"""Conservative CV 4.0 broadcast semantics sidecar adapter."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable


SCENE_CATEGORIES = {
    "LIVE_WIDE_PLAY", "LIVE_PARTIAL_PITCH", "LIVE_CLOSE_UP", "LIVE_DEAD_BALL",
    "REPLAY", "SLOW_MOTION_REPLAY", "GOAL_CELEBRATION", "CROWD",
    "COACH_CLOSE_UP", "SUBSTITUTES_BENCH", "COOLING_BREAK", "ADVERTISEMENT",
    "HALFTIME_OR_STUDIO", "GRAPHICS_ONLY", "TRANSITION", "UNKNOWN",
}
TRACKING_SUITABILITY = {
    "TRACKABLE_LIVE", "PARTIALLY_TRACKABLE_LIVE", "LIVE_BUT_UNTRACKABLE",
    "NON_LIVE_REPLAY", "NON_TACTICAL", "UNKNOWN",
}


def _semantics(segment: dict[str, Any]) -> tuple[str, str, list[str]]:
    legacy_type = str(segment.get("segment_type", "UNKNOWN")).upper()
    scale = str(segment.get("camera_scale", "UNKNOWN")).upper()
    reason = str(segment.get("non_play_reason") or "").upper()
    evidence = [
        f"legacy_segment_type={legacy_type}",
        f"camera_scale={scale}",
        f"pitch_visibility={float(segment.get('pitch_visibility_score') or 0.0):.3f}",
    ]

    if legacy_type == "REPLAY":
        evidence.append("legacy replay matcher labeled this segment replay; playback speed remains unknown")
        return "REPLAY", "NON_LIVE_REPLAY", evidence
    if legacy_type == "LIVE_PLAY":
        if scale == "WIDE":
            evidence.append("legacy live-play gate and wide framing")
            return "LIVE_WIDE_PLAY", "TRACKABLE_LIVE", evidence
        if scale == "MEDIUM":
            evidence.append("legacy live-play gate and medium framing")
            return "LIVE_PARTIAL_PITCH", "PARTIALLY_TRACKABLE_LIVE", evidence
        if scale == "CLOSE_UP":
            evidence.append("legacy live-play gate; close framing is not whole-pitch trackable")
            return "LIVE_CLOSE_UP", "LIVE_BUT_UNTRACKABLE", evidence
        evidence.append("legacy live-play gate passed but framing is unknown")
        return "UNKNOWN", "PARTIALLY_TRACKABLE_LIVE", evidence
    if legacy_type == "NON_PLAY" and reason == "FULL_SCREEN_GRAPHIC":
        evidence.append("legacy classifier explicitly recorded full-screen graphic")
        return "GRAPHICS_ONLY", "NON_TACTICAL", evidence
    if legacy_type == "NON_PLAY" and reason == "BENCH":
        evidence.append("legacy classifier explicitly recorded bench")
        return "SUBSTITUTES_BENCH", "NON_TACTICAL", evidence
    if legacy_type == "NON_PLAY" and reason == "CELEBRATION":
        evidence.append("legacy classifier explicitly recorded celebration")
        return "GOAL_CELEBRATION", "NON_TACTICAL", evidence

    # LOW_PITCH_COVERAGE and CLOSE_UP do not tell whether the shot is live,
    # replay, coach/crowd, commercial, or transition. Do not hard-exclude it
    # from downstream tactical records without evidence of non-live context.
    evidence.append("coarse NON_PLAY/UNKNOWN evidence does not support a fine scene or safe tracking decision")
    return "UNKNOWN", "UNKNOWN", evidence


def build_cv40_segment_manifest(
    segments: Iterable[dict[str, Any]],
    *,
    source_video_id: str,
    source_video_sha256: str,
) -> list[dict[str, Any]]:
    """Return new segment records; never mutates or overwrites legacy records."""
    result: list[dict[str, Any]] = []
    previous_end: int | None = None
    for legacy in segments:
        item = deepcopy(legacy)
        start = int(item["start_frame"])
        end = int(item["end_frame"])
        if end < start:
            raise ValueError(f"invalid segment range {start}..{end}")
        if previous_end is not None and start <= previous_end:
            raise ValueError("broadcast segment ranges overlap or are not strictly ordered")
        category, suitability, evidence = _semantics(item)
        item.update({
            "schema_version": "replay.cv40.broadcast-segment.v1",
            "source_video_id": source_video_id,
            "source_video_sha256": source_video_sha256,
            "scene_category": category,
            "tracking_suitability": suitability,
            "scene_evidence": evidence,
            "scene_review_status": "UNREVIEWED",
            "source_time_policy": "absolute source frames and timestamps retained; excluded intervals are not compressed",
        })
        if category not in SCENE_CATEGORIES or suitability not in TRACKING_SUITABILITY:
            raise ValueError("adapter produced a value outside the CV 4.0 schema vocabulary")
        result.append(item)
        previous_end = end
    return result
