"""Stage 5b roster-backed, confidence-aware player identity association.

This module intentionally consumes Stage 4/5 artifacts without changing them.  A
``track_id`` remains a temporary visual track.  A roster ``player_id`` is emitted
only when sufficient, compatible evidence exists; otherwise it is null.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class RosterPlayer(BaseModel):
    """A match roster entry; availability bounds prevent forced substitutions."""
    model_config = ConfigDict(extra="forbid")

    player_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    jersey_number: int = Field(ge=1, le=99)
    team_id: str = Field(min_length=1)
    primary_position: Optional[str] = None
    participation_status: str = "active"  # active, bench, unavailable
    active_from_frame: Optional[int] = Field(None, ge=0)
    active_until_frame: Optional[int] = Field(None, ge=0)


class IdentityFusionConfig(BaseModel):
    """Interpretable scores, not calibrated probabilities."""
    min_calibration_confidence: float = Field(0.60, ge=0.0, le=1.0)
    confirmed_score: float = 5.0
    probable_score: float = 3.0
    max_fragment_gap_frames: int = 150
    min_reid_similarity: float = Field(0.75, ge=-1.0, le=1.0)
    jersey_exact_weight: float = 5.0
    appearance_weight: float = 1.0
    continuity_weight: float = 1.0
    role_weight: float = 0.25


@dataclass(frozen=True)
class _Track:
    track_id: int
    start: int
    end: int
    team: str
    jersey_number: Optional[int]
    jersey_status: str
    role: Optional[str]


def _overlap(a: _Track, b: _Track) -> bool:
    return max(a.start, b.start) <= min(a.end, b.end)


def _cosine(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-12 else None


class Stage5BIdentityEngine:
    """Fuse roster, Stage 5 OCR/team output, and optional track appearance data.

    The algorithm uses hard compatibility gates followed by transparent evidence
    scores. Scores select an evidence state; they are explicitly *not* a
    probability. A roster identity cannot be assigned to overlapping tracks.
    """

    def __init__(self, config: Optional[IdentityFusionConfig] = None):
        self.config = config or IdentityFusionConfig()

    @staticmethod
    def load_roster(path: Path | str) -> List[RosterPlayer]:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = raw.get("players", raw) if isinstance(raw, (list, dict)) else []
        if not isinstance(rows, list):
            raise ValueError("Roster must be a list or an object with a 'players' list")
        return [RosterPlayer.model_validate(item) for item in rows]

    @staticmethod
    def _load_tracks(track_attributes_path: Path | str, tracklets_path: Path | str) -> List[_Track]:
        attrs = json.loads(Path(track_attributes_path).read_text(encoding="utf-8"))
        tracklets = json.loads(Path(tracklets_path).read_text(encoding="utf-8"))
        spans = {int(row["track_id"]): row for row in tracklets}
        tracks: List[_Track] = []
        for attr in attrs.get("tracks", []):
            tid = int(attr["track_id"])
            source = spans.get(tid, {})
            if attr.get("class_name") not in ("player", "goalkeeper"):
                continue
            team = (attr.get("team") or {}).get("label", "UNKNOWN")
            jersey = attr.get("jersey") or {}
            tracks.append(_Track(
                track_id=tid,
                start=int(source.get("start_frame", (attr.get("metadata") or {}).get("start_frame", 0) or 0)),
                end=int(source.get("end_frame", (attr.get("metadata") or {}).get("end_frame", 0) or 0)),
                team=str(team),
                jersey_number=jersey.get("number"),
                jersey_status=str(jersey.get("status", "UNKNOWN")),
                role=source.get("role_hint"),
            ))
        return sorted(tracks, key=lambda t: (t.start, t.track_id))

    def _score(
        self,
        track: _Track,
        roster: RosterPlayer,
        embeddings: Dict[int, np.ndarray],
        assigned: Dict[str, List[_Track]],
        calibration_confidence: Optional[float],
        camera_cut_frames: set[int],
    ) -> Tuple[Optional[float], List[str]]:
        if roster.participation_status == "unavailable":
            return None, ["roster_unavailable"]
        if roster.active_from_frame is not None and track.end < roster.active_from_frame:
            return None, ["before_roster_availability"]
        if roster.active_until_frame is not None and track.start > roster.active_until_frame:
            return None, ["after_roster_availability"]
        # Stage 5 team labels use TEAM_A/B. A roster can use those labels directly.
        if track.team in {"TEAM_A", "TEAM_B"} and roster.team_id != track.team:
            return None, ["team_mismatch"]
        if track.jersey_status == "CONFIDENT" and track.jersey_number is not None and track.jersey_number != roster.jersey_number:
            return None, ["confident_jersey_mismatch"]

        score, evidence = 0.0, []
        if track.jersey_status == "CONFIDENT" and track.jersey_number == roster.jersey_number:
            score += self.config.jersey_exact_weight
            evidence.append("multi_frame_jersey_match")

        # ReID is only supporting evidence and only against prior non-overlapping
        # fragments already assigned to this roster player.
        similarities = []
        for prior in assigned.get(roster.player_id, []):
            gap = track.start - prior.end
            crossed_cut = any(prior.end < cut <= track.start for cut in camera_cut_frames)
            if 0 < gap <= self.config.max_fragment_gap_frames and not crossed_cut:
                similarities.append(_cosine(embeddings.get(track.track_id), embeddings.get(prior.track_id)))
        similarities = [s for s in similarities if s is not None]
        if similarities and max(similarities) >= self.config.min_reid_similarity:
            score += self.config.appearance_weight
            evidence.append("reid_fragment_support")
            score += self.config.continuity_weight
            evidence.append("temporal_continuity")

        # Role is intentionally weak and only usable when a calibration confidence
        # is supplied. It is never enough to assign an identity by itself.
        if calibration_confidence is not None and calibration_confidence >= self.config.min_calibration_confidence:
            if track.role and roster.primary_position and track.role.lower() == roster.primary_position.lower():
                score += self.config.role_weight
                evidence.append("weak_role_context")
        return score, evidence

    def associate(
        self,
        *,
        track_attributes_path: Path | str,
        tracklets_path: Path | str,
        roster: Optional[Iterable[RosterPlayer]] = None,
        embeddings_by_track: Optional[Dict[int, np.ndarray]] = None,
        calibration_confidence: Optional[float] = None,
        camera_cut_frames: Optional[Iterable[int]] = None,
    ) -> Dict[str, Any]:
        tracks = self._load_tracks(track_attributes_path, tracklets_path)
        roster_rows = list(roster or [])
        embeddings = embeddings_by_track or {}
        cuts = {int(frame) for frame in (camera_cut_frames or [])}
        assignments: List[Dict[str, Any]] = []
        assigned: Dict[str, List[_Track]] = {}

        for track in tracks:
            if not roster_rows:
                assignments.append(self._unknown(track, "no_roster_provided"))
                continue
            candidates: List[Tuple[float, RosterPlayer, List[str]]] = []
            for player in roster_rows:
                score, evidence = self._score(track, player, embeddings, assigned, calibration_confidence, cuts)
                if score is not None:
                    candidates.append((score, player, evidence))
            candidates.sort(key=lambda item: (-item[0], item[1].player_id))
            if not candidates:
                assignments.append(self._unknown(track, "insufficient_compatible_evidence"))
                continue
            score, player, evidence = candidates[0]
            if score < self.config.probable_score:
                assignments.append({
                    "track_id": track.track_id, "player_id": None, "identity_state": "UNCERTAIN",
                    "evidence_score": round(score, 3), "score_is_probability": False,
                    "evidence": evidence, "team_id": track.team, "start_frame": track.start,
                    "end_frame": track.end, "candidate_count": len(candidates),
                    "reason": "compatible_but_insufficient_evidence",
                })
                continue
            # Enforce one physical player per concurrent visual track.
            if any(_overlap(track, prior) for prior in assigned.get(player.player_id, [])):
                assignments.append(self._unknown(track, "global_assignment_conflict"))
                continue
            state = "CONFIRMED" if score >= self.config.confirmed_score and "multi_frame_jersey_match" in evidence else "PROBABLE"
            assigned.setdefault(player.player_id, []).append(track)
            assignments.append({
                "track_id": track.track_id,
                "player_id": player.player_id,
                "identity_state": state,
                "evidence_score": round(score, 3),
                "score_is_probability": False,
                "evidence": evidence,
                "team_id": player.team_id,
                "start_frame": track.start,
                "end_frame": track.end,
                "candidate_count": len(candidates),
                "reason": "roster_assignment",
            })
        return {
            "schema_version": "5b.1",
            "stage": "stage_05b_identity_fusion",
            "identity_inference_enabled": bool(roster_rows),
            "calibration_confidence": calibration_confidence,
            "assignments": assignments,
            "summary": {
                "tracks_considered": len(tracks),
                "confirmed": sum(a["identity_state"] == "CONFIRMED" for a in assignments),
                "probable": sum(a["identity_state"] == "PROBABLE" for a in assignments),
                "uncertain": sum(a["identity_state"] == "UNCERTAIN" for a in assignments),
                "unknown": sum(a["identity_state"] == "UNKNOWN" for a in assignments),
                "roster_players": len(roster_rows),
            },
        }

    @staticmethod
    def _unknown(track: _Track, reason: str) -> Dict[str, Any]:
        return {
            "track_id": track.track_id, "player_id": None, "identity_state": "UNKNOWN",
            "evidence_score": 0.0, "score_is_probability": False, "evidence": [],
            "team_id": track.team, "start_frame": track.start, "end_frame": track.end,
            "candidate_count": 0, "reason": reason,
        }

    def run_to_directory(self, output_dir: Path | str, **kwargs: Any) -> Dict[str, Any]:
        """Run association and write an isolated, traceable Stage 5b artifact."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        result = self.associate(**kwargs)
        path = output / "identity_assignments.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return {"result": result, "artifact": str(path)}
