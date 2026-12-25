"""Read-only view over pipeline artifacts, shaped for the web interfaces.

Every number returned here is counted from a file the pipeline wrote. When a run
did not produce something, the field is null or the list is empty and
`available` says so. Nothing is estimated to fill a screen.
"""

from __future__ import annotations

import json
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

SAMPLE_ID = "sample_match"
SCENARIO_CONTRACT = "replay.tactical-scenario.v1"
NON_PLAYER_TEAMS = {"REFEREE", "REF", "OFFICIAL", "BALL", "OTHER"}
INTERVAL_MS = 5000
GRID_X, GRID_Y = 12, 8
HALF_LENGTH, HALF_WIDTH = 52.5, 34.0


class AnalysisUnavailable(LookupError):
    """The match exists but the pipeline has not produced this for it."""


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def track_number(entity_id: str) -> int:
    return int(entity_id.rsplit(":", 1)[-1])


def label(track_id: Optional[int]) -> Optional[str]:
    return None if track_id is None else f"P{track_id:03d}"


class MatchAnalysis:
    """One analysed match: a v1 scenario plus the optional stage 7 to 11 outputs."""

    def __init__(self, scenario_path: Path, artifacts: Optional[Path] = None):
        self.scenario_path = scenario_path
        self.artifacts = artifacts
        scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
        if scenario.get("schema_version") != SCENARIO_CONTRACT:
            raise ValueError(f"{scenario_path.name} is not a {SCENARIO_CONTRACT} scenario")
        self.fps: float = scenario["nominal_fps"]
        self.pitch = scenario["pitch"]
        self.data_kind = scenario["data_kind"]
        self.identity_note = scenario.get("validation", {}).get("identity_note")
        self.entities = {track_number(e["entity_id"]): e for e in scenario["entities"]}
        self.frames: List[Dict[str, Any]] = scenario["frames"]
        self.duration_ms = max(
            int(scenario.get("duration_ms") or 0),
            int((scenario.get("source", {}).get("video") or {}).get("duration_ms") or 0),
        )
        self._players = self._build_players()
        self._events = self._build_events()
        self._episodes = self._build_episodes()

    # -- construction -------------------------------------------------------
    def _path(self, *parts: str) -> Path:
        return self.artifacts.joinpath(*parts) if self.artifacts else Path("/nonexistent").joinpath(*parts)

    def _build_players(self) -> Dict[int, Dict[str, Any]]:
        observed: Counter = Counter()
        inferred: Counter = Counter()
        points: Dict[int, List[tuple]] = defaultdict(list)
        for frame in self.frames:
            for sample in frame["entities"]:
                tid = track_number(sample["entity_id"])
                (observed if sample["observation_state"] == "observed" else inferred)[tid] += 1
                points[tid].append((frame["source_timestamp_ms"], sample["x_m"], sample["y_m"]))
        players = {}
        for tid, entity in self.entities.items():
            grid = [[0] * GRID_X for _ in range(GRID_Y)]
            for _, x, y in points[tid]:
                col = min(GRID_X - 1, max(0, int((x + HALF_LENGTH) / (2 * HALF_LENGTH) * GRID_X)))
                row = min(GRID_Y - 1, max(0, int((HALF_WIDTH - y) / (2 * HALF_WIDTH) * GRID_Y)))
                grid[row][col] += 1
            seen = points[tid]
            players[tid] = {
                "track_id": tid, "label": entity["display_name"], "role": entity["role"], "team": entity["team_id"],
                "observed_frames": observed[tid], "inferred_frames": inferred[tid],
                "coverage": round(len(seen) / len(self.frames), 4) if self.frames else 0,
                "first_ms": seen[0][0] if seen else None, "last_ms": seen[-1][0] if seen else None,
                "heat": grid,
            }
        return players

    def _position_at(self, track_id: Optional[int], frame_id: Optional[int]) -> Optional[Dict[str, Any]]:
        """Pitch position at a frame. Falls back to the raw game state, which keeps
        positions the scenario export rejects for landing just outside the pitch."""
        if track_id is None or frame_id is None:
            return None
        if 0 <= frame_id < len(self.frames):
            for sample in self.frames[frame_id]["entities"]:
                if track_number(sample["entity_id"]) == track_id:
                    return {"x": sample["x_m"], "y": sample["y_m"], "state": sample["observation_state"], "off_pitch": False}
        path = self._path("gamestate", "game_state.jsonl")
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    if index == frame_id:
                        for ent in json.loads(line)["entities"]:
                            if ent["track_id"] == track_id and ent.get("pitch_x") is not None:
                                x, y = ent["pitch_x"], ent["pitch_y"]
                                return {"x": x, "y": y, "state": "inferred" if ent.get("is_predicted") else "observed",
                                        "off_pitch": abs(x) > HALF_LENGTH or abs(y) > HALF_WIDTH}
                        break
        return None

    def _build_events(self) -> List[Dict[str, Any]]:
        spots = _jsonl(self._path("actions", "operational_action_spots.jsonl"))
        actors = {a["event_id"]: a for a in _jsonl(self._path("tactics", "action_actor_attributions.jsonl"))}
        decisions = {d["event_id"]: d for d in _jsonl(self._path("decisions", "decision_opportunities.jsonl"))}
        verdicts = {m["event_id"]: m for m in _jsonl(self._path("mistakes", "mistake_assessments.jsonl"))}
        mistakes = {m["event_id"]: m for m in _jsonl(self._path("mistakes", "decision_mistakes.jsonl"))}
        events = []
        for spot in spots:
            eid = spot["event_id"]
            decision, verdict, mistake = decisions.get(eid), verdicts.get(eid), mistakes.get(eid)
            actor = (decision or {}).get("actor_track_id")
            if actor is None and actors.get(eid, {}).get("attribution_status") == "CONFIRMED":
                actor = actors[eid].get("actor_track_id")
            event = {
                "event_id": eid, "frame_id": spot["frame_id"], "timestamp_ms": spot["timestamp_ms"],
                "action": spot["action_class"], "action_confidence": spot["action_confidence"],
                "team": spot.get("team_label"), "operational_status": spot["operational_status"],
                "actor_track_id": actor, "actor": label(actor),
                "assessment": verdict["classification"] if verdict else "NOT_ASSESSED",
                "assessment_confidence": verdict["confidence"] if verdict else None,
                "reason": verdict["reason"] if verdict else "This event did not pass the operational gate, so it was not assessed.",
                "flagged": bool(verdict and verdict["classification"] == "MISTAKE"),
                "decision": None,
            }
            if decision and decision["candidate_options"]:
                event["decision"] = self._decision(decision, mistake)
            events.append(event)
        return sorted(events, key=lambda e: e["timestamp_ms"])

    def _decision(self, decision: Dict[str, Any], mistake: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        frame = decision["decision_frame"]
        chosen = decision.get("actual_option_id")
        options = sorted(
            ({
                "option_id": o["option_id"], "family": o["option_family"], "target_track_id": o["target_track_id"],
                "target": label(o["target_track_id"]), "x": o["target_x"], "y": o["target_y"],
                "distance_m": o["distance_m"], "blocked": o["line_blocked"], "score": o["option_value_score"],
                "rank": o["option_rank"], "chosen": o["option_id"] == chosen,
            } for o in decision["candidate_options"]),
            key=lambda o: (o["rank"] is None, o["rank"]),
        )
        return {
            "frame_id": frame, "timestamp_ms": round(frame * 1000 / self.fps),
            "actor_position": self._position_at(decision["actor_track_id"], frame),
            "actual_endpoint": self._endpoint(decision.get("actual_action_resolution")),
            "chosen_option_id": chosen, "best_option_id": options[0]["option_id"] if options else None,
            "value_gap": decision.get("value_gap"), "severity": (mistake or {}).get("severity"),
            "robustness": (mistake or {}).get("robustness_status"), "options": options,
        }

    @staticmethod
    def _endpoint(resolution: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
        if not resolution or resolution.get("actual_endpoint_x") is None or resolution.get("resolution_status") != "CONFIRMED":
            return None
        return {"x": resolution["actual_endpoint_x"], "y": resolution["actual_endpoint_y"]}

    def _build_episodes(self) -> List[Dict[str, Any]]:
        """Off-ball positioning, from the canonical recomputed run only.
        mistakes/provenance.json marks the older files as superseded."""
        rows = _jsonl(self._path("mistakes", "stage11_positioning_recomputed", "positioning_mistake_episodes.jsonl"))
        # a referee is not a player: an artifact made before the pipeline filter
        # cannot put an official in the episode list
        rows = [r for r in rows if str(r.get("team") or "").upper() not in NON_PLAYER_TEAMS]
        return [{
            "episode_id": r["episode_id"], "track_id": r["track_id"], "label": label(r["track_id"]), "team": r["team"],
            "context": r["context"], "start_ms": round(r["start_time_s"] * 1000), "end_ms": round(r["end_time_s"] * 1000),
            "timestamp_ms": round(r["representative_frame"] * 1000 / self.fps),
            "status": r["status"], "confidence": r["confidence"], "quality": r["quality"],
            "current": r["current_position"], "alternative": r["evidence_alternative_position"],
            "peak_delta": r["peak_raw_delta"], "reasons": r["decision_reasons"], "disclaimer": r["role_disclaimer"],
        } for r in rows]

    # -- queries ------------------------------------------------------------
    @property
    def events(self) -> List[Dict[str, Any]]:
        return self._events

    @property
    def players(self) -> List[Dict[str, Any]]:
        return sorted(self._players.values(), key=lambda p: -p["coverage"])

    def has_event(self, event_id: str) -> bool:
        return any(e["event_id"] == event_id for e in self._events) or any(
            e["episode_id"] == event_id for e in self._episodes)

    def positioning(self, status: Optional[str] = None, track_id: Optional[int] = None,
                    context: Optional[str] = None) -> List[Dict[str, Any]]:
        return [e for e in self._episodes
                if (not status or e["status"] == status)
                and (track_id is None or e["track_id"] == track_id)
                and (not context or e["context"] == context)]

    def frames_between(self, start_ms: int, end_ms: int, boxes: bool) -> Dict[str, Any]:
        """Compact frames. Entity tuple: [track, x, y, observed] plus an image box when asked."""
        out = []
        for frame in self.frames:
            ms = frame["source_timestamp_ms"]
            if ms < start_ms or ms > end_ms:
                continue
            entities = []
            for s in frame["entities"]:
                row: List[Any] = [track_number(s["entity_id"]), s["x_m"], s["y_m"], int(s["observation_state"] == "observed")]
                if boxes:
                    b = s.get("image_bbox")
                    row.append([b["x1"], b["y1"], b["x2"], b["y2"]] if b else None)
                entities.append(row)
            ball = frame.get("ball")
            out.append({"f": frame["frame_id"], "t": ms, "e": entities,
                        "b": [ball["x_m"], ball["y_m"], int(ball["observation_state"] == "observed")] if ball else None})
        return {"fps": self.fps, "pitch": self.pitch, "columns": ["track_id", "x_m", "y_m", "observed", "image_box"], "frames": out}

    def coverage(self) -> Dict[str, Any]:
        buckets: Dict[int, Counter] = defaultdict(Counter)
        for frame in self.frames:
            ball = frame.get("ball")
            key = "missing" if not ball else ("observed" if ball["observation_state"] == "observed" else "inferred")
            buckets[frame["source_timestamp_ms"] // INTERVAL_MS][key] += 1
        intervals = [{
            "start_ms": i * INTERVAL_MS, "end_ms": min((i + 1) * INTERVAL_MS, self.duration_ms), "frames": sum(c.values()),
            **{k: c[k] for k in ("observed", "inferred", "missing")},
        } for i, c in sorted(buckets.items())]
        return {"frames": len(self.frames), "intervals": intervals,
                **{k: sum(i[k] for i in intervals) for k in ("observed", "inferred", "missing")}}

    def summary(self) -> Dict[str, Any]:
        status = Counter(e["status"] for e in self._episodes)
        concern = [e for e in self._episodes if e["status"] == "MISTAKE"]
        by_player = Counter(e["track_id"] for e in concern)
        intervals = max(1, -(-self.duration_ms // INTERVAL_MS))
        timeline = [0] * intervals
        for episode in concern:
            timeline[min(intervals - 1, episode["timestamp_ms"] // INTERVAL_MS)] += 1
        roles = Counter(p["role"] for p in self._players.values())
        return {
            "duration_ms": self.duration_ms, "fps": self.fps, "frames": len(self.frames), "data_kind": self.data_kind,
            "identity_note": self.identity_note, "tracks": len(self._players), "tracks_by_role": dict(roles),
            "ball": self.coverage(),
            "events": {
                "available": bool(self._events), "total": len(self._events),
                "assessed": sum(e["assessment"] != "NOT_ASSESSED" for e in self._events),
                "flagged": sum(e["flagged"] for e in self._events),
                "insufficient_evidence": sum(e["assessment"] == "INSUFFICIENT_EVIDENCE" for e in self._events),
            },
            "positioning": {
                "available": bool(self._episodes), "episodes": len(self._episodes), "by_status": dict(status),
                "by_context": dict(Counter(e["context"] for e in concern).most_common()),
                "repeat_players": [{"track_id": t, "label": label(t), "count": n} for t, n in by_player.most_common() if n >= 2],
                "timeline": [{"start_ms": i * INTERVAL_MS, "count": n} for i, n in enumerate(timeline)],
                "validation": "USER_VALIDATION_PENDING",
            },
        }


class MatchLibrary:
    """Finds analyses on disk and keeps the parsed result until the file changes."""

    def __init__(self, root: Path, uploads_dir: Path):
        self.root = root
        self.uploads_dir = uploads_dir
        self._cache: Dict[str, tuple] = {}
        self._lock = threading.Lock()

    def _location(self, match_id: str) -> tuple:
        if match_id == SAMPLE_ID:
            return (self.root / "viewer/tactical-3d/public/data/sample_match_30s.json", self.root / "outputs/sample_match")
        folder = self.uploads_dir / match_id
        return (folder / "analysis" / "scenario.json", folder / "analysis")

    def has_analysis(self, match_id: str) -> bool:
        return self._location(match_id)[0].is_file()

    def analysis(self, match_id: str) -> MatchAnalysis:
        scenario, artifacts = self._location(match_id)
        if not scenario.is_file():
            raise AnalysisUnavailable("The video is stored, but player tracking and analysis have not been run for it.")
        stamp = scenario.stat().st_mtime_ns
        with self._lock:
            cached = self._cache.get(match_id)
            if cached and cached[0] == stamp:
                return cached[1]
            built = MatchAnalysis(scenario, artifacts)
            self._cache[match_id] = (stamp, built)
            return built

    def media(self, match_id: str) -> Dict[str, Path]:
        """Playable files for a match, keyed by view. Only files that exist."""
        if match_id == SAMPLE_ID:
            folder = self.root / "viewer/ui-b/media"
            wanted = {"broadcast": "sample_match_source.mp4", "tactical": "match-tactical.mp4",
                      "third": "match-third-person.mp4", "first": "match-first-person.mp4"}
        else:
            folder = self.uploads_dir / match_id
            wanted = {"broadcast": next((p.name for p in folder.glob("source.*")), "source.mp4"),
                      "contact_sheet": "contact_sheet.jpg",
                      "calibration_sheet": "calibration/calibration_contact_sheet.jpg"}
        return {key: folder / name for key, name in wanted.items() if (folder / name).is_file()}
