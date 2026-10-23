"""Live per-player feature aggregation for Talent ID."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from replay.talent_id.config import FEATURE_LABELS, TalentIDConfig
from replay.talent_id.schemas import (
    FEATURE_KEYS,
    PlayingPosition,
    PlayerFeatureVector,
    PoseFrameFeatures,
)


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _heading_deg(dx: float, dy: float) -> Optional[float]:
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None
    return math.degrees(math.atan2(dy, dx)) % 360.0


def _angle_delta(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return d if d <= 180.0 else 360.0 - d


@dataclass
class _PlayerAccumulator:
    track_id: int
    player_id: str
    jersey_number: Optional[int] = None
    display_name: Optional[str] = None
    position: PlayingPosition = PlayingPosition.UNKNOWN
    team_label: Optional[str] = None

    frames: int = 0
    first_ts_ms: Optional[int] = None
    last_ts_ms: Optional[int] = None

    speeds: List[float] = field(default_factory=list)
    accels: List[float] = field(default_factory=list)
    decels: List[float] = field(default_factory=list)
    sprint_events: int = 0
    cod_events: int = 0

    last_x: Optional[float] = None
    last_y: Optional[float] = None
    last_speed: Optional[float] = None
    last_heading: Optional[float] = None
    last_ts: Optional[int] = None

    # Ball / technical proxies
    touch_frames: int = 0
    possession_frames: int = 0
    pressure_on_ball_frames: int = 0
    pressure_survive_frames: int = 0

    # Tactical proxies from Stage 9-like fields when present
    support_samples: List[float] = field(default_factory=list)
    defensive_pos_samples: List[float] = field(default_factory=list)
    space_samples: List[float] = field(default_factory=list)
    lane_samples: List[float] = field(default_factory=list)
    decision_scores: List[float] = field(default_factory=list)

    # Pose rolling
    balance_samples: List[float] = field(default_factory=list)
    orientation_samples: List[float] = field(default_factory=list)
    efficiency_samples: List[float] = field(default_factory=list)
    reaction_samples: List[float] = field(default_factory=list)

    # Mistake counters (optional batch enrichment)
    decision_mistakes: int = 0
    decision_events: int = 0
    positioning_mistake_episodes: int = 0


class LiveFeatureAggregator:
    """Maintains rolling feature vectors for every live-tracked player."""

    def __init__(self, config: Optional[TalentIDConfig] = None):
        self.config = config or TalentIDConfig()
        self._players: Dict[str, _PlayerAccumulator] = {}

    def reset(self) -> None:
        self._players.clear()

    def _resolve_identity(self, track: Dict[str, Any]) -> Tuple[str, _PlayerAccumulator]:
        track_id = int(track["track_id"])
        jersey = track.get("jersey_number")
        team = track.get("team_label")

        candidate_keys = [
            str(track_id),
            f"T{track_id:03d}",
            f"jersey_{jersey}" if jersey is not None else None,
        ]
        roster_hit: Dict[str, str] = {}
        for key in candidate_keys:
            if key and key in self.config.roster:
                roster_hit = self.config.roster[key]
                break

        player_id = roster_hit.get("player_id") or (
            f"jersey_{jersey}" if jersey is not None else f"track_{track_id}"
        )
        if player_id not in self._players:
            pos_raw = roster_hit.get("position") or self.config.default_position.value
            try:
                position = PlayingPosition(pos_raw)
            except ValueError:
                position = PlayingPosition.UNKNOWN
            self._players[player_id] = _PlayerAccumulator(
                track_id=track_id,
                player_id=player_id,
                jersey_number=int(jersey) if jersey is not None else None,
                display_name=roster_hit.get("display_name"),
                position=position,
                team_label=roster_hit.get("team_label") or team,
            )
        acc = self._players[player_id]
        acc.track_id = track_id
        if jersey is not None:
            acc.jersey_number = int(jersey)
        if team:
            acc.team_label = team
        return player_id, acc

    def update_frame(
        self,
        frame_id: int,
        timestamp_ms: int,
        entities: Iterable[Dict[str, Any]],
        ball: Optional[Dict[str, Any]] = None,
        tactical_by_track: Optional[Dict[int, Dict[str, Any]]] = None,
        pose_features: Optional[List[PoseFrameFeatures]] = None,
    ) -> None:
        """Ingest one live frame of pitch entities (+ optional tactical/pose)."""
        tactical_by_track = tactical_by_track or {}
        pose_by_track = {
            p.track_id: p for p in (pose_features or []) if p.keypoints_available or p.confidence > 0
        }

        ball_x = _safe_float((ball or {}).get("pitch_x"))
        ball_y = _safe_float((ball or {}).get("pitch_y"))

        for ent in entities:
            class_name = str(ent.get("class_name") or ent.get("role_hint") or "").lower()
            if class_name in {"referee", "ball"}:
                continue
            if ent.get("track_id") is None:
                continue
            if ent.get("tactical_analysis_eligible") is False and ent.get("analysis_eligible") is False:
                continue

            x = _safe_float(ent.get("pitch_x"))
            y = _safe_float(ent.get("pitch_y"))
            if x is None or y is None:
                continue

            _, acc = self._resolve_identity(ent)
            self._update_kinematics(acc, x, y, timestamp_ms)

            # Ball proximity / possession proxy
            if ball_x is not None and ball_y is not None:
                dist = math.hypot(x - ball_x, y - ball_y)
                if dist <= self.config.possession_touch_radius_m:
                    acc.touch_frames += 1
                    acc.possession_frames += 1

            # Tactical fields if present on entity or side map
            tid = int(ent["track_id"])
            tac = tactical_by_track.get(tid) or ent.get("tactical") or {}
            self._ingest_tactical(acc, tac)

            pose = pose_by_track.get(tid)
            if pose is not None:
                self._ingest_pose(acc, pose)

    def _update_kinematics(
        self,
        acc: _PlayerAccumulator,
        x: float,
        y: float,
        timestamp_ms: int,
    ) -> None:
        acc.frames += 1
        if acc.first_ts_ms is None:
            acc.first_ts_ms = timestamp_ms
        acc.last_ts_ms = timestamp_ms

        if acc.last_x is not None and acc.last_y is not None and acc.last_ts is not None:
            dt = max((timestamp_ms - acc.last_ts) / 1000.0, 1e-3)
            dx = x - acc.last_x
            dy = y - acc.last_y
            speed = math.hypot(dx, dy) / dt
            acc.speeds.append(speed)

            if acc.last_speed is not None:
                accel = (speed - acc.last_speed) / dt
                if accel >= self.config.high_accel_mps2:
                    acc.accels.append(accel)
                elif accel <= -self.config.high_accel_mps2:
                    acc.decels.append(abs(accel))

            if speed >= self.config.sprint_speed_mps and (
                acc.last_speed is None or acc.last_speed < self.config.sprint_speed_mps
            ):
                acc.sprint_events += 1

            heading = _heading_deg(dx, dy)
            if heading is not None and acc.last_heading is not None:
                if _angle_delta(heading, acc.last_heading) >= self.config.cod_heading_change_deg:
                    if speed >= 2.0:
                        acc.cod_events += 1
            if heading is not None:
                acc.last_heading = heading

            acc.last_speed = speed
        else:
            acc.last_speed = 0.0

        acc.last_x = x
        acc.last_y = y
        acc.last_ts = timestamp_ms

    def _ingest_tactical(self, acc: _PlayerAccumulator, tac: Dict[str, Any]) -> None:
        pressure = _safe_float(tac.get("pressure_score") or tac.get("pressure"))
        if pressure is not None and acc.possession_frames > 0:
            # Approximate: if recently in possession and pressure high, count sample.
            acc.pressure_on_ball_frames += 1
            # Survive if still near ball next frames — approximated via continued possession later.
            if pressure < 0.6:
                acc.pressure_survive_frames += 1

        space = _safe_float(tac.get("local_space_m2") or tac.get("voronoi_area"))
        if space is not None:
            # Normalize roughly: 0–40 m² typical local cell
            acc.space_samples.append(_clamp01(space / 40.0))

        support = _safe_float(tac.get("support_score") or tac.get("attacking_support"))
        if support is not None:
            acc.support_samples.append(_clamp01(support))

        defensive = _safe_float(tac.get("defensive_cover") or tac.get("defensive_positioning"))
        if defensive is not None:
            acc.defensive_pos_samples.append(_clamp01(defensive))

        lane = _safe_float(tac.get("best_lane_openness") or tac.get("passing_lane_openness"))
        if lane is not None:
            acc.lane_samples.append(_clamp01(lane))

        decision = _safe_float(tac.get("decision_quality") or tac.get("option_value_score"))
        if decision is not None:
            # Map typical [-1,1] / [0,1] into 0–1
            if decision < 0:
                decision = 0.5 + 0.5 * decision
            acc.decision_scores.append(_clamp01(decision))

    def _ingest_pose(self, acc: _PlayerAccumulator, pose: PoseFrameFeatures) -> None:
        if pose.balance_score is not None:
            acc.balance_samples.append(_clamp01(pose.balance_score))
        if pose.body_orientation_deg is not None:
            # Prefer facing-play proxies later; store normalized orientation confidence via pose.confidence
            acc.orientation_samples.append(_clamp01(pose.confidence if pose.confidence else 0.5))
        if pose.stride_efficiency is not None:
            acc.efficiency_samples.append(_clamp01(pose.stride_efficiency))
        if pose.reaction_latency_ms is not None:
            # Lower latency is better → invert into 0–1 with 400ms soft cap
            acc.reaction_samples.append(_clamp01(1.0 - (pose.reaction_latency_ms / 400.0)))
        if pose.change_of_direction_flag:
            acc.cod_events += 1

    def ingest_decision_event(
        self,
        player_id: Optional[str],
        track_id: Optional[int],
        option_value: Optional[float],
        is_mistake: bool = False,
    ) -> None:
        """Optional enrichment from Stage 10/11 decision artifacts."""
        acc = self._find_acc(player_id, track_id)
        if acc is None:
            return
        acc.decision_events += 1
        if is_mistake:
            acc.decision_mistakes += 1
        if option_value is not None:
            v = option_value
            if v < 0:
                v = 0.5 + 0.5 * v
            acc.decision_scores.append(_clamp01(v))

    def ingest_positioning_episode(self, player_id: Optional[str], track_id: Optional[int]) -> None:
        acc = self._find_acc(player_id, track_id)
        if acc is None:
            return
        acc.positioning_mistake_episodes += 1

    def _find_acc(
        self,
        player_id: Optional[str],
        track_id: Optional[int],
    ) -> Optional[_PlayerAccumulator]:
        if player_id and player_id in self._players:
            return self._players[player_id]
        if track_id is not None:
            for acc in self._players.values():
                if acc.track_id == track_id:
                    return acc
        return None

    def build_vectors(self, updated_at_ms: int) -> List[PlayerFeatureVector]:
        """Materialize current feature vectors for all known players."""
        vectors: List[PlayerFeatureVector] = []
        for acc in self._players.values():
            features, confidence = self._compute_features(acc)
            seconds = 0.0
            if acc.first_ts_ms is not None and acc.last_ts_ms is not None:
                seconds = max(0.0, (acc.last_ts_ms - acc.first_ts_ms) / 1000.0)
            vectors.append(
                PlayerFeatureVector(
                    player_id=acc.player_id,
                    track_id=acc.track_id,
                    jersey_number=acc.jersey_number,
                    display_name=acc.display_name,
                    position=acc.position,
                    team_label=acc.team_label,
                    features=features,
                    feature_confidence=confidence,
                    sample_frames=acc.frames,
                    sample_seconds=seconds,
                    updated_at_ms=updated_at_ms,
                    provenance={
                        "touch_frames": acc.touch_frames,
                        "decision_events": acc.decision_events,
                        "decision_mistakes": acc.decision_mistakes,
                        "positioning_mistake_episodes": acc.positioning_mistake_episodes,
                    },
                )
            )
        return vectors

    def _mean(self, values: List[float]) -> Optional[float]:
        if not values:
            return None
        return sum(values) / len(values)

    def _compute_features(
        self,
        acc: _PlayerAccumulator,
    ) -> Tuple[Dict[str, Optional[float]], Dict[str, float]]:
        features: Dict[str, Optional[float]] = {k: None for k in FEATURE_KEYS}
        confidence: Dict[str, float] = {k: 0.0 for k in FEATURE_KEYS}

        max_speed = max(acc.speeds) if acc.speeds else None
        features["max_speed"] = max_speed
        confidence["max_speed"] = 0.8 if acc.speeds else 0.0

        features["acceleration"] = self._mean(acc.accels)
        confidence["acceleration"] = _clamp01(len(acc.accels) / 10.0)

        features["deceleration"] = self._mean(acc.decels)
        confidence["deceleration"] = _clamp01(len(acc.decels) / 10.0)

        # Sprint count normalized per minute of observation
        minutes = max(
            (
                ((acc.last_ts_ms or 0) - (acc.first_ts_ms or 0)) / 60000.0
                if acc.first_ts_ms is not None
                else 0.0
            ),
            1e-3,
        )
        features["sprint_count"] = float(acc.sprint_events) / minutes
        confidence["sprint_count"] = _clamp01(acc.frames / 100.0)

        features["change_of_direction"] = float(acc.cod_events) / minutes
        confidence["change_of_direction"] = _clamp01(acc.frames / 100.0)

        # Technical proxies (many remain None until ball-event / pose fusion is richer)
        if acc.decision_events > 0:
            miss_rate = acc.decision_mistakes / max(acc.decision_events, 1)
            features["decision_quality"] = 1.0 - miss_rate
            confidence["decision_quality"] = _clamp01(acc.decision_events / 5.0)
        elif acc.decision_scores:
            features["decision_quality"] = self._mean(acc.decision_scores)
            confidence["decision_quality"] = _clamp01(len(acc.decision_scores) / 10.0)

        if acc.pressure_on_ball_frames > 0:
            features["pressure_success"] = acc.pressure_survive_frames / acc.pressure_on_ball_frames
            confidence["pressure_success"] = _clamp01(acc.pressure_on_ball_frames / 20.0)

        if acc.lane_samples:
            features["passing_lane_usage"] = self._mean(acc.lane_samples)
            confidence["passing_lane_usage"] = _clamp01(len(acc.lane_samples) / 20.0)

        if acc.support_samples:
            features["support_positioning"] = self._mean(acc.support_samples)
            confidence["support_positioning"] = _clamp01(len(acc.support_samples) / 20.0)
            features["off_ball_movement"] = features["support_positioning"]
            confidence["off_ball_movement"] = confidence["support_positioning"]

        if acc.space_samples:
            features["space_creation"] = self._mean(acc.space_samples)
            confidence["space_creation"] = _clamp01(len(acc.space_samples) / 20.0)

        if acc.defensive_pos_samples:
            features["defensive_positioning"] = self._mean(acc.defensive_pos_samples)
            confidence["defensive_positioning"] = _clamp01(len(acc.defensive_pos_samples) / 20.0)
        elif acc.positioning_mistake_episodes > 0 and acc.frames > 0:
            # Inverse density of mistake episodes
            density = acc.positioning_mistake_episodes / max(minutes, 1e-3)
            features["defensive_positioning"] = _clamp01(1.0 - density / 5.0)
            confidence["defensive_positioning"] = 0.4

        if acc.balance_samples:
            features["balance_score"] = self._mean(acc.balance_samples)
            confidence["balance_score"] = _clamp01(len(acc.balance_samples) / 30.0)
        if acc.orientation_samples:
            features["body_orientation"] = self._mean(acc.orientation_samples)
            confidence["body_orientation"] = _clamp01(len(acc.orientation_samples) / 30.0)
        if acc.efficiency_samples:
            features["movement_efficiency"] = self._mean(acc.efficiency_samples)
            confidence["movement_efficiency"] = _clamp01(len(acc.efficiency_samples) / 30.0)
        if acc.reaction_samples:
            features["reaction_time"] = self._mean(acc.reaction_samples)
            confidence["reaction_time"] = _clamp01(len(acc.reaction_samples) / 20.0)

        # Touch involvement as a soft ball-control prior when richer tech stats absent
        if acc.frames > 0 and features["ball_control_score"] is None:
            touch_rate = acc.touch_frames / acc.frames
            features["ball_control_score"] = _clamp01(touch_rate * 5.0)
            confidence["ball_control_score"] = 0.25 if acc.touch_frames else 0.0

        return features, confidence


def feature_label(key: str) -> str:
    return FEATURE_LABELS.get(key, key.replace("_", " ").title())
