"""Adapt reconstructed RE:PLAY GameState JSONL to the portable scenario schema."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from replay.scenario.schema import (
    ObservationState, ScenarioBallSample, ScenarioEntity, ScenarioEntitySample,
    ScenarioFrame, ScenarioRejectedObservation, TacticalScenario,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class GameStateScenarioAdapter:
    """Create a real-data scenario without promoting inferred samples to observations."""

    def __init__(self, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0,
                 velocity_max_gap_ms: int = 120):
        self.pitch_length_m = float(pitch_length_m)
        self.pitch_width_m = float(pitch_width_m)
        self.velocity_max_gap_ms = int(velocity_max_gap_ms)

    def _team_map(self, team_rows: list[dict[str, Any]], frame_ids: set[int]) -> dict[int, tuple[str, str]]:
        votes: dict[int, Counter] = defaultdict(Counter)
        for frame in team_rows:
            if int(frame["frame_id"]) not in frame_ids:
                continue
            for entity in frame.get("entities", []):
                if entity.get("is_predicted"):
                    continue
                label = entity.get("team_id") or entity.get("team_label")
                if label in {"TEAM_A", "TEAM_B", "REFEREE"}:
                    votes[int(entity["track_id"])][label] += 1
        mapping = {}
        for track_id, count in votes.items():
            label, n = count.most_common(1)[0]
            mapping[track_id] = (label, f"majority_existing_team_labels:{n}/{sum(count.values())}")
        return mapping

    @staticmethod
    def _position(entity: dict[str, Any]) -> Optional[tuple[float, float]]:
        pos = entity.get("pitch_position_filtered")
        if pos is None:
            pos = [entity.get("pitch_x"), entity.get("pitch_y")]
        if not isinstance(pos, (list, tuple)) or len(pos) != 2:
            return None
        try:
            x, y = float(pos[0]), float(pos[1])
        except (TypeError, ValueError):
            return None
        return (x, y) if math.isfinite(x) and math.isfinite(y) else None

    def convert(self, game_state_path: Path | str, team_source_path: Path | str,
                start_frame: int = 0, duration_seconds: float = 10.0,
                scenario_id: str = "sample-match-real-10s", video_path: Path | str | None = None,
                video_uri: str | None = None, video_metadata_path: Path | str | None = None,
                scenario_title: str | None = None) -> TacticalScenario:
        source_path, team_path = Path(game_state_path), Path(team_source_path)
        rows, team_rows = _read_jsonl(source_path), _read_jsonl(team_path)
        if not rows:
            raise ValueError("game-state input is empty")
        selected_all = [r for r in rows if int(r["frame_id"]) >= int(start_frame)]
        if not selected_all:
            raise ValueError(f"start frame {start_frame} is outside the source")
        source_start_ms = int(selected_all[0]["timestamp_ms"])
        end_ms = source_start_ms + round(float(duration_seconds) * 1000)
        selected = [r for r in selected_all if int(r["timestamp_ms"]) < end_ms]
        if len(selected) < 2:
            raise ValueError("scenario requires at least two source frames")
        frame_ids = {int(r["frame_id"]) for r in selected}
        team_map = self._team_map(team_rows, frame_ids)

        valid_by_frame: dict[int, list[dict[str, Any]]] = {}
        rejected_detail_by_frame: dict[int, list[ScenarioRejectedObservation]] = defaultdict(list)
        rejected_by_frame: Counter = Counter()
        catalog_tracks: set[int] = set()
        observed_positions: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
        for frame in selected:
            fid = int(frame["frame_id"]); accepted = []
            for entity in frame.get("entities", []):
                pos = self._position(entity)
                if pos is None or entity.get("projection_status") != "VALID_ON_PITCH":
                    rejected_by_frame[fid] += 1
                    track_id = entity.get("track_id")
                    rejected_detail_by_frame[fid].append(ScenarioRejectedObservation(
                        source_track_id=int(track_id) if track_id is not None else None,
                        entity_id=f"track:{int(track_id)}" if track_id is not None else None,
                        role=entity.get("class_name"), image_bbox=entity.get("image_bbox"),
                        image_anchor_point=entity.get("image_anchor_point"),
                        projected_x_m=pos[0] if pos else None, projected_y_m=pos[1] if pos else None,
                        projection_status=str(entity.get("projection_status") or "POSITION_UNAVAILABLE"),
                        reason="invalid_or_off_pitch_projection" if pos else "missing_or_non_finite_pitch_position",
                    ))
                    continue
                track_id = int(entity["track_id"]); catalog_tracks.add(track_id)
                accepted.append(entity)
                if not entity.get("is_predicted", False):
                    observed_positions[track_id].append((int(frame["timestamp_ms"]), pos[0], pos[1]))
            valid_by_frame[fid] = accepted

        velocity: dict[tuple[int, int], tuple[float, float]] = {}
        for track_id, points in observed_positions.items():
            points.sort()
            for index, (timestamp, x, y) in enumerate(points):
                candidates = []
                if index > 0 and timestamp - points[index-1][0] <= self.velocity_max_gap_ms:
                    candidates.append(points[index-1])
                if index+1 < len(points) and points[index+1][0] - timestamp <= self.velocity_max_gap_ms:
                    candidates.append(points[index+1])
                if len(candidates) == 2:
                    a, b = candidates; dt = (b[0]-a[0])/1000.0
                    if dt > 0: velocity[(track_id,timestamp)] = ((b[1]-a[1])/dt, (b[2]-a[2])/dt)
                elif len(candidates) == 1:
                    other = candidates[0]; dt = (timestamp-other[0])/1000.0
                    if dt != 0: velocity[(track_id,timestamp)] = ((x-other[1])/dt, (y-other[2])/dt)

        entities = []
        role_votes: dict[int, Counter] = defaultdict(Counter)
        for frame in selected:
            for entity in valid_by_frame[int(frame["frame_id"])]:
                role_votes[int(entity["track_id"])][entity.get("class_name", "player")] += 1
        for track_id in sorted(catalog_tracks):
            team, provenance = team_map.get(track_id, ("UNKNOWN", "no_existing_team_label_for_track"))
            role = role_votes[track_id].most_common(1)[0][0]
            if role == "referee":
                team, provenance = "REFEREE", "entity_role_referee_overrides_team_vote"
            entities.append(ScenarioEntity(entity_id=f"track:{track_id}", source_track_id=track_id,
                display_name=("REF" if role == "referee" else "P") + f"{track_id:03d}", role=role,
                team_id=team, team_provenance=provenance))

        catalog_ids = {e.entity_id for e in entities}; frames = []
        observed_count = inferred_count = 0; ball_observed = ball_inferred = 0
        timestamps = [int(f["timestamp_ms"]) for f in selected]
        for frame in selected:
            fid, timestamp = int(frame["frame_id"]), int(frame["timestamp_ms"])
            samples = []
            for entity in valid_by_frame[fid]:
                track_id = int(entity["track_id"]); x, y = self._position(entity)  # already validated
                inferred = bool(entity.get("is_predicted", False)); state = ObservationState.INFERRED if inferred else ObservationState.OBSERVED
                inferred_count += int(inferred); observed_count += int(not inferred)
                vel = velocity.get((track_id, timestamp)) if not inferred else None
                samples.append(ScenarioEntitySample(entity_id=f"track:{track_id}", x_m=x, y_m=y,
                    velocity_x_mps=vel[0] if vel else None, velocity_y_mps=vel[1] if vel else None,
                    speed_mps=float(np.hypot(*vel)) if vel else None, observation_state=state,
                    source_confidence=entity.get("tracking_confidence"), source_frame_id=fid,
                    image_bbox=entity.get("image_bbox"), image_anchor_point=entity.get("image_anchor_point"),
                    projection_status=entity.get("projection_status")))
            present = {s.entity_id for s in samples}
            ball_sample = None; ball = frame.get("ball")
            if ball and ball.get("pitch_x") is not None and ball.get("pitch_y") is not None:
                bx, by = float(ball["pitch_x"]), float(ball["pitch_y"])
                if math.isfinite(bx) and math.isfinite(by) and abs(bx) <= self.pitch_length_m/2 and abs(by) <= self.pitch_width_m/2:
                    inferred = bool(ball.get("is_predicted", False)); ball_inferred += int(inferred); ball_observed += int(not inferred)
                    ball_bbox = ball.get("bbox") or (ball.get("metadata") or {}).get("bbox")
                    ball_sample = ScenarioBallSample(x_m=bx, y_m=by, z_m=float(ball.get("pitch_z") or 0),
                        velocity_x_mps=ball.get("velocity_x"), velocity_y_mps=ball.get("velocity_y"),
                        velocity_z_mps=ball.get("velocity_z"), observation_state=(ObservationState.INFERRED if inferred else ObservationState.OBSERVED),
                        source_confidence=ball.get("confidence"), ground_plane_assumption=bool(ball.get("ground_plane_assumption", True)),
                        image_bbox=ball_bbox, image_center=ball.get("image_center"))
            homography = frame.get("homography_image_to_pitch")
            calibration_status = "homography_present" if homography else "homography_missing"
            frames.append(ScenarioFrame(frame_id=fid, source_timestamp_ms=timestamp,
                scenario_time_ms=timestamp-source_start_ms, shot_id=str(frame.get("shot_id")) if frame.get("shot_id") is not None else None,
                entities=samples, ball=ball_sample, missing_entity_ids=sorted(catalog_ids-present),
                rejected_source_entities=rejected_by_frame[fid],
                rejected_observations=rejected_detail_by_frame[fid],
                calibration_status=calibration_status, homography_image_to_pitch=homography))

        deltas = np.diff(timestamps); median_delta = float(np.median(deltas))
        duration_ms = timestamps[-1]-timestamps[0]
        video_source = None
        if video_path is not None:
            resolved_video = Path(video_path)
            metadata = {}
            if video_metadata_path is not None and Path(video_metadata_path).exists():
                metadata = json.loads(Path(video_metadata_path).read_text(encoding="utf-8"))
            video_source = {
                "uri": video_uri, "source_path": str(resolved_video), "source_sha256": _sha256(resolved_video),
                "fps": float(metadata.get("fps", round(1000.0 / median_delta, 3))),
                "width": metadata.get("width"), "height": metadata.get("height"),
                "frame_count": metadata.get("frame_count"), "duration_ms": metadata.get("duration_ms"),
                "variable_frame_rate": metadata.get("variable_frame_rate"),
                "scenario_to_video": "video_time_ms = source_start_timestamp_ms + scenario_time_ms",
                "scenario_start_source_frame": int(selected[0]["frame_id"]),
                "scenario_end_source_frame": int(selected[-1]["frame_id"]),
            }
        source_metadata = {"game_state_path":str(source_path.resolve()),"game_state_sha256":_sha256(source_path),
            "team_source_path":str(team_path.resolve()),"team_source_sha256":_sha256(team_path),
            "start_frame":start_frame,"source_start_timestamp_ms":source_start_ms,
            "calibration_and_tracking":"existing experimental CV outputs; production stages were not modified"}
        if video_source is not None:
            source_metadata["video"] = video_source
        title = scenario_title or f"RE:PLAY real tracking — {duration_ms / 1000:.2f} second sample"
        return TacticalScenario(scenario_id=scenario_id, title=title,
            data_kind="real_reconstructed_tracking_not_ground_truth", duration_ms=duration_ms,
            nominal_fps=round(1000.0/median_delta, 3),
            coordinate_system={"id":"replay.pitch.center.xyz-m.v1", "units":"meters",
                "origin":"pitch center spot", "x":"pitch length; -52.5 left goal to +52.5 right goal",
                "y":"pitch width; -34 near touchline to +34 far touchline", "z":"height above turf",
                "viewer_mapping":"three_x=x_m, three_y=z_m, three_z=-y_m"},
            pitch={"length_m":self.pitch_length_m,"width_m":self.pitch_width_m,
                   "dimensions_status":"canonical_assumption_source_specific_dimensions_unverified"},
            interpolation_policy={"method":"linear_only_between_bracketing_observed_samples",
                "maximum_gap_ms":self.velocity_max_gap_ms,"inferred_samples_are_not_interpolation_endpoints":True,
                "missing_entities":"omitted_never_fabricated"},
            source=source_metadata,
            entities=entities, frames=frames,
            validation={"frame_count":len(frames),"observed_entity_samples":observed_count,
                "inferred_entity_samples":inferred_count,"rejected_source_entity_samples":sum(rejected_by_frame.values()),
                "observed_ball_frames":ball_observed,"inferred_ball_frames":ball_inferred,
                "unique_track_ids":len(catalog_tracks),"timestamp_monotonic":all(b>a for a,b in zip(timestamps,timestamps[1:])),
                "identity_note":"IDs are tracker identities, not verified roster identities"})
