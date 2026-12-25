"""Resumable chunk materialization for continuous RE:PLAY game state.

This module deliberately sits downstream of production CV.  It never invents
frames, identities, calibration, or ball observations; it packages matching
upstream game-state records into auditable chunks and records any unsupported
state explicitly.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import psutil

from replay.data.metadata_extractor import probe_video_metadata


SCHEMA_VERSION = "replay.continuous-reconstruction.v1"
FORMAT_REVISION = 3


def _sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc


def _gpu_memory_mb() -> tuple[float | None, str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        values = [float(value.strip()) for value in result.stdout.splitlines() if value.strip().isdigit()]
        return (sum(values), "nvidia-smi process allocation") if values else (None, "no active compute allocation reported")
    except (OSError, subprocess.SubprocessError):
        return None, "nvidia-smi unavailable"


@dataclass(frozen=True)
class ContinuousRunConfig:
    source_video: Path
    game_state: Path
    output_dir: Path
    chunk_seconds: float = 10.0
    start_frame: int | None = None
    end_frame: int | None = None
    camera_cuts: Path | None = None
    identity_map: Path | None = None
    broadcast_segments: Path | None = None
    resume: bool = True
    stop_after_chunks: int | None = None

    def normalized(self) -> dict[str, Any]:
        result = asdict(self)
        for key in ("source_video", "game_state", "output_dir", "camera_cuts", "identity_map", "broadcast_segments"):
            value = result[key]
            result[key] = str(Path(value).resolve()) if value is not None else None
        return result


class ContinuousMatchRunner:
    """Stream matching game state into resumable chunks without rerunning CV."""

    def __init__(self, config: ContinuousRunConfig):
        self.config = config
        if config.chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive")
        if not config.source_video.exists():
            raise FileNotFoundError(config.source_video)
        if not config.game_state.exists():
            raise FileNotFoundError(config.game_state)
        self.output_dir = config.output_dir
        self.chunk_dir = self.output_dir / "chunks"
        self.checkpoint_path = self.output_dir / "checkpoint.json"

    def _cut_frames(self) -> set[int]:
        if not self.config.camera_cuts or not self.config.camera_cuts.exists():
            return set()
        cuts: set[int] = set()
        for row in _jsonl(self.config.camera_cuts):
            for key in ("frame_id", "cut_frame", "boundary_frame", "start_frame"):
                if row.get(key) is not None:
                    cuts.add(int(row[key]))
                    break
        return cuts

    @staticmethod
    def _ball_state(row: dict[str, Any], observed_in_shot: bool) -> tuple[str, bool]:
        ball = row.get("ball")
        if not ball:
            return "UNKNOWN", observed_in_shot
        explicit = str(ball.get("observation_state") or ball.get("state") or "").upper()
        projection = str(ball.get("projection_status") or "").upper()
        if explicit == "REJECTED" or projection.startswith("REJECTED") or projection.startswith("INVALID"):
            return "REJECTED", observed_in_shot
        if explicit == "UNKNOWN":
            return "UNKNOWN", observed_in_shot
        try:
            pitch_x, pitch_y = float(ball["pitch_x"]), float(ball["pitch_y"])
        except (KeyError, TypeError, ValueError):
            return "UNKNOWN", observed_in_shot
        if abs(pitch_x) > 52.5 or abs(pitch_y) > 34.0:
            return "REJECTED", observed_in_shot
        inferred = bool(ball.get("is_predicted")) or explicit == "INFERRED"
        if inferred and not observed_in_shot:
            return "UNKNOWN", observed_in_shot
        if inferred:
            return "INFERRED", observed_in_shot
        return "OBSERVED", True

    @staticmethod
    def _identity_catalog(identity_path: Path | None) -> dict[int, dict[str, Any]]:
        if not identity_path or not identity_path.exists():
            return {}
        payload = json.loads(identity_path.read_text(encoding="utf-8"))
        rows = payload.get("tracks", payload if isinstance(payload, list) else [])
        result = {}
        for row in rows:
            if row.get("track_id") is None:
                continue
            declared_status = str(row.get("physical_identity_status", "UNKNOWN")).upper()
            review = row.get("identity_review") if isinstance(row.get("identity_review"), dict) else {}
            independently_adjudicated = (
                review.get("status") == "ADJUDICATED"
                and bool(review.get("independent_reference"))
                and bool(review.get("reference_id"))
            )
            source_identity_status = (
                "VERIFIED"
                if declared_status == "VERIFIED" and independently_adjudicated
                else "UNKNOWN"
                if declared_status in {"", "UNVERIFIED", "NOT_VERIFIED", "VERIFIED"}
                else declared_status
            )
            result[int(row["track_id"])] = {
                "proposed_player_id": row.get("player_id"),
                "team": row.get("team"),
                "jersey": row.get("jersey"),
                "physical_identity_status": source_identity_status,
                "source": str(identity_path.resolve()),
            }
        return result

    def run(self) -> dict[str, Any]:
        started = time.perf_counter()
        process = psutil.Process()
        baseline_rss = process.memory_info().rss
        peak_rss = baseline_rss
        gpu_start, gpu_note = _gpu_memory_mb()
        video = probe_video_metadata(self.config.source_video)
        fps = float(video.fps)
        chunk_frames = max(1, round(self.config.chunk_seconds * fps))
        source_hash = _sha256(self.config.game_state)
        signature_payload = self.config.normalized()
        signature_payload.pop("resume", None)
        signature_payload.pop("stop_after_chunks", None)
        signature_payload |= {
            "format_revision": FORMAT_REVISION,
            "game_state_sha256": source_hash,
            "video_sha256": video.source_hash,
            "chunk_frames": chunk_frames,
            "optional_input_sha256": {
                key: _sha256(getattr(self.config, key))
                for key in ("camera_cuts", "identity_map", "broadcast_segments")
                if getattr(self.config, key) is not None and getattr(self.config, key).exists()
            },
        }
        signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
        self.chunk_dir.mkdir(parents=True, exist_ok=True)

        previous_checkpoint: dict[str, Any] = {}
        if self.config.resume and self.checkpoint_path.exists():
            previous_checkpoint = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            if previous_checkpoint.get("configuration_signature") != signature:
                previous_checkpoint = {}

        completed = set(previous_checkpoint.get("completed_chunk_ids", []))
        cut_frames = self._cut_frames()
        identity_catalog = self._identity_catalog(self.config.identity_map)
        current_chunk_id: int | None = None
        current_rows: list[dict[str, Any]] = []
        chunk_summaries: list[dict[str, Any]] = []
        resumed_chunks = 0
        processed_chunks = 0
        all_frame_ids: list[int] = []
        all_timestamps: list[int] = []
        identity_stats: dict[int, dict[str, Any]] = {}
        ball_counts: Counter[str] = Counter()
        suitability_counts: Counter[str] = Counter()
        calibration_counts: Counter[str] = Counter()
        calibration_matrix_counts: Counter[str] = Counter()
        shot_ids: list[str] = []
        boundary_records: list[dict[str, Any]] = []
        calibration_timeline: list[dict[str, Any]] = []
        ball_timeline: list[dict[str, Any]] = []
        observed_ball_in_shot = False
        last_shot: str | None = None
        last_frame: int | None = None
        last_timestamp: int | None = None
        last_segment_id: str | None = None
        last_segment_trackable: bool | None = None
        segment_rows = list(_jsonl(self.config.broadcast_segments)) if self.config.broadcast_segments and self.config.broadcast_segments.exists() else []
        segment_rows.sort(key=lambda item: (int(item.get("start_frame", 0)), int(item.get("end_frame", 0))))
        if self.config.broadcast_segments:
            if not segment_rows:
                raise ValueError("broadcast segment manifest is empty or unavailable")
            source_hashes = {str(item.get("source_video_sha256", "")) for item in segment_rows}
            if source_hashes != {str(video.source_hash)}:
                raise ValueError("broadcast segment source hash does not match the selected source video")
            previous_end = -1
            for item in segment_rows:
                start, end = int(item.get("start_frame", -1)), int(item.get("end_frame", -1))
                if start < 0 or end < start or start <= previous_end:
                    raise ValueError("broadcast segment ranges must be valid, ordered, and non-overlapping")
                if end >= video.frame_count:
                    raise ValueError("broadcast segment extends beyond the source video")
                if str(item.get("tracking_suitability", "UNKNOWN")).upper() not in {
                    "TRACKABLE_LIVE", "PARTIALLY_TRACKABLE_LIVE", "LIVE_BUT_UNTRACKABLE",
                    "NON_LIVE_REPLAY", "NON_TACTICAL", "UNKNOWN",
                }:
                    raise ValueError("broadcast segment contains an unknown tracking suitability value")
                previous_end = end
        segment_cursor = 0
        ingestion_started = time.perf_counter()

        def flush(chunk_id: int, rows: list[dict[str, Any]]) -> None:
            nonlocal peak_rss, resumed_chunks, processed_chunks
            if not rows:
                return
            chunk_path = self.chunk_dir / f"chunk_{chunk_id:05d}.jsonl"
            manifest_path = self.chunk_dir / f"chunk_{chunk_id:05d}.manifest.json"
            if chunk_id in completed and chunk_path.exists() and manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("configuration_signature") == signature:
                    chunk_summaries.append(manifest)
                    resumed_chunks += 1
                    return
            temporary = chunk_path.with_suffix(".jsonl.tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                for item in rows:
                    handle.write(json.dumps(item, separators=(",", ":")) + "\n")
            os.replace(temporary, chunk_path)
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "configuration_signature": signature,
                "chunk_id": chunk_id,
                "frame_count": len(rows),
                "first_global_frame": int(rows[0]["frame_id"]),
                "last_global_frame": int(rows[-1]["frame_id"]),
                "first_source_timestamp_ms": int(rows[0]["timestamp_ms"]),
                "last_source_timestamp_ms": int(rows[-1]["timestamp_ms"]),
                "shot_ids": sorted({str(row.get("shot_id")) for row in rows}),
                "camera_cut_frames": [int(row["frame_id"]) for row in rows if row.get("continuous", {}).get("camera_cut_before")],
                "sha256": _sha256(chunk_path),
                "bytes": chunk_path.stat().st_size,
                "status": "COMPLETE",
            }
            _write_json(manifest_path, manifest)
            chunk_summaries.append(manifest)
            completed.add(chunk_id)
            processed_chunks += 1
            peak_rss = max(peak_rss, process.memory_info().rss)
            _write_json(self.checkpoint_path, {
                "schema_version": SCHEMA_VERSION,
                "configuration_signature": signature,
                "status": "IN_PROGRESS",
                "completed_chunk_ids": sorted(completed),
                "last_global_frame": manifest["last_global_frame"],
                "last_source_timestamp_ms": manifest["last_source_timestamp_ms"],
            })

        selected_origin: int | None = None
        for row in _jsonl(self.config.game_state):
            frame_id = int(row["frame_id"])
            timestamp_ms = int(row["timestamp_ms"])
            if self.config.start_frame is not None and frame_id < self.config.start_frame:
                continue
            if self.config.end_frame is not None and frame_id > self.config.end_frame:
                break
            if selected_origin is None:
                selected_origin = frame_id
            if last_frame is not None and frame_id != last_frame + 1:
                raise ValueError(f"non-contiguous global frame index: {last_frame} -> {frame_id}")
            if last_timestamp is not None and timestamp_ms <= last_timestamp:
                raise ValueError(f"non-monotonic source timestamp: {last_timestamp} -> {timestamp_ms}")

            chunk_id = (frame_id - selected_origin) // chunk_frames
            if current_chunk_id is None:
                current_chunk_id = chunk_id
            if chunk_id != current_chunk_id:
                flush(current_chunk_id, current_rows)
                current_rows = []
                current_chunk_id = chunk_id
                if self.config.stop_after_chunks is not None and processed_chunks >= self.config.stop_after_chunks:
                    break

            shot_id = str(row.get("shot_id", "UNKNOWN"))
            camera_cut_before = frame_id in cut_frames or (last_shot is not None and shot_id != last_shot)
            segment = None
            if self.config.broadcast_segments:
                while segment_cursor < len(segment_rows) and int(segment_rows[segment_cursor].get("end_frame", -1)) < frame_id:
                    segment_cursor += 1
                if segment_cursor < len(segment_rows):
                    candidate_segment = segment_rows[segment_cursor]
                    if int(candidate_segment.get("start_frame", 0)) <= frame_id <= int(candidate_segment.get("end_frame", -1)):
                        segment = candidate_segment
            segment_id = str(segment.get("segment_id", "UNCOVERED")) if self.config.broadcast_segments else "NO_MANIFEST"
            suitability = str(segment.get("tracking_suitability", "UNKNOWN")).upper() if self.config.broadcast_segments else "UNSPECIFIED"
            trackable = not self.config.broadcast_segments or suitability in {"TRACKABLE_LIVE", "PARTIALLY_TRACKABLE_LIVE"}
            segment_changed = self.config.broadcast_segments is not None and segment_id != last_segment_id
            suitability_changed = self.config.broadcast_segments is not None and last_segment_trackable is not None and trackable != last_segment_trackable
            tracking_boundary_before = camera_cut_before or segment_changed or suitability_changed
            if camera_cut_before or not trackable:
                observed_ball_in_shot = False
            if camera_cut_before or tracking_boundary_before:
                boundary_records.append({
                    "frame_id": frame_id,
                    "timestamp_ms": timestamp_ms,
                    "previous_shot_id": last_shot,
                    "shot_id": shot_id,
                    "previous_broadcast_segment_id": last_segment_id,
                    "broadcast_segment_id": segment_id,
                    "camera_cut_before": camera_cut_before,
                    "tracking_boundary_before": tracking_boundary_before,
                    "tracking_suitability": suitability,
                    "identity_policy": "no automatic cross-cut or excluded-gap merge",
                    "calibration_policy": "no raw-homography interpolation across cut or excluded gap",
                    "ball_policy": "requires observed reacquisition after every cut or excluded interval",
                })
            if trackable:
                ball_state, observed_ball_in_shot = self._ball_state(row, observed_ball_in_shot)
            else:
                ball_state = "UNKNOWN"
            normalized = dict(row)
            normalized["continuous"] = {
                "schema_version": SCHEMA_VERSION,
                "global_frame_index": frame_id,
                "source_timestamp_ms": timestamp_ms,
                "chunk_id": chunk_id,
                "camera_cut_before": camera_cut_before,
                "tracking_boundary_before": tracking_boundary_before,
                "broadcast_segment_id": segment_id,
                "broadcast_scene_category": str(segment.get("scene_category", "UNKNOWN")) if segment else ("UNKNOWN" if self.config.broadcast_segments else "UNSPECIFIED"),
                "tracking_suitability": suitability,
                "tracking_excluded": not trackable,
                "ball_observation_state": ball_state,
                "identity_scope": "original_tracker_id_unverified_physical_identity",
            }
            if not trackable:
                normalized["continuous"]["excluded_reason"] = "broadcast segment is not confirmed suitable for tactical tracking"
                normalized["continuous"]["withheld_entities"] = row.get("entities", [])
                normalized["entities"] = []
                if row.get("ball") is not None:
                    normalized["continuous"]["withheld_ball_candidate"] = row["ball"]
                    normalized["continuous"]["ball_withheld_reason"] = normalized["continuous"]["excluded_reason"]
                normalized["ball"] = None
            if trackable and ball_state in {"UNKNOWN", "REJECTED"} and row.get("ball") is not None:
                normalized["continuous"]["withheld_ball_candidate"] = row["ball"]
                normalized["ball"] = None
                normalized["continuous"]["ball_withheld_reason"] = (
                    "invalid or off-pitch ball projection"
                    if ball_state == "REJECTED"
                    else "missing coordinates or no observed reacquisition in current shot"
                )
            current_rows.append(normalized)
            all_frame_ids.append(frame_id)
            all_timestamps.append(timestamp_ms)
            ball_counts[ball_state] += 1
            suitability_counts[suitability] += 1
            calibration = str(row.get("calibration_mode") or row.get("calibration_status") or "UNKNOWN").upper()
            has_matrix = bool(row.get("homography_image_to_pitch"))
            # GameStateFrame v2 intentionally stores projected coordinates and
            # calibration provenance, not the raw 3x3 matrix. Do not turn a
            # valid upstream calibration mode into UNAVAILABLE just because
            # the matrix is not duplicated into every game-state row.
            if calibration not in {"DIRECT", "INTERPOLATED", "HELD", "UNAVAILABLE", "INVALID"}:
                calibration = "MATRIX_AVAILABLE" if has_matrix else "UNKNOWN"
            if str(row.get("calibration_status", "")).upper() == "UNAVAILABLE":
                calibration = "UNAVAILABLE"
            calibration_counts[calibration] += 1
            calibration_matrix_counts["EMBEDDED" if has_matrix else "NOT_EMBEDDED"] += 1
            for timeline, state in ((ball_timeline, ball_state), (calibration_timeline, calibration)):
                if timeline and timeline[-1]["state"] == state and timeline[-1]["shot_id"] == shot_id and not tracking_boundary_before:
                    timeline[-1]["end_frame"] = frame_id
                    timeline[-1]["end_timestamp_ms"] = timestamp_ms
                    timeline[-1]["frame_count"] += 1
                else:
                    timeline.append({
                        "state": state,
                        "shot_id": shot_id,
                        "start_frame": frame_id,
                        "end_frame": frame_id,
                        "start_timestamp_ms": timestamp_ms,
                        "end_timestamp_ms": timestamp_ms,
                        "frame_count": 1,
                    })
            shot_ids.append(shot_id)
            for entity in row.get("entities", []):
                if entity.get("track_id") is None:
                    continue
                track_id = int(entity["track_id"])
                state = "INFERRED" if entity.get("is_predicted") else "OBSERVED"
                stats = identity_stats.setdefault(track_id, {
                    "tracker_id": track_id,
                    "first_frame": frame_id,
                    "last_frame": frame_id,
                    "observed_samples": 0,
                    "inferred_samples": 0,
                    "team_votes": Counter(),
                    "proposed_identity": identity_catalog.get(track_id),
                    "identity_status": "PROPOSED_UNVERIFIED" if track_id in identity_catalog else "UNRESOLVED",
                    "physical_identity_status": (
                        identity_catalog.get(track_id, {}).get("physical_identity_status", "UNKNOWN")
                        if track_id in identity_catalog else "UNKNOWN"
                    ),
                })
                stats["last_frame"] = frame_id
                stats[f"{state.lower()}_samples"] += 1
                team = entity.get("team_label") or entity.get("team_id") or "UNKNOWN"
                stats["team_votes"][str(team)] += 1
            last_frame, last_timestamp, last_shot = frame_id, timestamp_ms, shot_id
            last_segment_id, last_segment_trackable = segment_id, trackable

        if current_chunk_id is not None and current_rows:
            flush(current_chunk_id, current_rows)

        if not all_frame_ids:
            raise ValueError("no game-state rows selected")
        incomplete = self.config.stop_after_chunks is not None and processed_chunks >= self.config.stop_after_chunks
        assembled = self.output_dir / "continuous_game_state.jsonl"
        if not incomplete:
            temporary = assembled.with_suffix(".jsonl.tmp")
            with temporary.open("wb") as output:
                for summary in sorted(chunk_summaries, key=lambda item: item["chunk_id"]):
                    with (self.chunk_dir / f"chunk_{summary['chunk_id']:05d}.jsonl").open("rb") as source:
                        shutil.copyfileobj(source, output)
            os.replace(temporary, assembled)

        identity_rows = []
        for track_id in sorted(identity_stats):
            stats = identity_stats[track_id]
            votes: Counter[str] = stats.pop("team_votes")
            stats["team_evidence"] = dict(votes)
            stats["team_label"] = votes.most_common(1)[0][0] if votes else "UNKNOWN"
            stats["chunk_boundary_policy"] = "tracker ID preserved; no proximity-only merge"
            identity_rows.append(stats)

        chunk_boundaries = []
        ordered_chunks = sorted(chunk_summaries, key=lambda item: item["chunk_id"])
        for previous, following in zip(ordered_chunks, ordered_chunks[1:]):
            previous_path = self.chunk_dir / f"chunk_{previous['chunk_id']:05d}.jsonl"
            following_path = self.chunk_dir / f"chunk_{following['chunk_id']:05d}.jsonl"
            previous_last = None
            for item in _jsonl(previous_path):
                previous_last = item
            following_first = next(_jsonl(following_path))
            previous_ids = {int(item["track_id"]) for item in (previous_last or {}).get("entities", []) if item.get("track_id") is not None}
            following_ids = {int(item["track_id"]) for item in following_first.get("entities", []) if item.get("track_id") is not None}
            chunk_boundaries.append({
                "previous_chunk_id": previous["chunk_id"],
                "next_chunk_id": following["chunk_id"],
                "previous_frame": previous["last_global_frame"],
                "next_frame": following["first_global_frame"],
                "timestamp_gap_ms": following["first_source_timestamp_ms"] - previous["last_source_timestamp_ms"],
                "global_frame_contiguous": following["first_global_frame"] == previous["last_global_frame"] + 1,
                "shared_tracker_ids": sorted(previous_ids & following_ids),
                "disappeared_tracker_ids": sorted(previous_ids - following_ids),
                "appeared_tracker_ids": sorted(following_ids - previous_ids),
                "identity_policy": "original tracker IDs retained; no boundary merge inferred",
            })

        ingestion_seconds = time.perf_counter() - ingestion_started
        peak_rss = max(peak_rss, process.memory_info().rss)
        gpu_end, _ = _gpu_memory_mb()
        duration_ms = all_timestamps[-1] - all_timestamps[0]
        runner_paths = [
            *(self.chunk_dir / f"chunk_{item['chunk_id']:05d}.jsonl" for item in ordered_chunks),
            *(self.chunk_dir / f"chunk_{item['chunk_id']:05d}.manifest.json" for item in ordered_chunks),
        ]
        if assembled.exists():
            runner_paths.append(assembled)
        if self.checkpoint_path.exists():
            runner_paths.append(self.checkpoint_path)
        output_bytes = sum(path.stat().st_size for path in runner_paths if path.exists())
        performance = {
            "workload": "incremental artifact materialization and diagnostics; excludes upstream CV inference",
            "frames": len(all_frame_ids),
            "wall_seconds": round(time.perf_counter() - started, 6),
            "ingestion_and_chunking_seconds": round(ingestion_seconds, 6),
            "frames_per_second": round(len(all_frame_ids) / max(ingestion_seconds, 1e-9), 3),
            "peak_process_rss_mb": round(peak_rss / 1024 / 1024, 3),
            "incremental_process_rss_mb": round((peak_rss - baseline_rss) / 1024 / 1024, 3),
            "gpu_memory_mb_start": gpu_start,
            "gpu_memory_mb_end": gpu_end,
            "gpu_measurement_note": gpu_note,
            "output_bytes": output_bytes,
            "storage_mb_per_minute": round((output_bytes / 1024 / 1024) / max(duration_ms / 60000, 1e-9), 3),
            "processed_chunks": processed_chunks,
            "resumed_chunks": resumed_chunks,
        }
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "INCOMPLETE_TEST_STOP" if incomplete else "COMPLETE",
            "source": {
                "video_path": str(self.config.source_video.resolve()),
                "video_sha256": video.source_hash,
                "video_duration_ms": video.duration_ms,
                "video_frame_count": video.frame_count,
                "fps": fps,
                "game_state_path": str(self.config.game_state.resolve()),
                "game_state_sha256": source_hash,
            },
            "coordinate_convention": "preserved from upstream game state; pitch-centered metric coordinates where available",
            "frame_count": len(all_frame_ids),
            "first_global_frame": all_frame_ids[0],
            "last_global_frame": all_frame_ids[-1],
            "first_source_timestamp_ms": all_timestamps[0],
            "last_source_timestamp_ms": all_timestamps[-1],
            "reconstructed_duration_ms": duration_ms,
            "exact_video_mapping": "video_time_ms = source_timestamp_ms",
            "chunk_seconds": self.config.chunk_seconds,
            "chunk_frames": chunk_frames,
            "chunks": sorted(chunk_summaries, key=lambda item: item["chunk_id"]),
            "shot_ids": sorted(set(shot_ids)),
            "camera_cut_count": sum(bool(item.get("camera_cut_before")) for item in boundary_records),
            "tracking_boundary_count": len(boundary_records),
            "ball_states": dict(ball_counts),
            "broadcast_tracking_suitability_frames": dict(suitability_counts),
            "broadcast_manifest_applied": self.config.broadcast_segments is not None,
            "calibration_states": dict(calibration_counts),
            "calibration_matrix_embedded": dict(calibration_matrix_counts),
            "calibration_semantics": "calibration_states preserve upstream status/mode; matrix presence is reported separately. Neither indicates independent world-coordinate accuracy.",
            "identity_count": len(identity_rows),
            "integrity": {
                "global_frame_ids_contiguous": all(b == a + 1 for a, b in zip(all_frame_ids, all_frame_ids[1:])),
                "timestamps_monotonic": all(b > a for a, b in zip(all_timestamps, all_timestamps[1:])),
                "unresolved_identities_preserved": sum(
                    str(row.get("physical_identity_status", "UNKNOWN")).upper()
                    not in {"VERIFIED"} for row in identity_rows
                ),
                "proposed_unverified_identity_count": sum(
                    row["identity_status"] == "PROPOSED_UNVERIFIED" for row in identity_rows
                ),
                "synthetic_frames_added": 0,
            },
            "performance": performance,
        }
        _write_json(self.output_dir / "continuous_manifest.json", manifest)
        _write_json(self.output_dir / "identity_continuity.json", {
            "schema_version": SCHEMA_VERSION,
            "policy": "preserve tracker and tracklet provenance; never merge by proximity alone",
            "identities": identity_rows,
            "chunk_boundaries": chunk_boundaries,
            "camera_cut_boundaries": [item for item in boundary_records if item.get("camera_cut_before")],
            "tracking_boundaries": boundary_records,
        })
        _write_json(self.output_dir / "ball_state_diagnostics.json", {
            "schema_version": SCHEMA_VERSION,
            "counts": dict(ball_counts),
            "cut_policy": "inferred states are withheld until observed reacquisition after every cut",
            "timeline": ball_timeline,
        })
        _write_json(self.output_dir / "calibration_timeline.json", {
            "schema_version": SCHEMA_VERSION,
            "counts": dict(calibration_counts),
            "matrix_embedded_counts": dict(calibration_matrix_counts),
            "semantics": "This timeline reflects upstream game-state calibration status/mode. A missing serialized matrix is not evidence of a missing calibration; the engine-neutral game-state schema stores projected entities and calibration provenance.",
            "cut_policy": "raw homographies are never interpolated across a detected shot boundary",
            "timeline": calibration_timeline,
            "boundaries": boundary_records,
        })
        _write_json(self.output_dir / "performance.json", performance)
        _write_json(self.checkpoint_path, {
            "schema_version": SCHEMA_VERSION,
            "configuration_signature": signature,
            "status": manifest["status"],
            "completed_chunk_ids": sorted(completed),
            "last_global_frame": all_frame_ids[-1],
            "last_source_timestamp_ms": all_timestamps[-1],
        })
        return manifest
