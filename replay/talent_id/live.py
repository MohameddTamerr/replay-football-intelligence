"""Live practice Talent ID stream runner."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import cv2

from replay.detection.yolo_detector import FootballYOLODetector, parse_detections_jsonl
from replay.data.video_reader import VideoReader
from replay.tracking.bytetrack import ByteTrackBaseline
from replay.talent_id.config import TalentIDConfig
from replay.talent_id.features import LiveFeatureAggregator
from replay.talent_id.pose import BasePoseEstimator, build_pose_estimator
from replay.talent_id.schemas import LivePlayerCard, LiveSessionSnapshot, PoseFrameFeatures
from replay.talent_id.scorer import BaseTalentScorer, build_scorer

logger = logging.getLogger("talent_id.live")


def _iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}")
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _index_tactical_by_frame(path: Path) -> Dict[int, Dict[int, Dict[str, Any]]]:
    """frame_id -> track_id -> tactical feature dict (best-effort)."""
    by_frame: Dict[int, Dict[int, Dict[str, Any]]] = {}
    if not path.exists():
        return by_frame
    for row in _iter_jsonl(path):
        frame_id = int(row.get("frame_id", -1))
        players = row.get("players") or row.get("player_features") or []
        if isinstance(players, dict):
            # Sometimes keyed by track id
            mapped: Dict[int, Dict[str, Any]] = {}
            for k, v in players.items():
                try:
                    mapped[int(k)] = v if isinstance(v, dict) else {}
                except (TypeError, ValueError):
                    continue
            by_frame[frame_id] = mapped
            continue
        mapped = {}
        for p in players:
            if not isinstance(p, dict) or p.get("track_id") is None:
                continue
            mapped[int(p["track_id"])] = p
        by_frame[frame_id] = mapped
    return by_frame


class LiveTalentIDSession:
    """Stateful live session: ingest frames → update features → emit player cards."""

    def __init__(
        self,
        config: Optional[TalentIDConfig] = None,
        pose: Optional[BasePoseEstimator] = None,
        scorer: Optional[BaseTalentScorer] = None,
    ):
        self.config = config or TalentIDConfig()
        self.aggregator = LiveFeatureAggregator(self.config)
        self.pose = pose or build_pose_estimator(
            self.config.pose_backend if self.config.enable_pose else "stub"
        )
        self.scorer = scorer or build_scorer(self.config)
        self.frames_seen = 0
        self.last_snapshot: Optional[LiveSessionSnapshot] = None
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._snapshot_path = self.output_dir / "live_snapshots.jsonl"
        self._latest_path = self.output_dir / "latest_cards.json"

    def process_frame(
        self,
        frame_id: int,
        timestamp_ms: int,
        entities: List[Dict[str, Any]],
        ball: Optional[Dict[str, Any]] = None,
        tactical_by_track: Optional[Dict[int, Dict[str, Any]]] = None,
        frame_image: Any = None,
        force_emit: bool = False,
    ) -> Optional[LiveSessionSnapshot]:
        """Ingest one live frame; emit a snapshot on the configured cadence."""
        pose_feats: List[PoseFrameFeatures] = []
        if self.config.enable_pose:
            tracks = [
                e
                for e in entities
                if e.get("track_id") is not None
                and str(e.get("class_name") or "").lower() not in {"referee", "ball"}
            ]
            pose_feats = self.pose.estimate_frame(
                frame_image, tracks, frame_id=frame_id, timestamp_ms=timestamp_ms
            )

        self.aggregator.update_frame(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            entities=entities,
            ball=ball,
            tactical_by_track=tactical_by_track,
            pose_features=pose_feats,
        )
        self.frames_seen += 1

        should_emit = force_emit or (
            self.frames_seen % max(self.config.emit_every_n_frames, 1) == 0
        )
        if not should_emit:
            return None
        return self.emit_snapshot(frame_id=frame_id, timestamp_ms=timestamp_ms)

    def emit_snapshot(self, frame_id: int, timestamp_ms: int) -> LiveSessionSnapshot:
        vectors = self.aggregator.build_vectors(updated_at_ms=timestamp_ms)
        cards: List[LivePlayerCard] = []
        for vector in vectors:
            if vector.sample_frames < self.config.min_frames_for_score:
                # Still emit a low-confidence card so the live UI can show the player.
                card = self.scorer.score_player(vector, self.config)
                card.overall_score = round(card.overall_score * 0.9, 1)
                cards.append(card)
            else:
                cards.append(self.scorer.score_player(vector, self.config))

        cards.sort(key=lambda c: (-c.overall_score, c.player_id))
        snapshot = LiveSessionSnapshot(
            session_id=self.config.session_id,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            players=cards,
            active_player_count=len(cards),
            notes=[],
        )
        self.last_snapshot = snapshot
        self._persist(snapshot)
        return snapshot

    def _persist(self, snapshot: LiveSessionSnapshot) -> None:
        if self.config.write_jsonl_snapshots:
            with self._snapshot_path.open("a", encoding="utf-8") as fh:
                fh.write(snapshot.model_dump_json() + "\n")
        if self.config.write_latest_cards:
            payload = {
                "session_id": snapshot.session_id,
                "frame_id": snapshot.frame_id,
                "timestamp_ms": snapshot.timestamp_ms,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "players": [p.model_dump(mode="json") for p in snapshot.players],
            }
            self._latest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_live_from_gamestate_artifacts(
    config: Optional[TalentIDConfig] = None,
) -> Dict[str, Any]:
    """Dry-run / practice replay: stream Stage-6 GameState as if it were live.

    This validates the live Talent ID loop using existing RE:PLAY artifacts
    without requiring a camera. Swap ``config.source`` / camera later for true live.
    """
    config = config or TalentIDConfig()
    session = LiveTalentIDSession(config=config)

    gs_path = Path(config.gamestate_path)
    tactical_index = _index_tactical_by_frame(Path(config.tactical_frames_path))

    # Optional decision / mistake enrichment (batch)
    _enrich_from_decisions(session, config)

    frames_processed = 0
    snapshots_emitted = 0
    last_snapshot: Optional[LiveSessionSnapshot] = None
    last_frame_id = 0
    last_timestamp_ms = 0

    for row in _iter_jsonl(gs_path):
        frame_id = int(row.get("frame_id", frames_processed))
        timestamp_ms = int(row.get("timestamp_ms", 0))
        last_frame_id = frame_id
        last_timestamp_ms = timestamp_ms
        entities = list(row.get("entities") or [])
        ball = row.get("ball")
        if isinstance(ball, dict):
            ball_state = ball
        else:
            ball_state = None

        snap = session.process_frame(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            entities=entities,
            ball=ball_state,
            tactical_by_track=tactical_index.get(frame_id),
            frame_image=None,
        )
        frames_processed += 1
        if snap is not None:
            snapshots_emitted += 1
            last_snapshot = snap

        if config.max_frames is not None and frames_processed >= config.max_frames:
            break

    # Always emit a final snapshot
    if last_snapshot is None or (
        last_snapshot.frame_id != last_frame_id if frames_processed else False
    ):
        if frames_processed:
            last_snapshot = session.emit_snapshot(
                frame_id=last_frame_id,
                timestamp_ms=last_timestamp_ms,
            )
            snapshots_emitted += 1

    summary = {
        "status": "PASS",
        "session_id": config.session_id,
        "frames_processed": frames_processed,
        "snapshots_emitted": snapshots_emitted,
        "active_players": last_snapshot.active_player_count if last_snapshot else 0,
        "output_dir": str(Path(config.output_dir).resolve()),
        "latest_cards": str((Path(config.output_dir) / "latest_cards.json").resolve()),
        "scorer_backend": config.scorer_backend,
        "pose_backend": config.pose_backend,
        "top_players": [
            {
                "player_id": p.player_id,
                "position": p.position.value,
                "overall": p.overall_score,
                "strengths": p.strengths[:3],
                "weak_spots": p.weak_spots[:3],
            }
            for p in (last_snapshot.players[:5] if last_snapshot else [])
        ],
    }
    summary_path = Path(config.output_dir) / "talent_id_run.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Talent ID dry-run complete: %d frames, %d players → %s",
        frames_processed,
        summary["active_players"],
        summary_path,
    )
    return summary


def _enrich_from_decisions(session: LiveTalentIDSession, config: TalentIDConfig) -> None:
    """Best-effort enrichment from Stage 10/11 artifacts when present."""
    dec_path = Path(config.decision_opportunities_path)
    if dec_path.exists():
        for row in _iter_jsonl(dec_path):
            track_id = row.get("actor_track_id")
            pid = row.get("persistent_player_id")
            value = None
            options = row.get("options") or row.get("candidate_options") or []
            if isinstance(options, list) and options:
                # Prefer actual option value when present
                for opt in options:
                    if isinstance(opt, dict) and opt.get("is_actual"):
                        value = opt.get("option_value_score") or opt.get("value")
                        break
                if value is None and isinstance(options[0], dict):
                    value = options[0].get("option_value_score") or options[0].get("value")
            session.aggregator.ingest_decision_event(
                player_id=str(pid) if pid else None,
                track_id=int(track_id) if track_id is not None else None,
                option_value=float(value) if value is not None else None,
                is_mistake=False,
            )

    mist_path = Path(config.mistakes_path)
    if mist_path.exists():
        for row in _iter_jsonl(mist_path):
            if str(row.get("classification", "")).upper() != "MISTAKE":
                continue
            track_id = row.get("actor_track_id")
            pid = row.get("persistent_player_id")
            session.aggregator.ingest_decision_event(
                player_id=str(pid) if pid else None,
                track_id=int(track_id) if track_id is not None else None,
                option_value=None,
                is_mistake=True,
            )

    pos_path = Path(config.positioning_mistakes_path)
    if pos_path.exists():
        for row in _iter_jsonl(pos_path):
            track_id = row.get("track_id")
            session.aggregator.ingest_positioning_episode(
                player_id=None,
                track_id=int(track_id) if track_id is not None else None,
            )


def run_talent_id_pipeline(config: Optional[TalentIDConfig] = None) -> Dict[str, Any]:
    """Public entrypoint used by CLI."""
    config = config or TalentIDConfig()
    # True camera live path reserved; artifact dry-run is the supported path today.
    if config.camera_index is not None or (config.source and config.source.startswith("cam:")):
        raise NotImplementedError(
            "Direct camera capture loop not wired yet. "
            "Run artifact dry-run first, then connect OpenCV capture → detect/track → LiveTalentIDSession."
        )
    return run_live_from_gamestate_artifacts(config)


def run_talent_id_video(
    video_path: str | Path,
    output_dir: str | Path,
    output_video: str | Path,
    max_frames: Optional[int] = None,
    sample_rate: int = 5,
    weights_path: Optional[str | Path] = None,
    device: str = "cuda",
    config: Optional[TalentIDConfig] = None,
) -> Dict[str, Any]:
    """Run detector, tracking, Talent ID aggregation, and annotated video output."""
    source = Path(video_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(output_video).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        raise FileNotFoundError(f"Video file does not exist: {source}")
    if sample_rate < 1:
        raise ValueError("sample_rate must be at least 1")

    config = config or TalentIDConfig(output_dir=str(out_dir))
    config.output_dir = str(out_dir)
    detector = FootballYOLODetector(
        weights_path=weights_path,
        device=device,
    )
    available, reason, _ = detector.check_availability()
    if not available:
        raise RuntimeError(
            "Video Talent ID requires the external YOLO detector. "
            f"{reason} Install the detector environment/model or pass --weights."
        )

    detections_path = out_dir / "video_detections.jsonl"
    detection_meta_path = out_dir / "video_detection_run.json"
    with VideoReader(source) as reader:
        frame_limit = max_frames
        detector.detect_video(
            video_path=source,
            output_jsonl_path=detections_path,
            run_meta_path=detection_meta_path,
            end_frame=frame_limit,
            step=sample_rate,
        )
        detections_by_frame = parse_detections_jsonl(detections_path)
        tracker = ByteTrackBaseline()
        session = LiveTalentIDSession(config=config)

        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {source}")
        writer = cv2.VideoWriter(
            str(output_path),
            getattr(cv2, "VideoWriter_fourcc")(*"mp4v"),
            reader.fps or 25.0,
            (reader.width, reader.height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Could not create annotated video: {output_path}")

        latest_scores: Dict[int, float] = {}
        processed = 0
        snapshots = 0
        try:
            while True:
                ok, frame_bgr = capture.read()
                if not ok:
                    break
                frame_id = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                if frame_limit is not None and frame_id >= frame_limit:
                    break

                if frame_id in detections_by_frame:
                    detections = detections_by_frame[frame_id]
                    observations = tracker.update(
                        detections=[
                            detection
                            for detection in detections
                            if detection.class_name != "ball"
                        ],
                        frame=None,
                        frame_id=frame_id,
                        timestamp_ms=int(round(frame_id / max(reader.fps, 1.0) * 1000)),
                    )
                    entities = [
                        _video_entity(observation, reader.width, reader.height)
                        for observation in observations
                        if observation.class_name not in {"referee", "ball"}
                    ]
                    snapshot = session.process_frame(
                        frame_id=frame_id,
                        timestamp_ms=int(round(frame_id / max(reader.fps, 1.0) * 1000)),
                        entities=entities,
                        ball=None,
                        frame_image=None,
                        force_emit=True,
                    )
                    if snapshot is not None:
                        snapshots += 1
                        latest_scores = {
                            card.track_id: card.overall_score
                            for card in snapshot.players
                            if card.track_id is not None
                        }
                    _draw_video_overlay(
                        frame_bgr,
                        observations,
                        latest_scores,
                        frame_id,
                        approximate_pitch=True,
                    )

                writer.write(frame_bgr)
                processed += 1
        finally:
            capture.release()
            writer.release()
            detector.unload_model()

    summary = {
        "status": "PASS",
        "video_path": str(source),
        "output_video": str(output_path),
        "frames_processed": processed,
        "snapshots_emitted": snapshots,
        "detections_jsonl": str(detections_path),
        "approximate_pitch_mapping": True,
    }
    (out_dir / "talent_id_video_run.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def _video_entity(observation: Any, width: int, height: int) -> Dict[str, Any]:
    """Convert a tracked pixel box into the live aggregator entity shape."""
    bbox = observation.bbox
    x1, x2, y2 = bbox.x1, bbox.x2, bbox.y2
    foot_x = (x1 + x2) / 2.0
    foot_y = y2
    return {
        "track_id": observation.track_id,
        "class_name": observation.class_name,
        "pitch_x": (foot_x / max(width, 1) - 0.5) * 105.0,
        "pitch_y": (foot_y / max(height, 1) - 0.5) * 68.0,
        "confidence": observation.confidence,
        "analysis_eligible": True,
    }


def _draw_video_overlay(
    frame_bgr: Any,
    observations: List[Any],
    scores: Dict[int, float],
    frame_id: int,
    approximate_pitch: bool,
) -> None:
    """Draw track IDs and current Talent ID scores on one video frame."""
    for observation in observations:
        bbox = observation.bbox
        x1, y1, x2, y2 = map(
            int,
            (round(bbox.x1), round(bbox.y1), round(bbox.x2), round(bbox.y2)),
        )
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 230, 255), 2)
        score = scores.get(observation.track_id)
        label = f"T{observation.track_id}"
        if score is not None:
            label += f"  Talent {score:.1f}"
        cv2.putText(
            frame_bgr,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
    banner = f"Talent ID | frame {frame_id}"
    if approximate_pitch:
        banner += " | approximate pitch mapping"
    cv2.rectangle(frame_bgr, (0, 0), (frame_bgr.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(
        frame_bgr,
        banner,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
