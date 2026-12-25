"""High-level tracking sequence runner, metrics computation, and artifact persistence."""

from __future__ import annotations
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from replay.core.exceptions import ReplayError
from replay.data.video_reader import VideoReader
from replay.detection.yolo_detector import parse_detections_jsonl
from replay.schemas.perception import DetectionItem, TrackObservation, Tracklet
from replay.tracking.ball_tracker import BallTracker
from replay.tracking.base import BaseTracker
from replay.tracking.bytetrack import ByteTrackBaseline
from replay.tracking.reid_extractor import ReIDFeatureExtractor, get_file_sha256
from replay.tracking.reid_tracker import StrongSORTReIDBaseline

logger = logging.getLogger(__name__)


class TrackingSequenceRunner:
    """Orchestrates multi-object and ball tracking across a video sequence."""

    def __init__(
        self,
        human_tracker: Optional[BaseTracker] = None,
        ball_tracker: Optional[BallTracker] = None,
        reid_extractor: Optional[ReIDFeatureExtractor] = None,
    ):
        self.human_tracker = human_tracker or ByteTrackBaseline()
        self.ball_tracker = ball_tracker or BallTracker()
        self.reid_extractor = reid_extractor or ReIDFeatureExtractor()

    def run_tracking(
        self,
        video_reader: VideoReader,
        detections_jsonl_path: Path | str,
        output_dir: Path | str,
        match_id: str = "sample_match",
        cache_dir: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Execute tracking sequence on precomputed detections and output canonical artifacts."""
        det_path = Path(detections_jsonl_path).resolve()
        if not det_path.exists():
            raise FileNotFoundError(f"Detections JSONL not found: {det_path}")

        out_base = Path(output_dir).resolve()
        track_dir = out_base / match_id / "tracking"
        track_dir.mkdir(parents=True, exist_ok=True)

        tracks_jsonl_path = track_dir / "tracks.jsonl"
        tracklets_json_path = track_dir / "tracklets.json"
        run_meta_path = track_dir / "tracking_run.json"

        # 1. Parse Stage 3 canonical detections
        detections_by_frame = parse_detections_jsonl(det_path)
        total_frames = video_reader.frame_count or len(detections_by_frame)
        fps = video_reader.fps or 25.0

        # 2. Extract / load appearance embeddings if using ReID tracker
        t_reid_start = time.time()
        reid_time_s = 0.0
        if hasattr(self.human_tracker, "set_embeddings"):
            cache_base = Path(cache_dir).resolve() if cache_dir else track_dir
            is_osnet = (
                getattr(self.human_tracker, "backend_name", "") == "identity_aware_tracker"
                or getattr(self.reid_extractor, "model_family", "") == "osnet"
            )
            emb_cache_name = "osnet_msmt17_embeddings_cache.npz" if is_osnet else "reid_embeddings_cache.npz"
            emb_cache_path = cache_base / emb_cache_name
            embeddings_dict = self.reid_extractor.extract_or_load_embeddings(
                video_path=video_reader.path,
                detections_jsonl_path=det_path,
                cache_path=emb_cache_path,
            )
            kit_dict = getattr(self.reid_extractor, "_cached_kit_descriptors", {})
            if getattr(self.human_tracker, "backend_name", "") == "identity_aware_tracker":
                self.human_tracker.set_embeddings(embeddings_dict, kit_descriptors_dict=kit_dict)
            else:
                self.human_tracker.set_embeddings(embeddings_dict)
            reid_time_s = time.time() - t_reid_start

        # 3. Execute sequential tracking
        t_track_start = time.time()
        self.human_tracker.reset()
        self.ball_tracker.reset()

        tracks_by_frame: Dict[int, List[TrackObservation]] = {}
        # Tracklet accumulators: track_id -> dict of properties
        tracklet_records: Dict[int, Dict[str, Any]] = {}

        frame_iter = None
        if video_reader is not None:
            try:
                frame_iter = iter(video_reader.iter_frames(start_frame=0, end_frame=total_frames))
            except Exception:
                frame_iter = None

        for f_id in range(total_frames):
            ts_ms = int(round((f_id / max(1.0, fps)) * 1000.0))
            frame_dets = detections_by_frame.get(f_id, [])

            curr_frame_img = None
            if frame_iter is not None:
                try:
                    vf = next(frame_iter)
                    curr_frame_img = vf.image
                except (StopIteration, Exception):
                    curr_frame_img = None

            # Split human and ball detections
            human_dets = [d for d in frame_dets if d.class_name != "ball"]
            ball_dets = [d for d in frame_dets if d.class_name == "ball"]

            # Update human tracker
            human_obs = self.human_tracker.update(
                detections=human_dets,
                frame=curr_frame_img,
                frame_id=f_id,
                timestamp_ms=ts_ms,
            )

            # Update ball tracker
            ball_obs = self.ball_tracker.update(
                ball_detections=ball_dets,
                frame_id=f_id,
                timestamp_ms=ts_ms,
            )

            frame_tracks: List[TrackObservation] = list(human_obs)
            if ball_obs is not None:
                # Ensure ball track ID is offset or distinct from human track IDs
                frame_tracks.append(ball_obs)

            # Sort by track_id
            frame_tracks.sort(key=lambda t: t.track_id)
            tracks_by_frame[f_id] = frame_tracks

            # Accumulate tracklet lifespans
            for obs in frame_tracks:
                tid = obs.track_id
                if tid not in tracklet_records:
                    tracklet_records[tid] = {
                        "track_id": tid,
                        "class_name": obs.class_name,
                        "start_frame": f_id,
                        "end_frame": f_id,
                        "start_timestamp_ms": ts_ms,
                        "end_timestamp_ms": ts_ms,
                        "observation_count": 0,
                        "detected_observation_count": 0,
                        "predicted_observation_count": 0,
                        "last_seen_frame": f_id,
                        "max_gap_frames": 0,
                        "confidences": [],
                        "status": "active",
                    }

                rec = tracklet_records[tid]
                rec["end_frame"] = f_id
                rec["end_timestamp_ms"] = ts_ms
                rec["observation_count"] += 1
                if obs.is_predicted:
                    rec["predicted_observation_count"] += 1
                else:
                    rec["detected_observation_count"] += 1
                    rec["confidences"].append(obs.confidence)

                gap = f_id - rec["last_seen_frame"] - 1
                if gap > rec["max_gap_frames"]:
                    rec["max_gap_frames"] = gap
                rec["last_seen_frame"] = f_id

        track_time_s = time.time() - t_track_start
        total_time_s = reid_time_s + track_time_s

        # 4. Finalize Tracklet instances
        canonical_tracklets: List[Tracklet] = []
        for tid, r in sorted(tracklet_records.items()):
            mean_conf = (
                float(np.mean(r["confidences"])) if r["confidences"] else 0.5
            )
            t_obj = Tracklet(
                track_id=tid,
                class_name=r["class_name"],
                start_frame=r["start_frame"],
                end_frame=r["end_frame"],
                start_timestamp_ms=r["start_timestamp_ms"],
                end_timestamp_ms=r["end_timestamp_ms"],
                observation_count=r["observation_count"],
                detected_observation_count=r["detected_observation_count"],
                predicted_observation_count=r["predicted_observation_count"],
                max_gap_frames=r["max_gap_frames"],
                mean_confidence=round(mean_conf, 4),
                status="finished" if r["end_frame"] < total_frames - 1 else "active",
            )
            canonical_tracklets.append(t_obj)

        # 5. Persist canonical artifacts
        # 5.1 tracks.jsonl
        with open(tracks_jsonl_path, "w", encoding="utf-8") as f:
            for f_id in range(total_frames):
                ts_ms = int(round((f_id / max(1.0, fps)) * 1000.0))
                frame_tracks = tracks_by_frame.get(f_id, [])
                record = {
                    "frame_id": f_id,
                    "timestamp_ms": ts_ms,
                    "image_width": video_reader.width or 1920,
                    "image_height": video_reader.height or 1080,
                    "tracks": [t.model_dump() for t in frame_tracks],
                }
                f.write(json.dumps(record) + "\n")

        # 5.2 tracklets.json
        with open(tracklets_json_path, "w", encoding="utf-8") as f:
            json.dump([t.model_dump() for t in canonical_tracklets], f, indent=2)

        # 6. Compute descriptive metrics (without ground truth)
        metrics = self.compute_descriptive_metrics(
            canonical_tracklets=canonical_tracklets,
            tracks_by_frame=tracks_by_frame,
            total_frames=total_frames,
            fps=fps,
            reid_time_s=reid_time_s,
            track_time_s=track_time_s,
        )

        # 5.3 tracking_run.json
        run_meta = {
            "tracker_backend": self.human_tracker.backend_name,
            "reid_backend": (
                "OSNet MSMT17 (512-dim, specialized person ReID, MIT License) + Kit HSV Descriptor (32-dim)"
                if getattr(self.human_tracker, "backend_name", "") == "identity_aware_tracker"
                else (
                    "MobileNet-V3 Small general visual feature extractor (576-dim L2, ImageNet pretrained; not specialized football ReID)"
                    if isinstance(self.human_tracker, StrongSORTReIDBaseline)
                    else "None (Pure IoU Motion)"
                )
            ),
            "ball_tracker": self.ball_tracker.backend_name,
            "source_detections_path": str(det_path),
            "source_detections_sha256": get_file_sha256(det_path),
            "total_frames": total_frames,
            "runtime": {
                "reid_extraction_seconds": round(reid_time_s, 2),
                "tracking_association_seconds": round(track_time_s, 2),
                "total_stage4_seconds": round(total_time_s, 2),
                "fps": round(total_frames / max(0.001, total_time_s), 2),
                "ms_per_frame": round((total_time_s / max(1, total_frames)) * 1000.0, 2),
            },
            "descriptive_metrics": metrics,
        }
        with open(run_meta_path, "w", encoding="utf-8") as f:
            json.dump(run_meta, f, indent=2)

        return {
            "tracks_jsonl": tracks_jsonl_path,
            "tracklets_json": tracklets_json_path,
            "tracking_run_json": run_meta_path,
            "tracks_by_frame": tracks_by_frame,
            "tracklets": canonical_tracklets,
            "descriptive_metrics": metrics,
            "run_metadata": run_meta,
        }

    @staticmethod
    def compute_descriptive_metrics(
        canonical_tracklets: List[Tracklet],
        tracks_by_frame: Dict[int, List[TrackObservation]],
        total_frames: int,
        fps: float,
        reid_time_s: float,
        track_time_s: float,
    ) -> Dict[str, Any]:
        """Compute non-ground-truth descriptive sanity metrics for track continuity and stability."""
        player_tracklets = [t for t in canonical_tracklets if t.class_name == "player"]
        referee_tracklets = [t for t in canonical_tracklets if t.class_name == "referee"]
        gk_tracklets = [t for t in canonical_tracklets if t.class_name == "goalkeeper"]
        ball_tracklets = [t for t in canonical_tracklets if t.class_name == "ball"]

        player_lens = [t.observation_count for t in player_tracklets] or [0]
        med_player_len = float(np.median(player_lens))
        p10_len = float(np.percentile(player_lens, 10))
        p90_len = float(np.percentile(player_lens, 90))

        # Heuristic track fragmentation proxy:
        # Number of short tracks (< 15 frames) of the same class starting shortly after an existing track ended
        short_tracks = [t for t in canonical_tracklets if t.observation_count < 15 and t.class_name != "ball"]
        fragmentation_proxy = len(short_tracks)

        # Recovered occlusion gaps (tracks that survived a gap > 0)
        reappeared_tracks = [t for t in canonical_tracklets if t.max_gap_frames > 0 and t.class_name != "ball"]
        reappearance_count = len(reappeared_tracks)
        avg_gap = (
            float(np.mean([t.max_gap_frames for t in reappeared_tracks]))
            if reappeared_tracks
            else 0.0
        )

        # 1. Human Observation breakdown (detected vs predicted)
        detected_human_obs = 0
        predicted_human_obs = 0
        active_counts = []

        # 2. Detailed Ball Tracking Metrics (Raw Observed vs Predicted vs Tracked)
        raw_ball_observed_frames = 0
        predicted_ball_frames = 0
        tracked_ball_frames = 0

        current_raw_gap = 0
        longest_raw_ball_detection_gap_frames = 0

        current_pred_run = 0
        longest_predicted_only_run_frames = 0

        ball_reacquisition_count = 0
        was_predicted_prior = False

        for f_id in range(total_frames):
            obs_list = tracks_by_frame.get(f_id, [])
            human_obs = [o for o in obs_list if o.class_name != "ball"]
            ball_obs = next((o for o in obs_list if o.class_name == "ball"), None)

            active_counts.append(len(human_obs))
            for h in human_obs:
                if h.is_predicted:
                    predicted_human_obs += 1
                else:
                    detected_human_obs += 1

            if ball_obs is not None:
                tracked_ball_frames += 1
                if not ball_obs.is_predicted:
                    raw_ball_observed_frames += 1
                    if current_raw_gap > longest_raw_ball_detection_gap_frames:
                        longest_raw_ball_detection_gap_frames = current_raw_gap
                    current_raw_gap = 0

                    if was_predicted_prior:
                        ball_reacquisition_count += 1
                        was_predicted_prior = False

                    if current_pred_run > longest_predicted_only_run_frames:
                        longest_predicted_only_run_frames = current_pred_run
                    current_pred_run = 0
                else:
                    predicted_ball_frames += 1
                    current_raw_gap += 1
                    current_pred_run += 1
                    was_predicted_prior = True
            else:
                current_raw_gap += 1
                if current_pred_run > longest_predicted_only_run_frames:
                    longest_predicted_only_run_frames = current_pred_run
                current_pred_run = 0

        if current_raw_gap > longest_raw_ball_detection_gap_frames:
            longest_raw_ball_detection_gap_frames = current_raw_gap
        if current_pred_run > longest_predicted_only_run_frames:
            longest_predicted_only_run_frames = current_pred_run

        total_human_obs = detected_human_obs + predicted_human_obs
        predicted_human_ratio = round(predicted_human_obs / max(1, total_human_obs), 4)

        raw_ball_coverage = round(raw_ball_observed_frames / max(1, total_frames), 4)
        tracked_ball_coverage = round(tracked_ball_frames / max(1, total_frames), 4)
        predicted_ball_ratio = round(predicted_ball_frames / max(1, tracked_ball_frames), 4)

        avg_humans_per_frame = float(np.mean(active_counts)) if active_counts else 0.0

        # 3. Long-track Sanity Analysis
        long_track_sanity: List[Dict[str, Any]] = []
        for t in player_tracklets:
            if t.observation_count >= 100:
                obs_for_t = []
                for f_id in range(t.start_frame, t.end_frame + 1):
                    for o in tracks_by_frame.get(f_id, []):
                        if o.track_id == t.track_id:
                            obs_for_t.append(o)

                # Compute spatial jumps and appearance similarities
                jumps = []
                sims = []
                for i in range(len(obs_for_t) - 1):
                    o1, o2 = obs_for_t[i], obs_for_t[i + 1]
                    if o2.frame_id - o1.frame_id == 1:
                        c1 = o1.bbox.center if hasattr(o1.bbox, "center") else (0, 0)
                        c2 = o2.bbox.center if hasattr(o2.bbox, "center") else (0, 0)
                        jumps.append(float(np.hypot(c2[0] - c1[0], c2[1] - c1[1])))
                    if o2.metadata and o2.metadata.get("appearance_similarity") is not None:
                        sims.append(float(o2.metadata["appearance_similarity"]))

                sanity_entry = {
                    "track_id": t.track_id,
                    "class_name": t.class_name,
                    "start_frame": t.start_frame,
                    "end_frame": t.end_frame,
                    "duration_frames": t.observation_count,
                    "detected_observation_count": t.detected_observation_count,
                    "predicted_observation_count": t.predicted_observation_count,
                    "max_gap_frames": t.max_gap_frames,
                    "mean_appearance_similarity": round(float(np.mean(sims)), 4) if sims else 1.0,
                    "max_spatial_jump_px": round(float(np.max(jumps)), 2) if jumps else 0.0,
                }
                long_track_sanity.append(sanity_entry)

        # 4. Suspected ID switch events: spatial jumps > 80 pixels in 1 frame
        suspected_switch_events: List[Dict[str, Any]] = []
        for t in canonical_tracklets:
            if t.class_name == "ball":
                continue
            obs_for_t = []
            for f_id in range(t.start_frame, t.end_frame + 1):
                for o in tracks_by_frame.get(f_id, []):
                    if o.track_id == t.track_id:
                        obs_for_t.append(o)
            for i in range(len(obs_for_t) - 1):
                o1, o2 = obs_for_t[i], obs_for_t[i + 1]
                if o2.frame_id - o1.frame_id == 1:
                    c1 = o1.bbox.center if hasattr(o1.bbox, "center") else (0, 0)
                    c2 = o2.bbox.center if hasattr(o2.bbox, "center") else (0, 0)
                    dist = float(np.hypot(c2[0] - c1[0], c2[1] - c1[1]))
                    if dist > 80.0:  # Suspicious sudden jump
                        sim = o2.metadata.get("appearance_similarity") if o2.metadata else None
                        f_after = min(total_frames - 1, o2.frame_id + 1)
                        suspected_switch_events.append({
                            "event_id": len(suspected_switch_events) + 1,
                            "track_id": t.track_id,
                            "class_name": t.class_name,
                            "frame_before": o1.frame_id,
                            "frame_event": o2.frame_id,
                            "frame_after": f_after,
                            "displacement_px": round(dist, 2),
                            "appearance_similarity": round(sim, 4) if sim is not None else None,
                            "reason": f"Sudden spatial displacement of {round(dist, 1)}px between consecutive frames",
                        })

        return {
            "total_tracks": len(canonical_tracklets),
            "player_tracks": len(player_tracklets),
            "referee_tracks": len(referee_tracklets),
            "goalkeeper_tracks": len(gk_tracklets),
            "ball_tracks": len(ball_tracklets),
            "median_player_track_length_frames": med_player_len,
            "p10_player_track_length_frames": p10_len,
            "p90_player_track_length_frames": p90_len,
            "median_player_track_duration_seconds": round(med_player_len / max(1.0, fps), 2),
            "track_fragmentation_proxy": fragmentation_proxy,
            "short_tracks_under_15_frames": len(short_tracks),
            "reappearance_recovered_count": reappearance_count,
            "average_occlusion_gap_frames": round(avg_gap, 2),
            "suspected_id_switch_events": len(suspected_switch_events),
            "suspected_id_switch_events_list": suspected_switch_events,
            "average_active_human_tracks_per_frame": round(avg_humans_per_frame, 2),
            # Human observations breakdown
            "detected_human_observations": detected_human_obs,
            "predicted_human_observations": predicted_human_obs,
            "predicted_observation_ratio": predicted_human_ratio,
            # Separated Ball Metrics
            "raw_ball_observed_frames": raw_ball_observed_frames,
            "raw_ball_observation_coverage": raw_ball_coverage,
            "tracked_ball_frames": tracked_ball_frames,
            "tracked_ball_coverage": tracked_ball_coverage,
            "predicted_ball_frames": predicted_ball_frames,
            "predicted_ball_ratio": predicted_ball_ratio,
            "longest_raw_ball_detection_gap_frames": longest_raw_ball_detection_gap_frames,
            "longest_predicted_only_run_frames": longest_predicted_only_run_frames,
            "ball_reacquisition_count": ball_reacquisition_count,
            "ball_number_of_fragments": len(ball_tracklets),
            # Long-track sanity
            "long_track_sanity_summary": long_track_sanity,
            "runtime_fps": round(total_frames / max(0.001, reid_time_s + track_time_s), 2),
            "metric_semantics_notes": (
                "These are descriptive volume and continuity proxy metrics, NOT ground-truth HOTA/MOTA/IDF1. "
                "True tracking accuracy requires manually annotated track ID labels. "
                "Raw ball detection coverage reflects frames with matched Stage 3 detections; "
                "tracked ball coverage includes aerodynamic Kalman predictions."
            ),
        }
