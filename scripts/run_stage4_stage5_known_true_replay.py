"""End-to-End Tracking (Stage 4) and Team Affiliation & Identity (Stage 5) Pipeline for known_true_replay.mp4.

Executes:
1. Stage 3: FootballYOLODetector (CUDA accelerated) on known_true_replay.mp4
2. Stage 4: ReID Extraction + IdentityAwareTracker (OSNet MSMT17, CMC, One-Euro smoothing)
3. Stage 4 Overlay Video & Contact Sheet generation
4. Stage 5: IdentityPipeline (Kit Torso Clustering, Jersey OCR, PlayerIdentityManager)
5. Stage 5 Team Overlay & Identity Overlay Video generation
"""

from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import sys
import time
import cv2
import numpy as np

# Ensure workspace root is in sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from replay.data.video_reader import VideoReader
from replay.detection.yolo_detector import FootballYOLODetector, parse_detections_jsonl
from replay.identity.manager import PlayerIdentityManager
from replay.identity.pipeline import IdentityPipeline
from replay.identity.visualizer import IdentityVisualizer
from replay.schemas.perception import DetectionItem, TrackObservation, Tracklet
from replay.tracking.config import TrackingConfig
from replay.tracking.identity_tracker import IdentityAwareTracker
from replay.tracking.reid_extractor import ReIDFeatureExtractor
from replay.tracking.runner import TrackingSequenceRunner
from replay.tracking.smoothing import BoxSmoothingFilter
from replay.tracking.visualizer import (
    create_tracking_contact_sheet,
    create_tracking_overlay_video,
    draw_track_overlay,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("stage4_5_known_true_replay")


def main() -> None:
    video_path = WORKSPACE_ROOT / "data" / "test" / "known_true_replay.mp4"
    if not video_path.exists():
        logger.error(f"Target video not found: {video_path}")
        sys.exit(1)

    out_det_dir = WORKSPACE_ROOT / "outputs" / "known_true_replay" / "detections"
    out_track_dir = WORKSPACE_ROOT / "outputs" / "known_true_replay" / "tracking"
    out_id_dir = WORKSPACE_ROOT / "outputs" / "known_true_replay" / "identity"
    val_s4_dir = WORKSPACE_ROOT / "outputs" / "validation" / "stage_04_known_true_replay"
    val_s5_dir = WORKSPACE_ROOT / "outputs" / "validation" / "stage_05_known_true_replay"

    for d in [out_det_dir, out_track_dir, out_id_dir, val_s4_dir, val_s5_dir]:
        d.mkdir(parents=True, exist_ok=True)

    det_jsonl_path = out_det_dir / "detections.jsonl"
    tracks_jsonl_path = out_track_dir / "tracks.jsonl"
    tracklets_json_path = out_track_dir / "tracklets.json"

    logger.info("============================================================")
    logger.info("RE:PLAY Stages 4 & 5 Execution on known_true_replay.mp4")
    logger.info("============================================================")

    # -------------------------------------------------------------------------
    # 1. Stage 3 Detection (if not cached)
    # -------------------------------------------------------------------------
    if not det_jsonl_path.exists() or det_jsonl_path.stat().st_size == 0:
        logger.info("[STEP 1/5] Running FootballYOLODetector (CUDA) on video...")
        detector = FootballYOLODetector(device="cuda")
        t0_det = time.time()
        detector.detect_video(
            video_path=video_path,
            output_jsonl_path=det_jsonl_path,
            run_meta_path=out_det_dir / "detection_run.json",
            step=1,
        )
        logger.info(f"Detections complete in {time.time() - t0_det:.2f}s -> {det_jsonl_path}")
    else:
        logger.info(f"[STEP 1/5] Using existing detections at {det_jsonl_path}")

    # -------------------------------------------------------------------------
    # 2. ReID Feature Extraction & Tracking (Stage 4)
    # -------------------------------------------------------------------------
    logger.info("[STEP 2/5] Running ReID Feature Extraction and IdentityAwareTracker...")
    reid_extractor = ReIDFeatureExtractor(device="cuda")
    reid_cache_path = out_track_dir / "osnet_msmt17_embeddings_cache.npz"
    emb_dict = reid_extractor.extract_or_load_embeddings(
        video_path=video_path,
        detections_jsonl_path=det_jsonl_path,
        cache_path=reid_cache_path,
    )
    kit_dict = getattr(reid_extractor, "_cached_kit_descriptors", {})
    logger.info(f"ReID embeddings ready: {len(emb_dict)} vectors.")

    tracker = IdentityAwareTracker(config=TrackingConfig())
    tracker.set_embeddings(emb_dict, kit_descriptors_dict=kit_dict)

    with VideoReader(video_path) as reader:
        total_frames = reader.frame_count
        fps = reader.fps
        dets_by_frame = parse_detections_jsonl(det_jsonl_path)
        logger.info(f"Tracking across {total_frames} frames ({fps} FPS)...")

        t0_tr = time.time()
        tracks_by_frame: dict[int, list[TrackObservation]] = {}
        tracklet_records: dict[int, dict] = {}

        for fid in range(total_frames):
            vf = reader.get_frame_by_index(fid)
            frame_dets = dets_by_frame.get(fid, [])
            human_dets = [d for d in frame_dets if d.class_name != "ball"]
            ball_dets = [d for d in frame_dets if d.class_name == "ball"]

            ts_ms = int(round((fid / max(1.0, fps)) * 1000.0))
            human_obs = tracker.update(human_dets, frame=vf.image, frame_id=fid, timestamp_ms=ts_ms)

            # Assign dummy/simple ball observation if ball detected
            frame_obs = list(human_obs)
            if ball_dets:
                best_ball = max(ball_dets, key=lambda b: b.confidence)
                b_obs = TrackObservation(
                    track_id=1,
                    frame_id=fid,
                    timestamp_ms=ts_ms,
                    class_name="ball",
                    bbox=best_ball.bbox,
                    confidence=best_ball.confidence,
                    is_predicted=False,
                    role_hint="ball",
                )
                frame_obs.append(b_obs)

            tracks_by_frame[fid] = frame_obs

            for obs in frame_obs:
                tid = obs.track_id
                if tid not in tracklet_records:
                    tracklet_records[tid] = {
                        "track_id": tid,
                        "class_name": obs.class_name,
                        "start_frame": fid,
                        "end_frame": fid,
                        "start_timestamp_ms": ts_ms,
                        "end_timestamp_ms": ts_ms,
                        "observation_count": 0,
                        "detected_observation_count": 0,
                        "predicted_observation_count": 0,
                        "last_seen_frame": fid,
                        "max_gap_frames": 0,
                        "confidences": [],
                        "status": "active",
                    }
                rec = tracklet_records[tid]
                rec["observation_count"] += 1
                rec["end_frame"] = fid
                rec["end_timestamp_ms"] = ts_ms
                rec["confidences"].append(obs.confidence)
                if obs.is_predicted:
                    rec["predicted_observation_count"] += 1
                else:
                    rec["detected_observation_count"] += 1

        track_dur = time.time() - t0_tr
        logger.info(f"Tracking complete in {track_dur:.2f}s ({track_dur/max(1, total_frames)*1000:.1f} ms/frame).")

        # Save tracks.jsonl
        with open(tracks_jsonl_path, "w", encoding="utf-8") as f:
            for fid in sorted(tracks_by_frame.keys()):
                ts_ms = int(round((fid / max(1.0, fps)) * 1000.0))
                row = {
                    "frame_id": fid,
                    "timestamp_ms": ts_ms,
                    "image_width": 640,
                    "image_height": 360,
                    "tracks": [t.model_dump() for t in tracks_by_frame[fid]],
                }
                f.write(json.dumps(row) + "\n")

        # Save tracklets.json
        tracklets_list = []
        for tid, r in tracklet_records.items():
            c_arr = r.pop("confidences", [0.8])
            mean_c = round(float(np.mean(c_arr)), 3) if c_arr else 0.8
            r["mean_confidence"] = mean_c
            tracklets_list.append(r)
        with open(tracklets_json_path, "w", encoding="utf-8") as f:
            json.dump(tracklets_list, f, indent=2)

    # -------------------------------------------------------------------------
    # 3. Stage 4 Visual Validation Videos & Contact Sheet
    # -------------------------------------------------------------------------
    logger.info("[STEP 3/5] Rendering Stage 4 Tracking Overlay Video...")
    s4_overlay_path = val_s4_dir / "tracking_overlay.mp4"
    with VideoReader(video_path) as reader:
        create_tracking_overlay_video(
            video_reader=reader,
            tracks_by_frame=tracks_by_frame,
            output_video_path=s4_overlay_path,
            backend_name="IdentityAwareTracker (OSNet+CMC)",
        )
        logger.info(f"Saved tracking overlay video to {s4_overlay_path}")

        contact_sheet_s4 = val_s4_dir / "tracking_contact_sheet.jpg"
        create_tracking_contact_sheet(
            video_reader=reader,
            tracks_by_frame=tracks_by_frame,
            output_path=contact_sheet_s4,
            start_seconds=(5.0, 20.0, 40.0, 60.0, 75.0),
        )
        logger.info(f"Saved tracking contact sheet to {contact_sheet_s4}")

    # -------------------------------------------------------------------------
    # 4. Stage 5: Identity & Team Affiliation Pipeline
    # -------------------------------------------------------------------------
    logger.info("[STEP 4/5] Executing Stage 5 IdentityPipeline...")
    identity_pipeline = IdentityPipeline(
        video_path=str(video_path),
        tracks_path=str(tracks_jsonl_path),
        tracklets_path=str(tracklets_json_path),
        output_dir=str(out_id_dir),
        python_ocr_worker="external/replay-track/Scripts/python.exe",
        worker_script="external/jersey_ocr_worker.py",
        max_crops_per_track=8,
        cache_enabled=True,
    )
    s5_res = identity_pipeline.run()
    logger.info(f"Stage 5 attributes computed: {s5_res.get('status')}")

    # -------------------------------------------------------------------------
    # 5. Stage 5 Visual Validation Videos (team_overlay.mp4 & identity_overlay.mp4)
    # -------------------------------------------------------------------------
    logger.info("[STEP 5/5] Rendering Stage 5 Videos (team_overlay.mp4 and identity_overlay.mp4)...")
    s5_visualizer = IdentityVisualizer(
        video_path=str(video_path),
        tracks_path=str(tracks_jsonl_path),
        attributes_path=s5_res["artifacts"]["track_attributes"],
        evidence_path=s5_res["artifacts"]["jersey_evidence"],
        output_dir=str(val_s5_dir),
    )

    # Remove pre-existing cached videos in val_s5_dir if any so they are freshly generated
    team_overlay_file = val_s5_dir / "team_overlay.mp4"
    if team_overlay_file.exists():
        team_overlay_file.unlink()
    id_overlay_file = val_s5_dir / "identity_overlay.mp4"
    if id_overlay_file.exists():
        id_overlay_file.unlink()

    s5_team_overlay = s5_visualizer.generate_team_overlay()
    logger.info(f"Saved Stage 5 Team Overlay video to {s5_team_overlay}")

    s5_id_overlay = s5_visualizer.generate_identity_overlay()
    logger.info(f"Saved Stage 5 Identity Overlay video to {s5_id_overlay}")

    s5_contact_sheet = s5_visualizer.generate_team_contact_sheet()
    logger.info(f"Saved Stage 5 Team Contact Sheet to {s5_contact_sheet}")

    # Build Stage 4/5 summary manifest
    manifest = {
        "video": str(video_path),
        "total_frames": total_frames,
        "fps": fps,
        "duration_seconds": round(total_frames / fps, 2),
        "total_tracklets": len(tracklets_list),
        "tracking_time_seconds": round(track_dur, 2),
        "stage_04_artifacts": {
            "tracks_jsonl": str(tracks_jsonl_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
            "tracklets_json": str(tracklets_json_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
            "tracking_overlay_video": str(s4_overlay_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
            "tracking_contact_sheet": str(contact_sheet_s4.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
        },
        "stage_05_artifacts": {
            "track_attributes": str(Path(s5_res["artifacts"]["track_attributes"]).relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
            "jersey_evidence": str(Path(s5_res["artifacts"]["jersey_evidence"]).relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
            "team_overlay_video": str(Path(s5_team_overlay).relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
            "identity_overlay_video": str(Path(s5_id_overlay).relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
            "team_contact_sheet": str(Path(s5_contact_sheet).relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
        },
    }
    with open(val_s5_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("All Stage 4 & Stage 5 artifacts successfully generated!")


if __name__ == "__main__":
    main()
