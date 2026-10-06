"""High-level detection pipeline runner, metrics computer, and validation artifact generator."""

from __future__ import annotations
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import numpy as np

from replay.core.exceptions import ReplayError
from replay.data.video_reader import VideoReader
from replay.detection.visualizer import (
    create_ball_detection_montage,
    create_ball_low_confidence_montage,
    create_crowded_scene_montage,
    create_detection_contact_sheet,
    create_detection_overlay_video,
)
from replay.detection.yolo_detector import FootballYOLODetector, parse_detections_jsonl
from replay.schemas.common import PixelBoundingBox
from replay.schemas.perception import DetectionItem

logger = logging.getLogger(__name__)


class DetectionRunner:
    """Manages full match entity detection execution, metrics compilation, and artifact rendering."""

    def __init__(
        self,
        detector: Optional[FootballYOLODetector] = None,
        conf_person: float = 0.25,
        conf_ball: float = 0.15,
        conf_debug_ball: float = 0.05,
        iou_threshold: float = 0.65,
        imgsz: int = 1280,
    ):
        self.detector = detector or FootballYOLODetector(
            conf_person=conf_person,
            conf_ball=conf_ball,
            conf_debug_ball=conf_debug_ball,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
        )

    def run_detection(
        self,
        video_reader: VideoReader,
        output_dir: Path | str,
        match_id: str = "sample_match",
        step: int = 1,
        homography_image_to_pitch: Optional[List[List[float]]] = None,
    ) -> Dict[str, Any]:
        """Execute detection over video and write canonical artifacts."""
        out_base = Path(output_dir).resolve()
        match_det_dir = out_base / match_id / "detections"
        match_det_dir.mkdir(parents=True, exist_ok=True)

        jsonl_path = match_det_dir / "detections.jsonl"
        run_meta_path = match_det_dir / "detection_run.json"

        # 1. Execute video detection via worker subprocess
        logger.info(f"Executing video detection on {video_reader.path.name}...")
        raw_meta = self.detector.detect_video(
            video_path=video_reader.path,
            output_jsonl_path=jsonl_path,
            run_meta_path=run_meta_path,
            step=step,
        )

        # 2. Parse canonical detections
        detections_by_frame = parse_detections_jsonl(jsonl_path)

        # 3. Optional pitch-aware hint calculation using homography
        H_i2p = np.array(homography_image_to_pitch, dtype=np.float64) if homography_image_to_pitch else None
        if H_i2p is not None:
            self._annotate_pitch_hints(detections_by_frame, H_i2p)

        # 4. Compute descriptive metrics
        descriptive_metrics = self.compute_descriptive_metrics(
            detections_by_frame,
            total_frames=video_reader.frame_count or len(detections_by_frame),
            total_runtime_s=raw_meta.get("total_runtime_seconds", 0.0),
        )

        return {
            "detections_jsonl": jsonl_path,
            "detection_run_json": run_meta_path,
            "detections_by_frame": detections_by_frame,
            "descriptive_metrics": descriptive_metrics,
            "raw_run_metadata": raw_meta,
        }

    @staticmethod
    def _annotate_pitch_hints(
        detections_by_frame: Dict[int, List[DetectionItem]],
        H_i2p: np.ndarray,
    ) -> None:
        """Annotate detections with inside_pitch_hint without deleting any detection."""
        for f_id, dets in detections_by_frame.items():
            for det in dets:
                if isinstance(det.bbox, PixelBoundingBox):
                    # Foot contact point
                    cx, cy = (det.bbox.x1 + det.bbox.x2) / 2.0, det.bbox.y2
                    p_img = np.array([cx, cy, 1.0], dtype=np.float64)
                    p_pitch = H_i2p @ p_img
                    if abs(p_pitch[2]) > 1e-4:
                        px = p_pitch[0] / p_pitch[2]
                        py = p_pitch[1] / p_pitch[2]
                        # Pitch boundary: length 105m ([-52.5, +52.5]), width 68m ([-34.0, +34.0])
                        inside = (-52.5 <= px <= 52.5) and (-34.0 <= py <= 34.0)
                        det.metadata["inside_pitch_hint"] = bool(inside)
                        det.metadata["estimated_pitch_coords_m"] = [round(float(px), 2), round(float(py), 2)]

    @staticmethod
    def compute_descriptive_metrics(
        detections_by_frame: Dict[int, List[DetectionItem]],
        total_frames: int,
        total_runtime_s: float = 0.0,
    ) -> Dict[str, Any]:
        """Compute non-ground-truth descriptive sanity metrics for detected entities."""
        person_counts = []
        ball_counts = []
        class_counts: Dict[str, int] = {}
        confidences_by_class: Dict[str, List[float]] = {}

        frames_with_person = 0
        frames_with_ball = 0
        frames_with_multiple_balls = 0

        for f_id in range(total_frames):
            dets = detections_by_frame.get(f_id, [])
            p_cnt = 0
            b_cnt = 0
            for d in dets:
                c = d.class_name.lower()
                class_counts[c] = class_counts.get(c, 0) + 1
                confidences_by_class.setdefault(c, []).append(d.confidence)
                if c in ("player", "goalkeeper", "referee", "sports_person"):
                    p_cnt += 1
                elif c == "ball":
                    b_cnt += 1

            person_counts.append(p_cnt)
            ball_counts.append(b_cnt)
            if p_cnt > 0:
                frames_with_person += 1
            if b_cnt > 0:
                frames_with_ball += 1
            if b_cnt > 1:
                frames_with_multiple_balls += 1

        p_arr = np.array(person_counts) if person_counts else np.array([0])
        b_arr = np.array(ball_counts) if ball_counts else np.array([0])

        mean_conf_by_class = {c: round(float(np.mean(vals)), 3) for c, vals in confidences_by_class.items()}
        med_conf_by_class = {c: round(float(np.median(vals)), 3) for c, vals in confidences_by_class.items()}

        avg_ms = (total_runtime_s / max(1, total_frames)) * 1000.0

        return {
            "total_frames": total_frames,
            "frames_with_person_detection": frames_with_person,
            "frames_with_ball_detection": frames_with_ball,
            "person_detection_frame_coverage": round(frames_with_person / max(1, total_frames), 4),
            "ball_detection_frame_coverage": round(frames_with_ball / max(1, total_frames), 4),
            "median_person_count_per_frame": float(np.median(p_arr)),
            "p05_person_count": float(np.percentile(p_arr, 5)),
            "p95_person_count": float(np.percentile(p_arr, 95)),
            "median_ball_count_per_frame": float(np.median(b_arr)),
            "frames_with_multiple_ball_detections": frames_with_multiple_balls,
            "total_detections_by_class": class_counts,
            "mean_confidence_by_class": mean_conf_by_class,
            "median_confidence_by_class": med_conf_by_class,
            "total_runtime_seconds": round(total_runtime_s, 2),
            "average_runtime_per_frame_ms": round(avg_ms, 2),
            "inference_fps": round(total_frames / max(0.001, total_runtime_s), 2),
            "metric_semantics_notes": (
                "These are descriptive volume and sanity metrics across the video sequence, "
                "NOT ground-truth precision/recall/mAP. True accuracy requires human annotation."
            ),
        }

    def generate_validation_artifacts(
        self,
        video_reader: VideoReader,
        detections_by_frame: Dict[int, List[DetectionItem]],
        descriptive_metrics: Dict[str, Any],
        raw_meta: Dict[str, Any],
        output_dir: Path | str,
        fractions: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 0.95),
    ) -> Dict[str, Any]:
        """Generate all visual inspection artifacts required for Stage 3 manual validation."""
        val_dir = Path(output_dir).resolve()
        val_dir.mkdir(parents=True, exist_ok=True)

        artifacts: Dict[str, Any] = {}

        # 1. Contact sheet (0%, 25%, 50%, 75%, 95%)
        cs_path = val_dir / "detection_contact_sheet.jpg"
        create_detection_contact_sheet(video_reader, detections_by_frame, cs_path, fractions=fractions)
        artifacts["detection_contact_sheet.jpg"] = cs_path
        logger.info(f"Saved contact sheet to {cs_path}")

        # 2. Ball detection montage
        ball_path = val_dir / "ball_detection_montage.jpg"
        create_ball_detection_montage(video_reader, detections_by_frame, ball_path, max_samples=12)
        artifacts["ball_detection_montage.jpg"] = ball_path
        logger.info(f"Saved ball detection montage to {ball_path}")

        # 3. Ball low-confidence debug montage
        debug_balls = raw_meta.get("debug_balls_sample", [])
        ball_debug_path = val_dir / "ball_low_confidence_montage.jpg"
        create_ball_low_confidence_montage(video_reader, debug_balls, ball_debug_path)
        artifacts["ball_low_confidence_montage.jpg"] = ball_debug_path
        logger.info(f"Saved ball low confidence montage to {ball_debug_path}")

        # 4. Crowded scene montage
        crowd_path = val_dir / "crowded_scene_montage.jpg"
        create_crowded_scene_montage(video_reader, detections_by_frame, crowd_path, max_samples=6)
        artifacts["crowded_scene_montage.jpg"] = crowd_path
        logger.info(f"Saved crowded scene montage to {crowd_path}")

        # 5. Full continuous 30-second overlay video (750 frames)
        overlay_video_path = val_dir / "detection_overlay.mp4"
        _, video_verification = create_detection_overlay_video(
            video_reader, detections_by_frame, overlay_video_path
        )
        artifacts["detection_overlay.mp4"] = overlay_video_path
        artifacts["video_verification"] = video_verification
        logger.info(f"Saved detection overlay video to {overlay_video_path}: {video_verification}")

        # 6. Manual gold template for user annotation
        gold_template_path = val_dir / "manual_gold_template.json"
        gold_template = {
            "template_description": "Manual validation template for Stage 3 detection spot checks",
            "source_video": str(video_reader.path),
            "sampled_frames": [],
        }
        for frac in fractions:
            t_ms = int(round(frac * video_reader.duration_ms))
            vf = video_reader.get_frame_by_timestamp(t_ms)
            f_id = vf.frame_id
            gold_template["sampled_frames"].append({
                "normalized_fraction": frac,
                "frame_id": f_id,
                "timestamp_ms": vf.timestamp_ms,
                "detected_person_count": sum(1 for d in detections_by_frame.get(f_id, []) if d.class_name != "ball"),
                "detected_ball_count": sum(1 for d in detections_by_frame.get(f_id, []) if d.class_name == "ball"),
                "expected_person_count": None,
                "ball_visible": None,
                "obvious_missed_objects": None,
                "notes": "",
            })
        with open(gold_template_path, "w", encoding="utf-8") as f:
            json.dump(gold_template, f, indent=2)
        artifacts["manual_gold_template.json"] = gold_template_path

        # 7. Detection metrics JSON
        metrics_path = val_dir / "detection_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(descriptive_metrics, f, indent=2)
        artifacts["detection_metrics.json"] = metrics_path

        # 8. Stage 3 validation manifest (USER_VALIDATION_PENDING)
        val_manifest = {
            "stage": "stage_03",
            "stage_name": "Player / Referee / Goalkeeper / Ball Detection",
            "status": "USER_VALIDATION_PENDING",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "user_approved": False,
            "backend": raw_meta.get("backend", "FootballYOLODetector"),
            "model_architecture": raw_meta.get("model_architecture", "Ultralytics YOLO11m"),
            "weights_file": raw_meta.get("weights_file", "yolo_football_player_detection.pt"),
            "weights_sha256": raw_meta.get("weights_sha256"),
            "model_license": "AGPL-3.0",
            "environment": {
                "name": "replay-det",
                "path": "external/replay-det",
                "python": "3.11",
                "device": raw_meta.get("device", "cuda"),
                "gpu_name": raw_meta.get("gpu_name"),
                "peak_vram_mb": raw_meta.get("peak_vram_mb"),
            },
            "video_integrity": video_verification,
            "descriptive_metrics": descriptive_metrics,
            "artifacts": {
                "detection_overlay_video": "outputs/validation/stage_03/detection_overlay.mp4",
                "detection_contact_sheet": "outputs/validation/stage_03/detection_contact_sheet.jpg",
                "ball_detection_montage": "outputs/validation/stage_03/ball_detection_montage.jpg",
                "ball_low_confidence_montage": "outputs/validation/stage_03/ball_low_confidence_montage.jpg",
                "crowded_scene_montage": "outputs/validation/stage_03/crowded_scene_montage.jpg",
                "manual_gold_template": "outputs/validation/stage_03/manual_gold_template.json",
                "detection_metrics": "outputs/validation/stage_03/detection_metrics.json",
            },
        }

        val_manifest_path = val_dir / "validation.json"
        with open(val_manifest_path, "w", encoding="utf-8") as f:
            json.dump(val_manifest, f, indent=2)
        artifacts["validation.json"] = val_manifest_path
        logger.info(f"Saved validation manifest to {val_manifest_path}")

        return artifacts
