"""Standalone worker script executing football object detection in isolated replay-det environment.

Runs under Python 3.11 with CUDA-enabled PyTorch and Ultralytics YOLO.
Communicates with RE:PLAY core via CLI arguments and JSON/JSONL artifacts.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("detection_worker")


def get_file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def check_availability(weights_path: str, device: str = "cuda") -> Dict[str, Any]:
    """Inspect environment, PyTorch CUDA capability, and weights file integrity."""
    w_path = Path(weights_path).resolve()
    weights_exist = w_path.exists()
    sha256 = get_file_sha256(w_path) if weights_exist else None

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    vram_mb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        if cuda_available
        else 0
    )

    resolved_device = "cuda" if (device == "cuda" and cuda_available) else "cpu"

    model_loaded = False
    class_names = {}
    if weights_exist:
        try:
            model = YOLO(str(w_path))
            class_names = model.names
            model_loaded = True
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")

    return {
        "available": weights_exist and model_loaded,
        "weights_path": str(w_path),
        "weights_exist": weights_exist,
        "weights_sha256": sha256,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_total_mb": round(vram_mb, 2),
        "requested_device": device,
        "resolved_device": resolved_device,
        "model_loaded": model_loaded,
        "classes": class_names,
        "pytorch_version": torch.__version__,
    }


def run_video_detection(
    video_path: str,
    weights_path: str,
    output_jsonl: str,
    run_meta_path: Optional[str] = None,
    device: str = "cuda",
    imgsz: int = 1280,
    conf_person: float = 0.25,
    conf_ball: float = 0.15,
    conf_debug_ball: float = 0.05,
    iou: float = 0.65,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    step: int = 1,
) -> Dict[str, Any]:
    """Execute sequential object detection across frames of a video file."""
    v_path = Path(video_path).resolve()
    if not v_path.exists():
        raise FileNotFoundError(f"Video not found: {v_path}")

    w_path = Path(weights_path).resolve()
    if not w_path.exists():
        raise FileNotFoundError(f"Weights not found: {w_path}")

    out_jsonl = Path(output_jsonl).resolve()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    weights_sha256 = get_file_sha256(w_path)
    video_sha256 = get_file_sha256(v_path)

    cuda_available = torch.cuda.is_available()
    resolved_device = "cuda" if (device == "cuda" and cuda_available) else "cpu"
    logger.info(f"Loading YOLO model {w_path.name} on {resolved_device}...")

    model = YOLO(str(w_path))
    class_names = model.names

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {v_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if resolved_device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    min_conf = min(conf_person, conf_ball, conf_debug_ball)

    current_idx = 0
    processed_count = 0
    total_person_count = 0
    total_ball_count = 0
    frames_with_person = 0
    frames_with_ball = 0
    frames_with_multiple_balls = 0
    debug_balls: List[Dict[str, Any]] = []

    t_start = time.time()
    logger.info(
        f"Starting detection on {v_path.name}: {total_frames} frames @ {fps} FPS, "
        f"resolution={src_w}x{src_h}, device={resolved_device}"
    )

    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if current_idx < start_frame:
                current_idx += 1
                continue
            if end_frame is not None and current_idx >= end_frame:
                break

            if (current_idx - start_frame) % step == 0:
                t_frame_start = time.time()
                ts_ms = int(round((current_idx / max(1.0, fps)) * 1000.0))

                # Ultralytics inference
                # stream=False, batch size 1
                res = model.predict(
                    frame,
                    device=resolved_device,
                    imgsz=imgsz,
                    conf=min_conf,
                    iou=iou,
                    verbose=False,
                )[0]

                frame_detections = []
                det_idx = 0
                frame_person_count = 0
                frame_ball_count = 0

                boxes = res.boxes
                if boxes is not None and len(boxes) > 0:
                    for b in boxes:
                        c_id = int(b.cls.item())
                        c_raw_name = class_names.get(c_id, f"class_{c_id}")
                        c_conf = float(b.conf.item())
                        xyxy = b.xyxy.cpu().numpy()[0]

                        # Original source image bounds clamp
                        x1 = max(0.0, min(float(src_w), float(xyxy[0])))
                        y1 = max(0.0, min(float(src_h), float(xyxy[1])))
                        x2 = max(0.0, min(float(src_w), float(xyxy[2])))
                        y2 = max(0.0, min(float(src_h), float(xyxy[3])))

                        if x2 <= x1 or y2 <= y1:
                            continue

                        # Class mapping
                        if c_raw_name == "ball":
                            if c_conf >= conf_ball:
                                det_idx += 1
                                frame_ball_count += 1
                                frame_detections.append({
                                    "detection_id": f"f{current_idx:05d}_d{det_idx:02d}",
                                    "frame_id": current_idx,
                                    "timestamp_ms": ts_ms,
                                    "class_name": "ball",
                                    "role_hint": "ball",
                                    "bbox": {
                                        "x1": round(x1, 1),
                                        "y1": round(y1, 1),
                                        "x2": round(x2, 1),
                                        "y2": round(y2, 1),
                                        "confidence": round(c_conf, 4),
                                    },
                                    "confidence": round(c_conf, 4),
                                    "backend": "yolo11m_football",
                                    "role": "ball",
                                    "metadata": {
                                        "raw_class": c_raw_name,
                                        "source_resolution": [src_w, src_h],
                                    },
                                })
                            elif c_conf >= conf_debug_ball:
                                debug_balls.append({
                                    "frame_id": current_idx,
                                    "timestamp_ms": ts_ms,
                                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                    "confidence": round(c_conf, 4),
                                })
                        elif c_raw_name in ("player", "goalkeeper", "referee", "person"):
                            if c_conf >= conf_person:
                                det_idx += 1
                                frame_person_count += 1
                                norm_class = "sports_person" if c_raw_name == "person" else c_raw_name
                                frame_detections.append({
                                    "detection_id": f"f{current_idx:05d}_d{det_idx:02d}",
                                    "frame_id": current_idx,
                                    "timestamp_ms": ts_ms,
                                    "class_name": norm_class,
                                    "role_hint": c_raw_name if c_raw_name != "person" else None,
                                    "bbox": {
                                        "x1": round(x1, 1),
                                        "y1": round(y1, 1),
                                        "x2": round(x2, 1),
                                        "y2": round(y2, 1),
                                        "confidence": round(c_conf, 4),
                                    },
                                    "confidence": round(c_conf, 4),
                                    "backend": "yolo11m_football",
                                    "role": c_raw_name if c_raw_name in ("player", "goalkeeper", "referee") else "unknown",
                                    "metadata": {
                                        "raw_class": c_raw_name,
                                        "source_resolution": [src_w, src_h],
                                    },
                                })

                # Write line to JSONL (EVERY frame represented even when detections are empty)
                frame_record = {
                    "frame_id": current_idx,
                    "timestamp_ms": ts_ms,
                    "image_width": src_w,
                    "image_height": src_h,
                    "detections": frame_detections,
                }
                out_f.write(json.dumps(frame_record) + "\n")

                processed_count += 1
                total_person_count += frame_person_count
                total_ball_count += frame_ball_count
                if frame_person_count > 0:
                    frames_with_person += 1
                if frame_ball_count > 0:
                    frames_with_ball += 1
                if frame_ball_count > 1:
                    frames_with_multiple_balls += 1

                if processed_count % 100 == 0 or processed_count == total_frames:
                    elapsed = time.time() - t_start
                    fps_proc = processed_count / max(0.001, elapsed)
                    logger.info(
                        f"Processed {processed_count} frames ({processed_count/max(1, total_frames)*100:.1f}%) "
                        f"- {fps_proc:.1f} FPS - Persons: {total_person_count}, Balls: {total_ball_count}"
                    )

            current_idx += 1

    cap.release()
    total_elapsed = time.time() - t_start
    avg_runtime_ms = (total_elapsed / max(1, processed_count)) * 1000.0

    peak_vram_mb = 0.0
    if resolved_device == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    run_meta = {
        "backend": "FootballYOLODetector",
        "model_architecture": "Ultralytics YOLO11m",
        "weights_file": w_path.name,
        "weights_sha256": weights_sha256,
        "source_video": str(v_path),
        "source_video_sha256": video_sha256,
        "source_resolution": [src_w, src_h],
        "source_fps": fps,
        "source_total_frames": total_frames,
        "processed_frames": processed_count,
        "total_runtime_seconds": round(total_elapsed, 2),
        "average_runtime_per_frame_ms": round(avg_runtime_ms, 2),
        "inference_fps": round(processed_count / max(0.001, total_elapsed), 2),
        "device": resolved_device,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "input_resolution": imgsz,
        "thresholds": {
            "conf_person": conf_person,
            "conf_ball": conf_ball,
            "conf_debug_ball": conf_debug_ball,
            "iou_nms": iou,
        },
        "descriptive_metrics": {
            "total_frames": processed_count,
            "frames_with_person_detection": frames_with_person,
            "frames_with_ball_detection": frames_with_ball,
            "person_detection_frame_coverage": round(frames_with_person / max(1, processed_count), 4),
            "ball_detection_frame_coverage": round(frames_with_ball / max(1, processed_count), 4),
            "total_person_detections": total_person_count,
            "total_ball_detections": total_ball_count,
            "frames_with_multiple_ball_detections": frames_with_multiple_balls,
            "average_persons_per_frame": round(total_person_count / max(1, processed_count), 2),
            "average_balls_per_frame": round(total_ball_count / max(1, processed_count), 2),
        },
        "debug_balls_count": len(debug_balls),
        "debug_balls_sample": debug_balls[:30],
    }

    if run_meta_path:
        rm_path = Path(run_meta_path).resolve()
        rm_path.parent.mkdir(parents=True, exist_ok=True)
        with open(rm_path, "w", encoding="utf-8") as f:
            json.dump(run_meta, f, indent=2)
        logger.info(f"Saved run metadata to {rm_path}")

    return run_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="RE:PLAY Football Detection Worker")
    parser.add_argument("--check-availability", action="store_true", help="Check CUDA and model availability")
    parser.add_argument("--weights-path", type=str, default="models/detection/yolo_football_player_detection.pt")
    parser.add_argument("--video-path", type=str, help="Path to input video")
    parser.add_argument("--output-jsonl", type=str, help="Path for output detections.jsonl")
    parser.add_argument("--run-meta-path", type=str, help="Path for output detection_run.json")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf-person", type=float, default=0.25)
    parser.add_argument("--conf-ball", type=float, default=0.15)
    parser.add_argument("--conf-debug-ball", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.65)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--step", type=int, default=1)

    args = parser.parse_args()

    if args.check_availability:
        status = check_availability(args.weights_path, device=args.device)
        print(json.dumps(status))
        sys.exit(0 if status["available"] else 1)

    if not args.video_path or not args.output_jsonl:
        parser.error("--video-path and --output-jsonl are required for detection")

    result = run_video_detection(
        video_path=args.video_path,
        weights_path=args.weights_path,
        output_jsonl=args.output_jsonl,
        run_meta_path=args.run_meta_path,
        device=args.device,
        imgsz=args.imgsz,
        conf_person=args.conf_person,
        conf_ball=args.conf_ball,
        conf_debug_ball=args.conf_debug_ball,
        iou=args.iou,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        step=args.step,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
