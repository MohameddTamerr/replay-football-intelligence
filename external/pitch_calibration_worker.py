"""Standalone football pitch calibration worker running in isolated replay-calib environment.

Infers 32 pitch landmarks from broadcast frames using fine-tuned YOLOv8 pose model
and computes canonical RE:PLAY pitch-to-image homographies via RANSAC.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


# Standard IFAB pitch geometry in RE:PLAY canonical convention:
# Units: meters. Origin: center spot (0, 0).
# X axis: [-52.5, +52.5] (left goal line to right goal line)
# Y axis: [-34.0, +34.0] (near touchline to far touchline / top of broadcast screen)
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
HL = PITCH_LENGTH / 2.0  # 52.5
HW = PITCH_WIDTH / 2.0   # 34.0

PB_WIDTH = 40.32
PB_LENGTH = 16.5
GB_WIDTH = 18.32
GB_LENGTH = 5.5
CC_RADIUS = 9.15
PENALTY_SPOT_DIST = 11.0

# 32 keypoints matching Roboflow SoccerPitchConfiguration / martinjolif dataset
# Note: In broadcast camera orientation, Y=+HW is top (far touchline) and Y=-HW is bottom (near touchline)
CANONICAL_KEYPOINTS_M: List[Tuple[float, float]] = [
    # 0..5: Left goal line
    (-HL, HW),                       # 0: Top-left pitch corner
    (-HL, PB_WIDTH / 2.0),           # 1: Left goal line, upper penalty box
    (-HL, GB_WIDTH / 2.0),           # 2: Left goal line, upper goal box
    (-HL, -GB_WIDTH / 2.0),          # 3: Left goal line, lower goal box
    (-HL, -PB_WIDTH / 2.0),          # 4: Left goal line, lower penalty box
    (-HL, -HW),                      # 5: Bottom-left pitch corner
    # 6..7: Left 6-yard box inner corners
    (-HL + GB_LENGTH, GB_WIDTH / 2.0),   # 6: Upper inner goal box corner
    (-HL + GB_LENGTH, -GB_WIDTH / 2.0),  # 7: Lower inner goal box corner
    # 8: Left penalty spot
    (-HL + PENALTY_SPOT_DIST, 0.0),      # 8: Left penalty spot
    # 9..12: Left penalty box inner corners & extensions
    (-HL + PB_LENGTH, PB_WIDTH / 2.0),   # 9: Upper inner penalty box corner
    (-HL + PB_LENGTH, GB_WIDTH / 2.0),   # 10: Penalty box line at goal box width
    (-HL + PB_LENGTH, -GB_WIDTH / 2.0),  # 11: Penalty box line at goal box width
    (-HL + PB_LENGTH, -PB_WIDTH / 2.0),  # 12: Lower inner penalty box corner
    # 13..16: Halfway line
    (0.0, HW),                           # 13: Halfway line top touchline
    (0.0, CC_RADIUS),                    # 14: Center circle top intersection
    (0.0, -CC_RADIUS),                   # 15: Center circle bottom intersection
    (0.0, -HW),                          # 16: Halfway line bottom touchline
    # 17..20: Right penalty box inner corners & extensions
    (HL - PB_LENGTH, PB_WIDTH / 2.0),    # 17: Upper inner penalty box corner
    (HL - PB_LENGTH, GB_WIDTH / 2.0),    # 18: Penalty box line at goal box width
    (HL - PB_LENGTH, -GB_WIDTH / 2.0),   # 19: Penalty box line at goal box width
    (HL - PB_LENGTH, -PB_WIDTH / 2.0),   # 20: Lower inner penalty box corner
    # 21: Right penalty spot
    (HL - PENALTY_SPOT_DIST, 0.0),       # 21: Right penalty spot
    # 22..23: Right 6-yard box inner corners
    (HL - GB_LENGTH, GB_WIDTH / 2.0),    # 22: Upper inner goal box corner
    (HL - GB_LENGTH, -GB_WIDTH / 2.0),   # 23: Lower inner goal box corner
    # 24..29: Right goal line
    (HL, HW),                            # 24: Top-right pitch corner
    (HL, PB_WIDTH / 2.0),                # 25: Right goal line, upper penalty box
    (HL, GB_WIDTH / 2.0),                # 26: Right goal line, upper goal box
    (HL, -GB_WIDTH / 2.0),               # 27: Right goal line, lower goal box
    (HL, -PB_WIDTH / 2.0),               # 28: Right goal line, lower penalty box
    (HL, -HW),                           # 29: Bottom-right pitch corner
    # 30..31: Center circle left and right apexes
    (-CC_RADIUS, 0.0),                   # 30: Center circle left apex
    (CC_RADIUS, 0.0),                    # 31: Center circle right apex
]


def calibrate_single_frame(
    model: Any,
    image_bgr: np.ndarray,
    conf_threshold: float = 0.50,
    ransac_threshold_px: float = 10.0,
    min_inliers: int = 4,
) -> Dict[str, Any]:
    """Run YOLO pitch keypoint detection and solve RANSAC homography."""
    h, w = image_bgr.shape[:2]

    # Inference with Ultralytics YOLOv8 pose model
    results = model(image_bgr, verbose=False)
    if not results or len(results) == 0:
        return {
            "success": False,
            "failure_reason": "no_detection_result",
            "correspondence_count": 0,
        }

    res = results[0]
    if res.keypoints is None or res.keypoints.xy is None or len(res.keypoints.xy) == 0:
        return {
            "success": False,
            "failure_reason": "no_keypoints_detected",
            "correspondence_count": 0,
        }

    xy = res.keypoints.xy[0].cpu().numpy()  # shape (32, 2)
    conf = res.keypoints.conf[0].cpu().numpy() if res.keypoints.conf is not None else np.ones(len(xy))

    valid_src = []
    valid_dst = []
    detected_keypoints_info = []

    for i in range(min(len(xy), len(CANONICAL_KEYPOINTS_M))):
        c = float(conf[i])
        pt_img = [float(xy[i, 0]), float(xy[i, 1])]
        pt_pitch = CANONICAL_KEYPOINTS_M[i]

        detected_keypoints_info.append({
            "index": i,
            "image_xy": pt_img,
            "pitch_xy": list(pt_pitch),
            "confidence": round(c, 4),
            "is_confident": bool(c >= conf_threshold),
        })

        if c >= conf_threshold:
            valid_src.append(pt_pitch)
            valid_dst.append(pt_img)

    valid_count = len(valid_src)
    if valid_count < min_inliers:
        return {
            "success": False,
            "failure_reason": f"insufficient_confident_keypoints_{valid_count}",
            "correspondence_count": valid_count,
            "keypoints": detected_keypoints_info,
        }

    src_arr = np.array(valid_src, dtype=np.float32)
    dst_arr = np.array(valid_dst, dtype=np.float32)

    # Solve homography pitch -> image using RANSAC
    H_p2i, inlier_mask = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, ransac_threshold_px)
    if H_p2i is None:
        return {
            "success": False,
            "failure_reason": "ransac_homography_fit_failed",
            "correspondence_count": valid_count,
            "keypoints": detected_keypoints_info,
        }

    inliers = inlier_mask.ravel() == 1 if inlier_mask is not None else np.zeros(valid_count, dtype=bool)
    inlier_count = int(np.sum(inliers))

    if inlier_count < min_inliers:
        return {
            "success": False,
            "failure_reason": f"insufficient_ransac_inliers_{inlier_count}",
            "correspondence_count": valid_count,
            "inlier_count": inlier_count,
            "keypoints": detected_keypoints_info,
        }

    # Optional refinement with inliers only (Levenberg-Marquardt / least-squares)
    inlier_src = src_arr[inliers]
    inlier_dst = dst_arr[inliers]
    H_refined, _ = cv2.findHomography(inlier_src, inlier_dst, 0)
    if H_refined is not None:
        H_p2i = H_refined

    # Normalize homography
    if abs(H_p2i[2, 2]) > 1e-9:
        H_p2i = H_p2i / H_p2i[2, 2]

    det = float(np.linalg.det(H_p2i))
    if abs(det) < 1e-12:
        return {
            "success": False,
            "failure_reason": "singular_homography_matrix",
            "correspondence_count": valid_count,
            "inlier_count": inlier_count,
            "keypoints": detected_keypoints_info,
        }

    H_i2p = np.linalg.inv(H_p2i)
    if abs(H_i2p[2, 2]) > 1e-9:
        H_i2p = H_i2p / H_i2p[2, 2]

    # Compute reprojection residual on inlier landmarks
    homog_inliers = np.hstack([inlier_src, np.ones((len(inlier_src), 1))])
    proj = (H_p2i @ homog_inliers.T).T
    proj_uv = proj[:, :2] / proj[:, 2:3]
    residuals = np.linalg.norm(proj_uv - inlier_dst, axis=1)
    mean_res = float(np.mean(residuals))

    # Overall confidence derived from inlier fraction, mean residual, and keypoint count
    c_inlier = min(1.0, inlier_count / 12.0)
    c_res = max(0.0, 1.0 - mean_res / 15.0)
    confidence = round(float(np.clip(0.6 * c_inlier + 0.4 * c_res, 0.20, 0.98)), 3)

    return {
        "success": True,
        "homography_pitch_to_image": H_p2i.tolist(),
        "homography_image_to_pitch": H_i2p.tolist(),
        "reprojection_error_px": round(mean_res, 2),
        "correspondence_count": valid_count,
        "inlier_count": inlier_count,
        "confidence": confidence,
        "keypoints": detected_keypoints_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone YOLO football pitch calibration worker")
    parser.add_argument("--model_path", type=str, required=True, help="Path to YOLO pitch detection weights")
    parser.add_argument("--video_path", type=str, default=None, help="Path to input video")
    parser.add_argument("--image_path", type=str, default=None, help="Path to single input image")
    parser.add_argument("--sample_fps", type=float, default=2.0, help="Sampling framerate for video")
    parser.add_argument("--frame_indices", type=str, default=None, help="Comma-separated frame indices to process")
    parser.add_argument("--output_json", type=str, required=True, help="Path to save output results JSON")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (cpu or cuda)")
    args = parser.parse_args()

    out_path = Path(args.output_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    try:
        from ultralytics import YOLO
        import torch

        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

        model = YOLO(args.model_path)
        # Warmup
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        _ = model(dummy, verbose=False, device=device)
    except Exception as e:
        err_res = {
            "worker_status": "error",
            "error_message": str(e),
            "results": [],
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(err_res, f, indent=2)
        sys.exit(1)

    results: List[Dict[str, Any]] = []

    if args.image_path:
        bgr = cv2.imread(args.image_path)
        if bgr is not None:
            res = calibrate_single_frame(model, bgr)
            res["frame_id"] = 0
            res["timestamp_ms"] = 0
            results.append(res)
    elif args.video_path:
        cap = cv2.VideoCapture(args.video_path)
        if not cap.isOpened():
            err_res = {"worker_status": "error", "error_message": f"Could not open video {args.video_path}", "results": []}
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(err_res, f, indent=2)
            sys.exit(1)

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if args.frame_indices:
            target_indices = [int(x.strip()) for x in args.frame_indices.split(",") if x.strip()]
        else:
            step = max(1, int(round(src_fps / args.sample_fps)))
            target_indices = list(range(0, total_frames, step))

        target_set = set(target_indices)
        current_frame_id = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if current_frame_id in target_set:
                timestamp_ms = int(round((current_frame_id / src_fps) * 1000.0))
                frame_res = calibrate_single_frame(model, frame)
                frame_res["frame_id"] = current_frame_id
                frame_res["timestamp_ms"] = timestamp_ms
                results.append(frame_res)
            current_frame_id += 1

        cap.release()

    total_time = time.time() - t0
    output_data = {
        "worker_status": "success",
        "backend": "yolo_pitch_keypoint_calibrator",
        "device": device,
        "total_frames_processed": len(results),
        "total_runtime_seconds": round(total_time, 3),
        "results": results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    # Clean release
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


if __name__ == "__main__":
    main()
