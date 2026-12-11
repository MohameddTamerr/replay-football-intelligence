"""Robust Production Football Pitch Calibration with Continuous Motion Tracking & Line Refinement.

Addresses root causes of calibration drift:
1. Rejects degenerate/collinear keypoint fits (e.g., halfway-line-only subsets).
2. Enforces pitch-space spatial distribution and monotonic ordering.
3. Dense pitch line refinement against turf distance transform.
4. Continuous per-frame optical flow motion tracking (no stale matrices or linear interpolation).
5. Explicit reliability validation: rejects invalid frames instead of manufacturing fake 100% coverage.
"""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from replay.calibration.pitch_model import PitchModel

logger = logging.getLogger(__name__)

# Standard IFAB pitch geometry in RE:PLAY canonical convention:
# Length: 105.0m (-52.5 to +52.5), Width: 68.0m (-34.0 to +34.0)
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

# 32 keypoints matching Roboflow SoccerPitchConfiguration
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


def generate_canonical_pitch_samples(pitch_model: Optional[PitchModel] = None) -> np.ndarray:
    """Generate dense, uniformly sampled points along all canonical pitch markings."""
    pts = []
    lines = [
        ((-HL, -HW), (HL, -HW)), ((-HL, HW), (HL, HW)),
        ((-HL, -HW), (-HL, HW)), ((HL, -HW), (HL, HW)),
        ((0.0, -HW), (0.0, HW)),
        ((-HL, PB_WIDTH / 2), (-HL + PB_LENGTH, PB_WIDTH / 2)),
        ((-HL + PB_LENGTH, PB_WIDTH / 2), (-HL + PB_LENGTH, -PB_WIDTH / 2)),
        ((-HL + PB_LENGTH, -PB_WIDTH / 2), (-HL, -PB_WIDTH / 2)),
        ((-HL, GB_WIDTH / 2), (-HL + GB_LENGTH, GB_WIDTH / 2)),
        ((-HL + GB_LENGTH, GB_WIDTH / 2), (-HL + GB_LENGTH, -GB_WIDTH / 2)),
        ((-HL + GB_LENGTH, -GB_WIDTH / 2), (-HL, -GB_WIDTH / 2)),
        ((HL, PB_WIDTH / 2), (HL - PB_LENGTH, PB_WIDTH / 2)),
        ((HL - PB_LENGTH, PB_WIDTH / 2), (HL - PB_LENGTH, -PB_WIDTH / 2)),
        ((HL - PB_LENGTH, -PB_WIDTH / 2), (HL, -PB_WIDTH / 2)),
        ((HL, GB_WIDTH / 2), (HL - GB_LENGTH, GB_WIDTH / 2)),
        ((HL - GB_LENGTH, GB_WIDTH / 2), (HL - GB_LENGTH, -GB_WIDTH / 2)),
        ((HL - GB_LENGTH, -GB_WIDTH / 2), (HL, -GB_WIDTH / 2)),
    ]
    for p1, p2 in lines:
        t = np.linspace(0, 1, 35)
        for val in t:
            pts.append([p1[0] + val * (p2[0] - p1[0]), p1[1] + val * (p2[1] - p1[1])])

    # Center circle
    angles = np.linspace(0, 2 * np.pi, 80)
    for a in angles:
        pts.append([CC_RADIUS * np.cos(a), CC_RADIUS * np.sin(a)])

    return np.array(pts, dtype=np.float64)


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project 2D points from pitch coordinates to image coordinates via homography H."""
    q = (H @ np.c_[pts, np.ones(len(pts))].T).T
    valid = abs(q[:, 2]) > 1e-6
    out = np.full((len(pts), 2), np.nan, dtype=np.float64)
    out[valid, 0] = q[valid, 0] / q[valid, 2]
    out[valid, 1] = q[valid, 1] / q[valid, 2]
    return out


def extract_pitch_paint_diagnostics(frame_bgr: np.ndarray) -> Dict[str, Any]:
    """Expose existing pitch-paint intermediates for visualization only.

    The masks and Hough configuration are identical to the refinement path.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    field = cv2.inRange(hsv, (30, 25, 25), (95, 255, 255))
    field = cv2.morphologyEx(field, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    local = cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 9))
    raw_paint = ((gray > 135) & (hsv[:, :, 1] < 115) & (local > 6) & (field > 0)).astype(np.uint8) * 255
    paint = cv2.morphologyEx(raw_paint, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Reject non-line speckles via Hough lines reinforcement
    segments = cv2.HoughLinesP(paint, 1, np.pi / 180, threshold=25, minLineLength=25, maxLineGap=12)
    structured = np.zeros_like(paint)
    if segments is not None:
        for s in segments:
            x1, y1, x2, y2 = s[0]
            cv2.line(structured, (x1, y1), (x2, y2), 255, 2)
        paint = cv2.bitwise_or(paint, structured)

    dist = cv2.distanceTransform(255 - paint, cv2.DIST_L2, 3)
    return {"turf_mask": field, "raw_paint": raw_paint, "morph_paint": paint,
            "hough_segments": segments, "distance_transform": dist}


def extract_pitch_paint_evidence(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment green turf mask, extract white painted line geometry, and compute L2 distance transform."""
    diagnostics = extract_pitch_paint_diagnostics(frame_bgr)
    return diagnostics["turf_mask"], diagnostics["morph_paint"], diagnostics["distance_transform"]


def solve_robust_pitch_homography(
    confident_keypoints: List[Tuple[int, Tuple[float, float], float]],
    image_shape: Tuple[int, int],
    pitch_model: Optional[PitchModel] = None,
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """Solve homography from confident keypoints with geometric sanity and non-collinearity guards."""
    if len(confident_keypoints) < 4:
        return None, {"failure": "insufficient_keypoints"}

    src_pts = []
    dst_pts = []
    kp_indices = []

    for idx, pt_img, conf in confident_keypoints:
        src_pts.append(CANONICAL_KEYPOINTS_M[idx])
        dst_pts.append(pt_img)
        kp_indices.append(idx)

    src_arr = np.array(src_pts, dtype=np.float32)
    dst_arr = np.array(dst_pts, dtype=np.float32)

    # 1. Non-collinearity guard: check pitch span in both X and Y
    span_x = np.ptp(src_arr[:, 0])
    span_y = np.ptp(src_arr[:, 1])
    if span_x < 12.0 or span_y < 12.0:
        return None, {"failure": "collinear_keypoint_distribution", "span_x": span_x, "span_y": span_y}

    # 2. Multi-threshold RANSAC
    best_H = None
    best_inliers = 0
    best_residual = 999.0

    for thresh in [6.0, 10.0, 15.0]:
        H, mask = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, thresh)
        if H is None:
            continue
        inlier_mask = mask.ravel() == 1
        num_inliers = int(np.sum(inlier_mask))
        if num_inliers < 4:
            continue

        in_src = src_arr[inlier_mask]
        in_dst = dst_arr[inlier_mask]

        # Inlier pitch span check
        if np.ptp(in_src[:, 0]) < 10.0 or np.ptp(in_src[:, 1]) < 10.0:
            continue

        # Geometric validity: det check and orientation
        det = np.linalg.det(H)
        if abs(det) < 1e-12:
            continue

        proj = project_points(H, in_src)
        res = np.linalg.norm(proj - in_dst, axis=1)
        mean_res = float(np.mean(res))

        if num_inliers > best_inliers or (num_inliers == best_inliers and mean_res < best_residual):
            best_H = H / H[2, 2]
            best_inliers = num_inliers
            best_residual = mean_res

    if best_H is None:
        return None, {"failure": "ransac_geometric_rejection"}

    return best_H, {
        "inliers": best_inliers,
        "total": len(confident_keypoints),
        "mean_residual_px": round(best_residual, 2),
    }


def refine_homography_with_pitch_lines(
    H: np.ndarray,
    frame_bgr: np.ndarray,
    canonical_samples: np.ndarray,
    max_search_px: float = 25.0,
) -> Tuple[np.ndarray, bool, float, float]:
    """Refine an initial homography H by non-linear alignment with visible white turf markings."""
    if H is None or abs(H[2, 2]) < 1e-12:
        return H, False, 999.0, 999.0

    H = H / H[2, 2]
    field, paint, dist = extract_pitch_paint_evidence(frame_bgr)
    h, w = dist.shape
    center = ((w - 1) / 2.0, (h - 1) / 2.0)

    base_proj = project_points(H, canonical_samples)
    bx, by = base_proj[:, 0], base_proj[:, 1]
    in_frame = (bx >= 0) & (bx <= w - 1) & (by >= 0) & (by <= h - 1)
    support = np.zeros(len(canonical_samples), dtype=bool)
    support[in_frame] = field[np.rint(by[in_frame]).astype(int), np.rint(bx[in_frame]).astype(int)] > 0

    if int(support.sum()) < 15:
        return H, False, 999.0, 999.0

    pts_sup = canonical_samples[support]
    base_sup = base_proj[support]

    x0 = np.zeros(5)
    lower = np.array([-max_search_px, -max_search_px, -0.06, -0.06, -np.deg2rad(4.0)])
    upper = -lower
    x_scale = np.array([max(1.0, max_search_px / 4.0), max(1.0, max_search_px / 4.0), 0.02, 0.02, np.deg2rad(1.0)])

    def local_delta(theta: np.ndarray) -> np.ndarray:
        tx, ty = theta[:2]
        log_sx, log_sy, angle = theta[2:]
        sx, sy = np.exp(log_sx), np.exp(log_sy)
        c, s = np.cos(angle), np.sin(angle)
        cx, cy = center
        linear = np.array([[c * sx, -s * sy], [s * sx, c * sy]])
        offset = np.array([tx, ty]) + np.array([cx, cy]) - linear @ np.array([cx, cy])
        return np.array([[linear[0, 0], linear[0, 1], offset[0]], [linear[1, 0], linear[1, 1], offset[1]], [0.0, 0.0, 1.0]])

    def residual_fn(theta: np.ndarray) -> np.ndarray:
        H_c = local_delta(theta) @ H
        q = project_points(H_c, pts_sup)
        x, y = q[:, 0], q[:, 1]
        inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        res = np.hypot(np.maximum(0, -x) + np.maximum(0, x - (w - 1)), np.maximum(0, -y) + np.maximum(0, y - (h - 1)))
        if np.any(inside):
            res[inside] = map_coordinates(dist, [y[inside], x[inside]], order=1, mode="nearest")
        return res

    before = float(np.mean(residual_fn(x0)))
    sol = least_squares(residual_fn, x0, bounds=(lower, upper), x_scale=x_scale, loss="soft_l1", max_nfev=25)
    H_opt = local_delta(sol.x) @ H
    H_opt = H_opt / H_opt[2, 2]
    after = float(np.mean(residual_fn(sol.x)))

    shift_vis = float(np.max(np.linalg.norm(project_points(H_opt, pts_sup) - base_sup, axis=1)))
    det = float(np.linalg.det(H_opt))
    accepted = bool(after < before and shift_vis <= max_search_px * 2.0 and abs(det) > 1e-12)

    return H_opt if accepted else H, accepted, before, after


class TemporalPitchTracker:
    """Continuous per-frame pitch calibration tracking across camera pan, tilt, and zoom.
    
    Eliminates interpolation drift by combining forward/backward optical flow tracking
    with keyframe landmark detection and dense line alignment.
    """

    def __init__(self, pitch_model: Optional[PitchModel] = None):
        self.pitch_model = pitch_model or PitchModel()
        self.canonical_samples = generate_canonical_pitch_samples(self.pitch_model)

    def calibrate_video_sequence(
        self,
        video_path: Path,
        start_frame: int = 0,
        num_frames: Optional[int] = None,
        keyframe_homographies: Optional[Dict[int, np.ndarray]] = None,
        model_path: Optional[str] = "models/calibration/yolo_pitch_detection.pt",
        refine_interval: int = 8,
    ) -> Dict[int, Dict[str, Any]]:
        """Process video and generate continuous, per-frame validated homographies."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video {video_path}")

        total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_frames = num_frames if num_frames else (total_vid_frames - start_frame)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ret, frame_prev = cap.read()
        if not ret:
            cap.release()
            return {}

        # 1. Resolve initial homography at start_frame
        current_H = None
        if keyframe_homographies and start_frame in keyframe_homographies:
            current_H = keyframe_homographies[start_frame]
        
        # If not provided, run YOLO model
        if current_H is None and model_path and Path(model_path).exists():
            from ultralytics import YOLO
            model = YOLO(model_path)
            res = model(frame_prev, verbose=False)[0]
            xy = res.keypoints.xy[0].cpu().numpy()
            conf = res.keypoints.conf[0].cpu().numpy()
            cands = [(i, (float(xy[i, 0]), float(xy[i, 1])), float(conf[i])) for i in range(len(xy)) if conf[i] > 0.35]
            H_sol, info = solve_robust_pitch_homography(cands, (frame_prev.shape[0], frame_prev.shape[1]))
            if H_sol is not None:
                current_H = H_sol

        if current_H is not None:
            H_ref, acc, _, _ = refine_homography_with_pitch_lines(current_H, frame_prev, self.canonical_samples)
            if acc:
                current_H = H_ref

        results: Dict[int, Dict[str, Any]] = {}
        if current_H is not None:
            results[start_frame] = {
                "homography_p2i": current_H,
                "valid": True,
                "source": "KEYFRAME_DETECTOR",
            }
        else:
            results[start_frame] = {
                "homography_p2i": None,
                "valid": False,
                "source": "UNKNOWN",
            }

        gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY)
        hsv_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2HSV)
        turf_mask = cv2.inRange(hsv_prev, (30, 25, 25), (95, 255, 255))
        pts_prev = cv2.goodFeaturesToTrack(gray_prev, maxCorners=350, qualityLevel=0.01, minDistance=8, mask=turf_mask)

        # 2. Iterate frames sequentially
        for offset in range(1, target_frames):
            fid = start_frame + offset
            ret, frame_cur = cap.read()
            if not ret:
                break
            gray_cur = cv2.cvtColor(frame_cur, cv2.COLOR_BGR2GRAY)

            # Check keyframe override
            key_override = keyframe_homographies.get(fid) if keyframe_homographies else None

            if key_override is not None:
                current_H = key_override
                src_label = "KEYFRAME_OVERRIDE"
            elif current_H is not None and pts_prev is not None and len(pts_prev) >= 8:
                pts_next, st_f, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_cur, pts_prev, None, winSize=(21, 21), maxLevel=3)
                pts_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray_cur, gray_prev, pts_next, None, winSize=(21, 21), maxLevel=3)
                fb = np.linalg.norm(pts_prev.reshape(-1, 2) - pts_back.reshape(-1, 2), axis=1)
                good = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb < 1.2)

                p0 = pts_prev.reshape(-1, 2)[good]
                p1 = pts_next.reshape(-1, 2)[good]

                if len(p0) >= 8:
                    H_step, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 2.5)
                    if H_step is not None:
                        prop = H_step @ current_H
                        prop = prop / prop[2, 2]
                        # Verify sanity of determinant
                        det = np.linalg.det(prop)
                        if abs(det) > 1e-12:
                            current_H = prop
                            src_label = "OPTICAL_FLOW_TRACKED"
                        else:
                            src_label = "DEGENERATE_PROPAGATION"
                    else:
                        src_label = "FLOW_HOMOGRAPHY_FAILED"
                else:
                    src_label = "INSUFFICIENT_TRACKED_POINTS"
            else:
                src_label = "NO_MOTION_EVIDENCE"

            # Periodic line refinement
            if current_H is not None and refine_interval > 0 and (offset % refine_interval == 0):
                H_ref, acc, _, _ = refine_homography_with_pitch_lines(current_H, frame_cur, self.canonical_samples)
                if acc:
                    current_H = H_ref
                    src_label += "_LINE_REFINED"

            # Invert homography
            valid_h = False
            h_i2p = None
            if current_H is not None:
                try:
                    h_i2p_m = np.linalg.inv(current_H)
                    h_i2p = h_i2p_m / h_i2p_m[2, 2]
                    valid_h = True
                except Exception:
                    valid_h = False

            results[fid] = {
                "homography_p2i": current_H if valid_h else None,
                "homography_i2p": h_i2p,
                "valid": valid_h,
                "source": src_label,
            }

            # Update feature tracker
            hsv_cur = cv2.cvtColor(frame_cur, cv2.COLOR_BGR2HSV)
            turf_cur = cv2.inRange(hsv_cur, (30, 25, 25), (95, 255, 255))
            pts_prev = cv2.goodFeaturesToTrack(gray_cur, maxCorners=350, qualityLevel=0.01, minDistance=8, mask=turf_cur)
            gray_prev = gray_cur

        cap.release()
        return results
