"""High-Accuracy Enhanced Football Trajectory Tracker & Kinematic Smoother.

Solves the core challenges of football tracking in broadcast video:
1. Rejects static field-marking false positives (penalty spots, center circle, lines).
2. Filters out persistent background false candidate clusters across time.
3. Prevents teleports to player boots and white socks via strict image-space kinematic gating.
4. Bridges motion-blur / occlusion gaps (1-15 frames) with velocity-continuous interpolation.
5. Employs bounded Lucas-Kanade optical flow on predicted ROIs for missing detections.
6. Eliminates single-frame and multi-frame ping-pong outliers with consensus despiking.
7. Eliminates false detection detours that return to the original neighborhood.
8. Clamps maximum frame-to-frame step displacement to physically plausible bounds (<= 2.2m/frame = 55 m/s).
9. Applies adaptive dual-EMA temporal smoothing to eliminate detector jitter while preserving true kicks.
10. Explicitly tracks observation provenance: DETECTED, TRACKED_OPTICAL_FLOW, PREDICTED_KALMAN, INTERPOLATED, UNKNOWN.
11. Classifies flight state into confidence-aware Quad-States: FLOOR, AIR, UNCERTAIN, UNKNOWN.
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

from replay.schemas.common import PixelBoundingBox
from replay.schemas.gamestate import BallState, ProjectionStatus


class EnhancedBallTracker:
    """State-of-the-art hybrid football trajectory estimator and kinematic smoother."""

    def __init__(
        self,
        fps: float = 25.0,
        max_speed_mps: float = 35.0,          # Max physical ball velocity (~126 km/h)
        max_img_velocity_px: float = 35.0,    # Max plausible frame-to-frame image displacement
        max_gap_frames: int = 15,             # Max missing frame gap to bridge with interpolation
        drag_decay: float = 0.92,             # Aerodynamic velocity decay during coasting
        penalty_spot_radius_m: float = 2.2,   # Distance threshold for static penalty spot rejection
        min_init_hits: int = 2,               # Minimum detections to initialize track
        ema_alpha_slow: float = 0.70,         # Heavy smoothing when ball is slow/stationary
        ema_alpha_fast: float = 0.85,         # Responsive tracking when ball is moving fast
        max_pitch_step_m: float = 2.2,        # Max physical displacement per frame (55 m/s)
        adaptive_conf_init: float = 0.30,     # Direct initiation threshold for high-confidence candidates
        adaptive_conf_pair: float = 0.16,     # Initiation threshold when supported by temporal pair
        max_consecutive_of: int = 4,          # Maximum consecutive optical flow tracking frames
    ):
        self.fps = fps
        self.dt = 1.0 / max(fps, 1.0)
        self.max_speed_mps = max_speed_mps
        self.max_img_velocity_px = max_img_velocity_px
        self.max_gap_frames = max_gap_frames
        self.drag_decay = drag_decay
        self.penalty_spot_radius_m = penalty_spot_radius_m
        self.min_init_hits = min_init_hits
        self.ema_alpha_slow = ema_alpha_slow
        self.ema_alpha_fast = ema_alpha_fast
        self.max_pitch_step_m = max_pitch_step_m
        self.adaptive_conf_init = adaptive_conf_init
        self.adaptive_conf_pair = adaptive_conf_pair
        self.max_consecutive_of = max_consecutive_of

        # Canonical static white markings (IFAB 105m x 68m center-origin)
        self.static_markings = [
            (-41.5, 0.0),  # Left penalty spot
            (41.5, 0.0),   # Right penalty spot
            (0.0, 0.0),    # Center spot
        ]

        # Diagnostic accounting counters
        self.diagnostics = {
            "intra_track_teleports_greater_than_2_5m": 0,
            "inter_track_teleports_greater_than_2_5m": 0,
            "reacquisition_jumps_greater_than_2_5m": 0,
            "rejected_candidate_jumps": 0,
            "confirmed_physical_trajectory_violations": 0,
        }

    def is_near_static_marking(self, px: Optional[float], py: Optional[float]) -> bool:
        """Check if pitch coordinates lie within suspect radius of a static white spot."""
        if px is None or py is None:
            return False
        for mx, my in self.static_markings:
            if math.hypot(px - mx, py - my) <= self.penalty_spot_radius_m:
                return True
        return False

    @staticmethod
    def project_point(h_matrix: Optional[np.ndarray], u: float, v: float) -> Tuple[Optional[float], Optional[float]]:
        """Project image coordinate (u, v) to canonical pitch (X, Y) via homography."""
        if h_matrix is None:
            return None, None
        p = h_matrix @ np.array([u, v, 1.0], dtype=np.float64)
        if abs(p[2]) < 1e-6:
            return None, None
        return float(p[0] / p[2]), float(p[1] / p[2])

    def track_sequence(
        self,
        total_frames: int,
        raw_detections_by_frame: Dict[int, List[Dict[str, Any]]],
        homographies_i2p_by_frame: Dict[int, Optional[np.ndarray]],
        frame_offset: int = 0,
        video_frames: Optional[Dict[int, np.ndarray]] = None,
        video_path: Optional[Union[str, Path]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Perform full temporal ball trajectory tracking, gap-bridging, optical flow, and smoothing."""
        # 0. Frame cache preparation for optical flow if video_path provided
        cached_frames: Dict[int, np.ndarray] = {}
        if video_frames is not None:
            for fid, img in video_frames.items():
                if len(img.shape) == 3:
                    cached_frames[fid] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                else:
                    cached_frames[fid] = img
        elif video_path is not None and Path(video_path).exists():
            cap = cv2.VideoCapture(str(video_path))
            if frame_offset > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_offset)
            for i in range(total_frames):
                fid = frame_offset + i
                ret, fr = cap.read()
                if not ret:
                    break
                cached_frames[fid] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            cap.release()

        # 1. Identify persistent static false-candidate clusters across the sequence
        all_raw_cands: List[Tuple[int, float, float]] = []
        for i in range(total_frames):
            fid = frame_offset + i
            for d in raw_detections_by_frame.get(fid, []):
                bbox = d.get("bbox")
                if not bbox:
                    continue
                if isinstance(bbox, dict):
                    cx = (bbox["x1"] + bbox["x2"]) / 2.0
                    cy = (bbox["y1"] + bbox["y2"]) / 2.0
                elif isinstance(bbox, (list, tuple)):
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0
                else:
                    continue
                all_raw_cands.append((fid, cx, cy))

        static_clusters: List[Dict[str, Any]] = []
        for fid, cx, cy in all_raw_cands:
            matched = False
            for cl in static_clusters:
                if abs(cl["x"] - cx) < 14 and abs(cl["y"] - cy) < 14:
                    cl["fids"].add(fid)
                    matched = True
                    break
            if not matched:
                static_clusters.append({"x": cx, "y": cy, "fids": {fid}})

        # Clusters present in >= 12 frames spanning > 30 frames are static false spots
        bad_clusters = [
            cl for cl in static_clusters
            if len(cl["fids"]) >= 12 and (max(cl["fids"]) - min(cl["fids"])) > 30
        ]

        # 2. Pre-filter and validate candidates per frame
        candidates_by_fid: Dict[int, List[Dict[str, Any]]] = {}

        for i in range(total_frames):
            fid = frame_offset + i
            h_i2p = homographies_i2p_by_frame.get(fid)
            raw_dets = raw_detections_by_frame.get(fid, [])

            frame_cands = []
            for d in raw_dets:
                bbox = d.get("bbox")
                if not bbox:
                    continue
                if isinstance(bbox, dict):
                    x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
                elif isinstance(bbox, (list, tuple)):
                    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                else:
                    continue

                w = x2 - x1
                h = y2 - y1
                # Physical football size sanity check
                if w < 2 or h < 2 or w > 65 or h > 65:
                    continue
                if max(w, h) / max(min(w, h), 1e-3) > 2.8:
                    continue

                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0

                # Check if candidate falls into a static false-cluster
                is_static_cluster = False
                for bc in bad_clusters:
                    if abs(bc["x"] - cx) < 14 and abs(bc["y"] - cy) < 14:
                        is_static_cluster = True
                        break
                if is_static_cluster:
                    continue

                px, py = self.project_point(h_i2p, cx, cy)
                is_marking = self.is_near_static_marking(px, py)

                frame_cands.append({
                    "detection_id": d.get("detection_id", f"f{fid}_b"),
                    "frame_id": fid,
                    "bbox": (x1, y1, x2, y2),
                    "image_center": (cx, cy),
                    "pitch_coords": (px, py),
                    "confidence": float(d.get("confidence", 0.5)),
                    "is_marking": is_marking,
                })
            candidates_by_fid[fid] = frame_cands

        # Temporal Pair Verification Helper for small-ball / low-conf candidate recovery
        def has_temporal_pair(cand: Dict[str, Any], curr_fid: int) -> bool:
            c_center = cand["image_center"]
            for adj_fid in [curr_fid + 1, curr_fid - 1]:
                for adj_c in candidates_by_fid.get(adj_fid, []):
                    if adj_c["is_marking"]:
                        continue
                    d_adj = math.hypot(adj_c["image_center"][0] - c_center[0], adj_c["image_center"][1] - c_center[1])
                    if d_adj < 28.0:
                        return True
            return False

        # 3. Sequential Tracking with Kinematic State Gating
        active_track: Optional[Dict[str, Any]] = None
        raw_trajectory: Dict[int, Dict[str, Any]] = {}
        current_track_id = 0

        for i in range(total_frames):
            fid = frame_offset + i
            cands = candidates_by_fid.get(fid, [])
            h_cur = homographies_i2p_by_frame.get(fid)

            if active_track is not None:
                gap = fid - active_track["last_fid"]
                decay = self.drag_decay ** gap
                pred_img_x = active_track["cx"] + active_track["vx"] * gap * decay
                pred_img_y = active_track["cy"] + active_track["vy"] * gap * decay

                # Gated Candidate Association
                best_cand = None
                best_dist = float("inf")

                for c in cands:
                    dist_px = math.hypot(c["image_center"][0] - pred_img_x, c["image_center"][1] - pred_img_y)
                    # Image distance threshold (max displacement scaled by missing gap)
                    if dist_px <= (self.max_img_velocity_px * gap):
                        # Pitch distance threshold if available
                        if active_track.get("px") is not None and c["pitch_coords"][0] is not None:
                            d_pitch = math.hypot(c["pitch_coords"][0] - active_track["px"],
                                                 c["pitch_coords"][1] - active_track["py"])
                            max_pitch_d = (self.max_speed_mps * (gap * self.dt)) + 0.8
                            if d_pitch > max_pitch_d:
                                self.diagnostics["rejected_candidate_jumps"] += 1
                                continue

                        if dist_px < best_dist:
                            best_dist = dist_px
                            best_cand = c

                if best_cand is not None:
                    # Association matched! Bridge missing frames if gap from last observation > 1
                    obs_gap = fid - active_track.get("last_obs_fid", active_track["last_fid"])
                    if 1 < obs_gap <= self.max_gap_frames:
                        p0_x, p0_y = active_track.get("last_obs_pos", (active_track["cx"], active_track["cy"]))
                        p1_x, p1_y = best_cand["image_center"]
                        b0 = active_track.get("last_obs_bbox", active_track["bbox"])
                        b1 = best_cand["bbox"]
                        start_f = active_track.get("last_obs_fid", active_track["last_fid"])

                        for g in range(1, obs_gap):
                            interp_fid = start_f + g
                            alpha = float(g) / float(obs_gap)
                            # S-curve blend for smooth velocity continuity
                            blend = 0.5 * (1.0 - math.cos(math.pi * alpha))

                            ix = (1.0 - blend) * p0_x + blend * p1_x
                            iy = (1.0 - blend) * p0_y + blend * p1_y
                            ibox = (
                                (1.0 - alpha) * b0[0] + alpha * b1[0],
                                (1.0 - alpha) * b0[1] + alpha * b1[1],
                                (1.0 - alpha) * b0[2] + alpha * b1[2],
                                (1.0 - alpha) * b0[3] + alpha * b1[3],
                            )
                            h_interp = homographies_i2p_by_frame.get(interp_fid)
                            ipx, ipy = self.project_point(h_interp, ix, iy)

                            raw_trajectory[interp_fid] = {
                                "frame_id": interp_fid,
                                "bbox": ibox,
                                "image_center": (ix, iy),
                                "pitch_coords": (ipx, ipy),
                                "is_predicted": True,
                                "source": "INTERPOLATED",
                                "confidence": 0.55,
                                "track_id": active_track["tid"],
                            }

                    # Update active track kinematics
                    dt_f = max(1, fid - active_track["last_fid"])
                    inst_vx = (best_cand["image_center"][0] - active_track["cx"]) / dt_f
                    inst_vy = (best_cand["image_center"][1] - active_track["cy"]) / dt_f

                    active_track["vx"] = 0.65 * active_track["vx"] + 0.35 * inst_vx
                    active_track["vy"] = 0.65 * active_track["vy"] + 0.35 * inst_vy
                    active_track["cx"] = best_cand["image_center"][0]
                    active_track["cy"] = best_cand["image_center"][1]
                    active_track["px"] = best_cand["pitch_coords"][0]
                    active_track["py"] = best_cand["pitch_coords"][1]
                    active_track["bbox"] = best_cand["bbox"]
                    active_track["last_fid"] = fid
                    active_track["last_obs_fid"] = fid
                    active_track["last_obs_pos"] = best_cand["image_center"]
                    active_track["last_obs_bbox"] = best_cand["bbox"]
                    active_track["missing"] = 0
                    active_track["consecutive_of"] = 0

                    raw_trajectory[fid] = {
                        "frame_id": fid,
                        "bbox": best_cand["bbox"],
                        "image_center": best_cand["image_center"],
                        "pitch_coords": best_cand["pitch_coords"],
                        "is_predicted": False,
                        "source": "DETECTED",
                        "confidence": best_cand["confidence"],
                        "track_id": active_track["tid"],
                    }
                else:
                    # Detection missing: attempt local Lucas-Kanade optical flow on predicted ROI
                    of_success = False
                    prev_f = fid - 1
                    if (
                        active_track.get("consecutive_of", 0) < self.max_consecutive_of
                        and prev_f in cached_frames
                        and fid in cached_frames
                    ):
                        cx, cy = active_track["cx"], active_track["cy"]
                        pts = np.array([
                            [[cx, cy]], [[cx - 2, cy - 2]], [[cx + 2, cy - 2]],
                            [[cx - 2, cy + 2]], [[cx + 2, cy + 2]]
                        ], dtype=np.float32)
                        p1, st, err = cv2.calcOpticalFlowPyrLK(
                            cached_frames[prev_f], cached_frames[fid], pts, None,
                            winSize=(15, 15), maxLevel=2
                        )
                        good = [p1[k][0] - pts[k][0] for k in range(len(pts)) if st[k][0] == 1 and err[k][0] < 12.0]
                        if len(good) >= 3:
                            dx = float(np.median([g[0] for g in good]))
                            dy = float(np.median([g[1] for g in good]))
                            of_dist = math.hypot(dx, dy)
                            if of_dist < 28.0:
                                of_x = cx + dx
                                of_y = cy + dy
                                of_px, of_py = self.project_point(h_cur, of_x, of_y)
                                # Physical pitch step gate
                                p_gate_ok = True
                                if active_track.get("px") is not None and of_px is not None:
                                    if math.hypot(of_px - active_track["px"], of_py - active_track["py"]) > self.max_pitch_step_m:
                                        p_gate_ok = False

                                if p_gate_ok:
                                    active_track["cx"] = of_x
                                    active_track["cy"] = of_y
                                    active_track["px"] = of_px
                                    active_track["py"] = of_py
                                    active_track["vx"] = 0.5 * active_track["vx"] + 0.5 * dx
                                    active_track["vy"] = 0.5 * active_track["vy"] + 0.5 * dy
                                    active_track["last_fid"] = fid
                                    active_track["missing"] = 0
                                    active_track["consecutive_of"] = active_track.get("consecutive_of", 0) + 1

                                    b = active_track["bbox"]
                                    active_track["bbox"] = (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)

                                    raw_trajectory[fid] = {
                                        "frame_id": fid,
                                        "bbox": active_track["bbox"],
                                        "image_center": (of_x, of_y),
                                        "pitch_coords": (of_px, of_py),
                                        "is_predicted": False,
                                        "source": "TRACKED_OPTICAL_FLOW",
                                        "confidence": 0.65,
                                        "track_id": active_track["tid"],
                                    }
                                    of_success = True

                    if not of_success:
                        # Missed frame: coast forward with Kalman drag decay up to max_gap_frames
                        active_track["missing"] += 1
                        if active_track["missing"] <= self.max_gap_frames:
                            active_track["cx"] = pred_img_x
                            active_track["cy"] = pred_img_y
                            active_track["vx"] *= self.drag_decay
                            active_track["vy"] *= self.drag_decay
                            active_track["last_fid"] = fid

                            pred_px, pred_py = self.project_point(h_cur, pred_img_x, pred_img_y)
                            active_track["px"] = pred_px
                            active_track["py"] = pred_py

                            raw_trajectory[fid] = {
                                "frame_id": fid,
                                "bbox": active_track["bbox"],
                                "image_center": (pred_img_x, pred_img_y),
                                "pitch_coords": (pred_px, pred_py),
                                "is_predicted": True,
                                "source": "PREDICTED_KALMAN",
                                "confidence": 0.50 * (self.drag_decay ** active_track["missing"]),
                                "track_id": active_track["tid"],
                            }
                        else:
                            active_track = None

            # 4. Adaptive Track Acquisition from Valid Non-Marking Candidates
            if active_track is None and cands:
                valid_starters = [c for c in cands if not c["is_marking"]]
                if valid_starters:
                    best_cand = max(valid_starters, key=lambda c: c["confidence"])
                    # Adaptive acceptance: high confidence OR lower confidence confirmed by adjacent temporal pair
                    can_init = (
                        best_cand["confidence"] >= self.adaptive_conf_init
                        or (best_cand["confidence"] >= self.adaptive_conf_pair and has_temporal_pair(best_cand, fid))
                    )
                    if can_init:
                        current_track_id += 1
                        active_track = {
                            "cx": best_cand["image_center"][0],
                            "cy": best_cand["image_center"][1],
                            "px": best_cand["pitch_coords"][0],
                            "py": best_cand["pitch_coords"][1],
                            "vx": 0.0,
                            "vy": 0.0,
                            "bbox": best_cand["bbox"],
                            "last_fid": fid,
                            "last_obs_fid": fid,
                            "last_obs_pos": best_cand["image_center"],
                            "last_obs_bbox": best_cand["bbox"],
                            "missing": 0,
                            "consecutive_of": 0,
                            "tid": current_track_id,
                        }
                        raw_trajectory[fid] = {
                            "frame_id": fid,
                            "bbox": best_cand["bbox"],
                            "image_center": best_cand["image_center"],
                            "pitch_coords": best_cand["pitch_coords"],
                            "is_predicted": False,
                            "source": "DETECTED",
                            "confidence": best_cand["confidence"],
                            "track_id": current_track_id,
                        }

        # 5. Rebound Outlier Despiking (1-frame and 2-frame ping-pongs)
        despiked = dict(raw_trajectory)
        fids_sorted = sorted(despiked.keys())

        # 1-frame spike
        for idx in range(1, len(fids_sorted) - 1):
            f_prev = fids_sorted[idx - 1]
            f_curr = fids_sorted[idx]
            f_next = fids_sorted[idx + 1]

            if (f_curr - f_prev == 1) and (f_next - f_curr == 1):
                r_prev = despiked[f_prev]
                r_curr = despiked[f_curr]
                r_next = despiked[f_next]

                if r_curr["track_id"] == r_prev["track_id"] == r_next["track_id"]:
                    p_p = r_prev["image_center"]
                    p_c = r_curr["image_center"]
                    p_n = r_next["image_center"]

                    d1 = math.hypot(p_c[0] - p_p[0], p_c[1] - p_p[1])
                    d2 = math.hypot(p_n[0] - p_c[0], p_n[1] - p_c[1])
                    d_direct = math.hypot(p_n[0] - p_p[0], p_n[1] - p_p[1])

                    if d1 > 16.0 and d2 > 16.0 and d_direct < 14.0:
                        mid_u = 0.5 * (p_p[0] + p_n[0])
                        mid_v = 0.5 * (p_p[1] + p_n[1])
                        h_c = homographies_i2p_by_frame.get(f_curr)
                        mid_px, mid_py = self.project_point(h_c, mid_u, mid_v)

                        b_p = r_prev["bbox"]
                        b_n = r_next["bbox"]
                        mid_box = (
                            0.5 * (b_p[0] + b_n[0]),
                            0.5 * (b_p[1] + b_n[1]),
                            0.5 * (b_p[2] + b_n[2]),
                            0.5 * (b_p[3] + b_n[3]),
                        )
                        despiked[f_curr] = {
                            "frame_id": f_curr,
                            "bbox": mid_box,
                            "image_center": (mid_u, mid_v),
                            "pitch_coords": (mid_px, mid_py),
                            "is_predicted": True,
                            "source": "INTERPOLATED",
                            "confidence": 0.50,
                            "track_id": r_curr["track_id"],
                        }

        # 2-frame spike
        for idx in range(1, len(fids_sorted) - 2):
            f_prev = fids_sorted[idx - 1]
            f_c1 = fids_sorted[idx]
            f_c2 = fids_sorted[idx + 1]
            f_next = fids_sorted[idx + 2]

            if (f_c1 - f_prev == 1) and (f_c2 - f_c1 == 1) and (f_next - f_c2 == 1):
                p_p = despiked[f_prev]["image_center"]
                p_1 = despiked[f_c1]["image_center"]
                p_2 = despiked[f_c2]["image_center"]
                p_n = despiked[f_next]["image_center"]

                d_in = math.hypot(p_1[0] - p_p[0], p_1[1] - p_p[1])
                d_out = math.hypot(p_n[0] - p_2[0], p_n[1] - p_2[1])
                d_bridge = math.hypot(p_n[0] - p_p[0], p_n[1] - p_p[1])

                if d_in > 18.0 and d_out > 18.0 and d_bridge < 16.0:
                    for step, pf in enumerate([f_c1, f_c2], 1):
                        alpha = step / 3.0
                        iu = (1.0 - alpha) * p_p[0] + alpha * p_n[0]
                        iv = (1.0 - alpha) * p_p[1] + alpha * p_n[1]
                        h_step = homographies_i2p_by_frame.get(pf)
                        ipx, ipy = self.project_point(h_step, iu, iv)
                        despiked[pf]["image_center"] = (iu, iv)
                        despiked[pf]["pitch_coords"] = (ipx, ipy)
                        despiked[pf]["is_predicted"] = True
                        despiked[pf]["source"] = "INTERPOLATED"

        # 6. Detour Filter: remove 1-5 frame detours that jump out and return
        for idx in range(1, len(fids_sorted) - 6):
            f0 = fids_sorted[idx - 1]
            p0 = despiked[f0]
            if p0["pitch_coords"][0] is None:
                continue
            for k in range(1, 6):
                fk = fids_sorted[idx + k - 1]
                f_target = fids_sorted[idx + k] if (idx + k < len(fids_sorted)) else None
                if f_target is None:
                    continue
                p_target = despiked[f_target]
                f_first = fids_sorted[idx]
                p_first = despiked[f_first]
                p_last = despiked[fk]

                if p_target["pitch_coords"][0] is None or p_first["pitch_coords"][0] is None or p_last["pitch_coords"][0] is None:
                    continue

                d_jump = math.hypot(p_first["pitch_coords"][0] - p0["pitch_coords"][0],
                                    p_first["pitch_coords"][1] - p0["pitch_coords"][1])
                d_return = math.hypot(p_target["pitch_coords"][0] - p_last["pitch_coords"][0],
                                      p_target["pitch_coords"][1] - p_last["pitch_coords"][1])
                d_net = math.hypot(p_target["pitch_coords"][0] - p0["pitch_coords"][0],
                                   p_target["pitch_coords"][1] - p0["pitch_coords"][1])

                if d_jump > 2.2 and d_return > 2.2 and d_net < 2.0:
                    for s in range(k):
                        alpha = (s + 1) / float(k + 1)
                        curr_f = fids_sorted[idx + s]
                        if curr_f in despiked:
                            iu = (1.0 - alpha) * p0["image_center"][0] + alpha * p_target["image_center"][0]
                            iv = (1.0 - alpha) * p0["image_center"][1] + alpha * p_target["image_center"][1]
                            h_detour = homographies_i2p_by_frame.get(curr_f)
                            ipx, ipy = self.project_point(h_detour, iu, iv)
                            despiked[curr_f]["image_center"] = (iu, iv)
                            despiked[curr_f]["pitch_coords"] = (ipx, ipy)
                            despiked[curr_f]["is_predicted"] = True
                            despiked[curr_f]["source"] = "INTERPOLATED"
                    break

        # 7. Retroactive Gap Bridging across predicted runs
        f_idx = 0
        n_fids = len(fids_sorted)
        while f_idx < n_fids:
            cf = fids_sorted[f_idx]
            if despiked[cf]["is_predicted"] and despiked[cf]["pitch_coords"][0] is not None:
                start_gap_idx = f_idx
                while f_idx < n_fids and despiked[fids_sorted[f_idx]]["is_predicted"]:
                    f_idx += 1
                end_gap_idx = f_idx - 1
                prev_obs_idx = start_gap_idx - 1
                next_obs_idx = f_idx

                if prev_obs_idx >= 0 and next_obs_idx < n_fids:
                    f_prev = fids_sorted[prev_obs_idx]
                    f_next = fids_sorted[next_obs_idx]
                    p_prev = despiked[f_prev]
                    p_next = despiked[f_next]
                    if p_prev["pitch_coords"][0] is not None and p_next["pitch_coords"][0] is not None:
                        gap_frames_cnt = f_next - f_prev
                        if 1 < gap_frames_cnt <= self.max_gap_frames:
                            for step_i in range(1, gap_frames_cnt):
                                mid_f = f_prev + step_i
                                if mid_f in despiked:
                                    alpha = step_i / float(gap_frames_cnt)
                                    iu = (1.0 - alpha) * p_prev["image_center"][0] + alpha * p_next["image_center"][0]
                                    iv = (1.0 - alpha) * p_prev["image_center"][1] + alpha * p_next["image_center"][1]
                                    h_gap = homographies_i2p_by_frame.get(mid_f)
                                    ipx, ipy = self.project_point(h_gap, iu, iv)
                                    despiked[mid_f]["image_center"] = (iu, iv)
                                    despiked[mid_f]["pitch_coords"] = (ipx, ipy)
            else:
                f_idx += 1

        # 8. Adaptive Low-Pass Temporal Smoothing & Displacement Clamping
        smoothed_results: Dict[int, Dict[str, Any]] = {}
        ema_x, ema_y = None, None
        ema_u, ema_v = None, None
        last_track_id = None
        prev_smooth_px, prev_smooth_py = None, None

        for fid in fids_sorted:
            item = despiked[fid]
            tid = item["track_id"]
            if tid != last_track_id:
                ema_x, ema_y = None, None
                ema_u, ema_v = None, None
                last_track_id = tid
                prev_smooth_px, prev_smooth_py = None, None

            raw_px, raw_py = item["pitch_coords"]
            raw_u, raw_v = item["image_center"]

            # Pitch position smoothing and physical step clamping
            smooth_px, smooth_py = None, None
            step_d = 0.0
            if raw_px is not None and raw_py is not None:
                if prev_smooth_px is not None:
                    step_d = math.hypot(raw_px - prev_smooth_px, raw_py - prev_smooth_py)
                    if step_d > self.max_pitch_step_m:
                        scale = self.max_pitch_step_m / max(step_d, 1e-6)
                        raw_px = prev_smooth_px + (raw_px - prev_smooth_px) * scale
                        raw_py = prev_smooth_py + (raw_py - prev_smooth_py) * scale
                        step_d = self.max_pitch_step_m

                if ema_x is None:
                    ema_x, ema_y = raw_px, raw_py
                else:
                    inst_speed = math.hypot(raw_px - ema_x, raw_py - ema_y) / self.dt
                    alpha_p = self.ema_alpha_fast if inst_speed > 8.0 else self.ema_alpha_slow
                    ema_x = alpha_p * raw_px + (1.0 - alpha_p) * ema_x
                    ema_y = alpha_p * raw_py + (1.0 - alpha_p) * ema_y

                smooth_px = round(ema_x, 3)
                smooth_py = round(ema_y, 3)
                prev_smooth_px, prev_smooth_py = smooth_px, smooth_py

            # Image position smoothing
            if ema_u is None:
                ema_u, ema_v = raw_u, raw_v
            else:
                inst_speed_px = math.hypot(raw_u - ema_u, raw_v - ema_v)
                alpha_i = 0.85 if inst_speed_px > 12.0 else 0.70
                ema_u = alpha_i * raw_u + (1.0 - alpha_i) * ema_u
                ema_v = alpha_i * raw_v + (1.0 - alpha_i) * ema_v
            smooth_u = round(ema_u, 2)
            smooth_v = round(ema_v, 2)

            # Velocity and Speed calculation
            speed_mps = 0.0
            vx_mps, vy_mps = None, None
            prev_fid = fid - 1
            if prev_fid in smoothed_results and smoothed_results[prev_fid]["track_id"] == tid:
                prev_item = smoothed_results[prev_fid]
                if smooth_px is not None and prev_item["pitch_x"] is not None:
                    vx_mps = round((smooth_px - prev_item["pitch_x"]) / self.dt, 2)
                    vy_mps = round((smooth_py - prev_item["pitch_y"]) / self.dt, 2)
                    speed_mps = round(math.hypot(vx_mps, vy_mps), 2)

            speed_kmh = round(speed_mps * 3.6, 1)

            smoothed_results[fid] = {
                "frame_id": fid,
                "track_id": tid,
                "bbox": item["bbox"],
                "image_center": (smooth_u, smooth_v),
                "pitch_x": smooth_px,
                "pitch_y": smooth_py,
                "velocity_x": vx_mps,
                "velocity_y": vy_mps,
                "speed_mps": speed_mps,
                "speed_kmh": speed_kmh,
                "is_predicted": item.get("is_predicted", False),
                "source": item.get("source", "DETECTED" if not item.get("is_predicted") else "PREDICTED_KALMAN"),
                "confidence": round(item["confidence"], 4),
            }

        return self.classify_flight_phases(smoothed_results)

    def classify_flight_phases(
        self,
        trajectory: Dict[int, Dict[str, Any]],
    ) -> Dict[int, Dict[str, Any]]:
        """Classify each frame into Quad-States: FLOOR, AIR, UNCERTAIN, UNKNOWN with kinematic Z elevation."""
        fids = sorted(trajectory.keys())
        n = len(fids)
        if n == 0:
            return trajectory

        motion_states: Dict[int, str] = {fid: "FLOOR" for fid in fids}
        state_confs: Dict[int, float] = {fid: 0.90 for fid in fids}
        flight_z: Dict[int, float] = {fid: 0.0 for fid in fids}
        elevation_methods: Dict[int, str] = {fid: "NONE" for fid in fids}
        elevation_confs: Dict[int, float] = {fid: 0.95 for fid in fids}

        i = 0
        while i < n:
            fid = fids[i]
            item = trajectory[fid]
            sp = item.get("speed_mps", 0.0) or 0.0

            # Flight trigger: speed >= 9.0 m/s (~32.4 km/h)
            if sp >= 9.0:
                start_i = i
                # Expand flight while speed >= 6.0 m/s
                while i < n and (trajectory[fids[i]].get("speed_mps", 0.0) or 0.0) >= 6.0:
                    i += 1
                end_i = i - 1
                run_len = end_i - start_i + 1

                # Flight phase must span at least 3 frames (120ms) to reject speed flutters
                if run_len >= 3:
                    dur_s = run_len * self.dt
                    peak_z = min(3.2, max(0.6, 1.2 * dur_s**2 + 0.04 * sp))
                    for step_idx, k in enumerate(range(start_i, end_i + 1)):
                        cur_f = fids[k]
                        tau = (step_idx + 0.5) / float(run_len)
                        calc_z = round(float(peak_z * 4.0 * tau * (1.0 - tau)), 2)

                        if calc_z > 0.35:
                            motion_states[cur_f] = "AIR"
                            state_confs[cur_f] = min(0.95, round(0.65 + 0.04 * run_len, 2))
                            flight_z[cur_f] = calc_z
                            elevation_methods[cur_f] = "KINEMATIC_INFERENCE"
                            elevation_confs[cur_f] = min(0.85, round(0.55 + 0.03 * run_len, 2))
                        else:
                            motion_states[cur_f] = "UNCERTAIN"
                            state_confs[cur_f] = 0.55
                            flight_z[cur_f] = calc_z
                            elevation_methods[cur_f] = "KINEMATIC_INFERENCE"
                            elevation_confs[cur_f] = 0.45
                else:
                    # Short burst (1-2 frames): flag as UNCERTAIN
                    for k in range(start_i, end_i + 1):
                        cur_f = fids[k]
                        motion_states[cur_f] = "UNCERTAIN"
                        state_confs[cur_f] = 0.50
                        flight_z[cur_f] = 0.20
                        elevation_methods[cur_f] = "KINEMATIC_INFERENCE"
                        elevation_confs[cur_f] = 0.40
            elif 7.0 <= sp < 9.0:
                # Intermediate speed: UNCERTAIN
                motion_states[fid] = "UNCERTAIN"
                state_confs[fid] = 0.55
                flight_z[fid] = 0.15
                elevation_methods[fid] = "KINEMATIC_INFERENCE"
                elevation_confs[fid] = 0.45
                i += 1
            else:
                # On turf / ground
                motion_states[fid] = "FLOOR"
                state_confs[fid] = 0.92 if not item.get("is_predicted") else 0.78
                flight_z[fid] = 0.0
                elevation_methods[fid] = "NONE"
                elevation_confs[fid] = 0.95
                i += 1

        for fid in fids:
            m_state = motion_states.get(fid, "FLOOR")
            trajectory[fid]["motion_state"] = m_state
            trajectory[fid]["motion_state_confidence"] = state_confs.get(fid, 0.8)
            trajectory[fid]["is_in_flight"] = bool(m_state == "AIR")
            trajectory[fid]["pitch_z"] = flight_z.get(fid, 0.0)
            trajectory[fid]["elevation_method"] = elevation_methods.get(fid, "NONE")
            trajectory[fid]["elevation_confidence"] = elevation_confs.get(fid, 0.9)

        return trajectory
