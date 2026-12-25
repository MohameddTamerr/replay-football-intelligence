"""RE:PLAY Live Real-Time Intelligence Engine.

Single-pass streaming pipeline executing object detection, zero-lag tracking,
unbroken physics-based ball tracking, automatic team kit classification,
continuous pitch homography propagation, and interactive 2D tactical mini-radar.
"""

from __future__ import annotations
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from replay.core.config import find_project_root
from replay.live.ball_tracker import HighPrecisionLiveBallTracker
from replay.live.homography_tracker import ContinuousHomographyTracker
from replay.live.jersey_ocr import AsyncJerseyRecognizer
from replay.live.radar import LiveTacticalRadar
from replay.live.team_classifier import LiveTeamClassifier
from replay.live.video_stream import AsyncVideoPrefetcher
from replay.schemas.common import PixelBoundingBox
from replay.schemas.perception import DetectionItem
from replay.tracking.identity_tracker import IdentityAwareTracker
from replay.tracking.kit_descriptor import KitDescriptorExtractor


class LiveReplayEngine:
    """Orchestrates end-to-end live real-time football computer vision streaming."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: str = "cuda",
        conf_person: float = 0.42,
        conf_ball: float = 0.18,
        imgsz: int = 896,
        enable_ocr: bool = True,
        enable_radar: bool = True,
        enable_team_clustering: bool = True,
    ):
        self.root = find_project_root()
        default_weights = self.root / "models" / "detection" / "yolo_football_player_detection.pt"
        self.weights_path = Path(weights_path or default_weights).resolve()
        self.device = device
        self.conf_person = conf_person
        self.conf_ball = conf_ball
        self.imgsz = imgsz
        self.enable_ocr = enable_ocr
        self.enable_radar = enable_radar
        self.enable_team_clustering = enable_team_clustering

        # 1. High-precision ball tracker with physical drag decay and smooth occlusion bridging
        self.ball_tracker = HighPrecisionLiveBallTracker(
            max_interpolation_frames=15,
            gate_radius_px=45.0,
            max_speed_px=52.0,
            min_init_conf=0.28,
            min_track_conf=0.16,
        )

        # 2. Asynchronous jersey OCR recognizer (CPU background thread to avoid CUDA contention)
        self.jersey_recognizer = AsyncJerseyRecognizer(use_gpu=False) if enable_ocr else None

        # 3. Automatic team kit appearance classifier
        self.team_classifier = LiveTeamClassifier() if enable_team_clustering else None

        # 4. Continuous optical flow pitch homography tracker
        calib_file = self.root / "outputs" / "validation" / "stage_02" / "calibration.json"
        self.homography_tracker = ContinuousHomographyTracker(
            calibration_path=str(calib_file) if calib_file.exists() else None
        )

        # 5. Interactive 2D tactical mini-radar
        self.tactical_radar = LiveTacticalRadar(radar_width=300, radar_height=196) if enable_radar else None

        # 6. Zero-lag multi-object tracker with live kit descriptor extraction and pitch gating
        self.kit_extractor = KitDescriptorExtractor()
        self.player_tracker = IdentityAwareTracker(
            max_age_frames=30,
            min_hits=2,
            calibration_path=str(calib_file) if calib_file.exists() else None,
        )

        self._model = None
        self._load_detector()

    def _load_detector(self) -> None:
        """Load YOLO model into GPU memory once."""
        from ultralytics import YOLO
        import torch

        if not self.weights_path.exists():
            raise FileNotFoundError(f"Detection weights not found: {self.weights_path}")

        cuda_available = torch.cuda.is_available()
        resolved_device = "cuda" if (self.device == "cuda" and cuda_available) else "cpu"
        self._model = YOLO(str(self.weights_path))
        self.resolved_device = resolved_device

    def process_stream(
        self,
        video_source: str | int,
        output_path: Optional[str] = None,
        show_window: bool = False,
        max_frames: Optional[int] = None,
        target_fps: float = 25.0,
    ) -> Dict[str, Any]:
        """Execute real-time streaming processing across video or live camera."""
        prefetcher = AsyncVideoPrefetcher(video_source, queue_size=16)

        width = prefetcher.width
        height = prefetcher.height
        source_fps = prefetcher.fps or target_fps
        total_frames = prefetcher.total_frames

        writer = None
        if output_path:
            out_p = Path(output_path).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.exists():
                try:
                    out_p.unlink()
                except Exception:
                    pass
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_p), fourcc, source_fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter for {out_p}")

        frame_idx = 0
        fps_meter: List[float] = []
        t_global_start = time.perf_counter()

        stats = {
            "total_frames_processed": 0,
            "mean_fps": 0.0,
            "ball_tracked_frames": 0,
            "ball_interpolated_frames": 0,
            "locked_jerseys_count": 0,
            "team_a_count": 0,
            "team_b_count": 0,
        }

        try:
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break

                t0 = time.perf_counter()
                ret, frame_bgr = prefetcher.read(timeout=2.0)
                if not ret or frame_bgr is None:
                    break

                # 1. Update pitch homography for current frame
                homography_i2p = self.homography_tracker.update(
                    frame_idx=frame_idx,
                    frame_bgr=frame_bgr,
                )

                # 2. Real-Time In-Memory YOLO Detection
                results = self._model(
                    frame_bgr,
                    conf=min(self.conf_person, self.conf_ball),
                    device=self.resolved_device,
                    imgsz=self.imgsz,
                    verbose=False,
                )

                person_detections: List[DetectionItem] = []
                ball_candidates: List[Dict[str, Any]] = []

                if results and len(results) > 0:
                    r = results[0]
                    boxes = r.boxes.xyxy.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    classes = r.boxes.cls.cpu().numpy()
                    names = r.names

                    for i, (box, conf, cls_idx) in enumerate(zip(boxes, confs, classes)):
                        cname = names.get(int(cls_idx), "").lower()
                        x1, y1, x2, y2 = box

                        if "ball" in cname:
                            if conf >= self.conf_ball:
                                ball_candidates.append({
                                    "x1": float(x1),
                                    "y1": float(y1),
                                    "x2": float(x2),
                                    "y2": float(y2),
                                    "confidence": float(conf),
                                })
                        else:
                            # Filter off-pitch entities (spectators in stands, cameramen, sideline dugout)
                            foot_x = (x1 + x2) / 2.0
                            foot_y = float(y2)

                            # Filter detections clearly above top ad-board or past bottom touchline into dugout benches
                            if foot_y < 280 or foot_y > 905:
                                continue

                            # Filter strictly to pitch surface (105m x 68m playing field: |X| <= 52.5m, |Y| <= 33.5m)
                            pitch_pt = self.homography_tracker.project_image_to_pitch(foot_x, foot_y)
                            if pitch_pt is None:
                                continue
                            xm, ym = pitch_pt
                            if abs(xm) > 52.5 or abs(ym) > 33.5:
                                continue

                            if conf >= self.conf_person:
                                p_box = PixelBoundingBox(
                                     x1=round(float(x1), 2),
                                     y1=round(float(y1), 2),
                                     x2=round(float(x2), 2),
                                     y2=round(float(y2), 2),
                                     confidence=float(conf),
                                 )
                                det_item = DetectionItem(
                                     detection_id=f"f{frame_idx:06d}_d{i:02d}",
                                     frame_id=frame_idx,
                                     timestamp_ms=int(round((frame_idx / source_fps) * 1000)),
                                     class_name="player" if "player" in cname else cname,
                                     confidence=float(conf),
                                     bbox=p_box,
                                     backend="yolov8_live",
                                 )
                                person_detections.append(det_item)

                # Prune duplicate overlapping detections (NMS IoU = 0.45 + Nested Containment IoM = 0.52)
                if len(person_detections) > 1:
                    nms_boxes = [
                        [int(d.bbox.x1), int(d.bbox.y1), int(max(1.0, d.bbox.x2 - d.bbox.x1)), int(max(1.0, d.bbox.y2 - d.bbox.y1))]
                        for d in person_detections
                    ]
                    nms_scores = [float(d.confidence) for d in person_detections]
                    keep_idx = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, score_threshold=0.35, nms_threshold=0.45)
                    if len(keep_idx) > 0:
                        flat_idx = [int(k[0]) if isinstance(k, (list, tuple, np.ndarray)) else int(k) for k in keep_idx]
                        survivors = [person_detections[idx] for idx in flat_idx]
                    else:
                        survivors = person_detections

                    # Additional Containment / IoM and vertical column suppression for nested/split part-boxes
                    survivors.sort(key=lambda d: d.confidence, reverse=True)
                    pruned_dets: List[DetectionItem] = []
                    for d in survivors:
                        d_box = [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]
                        d_area = max(1.0, (d_box[2] - d_box[0]) * (d_box[3] - d_box[1]))
                        d_cx = (d_box[0] + d_box[2]) / 2.0
                        is_nested = False
                        for p in pruned_dets:
                            p_box = [p.bbox.x1, p.bbox.y1, p.bbox.x2, p.bbox.y2]
                            p_area = max(1.0, (p_box[2] - p_box[0]) * (p_box[3] - p_box[1]))
                            p_cx = (p_box[0] + p_box[2]) / 2.0

                            ix1 = max(d_box[0], p_box[0])
                            iy1 = max(d_box[1], p_box[1])
                            ix2 = min(d_box[2], p_box[2])
                            iy2 = min(d_box[3], p_box[3])
                            if ix2 > ix1 and iy2 > iy1:
                                inter = (ix2 - ix1) * (iy2 - iy1)
                                if (inter / min(d_area, p_area)) > 0.35:
                                    is_nested = True
                                    break

                            # Vertical column duplicate suppression
                            dx = abs(d_cx - p_cx)
                            y_overlap = max(0.0, min(d_box[3], p_box[3]) - max(d_box[1], p_box[1]))
                            if dx < 18.0 and y_overlap > 15.0:
                                is_nested = True
                                break

                        if not is_nested:
                            pruned_dets.append(d)
                    person_detections = pruned_dets

                # 3. Live Kit Appearance Descriptors & Zero-Lag Multi-Object Tracking
                kit_descriptors_dict: Dict[str, np.ndarray] = {}
                for d in person_detections:
                    dx1 = max(0, min(width - 1, int(round(d.bbox.x1))))
                    dy1 = max(0, min(height - 1, int(round(d.bbox.y1))))
                    dx2 = max(0, min(width, int(round(d.bbox.x2))))
                    dy2 = max(0, min(height, int(round(d.bbox.y2))))
                    if dx2 > dx1 and dy2 > dy1:
                        d_crop = frame_bgr[dy1:dy2, dx1:dx2]
                        if d_crop.size > 0:
                            kit_descriptors_dict[str(d.detection_id)] = self.kit_extractor.extract_descriptor(d_crop, is_bgr=True)

                self.player_tracker.set_embeddings({}, kit_descriptors_dict=kit_descriptors_dict)
                if homography_i2p is not None:
                    self.player_tracker.pitch_gater.homographies_by_frame[frame_idx] = homography_i2p

                tracks = self.player_tracker.update(
                    detections=person_detections,
                    frame=frame_bgr,
                    frame_id=frame_idx,
                    timestamp_ms=int(round((frame_idx / source_fps) * 1000)),
                    homography_i2p=homography_i2p,
                )

                # 4. High-Precision Ball Kinematic Update
                ball_obs = self.ball_tracker.update(
                    frame_id=frame_idx,
                    candidates=ball_candidates,
                    fps=source_fps,
                    homography=homography_i2p,
                )

                if ball_obs is not None:
                    if ball_obs.is_interpolated:
                        stats["ball_interpolated_frames"] += 1
                    else:
                        stats["ball_tracked_frames"] += 1

                # 5. Extract Crops for Team Kit Classifier and Async Jersey OCR
                radar_player_points: List[Tuple[float, float, Tuple[int, int, int], str]] = []
                count_a = 0
                count_b = 0

                for trk in tracks:
                    tid = trk.track_id
                    bx = trk.bbox
                    if hasattr(bx, "x1"):
                        x1, y1, x2, y2 = int(round(bx.x1)), int(round(bx.y1)), int(round(bx.x2)), int(round(bx.y2))
                    else:
                        x1, y1, x2, y2 = int(round(bx[0])), int(round(bx[1])), int(round(bx[2])), int(round(bx[3]))

                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(width, x2)
                    y2 = min(height, y2)
                    crop = frame_bgr[y1:y2, x1:x2]

                    # Project player foot to 2D pitch coordinates for radar and role gating
                    foot_x = (x1 + x2) / 2.0
                    foot_y = float(y2)
                    pitch_coord = self.homography_tracker.project_image_to_pitch(foot_x, foot_y)
                    pitch_x = pitch_coord[0] if pitch_coord is not None else None

                    # Team Kit Classifier update with spatial pitch constraints and visual verification
                    if self.team_classifier is not None and crop.size > 0:
                        self.team_classifier.update_track_appearance(tid, crop, trk.class_name, pitch_x=pitch_x)
                        team_lbl = self.team_classifier.get_team(tid, trk.class_name, pitch_x=pitch_x, crop_bgr=crop)
                        if team_lbl == "TEAM_A":
                            count_a += 1
                        elif team_lbl == "TEAM_B":
                            count_b += 1

                    # Async Jersey OCR submission
                    if self.jersey_recognizer is not None:
                        if self.jersey_recognizer.get_locked_number(tid) is None:
                            self.jersey_recognizer.submit_crop_if_eligible(tid, crop)

                    if pitch_coord is not None:
                        player_col = (
                            self.team_classifier.get_color(tid, trk.class_name, pitch_x=pitch_x, crop_bgr=crop)
                            if self.team_classifier
                            else (240, 240, 240)
                        )
                        radar_player_points.append((pitch_coord[0], pitch_coord[1], player_col, trk.class_name))

                # Step team clustering periodically
                if self.team_classifier is not None:
                    self.team_classifier.step(frame_idx)
                    stats["team_a_count"] = min(11, count_a)
                    stats["team_b_count"] = min(11, count_b)

                # Ball pitch point for radar
                radar_ball_point: Optional[Tuple[float, float]] = None
                if ball_obs is not None:
                    ball_pitch = self.homography_tracker.project_image_to_pitch(ball_obs.x, ball_obs.y)
                    if ball_pitch is not None:
                        radar_ball_point = ball_pitch

                # Camera view frustum for radar
                camera_frustum = self.homography_tracker.get_camera_frustum_pitch(width, height)

                # 6. Live Overlay & Telemetry Rendering
                t1 = time.perf_counter()
                frame_fps = 1.0 / max(1e-4, (t1 - t0))
                fps_meter.append(frame_fps)
                if len(fps_meter) > 30:
                    fps_meter.pop(0)
                current_fps = sum(fps_meter) / len(fps_meter)

                overlay_frame = self._render_live_overlay(
                    frame_bgr=frame_bgr,
                    tracks=tracks,
                    ball_obs=ball_obs,
                    frame_idx=frame_idx,
                    fps=current_fps,
                    match_time_sec=frame_idx / source_fps,
                    radar_players=radar_player_points,
                    radar_ball=radar_ball_point,
                    camera_frustum=camera_frustum,
                    team_a_count=count_a,
                    team_b_count=count_b,
                )

                if writer is not None:
                    writer.write(overlay_frame)

                if show_window:
                    try:
                        cv2.imshow("RE:PLAY Live Football Intelligence", overlay_frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except Exception as e:
                        if frame_idx == 0:
                            print(f"[WARNING] GUI preview display unavailable ({e}). Continuing video stream export.")
                        show_window = False

                frame_idx += 1

        finally:
            prefetcher.release()
            if writer is not None:
                writer.release()
            if show_window:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
            if self.jersey_recognizer is not None:
                stats["locked_jerseys_count"] = len(self.jersey_recognizer.locked_numbers)
                self.jersey_recognizer.close()

        total_elapsed = time.perf_counter() - t_global_start
        stats["total_frames_processed"] = frame_idx
        stats["mean_fps"] = round(frame_idx / max(1e-3, total_elapsed), 2)
        return stats

    def _render_live_overlay(
        self,
        frame_bgr: np.ndarray,
        tracks: List[Any],
        ball_obs: Optional[Any],
        frame_idx: int,
        fps: float,
        match_time_sec: float,
        radar_players: List[Tuple[float, float, Tuple[int, int, int], str]],
        radar_ball: Optional[Tuple[float, float]],
        camera_frustum: Optional[List[Tuple[float, float]]],
        team_a_count: int = 0,
        team_b_count: int = 0,
    ) -> np.ndarray:
        """Render broadcast-grade HUD overlay with tactical turf halos, player pill badges, and mini-radar."""
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]

        # 1. Render Players with Broadcast Tactical Halos & Floating Pill Badges
        for trk in tracks:
            bx = trk.bbox
            if hasattr(bx, "x1"):
                x1, y1, x2, y2 = int(round(bx.x1)), int(round(bx.y1)), int(round(bx.x2)), int(round(bx.y2))
            else:
                x1, y1, x2, y2 = int(round(bx[0])), int(round(bx[1])), int(round(bx[2])), int(round(bx[3]))
            tid = trk.track_id

            foot_cx = int(round((x1 + x2) / 2.0))
            foot_cy = y2

            # Compute pitch coordinates for spatial role verification
            pitch_pt = self.homography_tracker.project_image_to_pitch(foot_cx, foot_cy)
            pitch_x = pitch_pt[0] if pitch_pt is not None else None
            player_crop = frame_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]

            # Determine entity styling based on team affiliation with dynamic crop verification
            if self.team_classifier is not None:
                team_lbl = self.team_classifier.get_team(tid, trk.class_name, pitch_x=pitch_x, crop_bgr=player_crop)
                team_color = self.team_classifier.team_colors.get(team_lbl, self.team_classifier.team_colors["TEAM_A"])
                team_abbr = self.team_classifier.team_names.get(team_lbl, "BMG")
            else:
                c_name = getattr(trk, "class_name", "player").lower()
                if "referee" in c_name:
                    team_color = (0, 225, 255)
                    team_abbr = "REF"
                elif "goalkeeper" in c_name and (pitch_x is None or abs(pitch_x) >= 28.0):
                    team_color = (0, 135, 255)
                    team_abbr = "GK"
                else:
                    team_color = (248, 248, 250)
                    team_abbr = "BMG"

            # Strict failsafe: An outfield player in midfield (|X| < 28m) can NEVER be rendered as GK
            if pitch_x is not None and abs(pitch_x) < 28.0 and team_abbr == "GK":
                is_b = (self.team_classifier and self.team_classifier.track_votes[tid].get("TEAM_B", 0) >= self.team_classifier.track_votes[tid].get("TEAM_A", 0))
                team_abbr = "WOB" if is_b else "BMG"
                team_color = (50, 235, 90) if is_b else (248, 248, 250)

            # A) Tactical Turf Halo (Sleek Anti-Aliased Ellipse on Grass)
            halo_rx = max(16, int(round((x2 - x1) * 0.42)))
            halo_ry = max(7, int(round(halo_rx * 0.38)))
            # Outer dark drop shadow
            cv2.ellipse(vis, (foot_cx, foot_cy), (halo_rx + 2, halo_ry + 1), 0, 0, 360, (12, 16, 20), 3, cv2.LINE_AA)
            # Inner vibrant team ring
            cv2.ellipse(vis, (foot_cx, foot_cy), (halo_rx, halo_ry), 0, 0, 360, team_color, 2, cv2.LINE_AA)

            # B) Floating Pill Badge Above Player Head
            locked_num = self.jersey_recognizer.get_locked_number(tid) if self.jersey_recognizer else None
            if locked_num:
                badge_text = f"{team_abbr} #{locked_num}"
                badge_border_col = (0, 215, 255)  # Gold highlight for confirmed jersey
            elif team_abbr in ("REF", "GK"):
                badge_text = team_abbr
                badge_border_col = team_color
            else:
                badge_text = f"{team_abbr} {tid:02d}"
                badge_border_col = team_color

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.38
            (tw, th), _ = cv2.getTextSize(badge_text, font, font_scale, 1)

            head_y = max(18, y1 - 6)
            bx1 = foot_cx - tw // 2 - 5
            by1 = head_y - th - 5
            bx2 = foot_cx + tw // 2 + 5
            by2 = head_y + 2

            # Translucent dark pill container
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), (14, 18, 24), -1)
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), badge_border_col, 1)
            cv2.putText(vis, badge_text, (bx1 + 5, by2 - 4), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # 2. Render Ball Dual-Ring Glowing Reticle & Tight Comet Trail
        if self.ball_tracker.is_active:
            trail_pts = self.ball_tracker.get_trajectory_points(max_points=8)
            if len(trail_pts) >= 2:
                for idx in range(1, len(trail_pts)):
                    p1 = trail_pts[idx - 1]
                    p2 = trail_pts[idx]
                    alpha = p2[3]
                    thickness = max(1, int(round(alpha * 3)))
                    trail_col = (0, 160, 255) if p2[2] else (0, 240, 255)
                    cv2.line(vis, (p1[0], p1[1]), (p2[0], p2[1]), trail_col, thickness, cv2.LINE_AA)

            if ball_obs is not None:
                bx, by = int(round(ball_obs.x)), int(round(ball_obs.y))
                # Outer glowing pulse ring
                cv2.circle(vis, (bx, by), 11, (0, 240, 255), 2, cv2.LINE_AA)
                # Inner crisp white core
                cv2.circle(vis, (bx, by), 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, (bx, by), 5, (10, 10, 10), 1, cv2.LINE_AA)

                # Subtle speed label offset below reticle if moving fast
                if ball_obs.speed_kmh is not None and ball_obs.speed_kmh >= 14.0:
                    spd_txt = f"{ball_obs.speed_kmh:.0f} km/h"
                    cv2.putText(vis, spd_txt, (bx + 14, by + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 240, 255), 1, cv2.LINE_AA)

        # 3. Render 2D Tactical Mini-Radar with Camera Frustum
        if self.tactical_radar is not None and radar_players:
            vis = self.tactical_radar.overlay_on_frame(
                frame_bgr=vis,
                player_points=radar_players,
                ball_point=radar_ball,
                camera_frustum_pts=camera_frustum,
            )

        # 4. Top Telemetry Glassmorphism Scoreboard Bar
        hud_h = 38
        hud_roi = vis[0:hud_h, :]
        hud_tint = np.full_like(hud_roi, (10, 14, 20))
        cv2.addWeighted(hud_tint, 0.90, hud_roi, 0.10, 0, hud_roi)
        cv2.line(vis, (0, hud_h), (w, hud_h), (0, 210, 255), 1)

        mins = int(match_time_sec) // 60
        secs = int(match_time_sec) % 60
        ms = int((match_time_sec - int(match_time_sec)) * 100)
        clock_str = f"TIME: {mins:02d}:{secs:02d}.{ms:02d}"

        fps_str = f"FPS: {fps:.1f} (REAL-TIME)"
        teams_str = f"BMG (White): {min(11, team_a_count)}   |   WOB (Green): {min(11, team_b_count)}"
        ball_status = "TRACKED" if (ball_obs and not ball_obs.is_interpolated) else ("PREDICTED" if ball_obs else "LOST")
        ball_str = f"BALL: {ball_status}"

        locked_count = len(self.jersey_recognizer.locked_numbers) if self.jersey_recognizer else 0
        jersey_str = f"JERSEY LOCKS: {locked_count}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        # Brand title with live indicator
        cv2.circle(vis, (22, 19), 4, (0, 60, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (22, 19), 6, (0, 60, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, "RE:PLAY PRO LIVE", (34, 24), font, 0.52, (0, 225, 255), 2, cv2.LINE_AA)

        cv2.putText(vis, clock_str, (240, 24), font, 0.44, (225, 225, 225), 1, cv2.LINE_AA)
        cv2.putText(vis, teams_str, (415, 24), font, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, ball_str, (685, 24), font, 0.44, (0, 240, 255) if ball_status == "TRACKED" else (0, 165, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, jersey_str, (845, 24), font, 0.44, (0, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, fps_str, (w - 200, 24), font, 0.44, (0, 255, 130), 1, cv2.LINE_AA)

        return vis
