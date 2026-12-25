"""Tactical feature visualizer, audits, broadcast overlay, and top-down animation (Stage 9)."""

from __future__ import annotations
import json
import math
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.spatial import ConvexHull

from replay.schemas.tactics import (
    ActionActorAttribution,
    EventTacticalSnapshot,
    PlayerIdentityMap,
    TacticalFrame,
)
from replay.gamestate.visualizer import PitchTopDownRenderer
from replay.tactics.geometry import compute_bounded_voronoi, polygon_area

logger = logging.getLogger("tactics_visualizer")

# Modern dark aesthetic palette (BGR)
COLOR_BG = (42, 23, 15)           # #0f172a (slate-900)
COLOR_CARD = (59, 41, 30)         # #1e293b (slate-800)
COLOR_CARD_BORDER = (105, 85, 71) # #475569 (slate-600)
COLOR_TEXT_PRIMARY = (255, 255, 255)
COLOR_TEXT_MUTED = (160, 160, 160)

COLOR_TEAM_A = (255, 170, 0)      # Cyan/Blue #00aaff in BGR
COLOR_TEAM_B = (30, 70, 240)      # Bright Red/Orange #f0461e in BGR
COLOR_BALL = (0, 255, 0)          # Green
COLOR_CONTROLLER = (0, 255, 255)  # Yellow
COLOR_LANE_OPEN = (0, 220, 100)   # Greenish lane
COLOR_LANE_BLOCKED = (0, 0, 220)  # Red blocked lane


class TacticalVisualizer:
    """Renders visual validation artifacts and audit panels for Stage 9 tactical features."""

    def __init__(
        self,
        output_dir: Path,
        tactical_frames: List[TacticalFrame],
        video_path: Optional[str] = "data/test/sample_match.mp4",
        tracks_path: Optional[str] = "outputs/sample_match/tracking/tracks.jsonl",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames = tactical_frames
        self.video_path = video_path
        self.tracks_path = tracks_path
        self._track_bboxes_cache: Optional[Dict[Tuple[int, int], Dict[str, float]]] = None

        # Derive video fps dynamically
        fps = 25.0
        if video_path and Path(video_path).exists():
            try:
                cap = cv2.VideoCapture(str(video_path))
                if cap.isOpened():
                    v_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    if v_fps > 0:
                        fps = v_fps
                cap.release()
            except Exception:
                pass
        if fps == 25.0 and len(tactical_frames) >= 2 and tactical_frames[-1].timestamp_ms > tactical_frames[0].timestamp_ms:
            dt = (tactical_frames[-1].timestamp_ms - tactical_frames[0].timestamp_ms) / max(1, len(tactical_frames) - 1)
            if dt > 0:
                fps = round(1000.0 / dt, 2)
        self.fps = fps

    def _load_track_bboxes(self) -> Dict[Tuple[int, int], Dict[str, float]]:
        """Load bounding boxes for (frame_id, track_id) from tracks.jsonl."""
        if self._track_bboxes_cache is not None:
            return self._track_bboxes_cache

        cache = {}
        if self.tracks_path and Path(self.tracks_path).exists():
            try:
                with open(self.tracks_path, "r", encoding="utf-8") as f:
                    for line in f:
                        data = json.loads(line)
                        fid = data.get("frame_id")
                        for t in data.get("tracks", []):
                            tid = t.get("track_id")
                            bbox = t.get("bbox")
                            if fid is not None and tid is not None and bbox:
                                cache[(fid, tid)] = bbox
            except Exception as e:
                logger.warning(f"Failed to load track bounding boxes: {e}")

        self._track_bboxes_cache = cache
        return cache

    def _get_video_crop(
        self,
        frame_id: int,
        bbox: Optional[Dict[str, float]],
        target_size: Tuple[int, int] = (100, 130),
    ) -> np.ndarray:
        """Extract a crop of the player from the video frame or return placeholder card."""
        crop_w, crop_h = target_size
        fallback = np.full((crop_h, crop_w, 3), (60, 42, 32), dtype=np.uint8)
        cv2.putText(fallback, f"F{frame_id}", (15, crop_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_TEXT_MUTED, 1)

        if not self.video_path or not Path(self.video_path).exists() or bbox is None:
            return fallback

        try:
            cap = cv2.VideoCapture(self.video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None:
                return fallback

            h, w = frame.shape[:2]
            x1 = bbox.get("x1", 0)
            y1 = bbox.get("y1", 0)
            x2 = bbox.get("x2", 0)
            y2 = bbox.get("y2", 0)

            # Add 25% margin around bbox
            bw = x2 - x1
            bh = y2 - y1
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            margin = 0.25
            nw = bw * (1.0 + margin)
            nh = bh * (1.0 + margin)

            ix1 = max(0, int(round(cx - nw / 2.0)))
            iy1 = max(0, int(round(cy - nh / 2.0)))
            ix2 = min(w, int(round(cx + nw / 2.0)))
            iy2 = min(h, int(round(cy + nh / 2.0)))

            if ix2 > ix1 and iy2 > iy1:
                crop = frame[iy1:iy2, ix1:ix2]
                return cv2.resize(crop, (crop_w, crop_h))
            return fallback
        except Exception:
            return fallback

    # -------------------------------------------------------------------------
    # 1. Pressure Audit (Clarified Player Pressure vs Controller Pressure)
    # -------------------------------------------------------------------------
    def generate_pressure_audit(self) -> Path:
        """Render 5-panel audit: low, medium, high, touchline, multi-opponent pressure."""
        out_path = self.output_dir / "pressure_audit.jpg"

        # Explicitly selected true representative frames and subject tracks:
        # Panel 1: Low pressure (F000, T11: open pitch, opp dist > 18m, score 0.000)
        # Panel 2: Medium pressure (F022, Controller T30: opp dist 3.43m, closing 1, score 0.461)
        # Panel 3: High pressure (F002, T25: opponent T23 at 0.40m, score 0.765)
        # Panel 4: Touchline pressure (F022, T23: touchline dist 0.81m < 1m, penalty 0.10, score 0.461)
        # Panel 5: Multi-opponent pressure (F345, T96: 3 opponents <= 1.5m [T114 @ 0.22m, T106 @ 1.04m, T118 @ 1.41m], score 0.995)
        cases = [
            {"fid": 0, "track_id": 11, "title": "LOW PRESSURE (Open Pitch, Opp Dist > 18m)"},
            {"fid": 22, "track_id": 30, "title": "MEDIUM PRESSURE (Ball Carrier T30)"},
            {"fid": 2, "track_id": 25, "title": "HIGH PRESSURE (Opponent at 0.40m)"},
            {"fid": 22, "track_id": 23, "title": "TOUCHLINE-RESTRICTED (Dist 0.81m < 1m)"},
            {"fid": 345, "track_id": 96, "title": "MULTI-OPPONENT (3 Opponents <= 1.5m)"},
        ]

        canvas_w = 1600
        canvas_h = 950
        canvas = np.full((canvas_h, canvas_w, 3), COLOR_BG, dtype=np.uint8)

        # Main Header
        cv2.putText(canvas, "RE:PLAY STAGE 9 - DECOMPOSED SPATIAL PRESSURE AUDIT", (40, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Disambiguated Semantic Layers: (A) Per-Player Tactical Pressure vs (B) Contextual Ball Controller Pressure",
                    (40, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        card_w = 295
        card_h = 820

        for col_idx, case in enumerate(cases):
            x0 = 40 + col_idx * (card_w + 15)
            y0 = 105

            fid = case["fid"]
            target_tid = case["track_id"]
            title = case["title"]

            tf = self.frames[min(fid, len(self.frames) - 1)]

            # Locate subject player features
            subj_feat = tf.per_player_features.get(target_tid)
            if not subj_feat and tf.per_player_features:
                subj_feat = list(tf.per_player_features.values())[0]
                target_tid = subj_feat.track_id

            p_press = subj_feat.pressure if subj_feat else None
            p_score = p_press.pressure_score if p_press else 0.0
            p_qual = p_press.pressure_quality.value if p_press else "UNAVAILABLE"
            p_intensity = p_press.pressure_intensity.value if (p_press and hasattr(p_press, "pressure_intensity")) else (
                "HIGH" if p_score >= 0.60 else ("MEDIUM" if p_score >= 0.25 else "LOW")
            )

            # Controller pressure context
            is_player_controlled = (tf.possession_state == "PLAYER_CONTROLLED")
            ctrl_tid = tf.possessing_player_track_id

            # Main Card Box
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w, y0 + card_h), COLOR_CARD, -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w, y0 + card_h), COLOR_CARD_BORDER, 1)

            # Sub-card header
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w, y0 + 64), (65, 48, 38), -1)
            cv2.putText(canvas, f"Panel {col_idx+1}: F{tf.frame_id:03d} ({tf.timestamp_ms/1000:.2f}s)",
                        (x0 + 12, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_CONTROLLER, 1, cv2.LINE_AA)
            cv2.putText(canvas, title[:30], (x0 + 12, y0 + 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)

            # Render Mini Radar / Local Pitch Inset (270 x 200)
            inset_w, inset_h = card_w - 24, 200
            inset_x, inset_y = x0 + 12, y0 + 75
            inset = np.full((inset_h, inset_w, 3), (35, 25, 20), dtype=np.uint8)
            cv2.rectangle(inset, (0, 0), (inset_w - 1, inset_h - 1), COLOR_CARD_BORDER, 1)

            # Draw local radar centered on subject player
            rcx, rcy = inset_w // 2, inset_h // 2
            m_to_px = 12.0  # 12 px per meter

            # Draw concentric distance rings (2m, 3m, 5m)
            for r_m, r_col in [(2.0, (80, 80, 220)), (3.0, (70, 150, 220)), (5.0, (100, 100, 100))]:
                cv2.circle(inset, (rcx, rcy), int(r_m * m_to_px), r_col, 1, cv2.LINE_AA)

            # Draw nearby opponents
            if subj_feat:
                opp_team = "TEAM_B" if subj_feat.team_label == "TEAM_A" else "TEAM_A"
                for opp_tid, opp_f in tf.per_player_features.items():
                    if opp_f.team_label == opp_team:
                        dx = opp_f.x - subj_feat.x
                        dy = opp_f.y - subj_feat.y
                        opx = int(round(rcx + dx * m_to_px))
                        opy = int(round(rcy - dy * m_to_px))
                        if 0 <= opx < inset_w and 0 <= opy < inset_h:
                            cv2.circle(inset, (opx, opy), 5, COLOR_TEAM_B if opp_team == "TEAM_B" else COLOR_TEAM_A, -1, cv2.LINE_AA)
                            cv2.putText(inset, f"T{opp_tid}", (opx + 4, opy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.30, COLOR_TEXT_MUTED, 1)

            # Draw subject player at center
            cv2.circle(inset, (rcx, rcy), 7, COLOR_CONTROLLER, -1, cv2.LINE_AA)
            cv2.circle(inset, (rcx, rcy), 7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(inset, f"T{target_tid}", (rcx - 12, rcy - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)

            # Blit inset
            canvas[inset_y:inset_y + inset_h, inset_x:inset_x + inset_w] = inset

            # Metrics text rows
            lines = [
                f"SUBJECT: T{target_tid} ({subj_feat.team_label if subj_feat else 'N/A'})",
                f"PLAYER PRESSURE SCORE: {p_score:.3f}",
                f"PRESSURE INTENSITY: {p_intensity}",
                f"PRESSURE QUALITY: {p_qual}",
                "-" * 28,
                f"Possession: {tf.possession_state}",
                f"Controller Track: T{ctrl_tid}" if is_player_controlled and ctrl_tid else "Controller: UNRESOLVED / N/A",
                f"CONTROLLER PRESSURE: {tf.controller_pressure.pressure_score:.3f}" if (is_player_controlled and tf.controller_pressure and target_tid == ctrl_tid) else "CONTROLLER PRESSURE: N/A",
                "-" * 28,
                f"Nearest Opponent: {p_press.nearest_opponent_distance:.2f}m" if p_press and p_press.nearest_opponent_distance else "Nearest Opponent: N/A",
                f"Opponents <= 2m: {p_press.pressure_count_2m if p_press else 0}",
                f"Opponents <= 3m: {p_press.pressure_count_3m if p_press else 0}",
                f"Opponents <= 5m: {p_press.pressure_count_5m if p_press else 0}",
                f"Closing Opponents: {p_press.closing_opponent_count if p_press else 0}",
                f"Closing Speed: {p_press.closing_speed_mps:.2f} m/s" if p_press and p_press.closing_speed_mps else "Closing Speed: 0.00 m/s",
                f"Escape Angle: {p_press.escape_angle_deg:.1f} deg" if p_press and p_press.escape_angle_deg else "Escape Angle: N/A",
                f"Touchline Dist: {subj_feat.touchline_distance_m:.2f}m (penalty: {p_press.details.get('boundary_penalty', 0.0):.2f})" if subj_feat and p_press else "Touchline Dist: N/A",
                "-" * 28,
                f"Ball Observed: {tf.ball_state.get('is_observed')}",
                f"Coverage Quality: {tf.global_features.coverage_quality.value}",
            ]

            cur_y = inset_y + inset_h + 18
            for l in lines:
                if "PLAYER PRESSURE SCORE:" in l:
                    cv2.putText(canvas, l, (x0 + 12, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1, cv2.LINE_AA)
                elif "PRESSURE INTENSITY:" in l:
                    col_int = (0, 100, 255) if "HIGH" in l else ((0, 200, 255) if "MEDIUM" in l else COLOR_TEXT_MUTED)
                    cv2.putText(canvas, l, (x0 + 12, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_int, 1, cv2.LINE_AA)
                elif "CONTROLLER PRESSURE:" in l:
                    col_p = COLOR_CONTROLLER if "N/A" not in l else COLOR_TEXT_MUTED
                    cv2.putText(canvas, l, (x0 + 12, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_p, 1, cv2.LINE_AA)
                elif l.startswith("-"):
                    cv2.putText(canvas, l, (x0 + 12, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.33, COLOR_CARD_BORDER, 1)
                else:
                    cv2.putText(canvas, l, (x0 + 12, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                cur_y += 22

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Saved pressure audit to {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 2. Passing Lane Audit (True Spatial Geometry with ±0.5m Corridor)
    # -------------------------------------------------------------------------
    def generate_passing_lane_audit(self) -> Path:
        """Render multi-panel audit of candidate passing lanes and corridor geometry."""
        out_path = self.output_dir / "passing_lane_audit.jpg"
        canvas_w = 1600
        canvas_h = 1000
        canvas = np.full((canvas_h, canvas_w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY STAGE 9 - PASSING LANE SPATIAL GEOMETRY AUDIT", (40, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Top-Down Corridor Evaluation (Total Corridor Width = 1.0m, Radius = 0.5m, Ground Interceptor Clearance)",
                    (40, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Representative frames with active controller and passing lanes: F022, F052, F300
        sample_fids = [22, 52, 300]
        col_w = 490

        for col_idx, fid in enumerate(sample_fids):
            x0 = 40 + col_idx * (col_w + 25)
            y0 = 105

            tf = self.frames[min(fid, len(self.frames) - 1)]
            ctrl_tid = tf.possessing_player_track_id
            ctrl_feat = tf.per_player_features.get(ctrl_tid) if ctrl_tid else None

            # Render Pitch Top-Down Canvas for this frame
            pitch_w, pitch_h = col_w, 420
            pv = PitchTopDownRenderer((pitch_w, pitch_h))
            pitch_img = pv.render_base_pitch()

            # 1. Draw Passing Lanes and Corridors
            if ctrl_feat and tf.candidate_passing_lanes:
                cx_m, cy_m = ctrl_feat.x, ctrl_feat.y
                c_px, c_py = pv.pitch_to_canvas(cx_m, cy_m)

                for lane in tf.candidate_passing_lanes:
                    rec_feat = tf.per_player_features.get(lane.receiver_track_id)
                    if not rec_feat:
                        continue
                    rx_m, ry_m = rec_feat.x, rec_feat.y
                    r_px, r_py = pv.pitch_to_canvas(rx_m, ry_m)

                    # Compute ±0.5m corridor polygon
                    dx = rx_m - cx_m
                    dy = ry_m - cy_m
                    dist = math.hypot(dx, dy)
                    if dist > 1e-4:
                        nx = -dy / dist * 0.5  # half-width = 0.5m
                        ny = dx / dist * 0.5

                        p1 = pv.pitch_to_canvas(cx_m + nx, cy_m + ny)
                        p2 = pv.pitch_to_canvas(rx_m + nx, ry_m + ny)
                        p3 = pv.pitch_to_canvas(rx_m - nx, ry_m - ny)
                        p4 = pv.pitch_to_canvas(cx_m - nx, cy_m - ny)

                        corridor_pts = np.array([p1, p2, p3, p4], dtype=np.int32)
                        lane_col = COLOR_LANE_BLOCKED if lane.line_blocked else COLOR_LANE_OPEN

                        # Translucent corridor fill
                        overlay = pitch_img.copy()
                        cv2.fillPoly(overlay, [corridor_pts], lane_col)
                        cv2.addWeighted(overlay, 0.22, pitch_img, 0.78, 0, pitch_img)

                        # Corridor boundary lines
                        cv2.polylines(pitch_img, [corridor_pts], True, lane_col, 1, cv2.LINE_AA)

                        # Center passing trajectory
                        cv2.line(pitch_img, (c_px, c_py), (r_px, r_py), lane_col, 1, cv2.LINE_AA)

            # 2. Draw Players
            for tid, feat in tf.per_player_features.items():
                px, py = pv.pitch_to_canvas(feat.x, feat.y)
                is_controller = (tid == ctrl_tid)
                is_receiver = any(l.receiver_track_id == tid for l in tf.candidate_passing_lanes)
                col = COLOR_TEAM_A if feat.team_label == "TEAM_A" else COLOR_TEAM_B

                if is_controller:
                    cv2.circle(pitch_img, (px, py), 13, COLOR_CONTROLLER, 2, cv2.LINE_AA)
                if is_receiver:
                    cv2.circle(pitch_img, (px, py), 11, (255, 255, 255), 1, cv2.LINE_AA)

                cv2.circle(pitch_img, (px, py), 6, col, -1, cv2.LINE_AA)
                cv2.putText(pitch_img, str(tid), (px - 5, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)

            # 3. Draw Ball
            if tf.ball_x is not None and tf.ball_y is not None:
                bx, by = pv.pitch_to_canvas(tf.ball_x, tf.ball_y)
                cv2.circle(pitch_img, (bx, by), 5, COLOR_BALL, -1, cv2.LINE_AA)
                cv2.circle(pitch_img, (bx, by), 6, (0, 0, 0), 1, cv2.LINE_AA)

            # Blit Pitch Image into Canvas
            canvas[y0:y0 + pitch_h, x0:x0 + col_w] = pitch_img
            cv2.rectangle(canvas, (x0, y0), (x0 + col_w, y0 + pitch_h), COLOR_CARD_BORDER, 1)

            # Card Box below Pitch for Lane Details
            table_y = y0 + pitch_h + 10
            table_h = canvas_h - table_y - 20
            cv2.rectangle(canvas, (x0, table_y), (x0 + col_w, table_y + table_h), COLOR_CARD, -1)
            cv2.rectangle(canvas, (x0, table_y), (x0 + col_w, table_y + table_h), COLOR_CARD_BORDER, 1)

            # Header info
            cv2.putText(canvas, f"Frame F{tf.frame_id:03d} ({tf.timestamp_ms/1000:.2f}s) | Controller T{ctrl_tid}",
                        (x0 + 15, table_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_CONTROLLER, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Possession: {tf.possession_state} | Total Candidate Lanes: {len(tf.candidate_passing_lanes)}",
                        (x0 + 15, table_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

            # List Candidate Lanes
            cur_y = table_y + 75
            for l_idx, lane in enumerate(tf.candidate_passing_lanes[:5]):
                stat_col = COLOR_LANE_BLOCKED if lane.line_blocked else COLOR_LANE_OPEN
                stat_str = "BLOCKED" if lane.line_blocked else "CLEAR"

                cv2.rectangle(canvas, (x0 + 10, cur_y), (x0 + col_w - 10, cur_y + 64), (45, 32, 24), -1)
                cv2.rectangle(canvas, (x0 + 10, cur_y), (x0 + col_w - 10, cur_y + 64), stat_col, 1)

                cv2.putText(canvas, f"Option {l_idx+1}: -> T{lane.receiver_track_id:02d} [{stat_str}]",
                            (x0 + 18, cur_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, stat_col, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Pass Dist: {lane.pass_distance_m:.1f}m | Interceptor Dist: {lane.nearest_interceptor_distance_to_lane:.2f}m",
                            (x0 + 18, cur_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Blocked: {lane.line_blocked} (Corridor Width = 1.0m, Radius = 0.5m)",
                            (x0 + 18, cur_y + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

                cur_y += 72

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Saved passing lane audit to {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 3. Space Control Audit (Bounded Voronoi Partitions)
    # -------------------------------------------------------------------------
    def generate_space_control_audit(self) -> Path:
        """Render pitch Voronoi partition contact sheet showing visible player control areas."""
        out_path = self.output_dir / "space_control_audit.jpg"
        canvas_w = 1600
        canvas_h = 960
        canvas = np.full((canvas_h, canvas_w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY STAGE 9 - GEOMETRIC SPACE CONTROL AUDIT (VORONOI CELLS)", (40, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Bounded Voronoi Partitions Clipped to 105m x 68m Boundary (Partition Areas Sum to Pitch Area 7,140 m2)",
                    (40, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        sample_fids = [22, 172, 451, 680]
        positions = [(40, 105), (820, 105), (40, 525), (820, 525)]
        pw, ph = 740, 395

        for fid, (px, py) in zip(sample_fids, positions):
            tf = self.frames[min(fid, len(self.frames) - 1)]
            pv = PitchTopDownRenderer((pw, ph))
            pitch_img = pv.render_base_pitch()

            # Gather player coordinates for Voronoi computation
            player_list = list(tf.per_player_features.values())
            if len(player_list) >= 2:
                pts = np.array([[p.x, p.y] for p in player_list], dtype=float)
                cells = compute_bounded_voronoi(pts, -52.5, 52.5, -34.0, 34.0)

                # 1. Draw Voronoi Cells (Light transparent fill + outlines)
                overlay = pitch_img.copy()
                for idx, poly_pts in cells.items():
                    if len(poly_pts) < 3:
                        continue
                    p_feat = player_list[idx]
                    poly_canvas = [pv.pitch_to_canvas(vx, vy) for vx, vy in poly_pts]
                    pts_arr = np.array(poly_canvas, dtype=np.int32)

                    cell_col = COLOR_TEAM_A if p_feat.team_label == "TEAM_A" else COLOR_TEAM_B
                    cv2.fillPoly(overlay, [pts_arr], cell_col)
                    cv2.polylines(pitch_img, [pts_arr], True, (180, 180, 180), 1, cv2.LINE_AA)

                cv2.addWeighted(overlay, 0.28, pitch_img, 0.72, 0, pitch_img)

                # 2. Draw Cell Area Badges and Player Markers
                for idx, poly_pts in cells.items():
                    p_feat = player_list[idx]
                    area_m2 = polygon_area(poly_pts)
                    cx, cy = pv.pitch_to_canvas(p_feat.x, p_feat.y)

                    # Player marker
                    col = COLOR_TEAM_A if p_feat.team_label == "TEAM_A" else COLOR_TEAM_B
                    cv2.circle(pitch_img, (cx, cy), 7, col, -1, cv2.LINE_AA)
                    cv2.circle(pitch_img, (cx, cy), 7, (255, 255, 255), 1, cv2.LINE_AA)

                    # Text area badge
                    txt = f"{int(round(area_m2))}m2"
                    cv2.putText(pitch_img, txt, (cx - 15, cy + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)

            # Draw Ball
            if tf.ball_x is not None and tf.ball_y is not None:
                bcx, bcy = pv.pitch_to_canvas(tf.ball_x, tf.ball_y)
                cv2.circle(pitch_img, (bcx, bcy), 5, COLOR_BALL, -1, cv2.LINE_AA)
                cv2.circle(pitch_img, (bcx, bcy), 6, (0, 0, 0), 1, cv2.LINE_AA)

            # Overlay pitch image into canvas
            canvas[py:py + ph, px:px + pw] = pitch_img
            cv2.rectangle(canvas, (px, py), (px + pw, py + ph), COLOR_CARD_BORDER, 1)

            # Header info banner
            cv2.putText(canvas, f"F{tf.frame_id:03d} ({tf.timestamp_ms/1000:.2f}s) | State: {tf.possession_state} | Visible: {len(tf.per_player_features)} | Coverage: {tf.global_features.coverage_quality.value}",
                        (px + 15, py + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Saved space control audit to {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 4. Team Shape Audit (Spatial Geometry and Metric Corroboration)
    # -------------------------------------------------------------------------
    def generate_team_shape_audit(self) -> Path:
        """Render representative frames showing team centroids, spread, and convex hulls."""
        out_path = self.output_dir / "team_shape_audit.jpg"
        canvas_w = 1600
        canvas_h = 1000
        canvas = np.full((canvas_h, canvas_w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY STAGE 9 - TEAM SHAPE & COMPACTNESS AUDIT", (40, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Top-Down Team Convex Hulls, Centroids, Defensive Lines, Width/Depth Span Brackets",
                    (40, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        sample_fids = [50, 200, 450, 700]
        col_w = 365

        for col_idx, fid in enumerate(sample_fids):
            x0 = 40 + col_idx * (col_w + 20)
            y0 = 105
            tf = self.frames[min(fid, len(self.frames) - 1)]

            # Top Pitch Render (365 x 380)
            pitch_w, pitch_h = col_w, 380
            pv = PitchTopDownRenderer((pitch_w, pitch_h))
            pitch_img = pv.render_base_pitch()

            # Separate players by team
            team_a_pts = [p for p in tf.per_player_features.values() if p.team_label == "TEAM_A"]
            team_b_pts = [p for p in tf.per_player_features.values() if p.team_label == "TEAM_B"]

            # Draw Convex Hulls with translucent fill
            overlay = pitch_img.copy()
            for pts_list, col in [(team_a_pts, COLOR_TEAM_A), (team_b_pts, COLOR_TEAM_B)]:
                if len(pts_list) >= 3:
                    coords = np.array([[p.x, p.y] for p in pts_list], dtype=float)
                    try:
                        hull = ConvexHull(coords)
                        hull_pts = [pv.pitch_to_canvas(coords[v, 0], coords[v, 1]) for v in hull.vertices]
                        hull_arr = np.array(hull_pts, dtype=np.int32)
                        cv2.fillPoly(overlay, [hull_arr], col)
                        cv2.polylines(pitch_img, [hull_arr], True, col, 2, cv2.LINE_AA)
                    except Exception:
                        pass
            cv2.addWeighted(overlay, 0.20, pitch_img, 0.80, 0, pitch_img)

            # Draw Defensive lines if inferable
            if tf.team_a_shape and tf.team_a_shape.defensive_line_x is not None:
                dlx_px, _ = pv.pitch_to_canvas(tf.team_a_shape.defensive_line_x, 0.0)
                cv2.line(pitch_img, (dlx_px, 30), (dlx_px, pitch_h - 30), COLOR_TEAM_A, 1, cv2.LINE_AA)
            if tf.team_b_shape and tf.team_b_shape.defensive_line_x is not None:
                dlx_px, _ = pv.pitch_to_canvas(tf.team_b_shape.defensive_line_x, 0.0)
                cv2.line(pitch_img, (dlx_px, 30), (dlx_px, pitch_h - 30), COLOR_TEAM_B, 1, cv2.LINE_AA)

            # Draw Centroids
            if tf.team_a_shape:
                cax, cay = pv.pitch_to_canvas(tf.team_a_shape.centroid_x, tf.team_a_shape.centroid_y)
                cv2.drawMarker(pitch_img, (cax, cay), COLOR_TEAM_A, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
            if tf.team_b_shape:
                cbx, cby = pv.pitch_to_canvas(tf.team_b_shape.centroid_x, tf.team_b_shape.centroid_y)
                cv2.drawMarker(pitch_img, (cbx, cby), COLOR_TEAM_B, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)

            # Draw Players
            for tid, feat in tf.per_player_features.items():
                cx, cy = pv.pitch_to_canvas(feat.x, feat.y)
                col = COLOR_TEAM_A if feat.team_label == "TEAM_A" else COLOR_TEAM_B
                cv2.circle(pitch_img, (cx, cy), 5, col, -1, cv2.LINE_AA)
                cv2.circle(pitch_img, (cx, cy), 6, (255, 255, 255), 1, cv2.LINE_AA)

            # Draw Ball
            if tf.ball_x is not None and tf.ball_y is not None:
                bcx, bcy = pv.pitch_to_canvas(tf.ball_x, tf.ball_y)
                cv2.circle(pitch_img, (bcx, bcy), 5, COLOR_BALL, -1, cv2.LINE_AA)

            # Blit Pitch Image into Canvas
            canvas[y0:y0 + pitch_h, x0:x0 + col_w] = pitch_img
            cv2.rectangle(canvas, (x0, y0), (x0 + col_w, y0 + pitch_h), COLOR_CARD_BORDER, 1)

            # Bottom Sub-Card for Metrics
            card_y = y0 + pitch_h + 10
            card_box_h = canvas_h - card_y - 20
            cv2.rectangle(canvas, (x0, card_y), (x0 + col_w, card_y + card_box_h), COLOR_CARD, -1)
            cv2.rectangle(canvas, (x0, card_y), (x0 + col_w, card_y + card_box_h), COLOR_CARD_BORDER, 1)

            cv2.putText(canvas, f"Frame F{tf.frame_id:03d} ({tf.timestamp_ms/1000:.2f}s)",
                        (x0 + 15, card_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Coverage: {tf.global_features.coverage_quality.value}",
                        (x0 + 15, card_y + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

            cur_y = card_y + 70
            for sh, team_name, col in [(tf.team_a_shape, "TEAM_A", COLOR_TEAM_A), (tf.team_b_shape, "TEAM_B", COLOR_TEAM_B)]:
                cv2.rectangle(canvas, (x0 + 10, cur_y), (x0 + col_w - 10, cur_y + 195), (48, 34, 25), -1)
                cv2.rectangle(canvas, (x0 + 10, cur_y), (x0 + col_w - 10, cur_y + 195), col, 1)

                cv2.putText(canvas, f"{team_name} Spatial Metrics", (x0 + 18, cur_y + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

                if sh:
                    s_lines = [
                        f"Physical Players: {getattr(sh, 'physical_entity_count', sh.visible_player_count)} (Raw: {getattr(sh, 'raw_track_count', sh.visible_player_count)}, Dup Suppressed: {getattr(sh, 'duplicate_suppressed_count', 0)})",
                        f"Centroid: ({sh.centroid_x:.1f}m, {sh.centroid_y:.1f}m)",
                        f"Width: {sh.width_m:.1f}m | Depth: {sh.depth_m:.1f}m",
                        f"Hull Area: {sh.convex_hull_area_m2:.1f} m2",
                        f"Compactness: {sh.compactness:.2f}m",
                        f"Defensive Line X: {sh.defensive_line_x:.1f}m",
                    ]
                else:
                    s_lines = ["No visible players for team"]

                sy = cur_y + 46
                for sl in s_lines:
                    cv2.putText(canvas, sl, (x0 + 18, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                    sy += 24

                cur_y += 210

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Saved team shape audit to {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 5. Persistent Identity Handoff Audit (Visual Crops & Handoff Distance)
    # -------------------------------------------------------------------------
    def generate_player_identity_audit(
        self,
        identity_map: PlayerIdentityMap,
    ) -> Path:
        """Render multi-track identity merge visual handoff audits with broadcast crops."""
        bboxes = self._load_track_bboxes()

        # Multi-track merged identities (all 9 PROBABLE merges)
        merged_ids = [ident for ident in identity_map.identities if len(ident.track_ids) > 1]

        # Generate paginated pages: Page 1 (Merges 1-5), Page 2 (Merges 6-9)
        pages = [
            (merged_ids[:5], self.output_dir / "player_identity_audit_01.jpg"),
            (merged_ids[5:], self.output_dir / "player_identity_audit_02.jpg"),
            (merged_ids, self.output_dir / "player_identity_audit.jpg"),
        ]

        for id_subset, page_path in pages:
            canvas_w = 1600
            canvas_h = 1000
            canvas = np.full((canvas_h, canvas_w, 3), COLOR_BG, dtype=np.uint8)

            cv2.putText(canvas, "RE:PLAY STAGE 9 - PERSISTENT PLAYER IDENTITY HANDOFF AUDIT", (40, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Visual Verification of Multi-Track Merges (Status: PROBABLE | ReID/Jersey Verification)",
                        (40, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

            row_h = 165
            for idx, ident in enumerate(id_subset[:5]):
                y_row = 105 + idx * (row_h + 12)

                cv2.rectangle(canvas, (40, y_row), (canvas_w - 40, y_row + row_h), COLOR_CARD, -1)
                cv2.rectangle(canvas, (40, y_row), (canvas_w - 40, y_row + row_h), COLOR_CARD_BORDER, 1)

                # Sort member tracks strictly chronologically
                t_frames_map = {t: [f for (f, tr) in bboxes.keys() if tr == t] for t in ident.track_ids}
                sorted_tids = sorted(ident.track_ids, key=lambda t: (min(t_frames_map.get(t, [0])), max(t_frames_map.get(t, [0]))))

                t1 = sorted_tids[0]
                t2 = sorted_tids[1] if len(sorted_tids) > 1 else t1
                t3 = sorted_tids[2] if len(sorted_tids) > 2 else None

                t1_frames = t_frames_map.get(t1, [0])
                t2_frames = t_frames_map.get(t2, [0])
                s1, e1 = min(t1_frames), max(t1_frames)
                s2, e2 = min(t2_frames), max(t2_frames)

                is_overlap = (s2 <= e1)

                if is_overlap:
                    gap_frames = 0
                    overlap_frames = min(e1, e2) - s2 + 1
                    f_rep1 = s2
                    f_rep2 = s2
                    lbl1 = f"T{t1} @ Overlap F{f_rep1}"
                    lbl2 = f"T{t2} @ Overlap F{f_rep2}"
                    rel_type = "DUPLICATE_OVERLAP"
                    rationale = "SIMULTANEOUS_DUPLICATE_TRACK_HYPOTHESIS"
                else:
                    gap_frames = s2 - e1
                    overlap_frames = 0
                    f_rep1 = e1
                    f_rep2 = s2
                    lbl1 = f"Track {t1} @ F{e1}"
                    lbl2 = f"Track {t2} @ F{s2}"
                    rel_type = "NORMAL_HANDOFF"
                    rationale = "SPATIAL_CONTINUITY_WITHOUT_REID_CORROBORATION"

                bbox1 = bboxes.get((f_rep1, t1))
                bbox2 = bboxes.get((f_rep2, t2))

                crop1 = self._get_video_crop(f_rep1, bbox1, target_size=(105, 135))
                crop2 = self._get_video_crop(f_rep2, bbox2, target_size=(105, 135))

                # Display Crop 1 (earlier track)
                cx1, cy1 = 60, y_row + 15
                canvas[cy1:cy1 + 135, cx1:cx1 + 105] = crop1
                cv2.rectangle(canvas, (cx1, cy1), (cx1 + 105, cy1 + 135), COLOR_CARD_BORDER, 1)
                cv2.putText(canvas, lbl1, (cx1 - 5, cy1 + 150), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_CONTROLLER, 1)

                # Display Handoff / Overlap Arrow
                arrow_x = cx1 + 120
                arr_col = (0, 220, 255) if is_overlap else (0, 255, 120)
                cv2.arrowedLine(canvas, (arrow_x, y_row + 80), (arrow_x + 65, y_row + 80), arr_col, 2, cv2.LINE_AA, tipLength=0.3)
                cv2.putText(canvas, "OVERLAP" if is_overlap else "HANDOFF", (arrow_x + 4, y_row + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.30, arr_col, 1)

                # Display Crop 2 (later track)
                cx2 = arrow_x + 85
                cy2 = cy1
                canvas[cy2:cy2 + 135, cx2:cx2 + 105] = crop2
                cv2.rectangle(canvas, (cx2, cy2), (cx2 + 105, cy2 + 135), COLOR_CARD_BORDER, 1)
                cv2.putText(canvas, lbl2, (cx2 - 5, cy2 + 150), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_CONTROLLER, 1)

                # Information Block on the Right
                info_x = cx2 + 130
                pw_ev = ident.evidence.get("pairwise_evidence", [{}])[0] if ident.evidence else {}
                jump_m = pw_ev.get("spatial_jump_m", 0.0)
                spd_mps = pw_ev.get("implied_speed_mps", 0.0)

                tracks_str = f"T{t1} (F{s1}-F{e1}) -> T{t2} (F{s2}-F{e2})"
                if t3 is not None:
                    t3_frames = t_frames_map.get(t3, [0])
                    s3, e3 = min(t3_frames), max(t3_frames)
                    tracks_str += f" -> T{t3} (F{s3}-F{e3})"

                lines = [
                    f"Persistent Identity: {ident.persistent_player_id} | Team: {ident.team_label} | Merge Status: {ident.status.value}",
                    f"Chronological Order: {tracks_str} (Total: {len(ident.track_ids)})",
                    f"Temporal Relations: GAP: {gap_frames} frames | OVERLAP: {overlap_frames} frames | Relation: {rel_type}",
                    f"Spatial Evidence: Distance: {jump_m:.2f}m | Implied Velocity: {spd_mps:.2f} m/s",
                    f"ReID Cosine Evidence: UNAVAILABLE (Protected: remain PROBABLE)",
                    f"Jersey OCR Evidence: UNAVAILABLE (No contradiction)",
                    f"Merge Decision Rationale: {rationale}",
                ]

                ly = y_row + 22
                for l in lines:
                    if "Merge Status:" in l:
                        cv2.putText(canvas, l, (info_x, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)
                    elif "OVERLAP:" in l or "GAP:" in l:
                        cv2.putText(canvas, l, (info_x, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 220, 100), 1, cv2.LINE_AA)
                    elif "ReID" in l or "Jersey" in l:
                        cv2.putText(canvas, l, (info_x, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
                    else:
                        cv2.putText(canvas, l, (info_x, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.37, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                    ly += 20

            cv2.imwrite(str(page_path), canvas)
            logger.info(f"Saved player identity audit to {page_path}")

        return self.output_dir / "player_identity_audit.jpg"

    # -------------------------------------------------------------------------
    # 6. Action Actor Attribution Audit (Stage 7 Provenance & Pre-Action Sequences)
    # -------------------------------------------------------------------------
    def generate_actor_attribution_audit(
        self,
        attributions: List[ActionActorAttribution],
    ) -> Path:
        """Render complete provenance table plus pre-action visual sequences for F022, F052, F300."""
        out_path = self.output_dir / "action_actor_attribution_audit.jpg"
        bboxes = self._load_track_bboxes()

        canvas_w = 1600
        canvas_h = 1100
        canvas = np.full((canvas_h, canvas_w, 3), COLOR_BG, dtype=np.uint8)

        # Header
        cv2.putText(canvas, "RE:PLAY STAGE 9 - ACTION ACTOR ATTRIBUTION & PROVENANCE AUDIT", (40, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Preservation of Frozen Stage 7 Event Team Uncertainty & Pre-Event Possession Verification",
                    (40, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Table Header
        headers = [
            "Event ID", "Frame", "Action", "Status",
            "Stage 7 Team", "Stage 7 Mapping", "Local Context Team",
            "Actor", "Attribution Status", "Decision Rationale"
        ]
        col_x = [40, 150, 230, 330, 430, 560, 740, 900, 1030, 1200]
        y0 = 120

        cv2.rectangle(canvas, (35, y0 - 20), (canvas_w - 35, y0 + 15), (70, 50, 40), -1)
        for h, x in zip(headers, col_x):
            cv2.putText(canvas, h, (x, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

        # Rows for all 13 operational actions
        cur_y = y0 + 36
        for attr in attributions:
            bg_col = (48, 35, 26) if cur_y % 2 == 0 else (40, 28, 20)
            cv2.rectangle(canvas, (35, cur_y - 16), (canvas_w - 35, cur_y + 14), bg_col, -1)

            st7_team = attr.stage7_team_label or "null"
            st7_stat = attr.stage7_team_mapping_status or "UNMAPPED"
            loc_team = attr.local_context_team or "null"
            actor_str = f"T{attr.actor_track_id:02d}" if attr.actor_track_id else "null"

            stat_col = (0, 220, 100) if attr.attribution_status.value == "CONFIRMED" else (
                (0, 200, 255) if attr.attribution_status.value == "PROBABLE" else (
                    (0, 165, 255) if attr.attribution_status.value == "TEAM_ONLY" else (0, 0, 255)
                )
            )

            cv2.putText(canvas, attr.event_id, (col_x[0], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"F{attr.frame_id:03d}", (col_x[1], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(canvas, attr.action_class, (col_x[2], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, attr.evidence.get("operational_status", "REVIEW"), (col_x[3], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1, cv2.LINE_AA)

            # Stage 7 Team vs Local context team
            st7_col = COLOR_TEAM_A if st7_team == "TEAM_A" else (COLOR_TEAM_B if st7_team == "TEAM_B" else (0, 120, 255))
            cv2.putText(canvas, st7_team, (col_x[4], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, st7_col, 1, cv2.LINE_AA)
            cv2.putText(canvas, st7_stat[:15], (col_x[5], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(canvas, loc_team, (col_x[6], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)

            # Actor & Status
            cv2.putText(canvas, actor_str, (col_x[7], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_CONTROLLER if attr.actor_track_id else COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(canvas, attr.attribution_status.value, (col_x[8], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, stat_col, 1, cv2.LINE_AA)

            rationale = attr.evidence.get("decision_rationale", "")
            cv2.putText(canvas, rationale[:42], (col_x[9], cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.32, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

            cur_y += 28

        # Bottom Section: Visual Pre-Action Temporal Strips for F022, F052, F300
        sec_y = cur_y + 20
        cv2.putText(canvas, "PRE-ACTION VISUAL VERIFICATION STRIPS (-0.40s, -0.20s, Event Frame 0.00s, +0.20s)",
                    (40, sec_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_CONTROLLER, 1, cv2.LINE_AA)

        seq_events = [
            ("act_b_0001", 22, 30, "F022 DRIVE -> Actor T30 (CONFIRMED)"),
            ("act_b_0002", 52, 30, "F052 PASS -> Actor T30 (CONFIRMED)"),
            ("act_b_0005", 300, 88, "F300 PASS -> Actor T88 (CONFIRMED)"),
        ]

        strip_y = sec_y + 15
        strip_h = 135
        for ev_idx, (eid, efid, actor_tid, ev_title) in enumerate(seq_events):
            y_base = strip_y + ev_idx * (strip_h + 10)
            cv2.rectangle(canvas, (40, y_base), (canvas_w - 40, y_base + strip_h), COLOR_CARD, -1)
            cv2.rectangle(canvas, (40, y_base), (canvas_w - 40, y_base + strip_h), COLOR_CARD_BORDER, 1)

            cv2.putText(canvas, ev_title, (55, y_base + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_CONTROLLER, 1, cv2.LINE_AA)

            # Sample 4 time steps: -0.40s, -0.20s, 0.0s, +0.20s
            sample_offsets = [-10, -5, 0, 5]
            step_w = 340
            for s_idx, off in enumerate(sample_offsets):
                s_fid = max(0, min(len(self.frames) - 1, efid + off))
                x_step = 55 + s_idx * (step_w + 25)
                y_step = y_base + 32

                bbox = bboxes.get((s_fid, actor_tid))
                crop = self._get_video_crop(s_fid, bbox, target_size=(70, 90))

                # Blit player crop
                canvas[y_step:y_step + 90, x_step:x_step + 70] = crop
                cv2.rectangle(canvas, (x_step, y_step), (x_step + 70, y_step + 90), COLOR_CARD_BORDER, 1)

                # Step metadata
                s_tf = self.frames[s_fid]
                s_feat = s_tf.per_player_features.get(actor_tid)
                dist_to_ball = s_feat.distance_to_ball if s_feat else None

                t_lbl = f"{off*0.040:+.2f}s (F{s_fid:03d})"
                cv2.putText(canvas, t_lbl, (x_step + 80, y_step + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"State: {s_tf.possession_state[:16]}", (x_step + 80, y_step + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Ball Dist: {dist_to_ball:.2f}m" if dist_to_ball is not None else "Ball Dist: N/A",
                            (x_step + 80, y_step + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 220, 255) if dist_to_ball and dist_to_ball <= 1.5 else COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Actor: T{actor_tid}", (x_step + 80, y_step + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_CONTROLLER, 1, cv2.LINE_AA)

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Saved actor attribution audit to {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 7. Event Tactical Snapshot Audit (Spatial Pitch Insets)
    # -------------------------------------------------------------------------
    def generate_event_snapshot_audit(
        self,
        snapshots: List[EventTacticalSnapshot],
    ) -> Path:
        """Render multi-timestamp snapshot panels (-1.0s, -0.5s, 0.0s, +0.5s) for representative events."""
        out_path = self.output_dir / "event_tactical_snapshot_audit.jpg"
        canvas_w = 1600
        canvas_h = 1050
        canvas = np.full((canvas_h, canvas_w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY STAGE 9 - EVENT TACTICAL SNAPSHOT AUDIT", (40, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Contextual Spatial Situation Around Operational Actions (-1.0s, -0.5s, event frame, +0.5s)",
                    (40, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Selected events: F022, F052, F300, F680
        chosen_events = [s for s in snapshots if s.event_frame in (22, 52, 300, 680)]
        if len(chosen_events) < 4:
            chosen_events = snapshots[:4]

        row_h = 220
        for row_idx, snap in enumerate(chosen_events[:4]):
            y_base = 105 + row_idx * (row_h + 10)
            cv2.rectangle(canvas, (40, y_base), (canvas_w - 40, y_base + row_h), COLOR_CARD, -1)
            cv2.rectangle(canvas, (40, y_base), (canvas_w - 40, y_base + row_h), COLOR_CARD_BORDER, 1)

            # Row title
            actor_tid = snap.actor_attribution.actor_track_id
            st7_team = snap.stage7_team_label or "null"
            cv2.putText(canvas, f"Event {snap.event_id}: {snap.action_class} (F{snap.event_frame:03d} @ {snap.event_timestamp_ms/1000:.2f}s) | Stage 7 Team: {st7_team} | Local: {snap.local_context_team or 'null'} | Actor: T{actor_tid or 'null'} [{snap.actor_attribution.attribution_status.value}]",
                        (55, y_base + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_CONTROLLER, 1, cv2.LINE_AA)

            sub_w = 350
            pitch_sub_h = 120
            for s_idx, sub in enumerate(snap.snapshots[:4]):
                x_sub = 55 + s_idx * (sub_w + 25)
                y_sub = y_base + 32

                sub_fid = sub["frame_id"]
                sub_tf = self.frames[min(sub_fid, len(self.frames) - 1)]

                # Mini Pitch Canvas
                pv = PitchTopDownRenderer((sub_w, pitch_sub_h))
                pitch_img = pv.render_base_pitch()

                # Draw Players
                ctrl_id = sub_tf.possessing_player_track_id
                for tid, feat in sub_tf.per_player_features.items():
                    px, py = pv.pitch_to_canvas(feat.x, feat.y)
                    is_c = (tid == ctrl_id)
                    col = COLOR_TEAM_A if feat.team_label == "TEAM_A" else COLOR_TEAM_B
                    if is_c:
                        cv2.circle(pitch_img, (px, py), 9, COLOR_CONTROLLER, 2, cv2.LINE_AA)
                    cv2.circle(pitch_img, (px, py), 4, col, -1, cv2.LINE_AA)

                # Draw Lanes if controller exists
                if ctrl_id and sub_tf.candidate_passing_lanes:
                    c_feat = sub_tf.per_player_features.get(ctrl_id)
                    if c_feat:
                        cx, cy = pv.pitch_to_canvas(c_feat.x, c_feat.y)
                        for l in sub_tf.candidate_passing_lanes[:3]:
                            rf = sub_tf.per_player_features.get(l.receiver_track_id)
                            if rf:
                                rx, ry = pv.pitch_to_canvas(rf.x, rf.y)
                                l_col = COLOR_LANE_BLOCKED if l.line_blocked else COLOR_LANE_OPEN
                                cv2.line(pitch_img, (cx, cy), (rx, ry), l_col, 1, cv2.LINE_AA)

                # Draw Ball
                if sub_tf.ball_x is not None and sub_tf.ball_y is not None:
                    bx, by = pv.pitch_to_canvas(sub_tf.ball_x, sub_tf.ball_y)
                    cv2.circle(pitch_img, (bx, by), 4, COLOR_BALL, -1, cv2.LINE_AA)

                # Blit pitch into canvas
                canvas[y_sub:y_sub + pitch_sub_h, x_sub:x_sub + sub_w] = pitch_img
                cv2.rectangle(canvas, (x_sub, y_sub), (x_sub + sub_w, y_sub + pitch_sub_h), COLOR_CARD_BORDER, 1)

                # Sub text badge
                p_score = f"{sub['pressure_score']:.2f}" if sub['pressure_score'] is not None else "N/A"
                cv2.putText(canvas, f"T {sub['offset_s']:+4.1f}s (F{sub_fid:03d}) | State: {sub['possession_state'][:15]}",
                            (x_sub, y_sub + pitch_sub_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Ctrl: T{ctrl_id or 'None'} | Press: {p_score} | Options: {sub['candidate_lanes_count']}",
                            (x_sub, y_sub + pitch_sub_h + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Saved event snapshot audit to {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 8. Tactical Broadcast Overlay Video
    # -------------------------------------------------------------------------
    def generate_tactical_overlay(self) -> Path:
        """Render broadcast video overlay with tactical HUD, pressure, and balance."""
        out_path = self.output_dir / "tactical_overlay.mp4"
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video {self.video_path}")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or self.fps)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

        frame_idx = 0
        while cap.isOpened() and frame_idx < len(self.frames):
            ret, frame = cap.read()
            if not ret:
                break
            tf = self.frames[frame_idx]

            # Tactical HUD (Top-Right)
            hud_w = 460
            hud_h = 160
            hud_x = w - hud_w - 40
            hud_y = 40

            sub_hud = frame[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w]
            overlay = np.full(sub_hud.shape, COLOR_CARD, dtype=np.uint8)
            cv2.addWeighted(overlay, 0.85, sub_hud, 0.15, 0, sub_hud)
            cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), COLOR_CARD_BORDER, 2)

            # Left accent
            cv2.rectangle(frame, (hud_x, hud_y), (hud_x + 8, hud_y + hud_h), COLOR_CONTROLLER, -1)

            cv2.putText(frame, "RE:PLAY TACTICAL STATE", (hud_x + 22, hud_y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(frame, f"F{tf.frame_id:03d} | {tf.timestamp_ms/1000:.2f}s", (hud_x + 300, hud_y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)

            pos_desc = f"{tf.possession_state} ({tf.possessing_team or 'NEUTRAL'})"
            cv2.putText(frame, pos_desc, (hud_x + 22, hud_y + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)

            press_str = f"PRESSURE: {tf.controller_pressure.pressure_score:.2f} ({tf.controller_pressure.pressure_quality.value})" if tf.controller_pressure else "PRESSURE: N/A"
            cv2.putText(frame, press_str, (hud_x + 22, hud_y + 96),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_CONTROLLER, 1, cv2.LINE_AA)

            bal_str = f"LOCAL BALANCE: {tf.global_features.numerical_balance_near_ball:+d} (5m)"
            cov_str = f"COVERAGE: {tf.global_features.coverage_quality.value}"
            cv2.putText(frame, f"{bal_str} | {cov_str}", (hud_x + 22, hud_y + 134),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

            writer.write(frame)
            frame_idx += 1

        cap.release()
        writer.release()
        logger.info(f"Generated tactical overlay video at {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 9. Top-Down Tactical Animation Video
    # -------------------------------------------------------------------------
    def generate_topdown_tactical(self) -> Path:
        """Render top-down 2D pitch animation with team shapes, lanes, and pressure."""
        out_path = self.output_dir / "topdown_tactical.mp4"
        canvas_w = 1280
        canvas_h = 720
        fps = self.fps
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (canvas_w, canvas_h))

        pv = PitchTopDownRenderer((canvas_w, canvas_h))
        base_pitch = pv.render_base_pitch()

        for tf in self.frames:
            frame = base_pitch.copy()

            # 1. Draw Passing Lanes from controller if reliable
            if tf.possessing_player_track_id and tf.candidate_passing_lanes:
                c_feat = tf.per_player_features.get(tf.possessing_player_track_id)
                if c_feat:
                    cx, cy = pv.pitch_to_canvas(c_feat.x, c_feat.y)
                    for lane in tf.candidate_passing_lanes[:4]:
                        r_feat = tf.per_player_features.get(lane.receiver_track_id)
                        if r_feat:
                            rx, ry = pv.pitch_to_canvas(r_feat.x, r_feat.y)
                            col = COLOR_LANE_BLOCKED if lane.line_blocked else COLOR_LANE_OPEN
                            cv2.line(frame, (cx, cy), (rx, ry), col, 1, cv2.LINE_AA)

            # 2. Draw Players
            for tid, feat in tf.per_player_features.items():
                cx, cy = pv.pitch_to_canvas(feat.x, feat.y)
                is_controller = (tid == tf.possessing_player_track_id)
                col = COLOR_TEAM_A if feat.team_label == "TEAM_A" else COLOR_TEAM_B

                if is_controller:
                    cv2.circle(frame, (cx, cy), 18, COLOR_CONTROLLER, 2, cv2.LINE_AA)

                cv2.circle(frame, (cx, cy), 8, col, -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 8, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, str(tid), (cx - 7, cy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)

            # 3. Draw Ball
            if tf.ball_x is not None and tf.ball_y is not None:
                bx, by = pv.pitch_to_canvas(tf.ball_x, tf.ball_y)
                cv2.circle(frame, (bx, by), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 4, COLOR_BALL, -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 7, (0, 0, 0), 1, cv2.LINE_AA)

            # 4. HUD
            cv2.rectangle(frame, (30, 20), (canvas_w - 30, 80), COLOR_CARD, -1)
            cv2.rectangle(frame, (30, 20), (canvas_w - 30, 80), COLOR_CARD_BORDER, 1)

            t1 = f"F{tf.frame_id:03d} | {tf.timestamp_ms/1000:.2f}s | POSSESSION: {tf.possession_state} ({tf.possessing_team or 'NEUTRAL'})"
            ctrl_str = f"T{tf.possessing_player_track_id}" if tf.possessing_player_track_id else "UNRESOLVED"
            p_score = f"{tf.controller_pressure.pressure_score:.2f}" if tf.controller_pressure else "N/A"
            t2 = f"CONTROLLER: {ctrl_str} | PRESSURE: {p_score} | COVERAGE: {tf.global_features.coverage_quality.value}"

            cv2.putText(frame, t1, (50, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(frame, t2, (50, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

            writer.write(frame)

        writer.release()
        logger.info(f"Generated topdown tactical animation at {out_path}")
        return out_path
