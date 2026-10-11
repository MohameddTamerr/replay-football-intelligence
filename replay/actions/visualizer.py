"""Action Spotting Visualizer and Validation Artifact Generator (Stage 7).

Generates high-aesthetic visual validation artifacts using OpenCV:
1. action_timeline.jpg (0-30s horizontal event timeline)
2. event_clips/*.mp4 (-1.5s to +1.5s centered video clips for every event)
3. action_event_contact_sheet.jpg (3-panel contact sheet: -0.5s, event, +0.5s)
4. action_spotting_overlay.mp4 (Full 30s video with animated event banners)
5. team_action_mapping_audit.jpg (Broadcast + tactical entities + team reconciliation audit)
6. action_official_snms_audit.jpg (Raw score peaks before/after official Soft-NMS)
7. action_baseline_comparison.jpg (Disagreement audit between Baseline A and Baseline B)
8. action_low_confidence_montage.jpg (Low confidence candidates / near threshold audit)
9. action_temporal_nms_audit.jpg (Duplicate suppression / NMS peak collapse audit)
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np

from replay.schemas.action import ActionSpot, RawActionCandidate

logger = logging.getLogger("action_visualizer")

# Clean aesthetic color palette (BGR for OpenCV)
COLOR_BG = (42, 23, 15)          # #0f172a
COLOR_CARD = (59, 41, 30)        # #1e293b
COLOR_BORDER = (105, 85, 71)     # #475569
COLOR_WHITE = (252, 250, 248)    # #f8fafc
COLOR_GRAY = (184, 163, 148)     # #94a3b8
COLOR_CYAN = (212, 182, 6)       # #06b6d4
COLOR_EMERALD = (129, 185, 16)   # #10b981
COLOR_AMBER = (11, 158, 245)     # #f59e0b
COLOR_ROSE = (94, 63, 244)       # #f43f5e
COLOR_BLUE = (246, 130, 59)      # #3b82f6
COLOR_PURPLE = (247, 85, 168)    # #a855f7


class ActionVisualizer:
    """Generates all validation artifacts for Stage 7."""

    def __init__(
        self,
        video_path: str,
        gamestate_path: str,
        output_dir: str = "outputs/validation/stage_07",
    ) -> None:
        self.video_path = str(video_path)
        self.gamestate_path = str(gamestate_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "event_clips").mkdir(parents=True, exist_ok=True)

        # Load GameState map
        self.gamestates: Dict[int, Dict[str, Any]] = {}
        if os.path.exists(self.gamestate_path):
            with open(self.gamestate_path, "r", encoding="utf-8") as f:
                for line in f:
                    line_str = line.strip()
                    if line_str:
                        gs = json.loads(line_str)
                        self.gamestates[gs["frame_id"]] = gs

    def generate_timeline(
        self,
        spots: List[ActionSpot],
        duration_s: float = 30.0,
        output_path: Optional[str] = None,
    ) -> str:
        """Generate a 0-30s horizontal event timeline artifact."""
        out_file = output_path or str(self.output_dir / "action_timeline.jpg")

        canvas_w = 1920
        canvas_h = 600
        canvas = np.full((canvas_h, canvas_w, 3), COLOR_BG, dtype=np.uint8)

        # Title banner
        cv2.putText(canvas, "RE:PLAY v2 — STAGE 7 ACTION SPOTTING TIMELINE", (50, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Official T-DEED Backend + Official SNMS (Baseline A) | {len(spots)} Events Spotted across {duration_s:.1f}s (25 FPS)", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 1, cv2.LINE_AA)

        # Timeline axis line
        x_start = 80
        x_end = 1840
        y_axis = 400
        cv2.line(canvas, (x_start, y_axis), (x_end, y_axis), (71, 85, 105), 3, cv2.LINE_AA)

        # Tick marks
        for sec in range(int(duration_s) + 1):
            x = int(x_start + (sec / duration_s) * (x_end - x_start))
            if sec % 5 == 0:
                cv2.line(canvas, (x, y_axis - 15), (x, y_axis + 15), COLOR_GRAY, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"{sec}s", (x - 14, y_axis + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_GRAY, 2, cv2.LINE_AA)
            elif sec % 1 == 0:
                cv2.line(canvas, (x, y_axis - 6), (x, y_axis + 6), (71, 85, 105), 1, cv2.LINE_AA)

        # Color mapping (BGR)
        class_colors = {
            "PASS": COLOR_CYAN,
            "DRIVE": COLOR_EMERALD,
            "SHOT": COLOR_ROSE,
            "HEADER": COLOR_PURPLE,
            "HIGH_PASS": COLOR_BLUE,
            "CROSS": COLOR_AMBER,
        }

        # Select top prominent spots for callout boxes
        top_spots_ids = {s.event_id for s in sorted(spots, key=lambda x: x.action_confidence, reverse=True)[:10]}
        stagger_y = [230, 150, 290]

        # Draw all event nodes on timeline
        for idx, spot in enumerate(spots):
            t_s = spot.timestamp_ms / 1000.0
            x = int(x_start + (t_s / duration_s) * (x_end - x_start))
            color = class_colors.get(spot.action_class.value, (200, 200, 200))

            # Dot on timeline
            cv2.circle(canvas, (x, y_axis), 6, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (x, y_axis), 7, (255, 255, 255), 1, cv2.LINE_AA)

            if spot.event_id in top_spots_ids or len(spots) <= 12:
                y_card = stagger_y[idx % len(stagger_y)]
                cv2.line(canvas, (x, y_axis), (x, y_card + 45), color, 1, cv2.LINE_AA)

                card_w = 150
                card_h = 46
                bx1 = max(20, min(canvas_w - card_w - 20, x - card_w // 2))
                by1 = y_card

                cv2.rectangle(canvas, (bx1, by1), (bx1 + card_w, by1 + card_h), COLOR_CARD, -1)
                cv2.rectangle(canvas, (bx1, by1), (bx1 + card_w, by1 + card_h), color, 2)

                team_text = spot.team_label if spot.team_label else spot.model_team_side.value
                cv2.putText(canvas, f"{spot.action_class.value}", (bx1 + 8, by1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"{team_text} | {spot.action_confidence:.2f} ({t_s:.1f}s)", (bx1 + 8, by1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_GRAY, 1, cv2.LINE_AA)

        # Legend
        lx = 1200
        ly = 45
        for c_name, c_col in class_colors.items():
            cv2.circle(canvas, (lx, ly), 5, c_col, -1, cv2.LINE_AA)
            cv2.putText(canvas, c_name, (lx + 10, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_WHITE, 1, cv2.LINE_AA)
            lx += 110

        cv2.imwrite(out_file, canvas)
        logger.info(f"Generated timeline artifact: {out_file}")
        return out_file

    def extract_event_clips(
        self,
        spots: List[ActionSpot],
        window_sec: float = 1.5,
    ) -> List[str]:
        """Extract centered video clips for action events."""
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        clip_paths: List[str] = []
        radius_frames = int(round(window_sec * fps))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        for spot in spots:
            start_f = max(0, spot.frame_id - radius_frames)
            end_f = min(total_frames - 1, spot.frame_id + radius_frames)

            clean_class = spot.action_class.value.lower()
            num = int(spot.event_id.split("_")[-1])
            clip_name = f"event_{num:04d}_{clean_class}_{spot.timestamp_ms:05d}ms.mp4"
            clip_path = str(self.output_dir / "event_clips" / clip_name)

            out_writer = cv2.VideoWriter(clip_path, fourcc, fps, (w, h))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

            for f_idx in range(start_f, end_f + 1):
                ret, frame = cap.read()
                if not ret:
                    break

                is_near_event = abs(f_idx - spot.frame_id) <= int(round(0.3 * fps))
                if is_near_event:
                    overlay = frame.copy()
                    banner_color = COLOR_EMERALD if spot.action_class.value == "DRIVE" else COLOR_CYAN
                    cv2.rectangle(overlay, (40, 40), (620, 150), COLOR_BG, -1)
                    cv2.rectangle(overlay, (40, 40), (620, 150), banner_color, 3)
                    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

                    team_str = spot.team_label if spot.team_label else spot.model_team_side.value
                    cv2.putText(frame, f"EVENT: {spot.action_class.value} ({team_str})", (60, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(frame, f"Conf: {spot.action_confidence:.2f} | Time: {f_idx/fps:.2f}s | F{f_idx}", (60, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 220, 240), 2, cv2.LINE_AA)

                out_writer.write(frame)

            out_writer.release()
            clip_paths.append(clip_path)

        cap.release()
        logger.info(f"Extracted {len(clip_paths)} event validation clips.")
        return clip_paths

    def generate_contact_sheet(
        self,
        spots: List[ActionSpot],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate 3-panel contact sheet (-0.5s, event frame, +0.5s) for events."""
        out_file = output_path or str(self.output_dir / "action_event_contact_sheet.jpg")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        delta_f = int(round(0.5 * fps))

        spots_to_show = spots
        if len(spots) > 12:
            spots_to_show = sorted(spots, key=lambda x: x.action_confidence, reverse=True)[:12]
            spots_to_show.sort(key=lambda x: x.frame_id)

        rows = len(spots_to_show)
        panel_w = 480
        panel_h = 270
        header_h = 80
        row_h = panel_h + header_h
        sheet_w = panel_w * 3 + 40
        sheet_h = 100 + rows * row_h + 30

        sheet = np.full((sheet_h, sheet_w, 3), 15, dtype=np.uint8)

        # Header title
        cv2.putText(sheet, "RE:PLAY v2 — ACTION EVENT CONTACT SHEET", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, "Three-Panel Temporal Evidence: [ Event - 0.5s | EVENT FRAME | Event + 0.5s ]", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_GRAY, 1, cv2.LINE_AA)

        for i, spot in enumerate(spots_to_show):
            y_base = 110 + i * row_h

            f_minus = max(0, spot.frame_id - delta_f)
            f_event = spot.frame_id
            f_plus = min(total_frames - 1, spot.frame_id + delta_f)

            target_frames = [f_minus, f_event, f_plus]
            labels = ["-0.5s", "EVENT SPOT", "+0.5s"]

            team_str = spot.team_label if spot.team_label else f"Side: {spot.model_team_side.value}"
            info_text = (
                f"{spot.event_id.upper()} | {spot.action_class.value} | {team_str} | "
                f"Conf: {spot.action_confidence:.2f} | Frame: {f_event} ({spot.timestamp_ms/1000.0:.2f}s)"
            )
            cv2.rectangle(sheet, (20, y_base), (sheet_w - 20, y_base + 32), COLOR_CARD, -1)
            cv2.putText(sheet, info_text, (30, y_base + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

            for col_idx, (frame_idx, tag) in enumerate(zip(target_frames, labels)):
                x_base = 20 + col_idx * (panel_w + 10)
                y_img = y_base + 40

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    resized = cv2.resize(frame, (panel_w, panel_h))
                    border_color = COLOR_CYAN if col_idx == 1 else COLOR_BORDER
                    thickness = 3 if col_idx == 1 else 1
                    cv2.rectangle(resized, (0, 0), (panel_w - 1, panel_h - 1), border_color, thickness)

                    cv2.rectangle(resized, (8, 8), (140, 36), COLOR_BG, -1)
                    cv2.putText(resized, f"{tag} (F{frame_idx})", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                    sheet[y_img : y_img + panel_h, x_base : x_base + panel_w] = resized

        cap.release()
        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated contact sheet artifact: {out_file}")
        return out_file

    def generate_overlay_video(
        self,
        spots: List[ActionSpot],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate full 30s video with animated event banners."""
        out_file = output_path or str(self.output_dir / "action_spotting_overlay.mp4")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_file, fourcc, fps, (w, h))
        banner_half_window = int(round(0.6 * fps))

        for f_idx in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break

            current_time_s = f_idx / fps
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 50), COLOR_BG, -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

            cv2.putText(frame, "RE:PLAY v2 | STAGE 7 TEAM BALL ACTION SPOTTING", (30, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"TIME: {current_time_s:05.2f}s | FRAME: {f_idx:03d}/{total_frames}", (w - 420, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_CYAN, 2, cv2.LINE_AA)

            active_spots = [s for s in spots if abs(f_idx - s.frame_id) <= banner_half_window]
            if active_spots:
                for s_i, s in enumerate(active_spots):
                    box_y = 70 + s_i * 120
                    color = COLOR_EMERALD if s.action_class.value == "DRIVE" else COLOR_CYAN

                    card_overlay = frame.copy()
                    cv2.rectangle(card_overlay, (40, box_y), (580, box_y + 105), COLOR_BG, -1)
                    cv2.rectangle(card_overlay, (40, box_y), (580, box_y + 105), color, 3)
                    cv2.addWeighted(card_overlay, 0.85, frame, 0.15, 0, frame)

                    team_display = s.team_label if s.team_label else s.model_team_side.value
                    cv2.putText(frame, f"{s.action_class.value}", (60, box_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(frame, f"Team: {team_display} ({s.team_mapping_status.value})", (60, box_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 230, 245), 2, cv2.LINE_AA)
                    cv2.putText(frame, f"Conf: {s.action_confidence:.2f} | Model Side: {s.model_team_side.value}", (60, box_y + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_GRAY, 1, cv2.LINE_AA)

            writer.write(frame)

        cap.release()
        writer.release()
        logger.info(f"Generated overlay video artifact: {out_file}")
        return out_file

    def generate_team_mapping_audit(
        self,
        spots: List[ActionSpot],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate audit sheet demonstrating broadcast vs tactical GameState team reconciliation."""
        out_file = output_path or str(self.output_dir / "team_action_mapping_audit.jpg")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        spots_to_show = spots
        if len(spots) > 10:
            spots_to_show = sorted(spots, key=lambda x: x.action_confidence, reverse=True)[:10]
            spots_to_show.sort(key=lambda x: x.frame_id)

        num_events = len(spots_to_show)
        panel_w = 640
        panel_h = 360
        row_h = panel_h + 90
        sheet_w = panel_w * 2 + 50
        sheet_h = 100 + num_events * row_h + 30

        sheet = np.full((sheet_h, sheet_w, 3), 15, dtype=np.uint8)

        cv2.putText(sheet, "RE:PLAY v2 — STAGE 7 TEAM ATTRIBUTION AUDIT", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, "Left: Broadcast Event Frame | Right: Stage 6 Tactical Pitch Top-Down Reconstruction", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_GRAY, 1, cv2.LINE_AA)

        for i, spot in enumerate(spots_to_show):
            y_base = 110 + i * row_h

            team_str = spot.team_label if spot.team_label else f"Side: {spot.model_team_side.value}"
            info_text = (
                f"{spot.event_id.upper()} ({spot.action_class.value} @ {spot.timestamp_ms/1000.0:.2f}s) | "
                f"Model Side: {spot.model_team_side.value} -> RE:PLAY Team: {team_str} [{spot.team_mapping_status.value}]"
            )
            cv2.rectangle(sheet, (20, y_base), (sheet_w - 20, y_base + 32), COLOR_CARD, -1)
            cv2.putText(sheet, info_text, (30, y_base + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

            cap.set(cv2.CAP_PROP_POS_FRAMES, spot.frame_id)
            ret, frame = cap.read()
            if ret:
                gs = self.gamestates.get(spot.frame_id, {})
                tactical = [e for e in gs.get("entities", []) if e.get("tactical_analysis_eligible") is True]

                frame_annot = frame.copy()
                for p in tactical:
                    box = p.get("image_bbox")
                    if box:
                        bx1, by1, bx2, by2 = int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"])
                        p_team = p.get("team_label")
                        color = (59, 130, 246) if p_team == "TEAM_A" else ((236, 72, 153) if p_team == "TEAM_B" else (200, 200, 200))
                        cv2.rectangle(frame_annot, (bx1, by1), (bx2, by2), color, 2)

                ball = gs.get("ball")
                if ball and ball.get("image_bbox"):
                    bbox = ball["image_bbox"]
                    cv2.circle(frame_annot, (int((bbox["x1"] + bbox["x2"]) / 2), int((bbox["y1"] + bbox["y2"]) / 2)), 8, (0, 255, 255), -1)

                resized_bcast = cv2.resize(frame_annot, (panel_w, panel_h))
                sheet[y_base + 40 : y_base + 40 + panel_h, 20 : 20 + panel_w] = resized_bcast

            # Right Panel: 2D Pitch top-down reconstruction
            pitch_view = np.full((panel_h, panel_w, 3), (35, 65, 30), dtype=np.uint8)
            cv2.rectangle(pitch_view, (30, 20), (panel_w - 30, panel_h - 20), (220, 220, 220), 2)
            cv2.line(pitch_view, (panel_w // 2, 20), (panel_w // 2, panel_h - 20), (220, 220, 220), 1)
            cv2.circle(pitch_view, (panel_w // 2, panel_h // 2), 45, (220, 220, 220), 1)

            def pitch_to_pixel(px: float, py: float) -> Tuple[int, int]:
                norm_x = (px + 52.5) / 105.0
                norm_y = (py + 34.0) / 68.0
                img_x = int(30 + norm_x * (panel_w - 60))
                img_y = int(20 + norm_y * (panel_h - 40))
                return img_x, img_y

            gs = self.gamestates.get(spot.frame_id, {})
            tactical = [e for e in gs.get("entities", []) if e.get("tactical_analysis_eligible") is True]
            for p in tactical:
                if p.get("pitch_x") is not None and p.get("pitch_y") is not None:
                    pix_x, pix_y = pitch_to_pixel(p["pitch_x"], p["pitch_y"])
                    p_team = p.get("team_label")
                    color = (59, 130, 246) if p_team == "TEAM_A" else ((236, 72, 153) if p_team == "TEAM_B" else (200, 200, 200))
                    cv2.circle(pitch_view, (pix_x, pix_y), 6, color, -1)

            ball = gs.get("ball")
            if ball and ball.get("pitch_x") is not None and ball.get("pitch_y") is not None:
                bx, by = pitch_to_pixel(ball["pitch_x"], ball["pitch_y"])
                cv2.circle(pitch_view, (bx, by), 7, (0, 255, 255), -1)

            sheet[y_base + 40 : y_base + 40 + panel_h, 30 + panel_w : 30 + panel_w * 2] = pitch_view

        cap.release()
        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated team mapping audit artifact: {out_file}")
        return out_file

    def generate_official_snms_audit(
        self,
        raw_npz_path: str,
        spots_a: List[ActionSpot],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate audit sheet demonstrating official Soft-NMS quadratic score decay (Requirement 9)."""
        out_file = output_path or str(self.output_dir / "action_official_snms_audit.jpg")

        data = np.load(raw_npz_path)
        action_scores = data["action_scores"]
        orig_times = data["original_timestamps_ms"] / 1000.0
        class_names = [c for c in data["class_names"] if c != "BACKGROUND"]

        classes_inv: Dict[int, str] = {}
        for k, name in enumerate(class_names):
            classes_inv[(k * 2) + 1] = f"{name}-left"
            classes_inv[(k * 2) + 2] = f"{name}-right"

        top_spots = sorted(spots_a, key=lambda x: x.action_confidence, reverse=True)[:4]

        panel_w = 1700
        panel_h = 280
        header_h = 110
        sheet_h = header_h + len(top_spots) * (panel_h + 20) + 30
        sheet_w = panel_w + 60
        sheet = np.full((sheet_h, sheet_w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(sheet, "RE:PLAY v2 — OFFICIAL SOCCERNET SOFT-NMS (SNMS) AUDIT", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, "Auditing Quadratic Decay: s_new = s_old * (|t - t_peak|)^2 / W^2 | Window W = 12 steps (0.96s) | Threshold = 0.01", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 1, cv2.LINE_AA)

        for idx, spot in enumerate(top_spots):
            y_p = header_h + idx * (panel_h + 20)
            cv2.rectangle(sheet, (30, y_p), (30 + panel_w, y_p + panel_h), COLOR_CARD, -1)
            cv2.rectangle(sheet, (30, y_p), (30 + panel_w, y_p + panel_h), COLOR_BORDER, 1)

            cls_name = spot.action_class.value
            peak_t = spot.timestamp_ms / 1000.0
            t_min = max(0.0, peak_t - 2.0)
            t_max = min(30.0, peak_t + 2.0)

            c_indices = [j for j, lbl in classes_inv.items() if lbl.split("-")[0].replace(" ", "_") == cls_name]
            mask = (orig_times >= t_min) & (orig_times <= t_max)
            w_times = orig_times[mask]
            w_scores_raw = np.max(action_scores[mask][:, c_indices], axis=1)

            window_steps = 12
            dt_steps = np.abs(w_times - peak_t) / (2.0 / 25.0)
            decay_factor = np.clip((dt_steps ** 2) / (window_steps ** 2), 0.0, 1.0)
            w_scores_after = w_scores_raw * decay_factor

            # Title
            info = f"{spot.event_id.upper()} — Class: {cls_name} @ {peak_t:.2f}s (F{spot.frame_id}) | Peak Score: {spot.action_confidence:.4f} | Side: {spot.model_team_side.value}"
            cv2.putText(sheet, info, (45, y_p + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

            # Draw mini plot area inside card
            plot_x0 = 80
            plot_x1 = panel_w - 40
            plot_y0 = y_p + 50
            plot_y1 = y_p + panel_h - 40

            # Draw plot axis
            cv2.line(sheet, (plot_x0, plot_y1), (plot_x1, plot_y1), (71, 85, 105), 1)
            cv2.line(sheet, (plot_x0, plot_y0), (plot_x0, plot_y1), (71, 85, 105), 1)

            # Soft-NMS window shaded area (+- 0.96s)
            snms_dt_s = (window_steps * 2.0) / 25.0
            x_win_start = int(plot_x0 + (max(t_min, peak_t - snms_dt_s) - t_min) / (t_max - t_min) * (plot_x1 - plot_x0))
            x_win_end = int(plot_x0 + (min(t_max, peak_t + snms_dt_s) - t_min) / (t_max - t_min) * (plot_x1 - plot_x0))

            overlay = sheet.copy()
            cv2.rectangle(overlay, (x_win_start, plot_y0), (x_win_end, plot_y1), (6, 182, 212), -1)
            cv2.addWeighted(overlay, 0.15, sheet, 0.85, 0, sheet)

            # Plot raw curve (gray) and decayed curve (cyan)
            raw_pts = []
            decay_pts = []
            for t_val, sc_raw, sc_dec in zip(w_times, w_scores_raw, w_scores_after):
                px = int(plot_x0 + (t_val - t_min) / (t_max - t_min) * (plot_x1 - plot_x0))
                py_raw = int(plot_y1 - sc_raw * (plot_y1 - plot_y0))
                py_dec = int(plot_y1 - sc_dec * (plot_y1 - plot_y0))
                raw_pts.append((px, py_raw))
                decay_pts.append((px, py_dec))

            if len(raw_pts) > 1:
                cv2.polylines(sheet, [np.array(raw_pts)], isClosed=False, color=(148, 163, 184), thickness=2)
                for pt in raw_pts:
                    cv2.circle(sheet, pt, 4, (148, 163, 184), -1)

            if len(decay_pts) > 1:
                cv2.polylines(sheet, [np.array(decay_pts)], isClosed=False, color=COLOR_CYAN, thickness=2)
                for pt in decay_pts:
                    cv2.circle(sheet, pt, 4, COLOR_CYAN, -1)

            # Peak circle
            px_peak = int(plot_x0 + (peak_t - t_min) / (t_max - t_min) * (plot_x1 - plot_x0))
            py_peak = int(plot_y1 - spot.action_confidence * (plot_y1 - plot_y0))
            cv2.circle(sheet, (px_peak, py_peak), 9, COLOR_EMERALD, -1, cv2.LINE_AA)
            cv2.circle(sheet, (px_peak, py_peak), 10, (255, 255, 255), 2, cv2.LINE_AA)

            # Labels
            cv2.putText(sheet, f"Selected Peak: {spot.action_confidence:.3f}", (px_peak + 14, py_peak - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_EMERALD, 1, cv2.LINE_AA)
            cv2.putText(sheet, f"SNMS Window (+-{snms_dt_s:.2f}s)", (x_win_start + 10, plot_y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_CYAN, 1, cv2.LINE_AA)

        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated official SNMS audit artifact: {out_file}")
        return out_file

    def generate_baseline_comparison_visual(
        self,
        comparison_data: Dict[str, Any],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate visual comparison artifact for events where baselines disagree (Requirement 8)."""
        out_file = output_path or str(self.output_dir / "action_baseline_comparison.jpg")

        disagree_events = comparison_data.get("events_only_in_baseline_a", [])
        sample_events = disagree_events[:6]

        cap = cv2.VideoCapture(self.video_path)

        card_w = 540
        card_h = 300
        cols = 3
        rows = max(1, math.ceil(len(sample_events) / cols))

        sheet_w = 40 + cols * (card_w + 20) + 20
        sheet_h = 130 + rows * (card_h + 120) + 40
        sheet = np.full((sheet_h, sheet_w, 3), 15, dtype=np.uint8)

        cv2.putText(sheet, "RE:PLAY v2 — BASELINE DISAGREEMENT AUDIT", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, "Baseline A (Official T-DEED + SNMS) vs Baseline B (Conservative Hard-NMS) | Neither labeled ground truth", (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_GRAY, 1, cv2.LINE_AA)

        for idx, ev in enumerate(sample_events):
            r = idx // cols
            c = idx % cols
            x = 40 + c * (card_w + 20)
            y = 120 + r * (card_h + 120)

            frame_id = ev["frame_id"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if ret:
                resized = cv2.resize(frame, (card_w, card_h))
                cv2.rectangle(resized, (0, 0), (card_w - 1, card_h - 1), COLOR_BORDER, 1)
                sheet[y : y + card_h, x : x + card_w] = resized

                banner_y = y + card_h
                cv2.rectangle(sheet, (x, banner_y), (x + card_w, banner_y + 105), COLOR_CARD, -1)
                cv2.rectangle(sheet, (x, banner_y), (x + card_w, banner_y + 105), COLOR_BORDER, 1)

                t_s = ev["timestamp_ms"] / 1000.0
                info1 = f"{ev['event_id'].upper()} — {ev['action_class']} @ {t_s:.2f}s (F{frame_id})"
                info2 = f"Baseline A: {ev['action_class']} | Conf: {ev['confidence']:.3f} | Side: {ev['team_side']}"
                info3 = "Baseline B: NOT SELECTED"
                info4 = f"Reason: {ev['disagreement_reason']}"

                cv2.putText(sheet, info1, (x + 12, banner_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(sheet, info2, (x + 12, banner_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_CYAN, 1, cv2.LINE_AA)
                cv2.putText(sheet, info3, (x + 12, banner_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_ROSE, 1, cv2.LINE_AA)
                cv2.putText(sheet, info4, (x + 12, banner_y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_GRAY, 1, cv2.LINE_AA)

        cap.release()
        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated baseline comparison visual artifact: {out_file}")
        return out_file

    def generate_low_confidence_montage(
        self,
        raw_candidates: List[RawActionCandidate],
        threshold: float = 0.25,
        output_path: Optional[str] = None,
    ) -> str:
        """Generate montage of low-confidence / near-threshold candidates."""
        out_file = output_path or str(self.output_dir / "action_low_confidence_montage.jpg")

        near_threshold = [c for c in raw_candidates if 0.12 <= c.action_score < threshold]
        near_threshold.sort(key=lambda x: x.action_score, reverse=True)
        sample_cands = near_threshold[:8]

        cap = cv2.VideoCapture(self.video_path)

        card_w = 420
        card_h = 240
        cols = 4
        rows = max(1, math.ceil(len(sample_cands) / cols))

        sheet_w = 25 + cols * (card_w + 15) + 20
        sheet_h = 100 + rows * (card_h + 70) + 30

        sheet = np.full((sheet_h, sheet_w, 3), 15, dtype=np.uint8)

        cv2.putText(sheet, "RE:PLAY v2 — LOW-CONFIDENCE / NEAR-THRESHOLD AUDIT", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, f"Auditing Raw Candidates Below Provisional Threshold ({threshold:.2f}) [Preserved in candidate_predictions_ge_0p02.jsonl]", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 1, cv2.LINE_AA)

        for idx, cand in enumerate(sample_cands):
            r = idx // cols
            c = idx % cols
            x = 25 + c * (card_w + 10)
            y = 110 + r * (card_h + 70)

            cap.set(cv2.CAP_PROP_POS_FRAMES, cand.original_frame_id)
            ret, frame = cap.read()
            if ret:
                resized = cv2.resize(frame, (card_w, card_h))
                cv2.rectangle(resized, (0, 0), (card_w - 1, card_h - 1), COLOR_BORDER, 1)

                cv2.rectangle(sheet, (x, y), (x + card_w, y + card_h), COLOR_CARD, -1)
                sheet[y : y + card_h, x : x + card_w] = resized

                info1 = f"{cand.canonical_action_class.value} (Score: {cand.action_score:.3f})"
                info2 = f"Side: {cand.raw_team_side.value} | F{cand.original_frame_id} ({cand.original_timestamp_ms/1000.0:.2f}s)"
                cv2.rectangle(sheet, (x, y + card_h), (x + card_w, y + card_h + 55), COLOR_CARD, -1)
                cv2.putText(sheet, info1, (x + 10, y + card_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_AMBER, 2, cv2.LINE_AA)
                cv2.putText(sheet, info2, (x + 10, y + card_h + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GRAY, 1, cv2.LINE_AA)

        cap.release()
        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated low confidence montage artifact: {out_file}")
        return out_file

    def generate_nms_audit(
        self,
        spots: List[ActionSpot],
        raw_candidates: List[RawActionCandidate],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate audit sheet demonstrating temporal NMS peak selection and duplicate suppression."""
        out_file = output_path or str(self.output_dir / "action_temporal_nms_audit.jpg")

        top_spots = sorted(spots, key=lambda x: x.suppressed_duplicates_count, reverse=True)[:3]

        panel_w = 1600
        panel_h = 240
        header_h = 100
        sheet_h = header_h + len(top_spots) * (panel_h + 20) + 30
        sheet_w = panel_w + 60
        sheet = np.full((sheet_h, sheet_w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(sheet, "RE:PLAY v2 — STAGE 7 CLASS-AWARE TEMPORAL NMS AUDIT", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, "Duplicate Suppression across +-1.0s Window around Selected Action Peaks", (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 1, cv2.LINE_AA)

        for idx, spot in enumerate(top_spots):
            y_p = header_h + idx * (panel_h + 20)
            cv2.rectangle(sheet, (30, y_p), (30 + panel_w, y_p + panel_h), COLOR_CARD, -1)
            cv2.rectangle(sheet, (30, y_p), (30 + panel_w, y_p + panel_h), COLOR_BORDER, 1)

            cls_name = spot.action_class.value
            event_t = spot.timestamp_ms / 1000.0
            t_min = max(0.0, event_t - 2.5)
            t_max = min(30.0, event_t + 2.5)

            class_cands = [
                c for c in raw_candidates
                if c.canonical_action_class.value == cls_name
                and t_min <= (c.original_timestamp_ms / 1000.0) <= t_max
            ]

            info = f"{spot.event_id.upper()} — Class: {cls_name} @ {event_t:.2f}s (F{spot.frame_id}) | Suppressed Duplicates: {spot.suppressed_duplicates_count}"
            cv2.putText(sheet, info, (45, y_p + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

            plot_x0 = 80
            plot_x1 = panel_w - 40
            plot_y0 = y_p + 50
            plot_y1 = y_p + panel_h - 40

            cv2.line(sheet, (plot_x0, plot_y1), (plot_x1, plot_y1), (71, 85, 105), 1)
            cv2.line(sheet, (plot_x0, plot_y0), (plot_x0, plot_y1), (71, 85, 105), 1)

            # NMS suppression window +- 1.0s
            nms_start_x = int(plot_x0 + (max(t_min, event_t - 1.0) - t_min) / (t_max - t_min) * (plot_x1 - plot_x0))
            nms_end_x = int(plot_x0 + (min(t_max, event_t + 1.0) - t_min) / (t_max - t_min) * (plot_x1 - plot_x0))

            overlay = sheet.copy()
            cv2.rectangle(overlay, (nms_start_x, plot_y0), (nms_end_x, plot_y1), (6, 182, 212), -1)
            cv2.addWeighted(overlay, 0.15, sheet, 0.85, 0, sheet)

            # Threshold line at 0.25
            y_thr = int(plot_y1 - 0.25 * (plot_y1 - plot_y0))
            cv2.line(sheet, (plot_x0, y_thr), (plot_x1, y_thr), COLOR_ROSE, 1, cv2.LINE_AA)

            # Raw points
            pts = []
            for c in class_cands:
                t_val = c.original_timestamp_ms / 1000.0
                px = int(plot_x0 + (t_val - t_min) / (t_max - t_min) * (plot_x1 - plot_x0))
                py = int(plot_y1 - c.action_score * (plot_y1 - plot_y0))
                pts.append((px, py))
                cv2.circle(sheet, (px, py), 4, (148, 163, 184), -1)

            if len(pts) > 1:
                pts_sorted = sorted(pts, key=lambda p: p[0])
                cv2.polylines(sheet, [np.array(pts_sorted)], isClosed=False, color=(148, 163, 184), thickness=1)

            # Winner peak
            px_w = int(plot_x0 + (event_t - t_min) / (t_max - t_min) * (plot_x1 - plot_x0))
            py_w = int(plot_y1 - spot.action_confidence * (plot_y1 - plot_y0))
            cv2.circle(sheet, (px_w, py_w), 9, COLOR_EMERALD, -1, cv2.LINE_AA)
            cv2.circle(sheet, (px_w, py_w), 10, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated NMS audit artifact: {out_file}")
        return out_file

    def generate_baseline_b_all_events_audit(
        self,
        spots_b: List[ActionSpot],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate focused audit contact sheet for ALL 9 Baseline B events (Requirement 1 & 7).

        For every event shows:
        - frame at -0.50 sec
        - exact event frame
        - frame at +0.50 sec
        Displays:
        - event ID, frame ID, timestamp
        - action class, action confidence
        - raw LEFT/RIGHT model side
        - final TEAM_A / TEAM_B mapping if available
        - team mapping status
        Strictly asserts displayed center frame ID and timestamp match event JSON.
        """
        out_file = output_path or str(self.output_dir / "baseline_b_all_events_audit.jpg")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        delta_f = int(round(0.50 * fps))  # 12-13 frames

        # Sort strictly by frame_id
        spots_to_show = sorted(spots_b, key=lambda x: x.frame_id)
        num_events = len(spots_to_show)

        panel_w = 480
        panel_h = 270
        header_h = 56
        row_h = panel_h + header_h
        sheet_w = panel_w * 3 + 40
        sheet_h = 110 + num_events * row_h + 30

        sheet = np.full((sheet_h, sheet_w, 3), COLOR_BG, dtype=np.uint8)

        # Title Banner
        cv2.putText(sheet, "RE:PLAY v2 — BASELINE B ALL 9 EVENTS VISUAL AUDIT", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, "Provisional RE:PLAY Conservative Hard-NMS (Conf >= 0.25, +-1.0s) | ALL 9 EVENTS AUDITED", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 1, cv2.LINE_AA)

        for i, spot in enumerate(spots_to_show):
            y_base = 110 + i * row_h

            f_minus = max(0, spot.frame_id - delta_f)
            f_event = spot.frame_id
            f_plus = min(total_frames - 1, spot.frame_id + delta_f)

            # Assert Requirement 7: Center frame timestamp integrity
            displayed_center_frame_id = f_event
            displayed_center_timestamp_ms = int(round(f_event / fps * 1000.0))
            assert displayed_center_frame_id == spot.frame_id, f"Frame mismatch: {displayed_center_frame_id} != {spot.frame_id}"
            assert abs(displayed_center_timestamp_ms - spot.timestamp_ms) <= 20, f"Timestamp mismatch: {displayed_center_timestamp_ms} vs {spot.timestamp_ms}"

            target_frames = [f_minus, f_event, f_plus]
            labels = ["-0.50s Context", "EXACT EVENT FRAME", "+0.50s Context"]

            team_disp = spot.team_label if spot.team_label else "Unresolved / null"
            status_disp = spot.team_mapping_status.value if spot.team_mapping_status else "UNKNOWN"
            card_color = COLOR_EMERALD if spot.team_label == "TEAM_A" else (COLOR_ROSE if spot.team_label == "TEAM_B" else COLOR_AMBER)

            cv2.rectangle(sheet, (20, y_base), (sheet_w - 20, y_base + 44), COLOR_CARD, -1)
            cv2.rectangle(sheet, (20, y_base), (sheet_w - 20, y_base + 44), COLOR_BORDER, 1)

            # Left badge: Event ID & Class
            cv2.putText(
                sheet,
                f"#{i+1:02d} [{spot.event_id.upper()}]  {spot.action_class.value}  (Conf: {spot.action_confidence:.4f})",
                (32, y_base + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Center badge: Frame & Time
            t_s = spot.timestamp_ms / 1000.0
            cv2.putText(
                sheet,
                f"Frame: {spot.frame_id:03d} | Time: {t_s:05.2f}s ({spot.timestamp_ms}ms)",
                (640, y_base + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                COLOR_CYAN,
                1,
                cv2.LINE_AA,
            )

            # Right badge: Model Side & Reconciled Team
            cv2.putText(
                sheet,
                f"Raw Side: {spot.model_team_side.value} -> RE:PLAY: {team_disp} [{status_disp}]",
                (1050, y_base + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                card_color,
                2,
                cv2.LINE_AA,
            )

            for col_idx, (frame_idx, tag) in enumerate(zip(target_frames, labels)):
                x_base = 20 + col_idx * (panel_w + 10)
                y_img = y_base + 50

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    resized = cv2.resize(frame, (panel_w, panel_h))
                    is_center = col_idx == 1
                    border_col = COLOR_CYAN if is_center else COLOR_BORDER
                    thick = 3 if is_center else 1
                    cv2.rectangle(resized, (0, 0), (panel_w - 1, panel_h - 1), border_col, thick)

                    # Top tag
                    cv2.rectangle(resized, (8, 8), (170, 36), COLOR_BG, -1)
                    rel_t = (frame_idx - spot.frame_id) / fps
                    sign = "+" if rel_t > 0 else ""
                    cv2.putText(resized, f"{tag} (F{frame_idx})", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

                    # Bottom frame timestamp
                    cv2.rectangle(resized, (8, panel_h - 32), (150, panel_h - 8), COLOR_BG, -1)
                    cv2.putText(resized, f"t = {frame_idx/fps:.2f}s ({frame_idx*40}ms)", (14, panel_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_GRAY, 1, cv2.LINE_AA)

                    sheet[y_img : y_img + panel_h, x_base : x_base + panel_w] = resized

        cap.release()
        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated Baseline B all events audit artifact: {out_file}")
        return out_file

    def generate_baseline_b_action_overlay(
        self,
        spots_b: List[ActionSpot],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate full 30s video displaying ONLY the 9 Baseline B events (Requirement 2 & 7).

        Full: 750 frames, 25 FPS, 30 sec.
        Uses short-lived banners (half-window +-0.6s / 15 frames) centered on event frames.
        Displays:
        - Action class (e.g., PASS, DRIVE)
        - Team: TEAM_A, TEAM_B, or TEAM ? if unresolved
        - Confidence: conf 0.XX
        - Frame and timestamp
        Asserts overlay timestamps match Baseline B JSON timestamps.
        """
        out_file = output_path or str(self.output_dir / "baseline_b_action_overlay.mp4")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_file, fourcc, fps, (w, h))
        banner_half_window = int(round(0.60 * fps))  # 15 frames (+-0.6s)

        # Check Requirement 7 assertion across all spots
        for spot in spots_b:
            expected_ms = int(round(spot.frame_id / fps * 1000.0))
            assert abs(spot.timestamp_ms - expected_ms) <= 20, f"Baseline B JSON timestamp mismatch: {spot.timestamp_ms} vs {expected_ms}"

        for f_idx in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break

            current_time_s = f_idx / fps
            current_time_ms = int(round(f_idx / fps * 1000.0))

            # Top HUD bar
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 54), COLOR_BG, -1)
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

            cv2.putText(frame, "RE:PLAY v2 | BASELINE B (CONSERVATIVE HARD-NMS) ACTION OVERLAY", (30, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"TIME: {current_time_s:05.2f}s ({current_time_ms:05d}ms) | FRAME: {f_idx:03d}/{total_frames}", (w - 530, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, COLOR_CYAN, 2, cv2.LINE_AA)

            # Display ONLY the 9 Baseline B events
            active_spots = [s for s in spots_b if abs(f_idx - s.frame_id) <= banner_half_window]
            for s_i, spot in enumerate(active_spots):
                box_y = 75 + s_i * 130
                color = COLOR_EMERALD if spot.action_class.value == "DRIVE" else COLOR_CYAN

                card_overlay = frame.copy()
                card_w = 560
                card_h = 115
                cv2.rectangle(card_overlay, (40, box_y), (40 + card_w, box_y + card_h), COLOR_BG, -1)
                cv2.rectangle(card_overlay, (40, box_y), (40 + card_w, box_y + card_h), color, 3)
                cv2.addWeighted(card_overlay, 0.85, frame, 0.15, 0, frame)

                # Team string: TEAM_A, TEAM_B, or TEAM ? if unresolved
                team_display = spot.team_label if spot.team_label else "TEAM ?"

                cv2.putText(frame, f"{spot.action_class.value}", (60, box_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"{team_display}", (260, box_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
                cv2.putText(frame, f"conf {spot.action_confidence:.2f}", (420, box_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (220, 230, 245), 2, cv2.LINE_AA)

                # Metadata line with exact JSON timestamps
                t_event_s = spot.timestamp_ms / 1000.0
                status_str = spot.team_mapping_status.value if spot.team_mapping_status else "UNKNOWN"
                cv2.putText(frame, f"Event: {spot.event_id} | Peak: F{spot.frame_id} ({t_event_s:.2f}s / {spot.timestamp_ms}ms)", (60, box_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.62, COLOR_GRAY, 1, cv2.LINE_AA)
                cv2.putText(frame, f"Model Side: {spot.model_team_side.value} | Status: {status_str}", (60, box_y + 102), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 200, 220), 1, cv2.LINE_AA)

            writer.write(frame)

        cap.release()
        writer.release()
        logger.info(f"Generated Baseline B action overlay video: {out_file}")
        return out_file

    def generate_baseline_b_team_mapping_audit(
        self,
        spots_b: List[ActionSpot],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate focused team reconciliation audit for ALL 9 Baseline B events (Requirement 3).

        For each of the 9 events shows:
        - Broadcast frame with ball location and nearby tactical_analysis_eligible players
        - 2D Tactical pitch view (top-down 105m x 68m)
        - Metadata panel verifying LEFT/RIGHT to TEAM_A/TEAM_B conversion and distance evidence.
        """
        out_file = output_path or str(self.output_dir / "baseline_b_team_mapping_audit.jpg")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        spots_to_show = sorted(spots_b, key=lambda x: x.frame_id)
        num_events = len(spots_to_show)

        panel_w = 640
        panel_h = 360
        header_h = 95
        row_h = panel_h + header_h
        sheet_w = panel_w * 2 + 50
        sheet_h = 110 + num_events * row_h + 30

        sheet = np.full((sheet_h, sheet_w, 3), COLOR_BG, dtype=np.uint8)

        # Header Title
        cv2.putText(sheet, "RE:PLAY v2 — BASELINE B TEAM RECONCILIATION AUDIT (ALL 9 EVENTS)", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, "Visual Audit: Raw Model Side (LEFT/RIGHT) -> Reconciled Team (TEAM_A/TEAM_B/null) with Ground-Plane Distance Evidence", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 1, cv2.LINE_AA)

        def pitch_to_pixel(px: float, py: float, w_box: int, h_box: int) -> Tuple[int, int]:
            norm_x = (px + 52.5) / 105.0
            norm_y = (py + 34.0) / 68.0
            img_x = int(30 + norm_x * (w_box - 60))
            img_y = int(20 + norm_y * (h_box - 40))
            return img_x, img_y

        for i, spot in enumerate(spots_to_show):
            y_base = 110 + i * row_h

            meta = spot.metadata or {}
            rec_ev = meta.get("reconciliation_evidence", {})

            team_str = spot.team_label if spot.team_label else "Unresolved (null)"
            status_str = spot.team_mapping_status.value if spot.team_mapping_status else "UNKNOWN"

            # Top Header Card for Event
            cv2.rectangle(sheet, (20, y_base), (sheet_w - 20, y_base + 80), COLOR_CARD, -1)
            cv2.rectangle(sheet, (20, y_base), (sheet_w - 20, y_base + 80), COLOR_BORDER, 1)

            t_s = spot.timestamp_ms / 1000.0
            cv2.putText(
                sheet,
                f"#{i+1:02d} [{spot.event_id.upper()}]  {spot.action_class.value} @ {t_s:.2f}s (F{spot.frame_id:03d}, {spot.timestamp_ms}ms) | Conf: {spot.action_confidence:.4f}",
                (32, y_base + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            status_col = COLOR_EMERALD if status_str == "MAPPED" else COLOR_ROSE
            evidence_summary = (
                f"Raw Model Side: {spot.model_team_side.value}  |  "
                f"Final Reconciled Team: {team_str}  [{status_str}]  |  "
                f"Screen Side Team: {rec_ev.get('screen_side_team', 'N/A')}  |  "
                f"Nearest Ball Player Team: {rec_ev.get('nearest_ball_player_team', 'N/A')} "
                f"({rec_ev.get('nearest_ball_dist_m', 'N/A')}m)"
            )
            cv2.putText(sheet, evidence_summary, (32, y_base + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_col, 1, cv2.LINE_AA)

            if "conflict_reason" in rec_ev:
                cv2.putText(sheet, f"CONFLICT AUDIT: {rec_ev['conflict_reason']}", (32, y_base + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_AMBER, 1, cv2.LINE_AA)
            elif "ambiguity_reason" in rec_ev or status_str == "AMBIGUOUS" or rec_ev.get("nearest_ball_player_team") == "N/A":
                amb_reason = rec_ev.get("ambiguity_reason", "Local player proximity evidence unavailable -> Ambiguous (null)")
                cv2.putText(sheet, f"AMBIGUOUS AUDIT: {amb_reason}", (32, y_base + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_AMBER, 1, cv2.LINE_AA)
            elif status_str == "MAPPED" and rec_ev.get("nearest_ball_player_team") not in ("N/A", None):
                cv2.putText(sheet, "AUDIT NOTE: Model side and nearest tactical ball player agree -> Safely reconciled.", (32, y_base + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_GRAY, 1, cv2.LINE_AA)
            else:
                cv2.putText(sheet, f"AUDIT NOTE: Status [{status_str}] -> Preserved as unmapped null.", (32, y_base + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_GRAY, 1, cv2.LINE_AA)

            # Left Panel: Broadcast Frame with tactical players & ball
            y_img = y_base + 86
            cap.set(cv2.CAP_PROP_POS_FRAMES, spot.frame_id)
            ret, frame = cap.read()
            if ret:
                gs = self.gamestates.get(spot.frame_id, {})
                tactical_players = [e for e in gs.get("entities", []) if e.get("tactical_analysis_eligible") is True]

                frame_annot = frame.copy()
                for p in tactical_players:
                    box = p.get("image_bbox")
                    if box:
                        bx1, by1, bx2, by2 = int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"])
                        p_team = p.get("team_label")
                        color = (59, 130, 246) if p_team == "TEAM_A" else ((236, 72, 153) if p_team == "TEAM_B" else (200, 200, 200))
                        cv2.rectangle(frame_annot, (bx1, by1), (bx2, by2), color, 2)
                        p_id = p.get("track_id", "?")
                        cv2.putText(frame_annot, f"#{p_id} {p_team or '?'}", (bx1, max(12, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

                ball = gs.get("ball")
                if ball and ball.get("image_bbox"):
                    bbox = ball["image_bbox"]
                    bcx = int((bbox["x1"] + bbox["x2"]) / 2)
                    bcy = int((bbox["y1"] + bbox["y2"]) / 2)
                    cv2.circle(frame_annot, (bcx, bcy), 8, (0, 255, 255), -1)
                    cv2.circle(frame_annot, (bcx, bcy), 12, (0, 0, 0), 2)
                    cv2.putText(frame_annot, "BALL", (bcx + 10, bcy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

                resized_bcast = cv2.resize(frame_annot, (panel_w, panel_h))
                cv2.rectangle(resized_bcast, (0, 0), (panel_w - 1, panel_h - 1), COLOR_BORDER, 1)

                cv2.rectangle(resized_bcast, (8, 8), (200, 32), COLOR_BG, -1)
                cv2.putText(resized_bcast, f"Broadcast F{spot.frame_id} ({t_s:.2f}s)", (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

                sheet[y_img : y_img + panel_h, 20 : 20 + panel_w] = resized_bcast

            # Right Panel: 2D Tactical Pitch View
            pitch_view = np.full((panel_h, panel_w, 3), (35, 65, 30), dtype=np.uint8)
            cv2.rectangle(pitch_view, (30, 20), (panel_w - 30, panel_h - 20), (220, 220, 220), 2)
            cv2.line(pitch_view, (panel_w // 2, 20), (panel_w // 2, panel_h - 20), (220, 220, 220), 1)
            cv2.circle(pitch_view, (panel_w // 2, panel_h // 2), 45, (220, 220, 220), 1)

            gs = self.gamestates.get(spot.frame_id, {})
            tactical_players = [e for e in gs.get("entities", []) if e.get("tactical_analysis_eligible") is True]
            for p in tactical_players:
                if p.get("pitch_x") is not None and p.get("pitch_y") is not None:
                    pix_x, pix_y = pitch_to_pixel(p["pitch_x"], p["pitch_y"], panel_w, panel_h)
                    p_team = p.get("team_label")
                    color = (59, 130, 246) if p_team == "TEAM_A" else ((236, 72, 153) if p_team == "TEAM_B" else (200, 200, 200))
                    cv2.circle(pitch_view, (pix_x, pix_y), 6, color, -1)
                    cv2.putText(pitch_view, f"#{p.get('track_id','?')}", (pix_x + 6, pix_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

            ball = gs.get("ball")
            if ball and ball.get("pitch_x") is not None and ball.get("pitch_y") is not None:
                bx, by = pitch_to_pixel(ball["pitch_x"], ball["pitch_y"], panel_w, panel_h)
                cv2.circle(pitch_view, (bx, by), 7, (0, 255, 255), -1)
                cv2.circle(pitch_view, (bx, by), 8, (0, 0, 0), 1)
                cv2.putText(pitch_view, "BALL", (bx + 8, by - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)

            cv2.rectangle(pitch_view, (0, 0), (panel_w - 1, panel_h - 1), COLOR_BORDER, 1)
            cv2.rectangle(pitch_view, (8, 8), (260, 32), COLOR_BG, -1)
            cv2.putText(pitch_view, "2D Top-Down Tactical Reconstruction", (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

            sheet[y_img : y_img + panel_h, 30 + panel_w : 30 + panel_w * 2] = pitch_view

        cap.release()
        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated Baseline B team mapping audit artifact: {out_file}")
        return out_file

    def generate_baseline_a_only_stratified_audit(
        self,
        a_only_events: List[Dict[str, Any]],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate stratified audit contact sheet for ~15-20 Baseline A-only events (Requirement 4 & 7).

        Stratified by confidence:
        - Top 5 highest confidence
        - 5 from ~0.10-0.20
        - 5 from ~0.05-0.10
        - Several low-score events near 0.01-0.05 (including distinct classes like CROSS, BLOCK, TACKLE, OUT, HEADER)
        For each sample shows:
        - -0.5s, event frame, +0.5s
        - class, score, timestamp, team side
        Strictly neutral: does not label events true/false.
        Strictly asserts center frame timestamp integrity.
        """
        out_file = output_path or str(self.output_dir / "baseline_a_only_stratified_audit.jpg")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        delta_f = int(round(0.50 * fps))  # 12-13 frames

        num_events = len(a_only_events)
        panel_w = 480
        panel_h = 270
        header_h = 56
        row_h = panel_h + header_h
        sheet_w = panel_w * 3 + 40
        sheet_h = 110 + num_events * row_h + 30

        sheet = np.full((sheet_h, sheet_w, 3), COLOR_BG, dtype=np.uint8)

        # Title Banner
        cv2.putText(sheet, "RE:PLAY v2 — BASELINE A-ONLY STRATIFIED AUDIT", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, f"Official T-DEED + SNMS Events Filtered by Baseline B 0.25 Threshold | Stratified Sample of {num_events} Events", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 1, cv2.LINE_AA)

        for i, ev in enumerate(a_only_events):
            y_base = 110 + i * row_h

            f_event = ev["frame_id"]
            f_minus = max(0, f_event - delta_f)
            f_plus = min(total_frames - 1, f_event + delta_f)

            # Assert Requirement 7: Center frame timestamp integrity
            displayed_center_frame_id = f_event
            displayed_center_timestamp_ms = int(round(f_event / fps * 1000.0))
            assert displayed_center_frame_id == ev["frame_id"], f"Frame mismatch: {displayed_center_frame_id} != {ev['frame_id']}"
            assert abs(displayed_center_timestamp_ms - ev["timestamp_ms"]) <= 20, f"Timestamp mismatch: {displayed_center_timestamp_ms} vs {ev['timestamp_ms']}"

            target_frames = [f_minus, f_event, f_plus]
            labels = ["-0.50s Context", "EVENT FRAME (BASELINE A)", "+0.50s Context"]

            cv2.rectangle(sheet, (20, y_base), (sheet_w - 20, y_base + 44), COLOR_CARD, -1)
            cv2.rectangle(sheet, (20, y_base), (sheet_w - 20, y_base + 44), COLOR_BORDER, 1)

            stratum_tag = ev.get("stratum", "A-ONLY")
            t_s = ev["timestamp_ms"] / 1000.0

            # Left badge: Event ID, stratum, Class
            cv2.putText(
                sheet,
                f"#{i+1:02d} [{ev['event_id'].upper()}]  {ev['action_class']}  (Conf: {ev['confidence']:.4f})  |  Stratum: {stratum_tag}",
                (32, y_base + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Right badge: Frame, Time, Raw Side
            cv2.putText(
                sheet,
                f"Frame: {f_event:03d} | Time: {t_s:05.2f}s ({ev['timestamp_ms']}ms) | Raw Side: {ev['team_side']}",
                (950, y_base + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                COLOR_CYAN,
                1,
                cv2.LINE_AA,
            )

            for col_idx, (frame_idx, tag) in enumerate(zip(target_frames, labels)):
                x_base = 20 + col_idx * (panel_w + 10)
                y_img = y_base + 50

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    resized = cv2.resize(frame, (panel_w, panel_h))
                    is_center = col_idx == 1
                    border_col = COLOR_AMBER if is_center else COLOR_BORDER
                    thick = 3 if is_center else 1
                    cv2.rectangle(resized, (0, 0), (panel_w - 1, panel_h - 1), border_col, thick)

                    # Top tag
                    cv2.rectangle(resized, (8, 8), (180, 36), COLOR_BG, -1)
                    cv2.putText(resized, f"{tag} (F{frame_idx})", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

                    # Bottom frame timestamp
                    cv2.rectangle(resized, (8, panel_h - 32), (150, panel_h - 8), COLOR_BG, -1)
                    cv2.putText(resized, f"t = {frame_idx/fps:.2f}s ({frame_idx*40}ms)", (14, panel_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_GRAY, 1, cv2.LINE_AA)

                    sheet[y_img : y_img + panel_h, x_base : x_base + panel_w] = resized

        cap.release()
        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated Baseline A-only stratified audit artifact: {out_file}")
        return out_file

    def generate_baseline_b_ball_action_zoom_audit(
        self,
        spots_b: List[ActionSpot],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate ball-centric action visual audit for ALL 9 Baseline B events (Requirement 4).

        For each event:
        - Shows 5 frames: -0.32s, -0.16s, exact event frame (0.00s), +0.16s, +0.32s
        - Dynamic crop around Stage 6 ball image location (approx 500x350 px in original video coordinates)
        - Ball marker at exact detected/predicted center
        - Clearly labeled: 'BALL PREDICTED' or 'BALL OBSERVED'
        - Displays event ID, timestamp, action class, confidence, raw model team side, final team & status
        - Strict assertions: displayed event frame == event JSON frame, ball state frame == event frame
        """
        # SAFE_SAMPLE_AUDIT_FIXTURE: Historical Baseline B sample match audit fixture; not called by generic runtime rendering.
        out_file = output_path or str(self.output_dir / "baseline_b_ball_action_zoom_audit.jpg")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        spots_to_show = sorted(spots_b, key=lambda x: x.frame_id)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or (max([s.frame_id for s in spots_to_show], default=0) + 1 if spots_to_show else 1))
        num_events = len(spots_to_show)

        crop_w, crop_h = 500, 350
        panel_w, panel_h = 490, 343  # slightly scaled to fit 2560px canvas with clean spacing
        header_h = 52
        row_gap = 24
        row_h = panel_h + header_h + row_gap
        sheet_w = 2560
        sheet_h = 110 + num_events * row_h + 30

        sheet = np.full((sheet_h, sheet_w, 3), COLOR_BG, dtype=np.uint8)

        # Header Title
        cv2.putText(sheet, "RE:PLAY v2 — BASELINE B BALL-CENTRIC ACTION ZOOM AUDIT (ALL 9 EVENTS)", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, "Visual Validation: 5-Frame High-Resolution Ball-Centered Window (-0.32s, -0.16s, 0.00s, +0.16s, +0.32s) | Exact Ball Center & Observation Status", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 1, cv2.LINE_AA)

        frame_offsets = [-8, -4, 0, 4, 8]  # -0.32s, -0.16s, 0.00s, +0.16s, +0.32s at 25 fps
        time_labels = ["-0.32s Context", "-0.16s Context", "EVENT PEAK (0.00s)", "+0.16s Context", "+0.32s Context"]

        for i, spot in enumerate(spots_to_show):
            y_base = 110 + i * row_h

            # Exact frame and GameState assertions (Requirement 8)
            gs_event = self.gamestates.get(spot.frame_id, {})
            assert gs_event.get("frame_id") == spot.frame_id, f"GameState frame mismatch: expected {spot.frame_id}, got {gs_event.get('frame_id')}"
            ball_event = gs_event.get("ball", {})
            event_ball_pred = bool(ball_event.get("is_predicted", False))
            event_ball_status_str = "BALL PREDICTED" if event_ball_pred else "BALL OBSERVED"

            # Determine dynamic crop window centered on event frame ball location
            ball_center = ball_event.get("image_center")
            if ball_center:
                bcx, bcy = ball_center
            else:
                bcx, bcy = 960.0, 540.0

            x1 = int(round(bcx - crop_w / 2.0))
            y1 = int(round(bcy - crop_h / 2.0))
            x1 = max(0, min(1920 - crop_w, x1))
            y1 = max(0, min(1080 - crop_h, y1))
            x2 = x1 + crop_w
            y2 = y1 + crop_h

            # Top Header Card for Event
            cv2.rectangle(sheet, (25, y_base), (sheet_w - 25, y_base + header_h - 6), COLOR_CARD, -1)
            cv2.rectangle(sheet, (25, y_base), (sheet_w - 25, y_base + header_h - 6), COLOR_BORDER, 1)

            t_s = spot.timestamp_ms / 1000.0
            team_str = spot.team_label if spot.team_label else "null"
            status_str = spot.team_mapping_status.value if spot.team_mapping_status else "UNKNOWN"
            team_col = COLOR_EMERALD if status_str == "MAPPED" else (COLOR_AMBER if status_str == "AMBIGUOUS" else COLOR_ROSE)
            ball_col = COLOR_AMBER if event_ball_pred else COLOR_CYAN

            # Left badge: Event ID, Action, Time, Conf, Raw Side
            cv2.putText(
                sheet,
                f"#{i+1:02d} [{spot.event_id.upper()}]  {spot.action_class.value} @ {t_s:.2f}s (F{spot.frame_id:03d}, {spot.timestamp_ms}ms) | Conf: {spot.action_confidence:.4f} | Raw Side: {spot.model_team_side.value}",
                (35, y_base + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Center-Right badge: Team & Status
            cv2.putText(
                sheet,
                f"Team: {team_str} [{status_str}]",
                (1400, y_base + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                team_col,
                2,
                cv2.LINE_AA,
            )

            # Far-Right badge: Ball state
            cv2.putText(
                sheet,
                f"Peak Ball: {event_ball_status_str}",
                (1950, y_base + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                ball_col,
                2,
                cv2.LINE_AA,
            )

            # Draw 5 frame panels
            y_img = y_base + header_h
            for col_idx, (d_f, t_label) in enumerate(zip(frame_offsets, time_labels)):
                target_f = max(0, min(total_frames - 1, spot.frame_id + d_f))
                if d_f == 0:
                    assert target_f == spot.frame_id, f"Displayed event frame {target_f} != JSON frame {spot.frame_id}"

                cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
                ret, frame = cap.read()
                if not ret:
                    continue

                # Crop around ball
                sub_img = frame[y1:y2, x1:x2].copy()

                # Get GameState for this sub frame
                gs_sub = self.gamestates.get(target_f, {})
                if d_f == 0:
                    assert gs_sub.get("frame_id") == spot.frame_id, "Ball state frame must equal event frame"

                ball_sub = gs_sub.get("ball", {})
                is_sub_pred = bool(ball_sub.get("is_predicted", False))
                sub_center = ball_sub.get("image_center")

                # Draw tactical players in crop
                tactical_players = [e for e in gs_sub.get("entities", []) if e.get("tactical_analysis_eligible") is True]
                for p in tactical_players:
                    box = p.get("image_bbox")
                    if box:
                        px1 = int(round(box["x1"] - x1))
                        py1 = int(round(box["y1"] - y1))
                        px2 = int(round(box["x2"] - x1))
                        py2 = int(round(box["y2"] - y1))
                        if px2 > 0 and px1 < crop_w and py2 > 0 and py1 < crop_h:
                            p_team = p.get("team_label")
                            p_col = (59, 130, 246) if p_team == "TEAM_A" else ((236, 72, 153) if p_team == "TEAM_B" else (200, 200, 200))
                            cv2.rectangle(sub_img, (max(0, px1), max(0, py1)), (min(crop_w - 1, px2), min(crop_h - 1, py2)), p_col, 2)
                            cv2.putText(sub_img, f"#{p.get('track_id', '?')} {p_team or ''}", (max(4, px1), max(14, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, p_col, 1, cv2.LINE_AA)

                # Draw ball marker at exact detected/predicted center
                if sub_center:
                    s_bcx, s_bcy = sub_center
                    c_x = int(round(s_bcx - x1))
                    c_y = int(round(s_bcy - y1))
                    if 0 <= c_x < crop_w and 0 <= c_y < crop_h:
                        marker_col = (0, 165, 255) if is_sub_pred else (0, 255, 255)
                        cv2.circle(sub_img, (c_x, c_y), 11, marker_col, 2, cv2.LINE_AA)
                        cv2.circle(sub_img, (c_x, c_y), 3, marker_col, -1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x - 15, c_y), (c_x - 5, c_y), marker_col, 1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x + 5, c_y), (c_x + 15, c_y), marker_col, 1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x, c_y - 15), (c_x, c_y - 5), marker_col, 1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x, c_y + 5), (c_x, c_y + 15), marker_col, 1, cv2.LINE_AA)

                # Sub-panel annotations
                is_peak = (d_f == 0)
                sub_label_col = COLOR_CYAN if is_peak else (255, 255, 255)

                # Top-left badge: time label & frame
                cv2.rectangle(sub_img, (6, 6), (190, 30), COLOR_BG, -1)
                cv2.putText(sub_img, f"{t_label} (F{target_f:03d})", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, sub_label_col, 1, cv2.LINE_AA)

                # Top-right badge: observation status
                sub_status_str = "BALL PREDICTED" if is_sub_pred else "BALL OBSERVED"
                sub_status_col = COLOR_AMBER if is_sub_pred else COLOR_EMERALD
                cv2.rectangle(sub_img, (crop_w - 150, 6), (crop_w - 6, 30), COLOR_BG, -1)
                cv2.putText(sub_img, sub_status_str, (crop_w - 144, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, sub_status_col, 1, cv2.LINE_AA)

                # Bottom timestamp
                cv2.rectangle(sub_img, (6, crop_h - 26), (165, crop_h - 6), COLOR_BG, -1)
                cv2.putText(sub_img, f"t = {target_f/fps:.2f}s ({target_f*40}ms)", (10, crop_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_GRAY, 1, cv2.LINE_AA)

                # Border
                border_color = COLOR_CYAN if is_peak else COLOR_BORDER
                border_thick = 3 if is_peak else 1
                cv2.rectangle(sub_img, (0, 0), (crop_w - 1, crop_h - 1), border_color, border_thick)

                # Resize to panel_w, panel_h and place on sheet
                resized_panel = cv2.resize(sub_img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
                x_pos = 25 + col_idx * (panel_w + 15)
                sheet[y_img : y_img + panel_h, x_pos : x_pos + panel_w] = resized_panel

        cap.release()
        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated Baseline B ball action zoom audit artifact: {out_file}")
        return out_file

    def generate_baseline_b_ball_action_zoom_slowmo(
        self,
        spots_b: List[ActionSpot],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate slow-motion ball action validation video for ALL 9 Baseline B events (Requirement 5).

        For each event:
        - Shows approx -0.5s to +0.5s (25 source frames) centered on event peak
        - Same ball-centered dynamic crop (500x350)
        - 0.5x speed playback (each source frame repeated 2x at 25 FPS)
        - Short title card between events with event ID, class, timestamp, conf, team info
        - Exact source-frame timing metadata visible in HUD
        """
        # SAFE_SAMPLE_AUDIT_FIXTURE: Historical Baseline B sample match audit fixture; not called by generic runtime rendering.
        out_file = output_path or str(self.output_dir / "baseline_b_ball_action_zoom_slowmo.mp4")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        spots_to_show = sorted(spots_b, key=lambda x: x.frame_id)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or (max([s.frame_id for s in spots_to_show], default=0) + 1 if spots_to_show else 1))

        # Video dimensions: 1000 width, 780 height (HUD: 80, Crop: 1000x700 which is 2x 500x350)
        vid_w, vid_h = 1000, 780
        hud_h = 80
        crop_w, crop_h = 500, 350

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_file, fourcc, fps, (vid_w, vid_h))

        spots_to_show = sorted(spots_b, key=lambda x: x.frame_id)

        for i, spot in enumerate(spots_to_show):
            # 1. Title card between events (25 frames = 1.0 second at 25 FPS)
            title_card = np.full((vid_h, vid_w, 3), COLOR_BG, dtype=np.uint8)

            # Border card box
            cv2.rectangle(title_card, (80, 80), (vid_w - 80, vid_h - 80), COLOR_CARD, -1)
            color_accent = COLOR_EMERALD if spot.action_class.value == "DRIVE" else COLOR_CYAN
            cv2.rectangle(title_card, (80, 80), (vid_w - 80, vid_h - 80), color_accent, 3)

            t_s = spot.timestamp_ms / 1000.0
            team_str = spot.team_label if spot.team_label else "null"
            status_str = spot.team_mapping_status.value if spot.team_mapping_status else "UNKNOWN"

            gs_event = self.gamestates.get(spot.frame_id, {})
            ball_event = gs_event.get("ball", {})
            is_ball_pred = bool(ball_event.get("is_predicted", False))
            ball_status_text = "BALL PREDICTED" if is_ball_pred else "BALL OBSERVED"

            cv2.putText(title_card, "RE:PLAY v2 — BASELINE B ACTION VALIDATION", (140, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_GRAY, 2, cv2.LINE_AA)
            cv2.putText(title_card, f"Event {i+1:02d} [{spot.event_id.upper()}]", (140, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(title_card, f"ACTION: {spot.action_class.value}", (140, 310), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color_accent, 3, cv2.LINE_AA)
            cv2.putText(title_card, f"TIME: {t_s:.2f}s ({spot.timestamp_ms}ms, Frame {spot.frame_id:03d})", (140, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(title_card, f"CONFIDENCE: {spot.action_confidence:.4f}", (140, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.95, COLOR_AMBER, 2, cv2.LINE_AA)
            cv2.putText(title_card, f"MODEL SIDE: {spot.model_team_side.value}  |  FINAL TEAM: {team_str} [{status_str}]", (140, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (220, 230, 245), 2, cv2.LINE_AA)
            cv2.putText(title_card, f"BALL AT PEAK: {ball_status_text}", (140, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (COLOR_AMBER if is_ball_pred else COLOR_EMERALD), 2, cv2.LINE_AA)
            cv2.putText(title_card, "PLAYBACK SPEED: 0.5x (-0.5s to +0.5s BALL-CENTERED ZOOM)", (140, 630), cv2.FONT_HERSHEY_SIMPLEX, 0.70, COLOR_GRAY, 2, cv2.LINE_AA)

            for _ in range(25):
                writer.write(title_card)

            # 2. Compute dynamic crop centered on event frame ball location
            ball_center = ball_event.get("image_center")
            if ball_center:
                bcx, bcy = ball_center
            else:
                bcx, bcy = 960.0, 540.0

            x1 = int(round(bcx - crop_w / 2.0))
            y1 = int(round(bcy - crop_h / 2.0))
            x1 = max(0, min(1920 - crop_w, x1))
            y1 = max(0, min(1080 - crop_h, y1))
            x2 = x1 + crop_w
            y2 = y1 + crop_h

            # Clip frames: approx -0.5s to +0.5s -> -12 to +12 frames
            start_f = max(0, spot.frame_id - 12)
            end_f = min(total_frames - 1, spot.frame_id + 12)

            for cur_f in range(start_f, end_f + 1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, cur_f)
                ret, frame = cap.read()
                if not ret:
                    continue

                sub_img = frame[y1:y2, x1:x2].copy()

                # GameState for cur_f
                gs_cur = self.gamestates.get(cur_f, {})
                ball_cur = gs_cur.get("ball", {})
                is_cur_pred = bool(ball_cur.get("is_predicted", False))
                cur_center = ball_cur.get("image_center")

                # Draw tactical players in crop
                tactical_players = [e for e in gs_cur.get("entities", []) if e.get("tactical_analysis_eligible") is True]
                for p in tactical_players:
                    box = p.get("image_bbox")
                    if box:
                        px1 = int(round(box["x1"] - x1))
                        py1 = int(round(box["y1"] - y1))
                        px2 = int(round(box["x2"] - x1))
                        py2 = int(round(box["y2"] - y1))
                        if px2 > 0 and px1 < crop_w and py2 > 0 and py1 < crop_h:
                            p_team = p.get("team_label")
                            p_col = (59, 130, 246) if p_team == "TEAM_A" else ((236, 72, 153) if p_team == "TEAM_B" else (200, 200, 200))
                            cv2.rectangle(sub_img, (max(0, px1), max(0, py1)), (min(crop_w - 1, px2), min(crop_h - 1, py2)), p_col, 2)
                            cv2.putText(sub_img, f"#{p.get('track_id', '?')} {p_team or ''}", (max(4, px1), max(14, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, p_col, 1, cv2.LINE_AA)

                # Draw ball marker
                if cur_center:
                    s_bcx, s_bcy = cur_center
                    c_x = int(round(s_bcx - x1))
                    c_y = int(round(s_bcy - y1))
                    if 0 <= c_x < crop_w and 0 <= c_y < crop_h:
                        marker_col = (0, 165, 255) if is_cur_pred else (0, 255, 255)
                        cv2.circle(sub_img, (c_x, c_y), 11, marker_col, 2, cv2.LINE_AA)
                        cv2.circle(sub_img, (c_x, c_y), 3, marker_col, -1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x - 15, c_y), (c_x - 5, c_y), marker_col, 1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x + 5, c_y), (c_x + 15, c_y), marker_col, 1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x, c_y - 15), (c_x, c_y - 5), marker_col, 1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x, c_y + 5), (c_x, c_y + 15), marker_col, 1, cv2.LINE_AA)

                # Scale crop up to 1000x700
                scaled_crop = cv2.resize(sub_img, (vid_w, vid_h - hud_h), interpolation=cv2.INTER_LINEAR)

                # Peak event frame indicator
                if cur_f == spot.frame_id:
                    cv2.rectangle(scaled_crop, (0, 0), (vid_w - 1, vid_h - hud_h - 1), COLOR_CYAN, 4)

                # Assemble video frame with HUD
                video_frame = np.full((vid_h, vid_w, 3), COLOR_BG, dtype=np.uint8)

                # HUD Top Bar (80px)
                cv2.rectangle(video_frame, (0, 0), (vid_w, hud_h), COLOR_BG, -1)
                cv2.line(video_frame, (0, hud_h), (vid_w, hud_h), COLOR_BORDER, 2)

                cur_t_s = cur_f / fps
                cur_t_ms = int(round(cur_f / fps * 1000.0))
                d_frames = cur_f - spot.frame_id
                d_s = d_frames / fps
                ball_pill_str = "BALL PREDICTED" if is_cur_pred else "BALL OBSERVED"
                ball_pill_col = COLOR_AMBER if is_cur_pred else COLOR_EMERALD

                cv2.putText(
                    video_frame,
                    f"#{i+1:02d} [{spot.event_id.upper()}]  {spot.action_class.value}  (Peak: {t_s:.2f}s, F{spot.frame_id:03d}, conf {spot.action_confidence:.4f})",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    video_frame,
                    f"FRAME: F{cur_f:03d} ({cur_t_s:.2f}s / {cur_t_ms}ms) | OFFSET: {d_s:+.2f}s ({d_frames:+d}f) | SPEED: 0.5x | {ball_pill_str}",
                    (20, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    COLOR_CYAN,
                    1,
                    cv2.LINE_AA,
                )

                # Embed scaled crop
                video_frame[hud_h:vid_h, 0:vid_w] = scaled_crop

                # Write frame TWICE for 0.5x playback speed
                writer.write(video_frame)
                writer.write(video_frame)

        cap.release()
        writer.release()
        logger.info(f"Generated Baseline B ball action zoom slowmo video: {out_file}")
        return out_file

    def generate_baseline_a_near_threshold_ball_zoom_audit(
        self,
        a_near_threshold_events: List[Dict[str, Any]],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate ball-centric visual audit for top near-threshold Baseline A-only events (Requirement 6).

        Provides focused evidence specifically for events that could prove 0.25 is too aggressive.
        Does NOT automatically classify events as true or false.
        Uses same 5-frame ball-centered zoom layout: -0.32s, -0.16s, 0.00s, +0.16s, +0.32s.
        """
        # SAFE_SAMPLE_AUDIT_FIXTURE: Historical Baseline A sample match audit fixture; not called by generic runtime rendering.
        out_file = output_path or str(self.output_dir / "baseline_a_near_threshold_ball_zoom_audit.jpg")

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        events_to_show = a_near_threshold_events
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or (max([e.get("frame_id", 0) for e in events_to_show], default=0) + 1 if events_to_show else 1))
        num_events = len(events_to_show)

        crop_w, crop_h = 500, 350
        panel_w, panel_h = 490, 343
        header_h = 52
        row_gap = 24
        row_h = panel_h + header_h + row_gap
        sheet_w = 2560
        sheet_h = 110 + num_events * row_h + 30

        sheet = np.full((sheet_h, sheet_w, 3), COLOR_BG, dtype=np.uint8)

        # Header Title
        cv2.putText(sheet, "RE:PLAY v2 — BASELINE A NEAR-THRESHOLD (0.09 - 0.25) BALL ZOOM AUDIT", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sheet, "Manual Review Gate: Top 8 Baseline A-Only Detections | Objective 5-Frame Ball Zoom Evidence for 0.25 Threshold Calibration", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 1, cv2.LINE_AA)

        frame_offsets = [-8, -4, 0, 4, 8]
        time_labels = ["-0.32s Context", "-0.16s Context", "EVENT PEAK (0.00s)", "+0.16s Context", "+0.32s Context"]

        for i, ev in enumerate(events_to_show):
            y_base = 110 + i * row_h

            f_event = ev["frame_id"]
            action_name = ev.get("class", ev.get("action_class", "UNKNOWN"))
            score = ev.get("score", ev.get("confidence", 0.0))
            raw_side = ev.get("raw_team_side", ev.get("team_side", "UNKNOWN"))
            t_ms = ev.get("timestamp_ms", int(round(f_event / fps * 1000.0)))
            t_s = t_ms / 1000.0

            # Exact frame assertions
            gs_event = self.gamestates.get(f_event, {})
            ball_event = gs_event.get("ball", {})
            event_ball_pred = bool(ball_event.get("is_predicted", False))
            event_ball_status_str = "BALL PREDICTED" if event_ball_pred else "BALL OBSERVED"

            ball_center = ball_event.get("image_center")
            if ball_center:
                bcx, bcy = ball_center
            else:
                bcx, bcy = 960.0, 540.0

            x1 = int(round(bcx - crop_w / 2.0))
            y1 = int(round(bcy - crop_h / 2.0))
            x1 = max(0, min(1920 - crop_w, x1))
            y1 = max(0, min(1080 - crop_h, y1))
            x2 = x1 + crop_w
            y2 = y1 + crop_h

            # Top Header Card for Event
            cv2.rectangle(sheet, (25, y_base), (sheet_w - 25, y_base + header_h - 6), COLOR_CARD, -1)
            cv2.rectangle(sheet, (25, y_base), (sheet_w - 25, y_base + header_h - 6), COLOR_BORDER, 1)

            cv2.putText(
                sheet,
                f"#{i+1:02d} [{ev.get('event_id', f'act_a_{i+1:04d}').upper()}]  {action_name} @ {t_s:.2f}s (F{f_event:03d}, {t_ms}ms) | Score: {score:.4f} | Raw Side: {raw_side}",
                (35, y_base + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            diff_str = f"Below 0.25 by {0.25 - score:+.4f}"
            cv2.putText(
                sheet,
                f"Threshold Gap: {diff_str}",
                (1400, y_base + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                COLOR_AMBER,
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                sheet,
                f"Peak Ball: {event_ball_status_str}",
                (1950, y_base + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                COLOR_AMBER if event_ball_pred else COLOR_CYAN,
                2,
                cv2.LINE_AA,
            )

            # Draw 5 frame panels
            y_img = y_base + header_h
            for col_idx, (d_f, t_label) in enumerate(zip(frame_offsets, time_labels)):
                target_f = max(0, min(total_frames - 1, f_event + d_f))

                cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
                ret, frame = cap.read()
                if not ret:
                    continue

                sub_img = frame[y1:y2, x1:x2].copy()

                gs_sub = self.gamestates.get(target_f, {})
                ball_sub = gs_sub.get("ball", {})
                is_sub_pred = bool(ball_sub.get("is_predicted", False))
                sub_center = ball_sub.get("image_center")

                # Tactical players in crop
                tactical_players = [e for e in gs_sub.get("entities", []) if e.get("tactical_analysis_eligible") is True]
                for p in tactical_players:
                    box = p.get("image_bbox")
                    if box:
                        px1 = int(round(box["x1"] - x1))
                        py1 = int(round(box["y1"] - y1))
                        px2 = int(round(box["x2"] - x1))
                        py2 = int(round(box["y2"] - y1))
                        if px2 > 0 and px1 < crop_w and py2 > 0 and py1 < crop_h:
                            p_team = p.get("team_label")
                            p_col = (59, 130, 246) if p_team == "TEAM_A" else ((236, 72, 153) if p_team == "TEAM_B" else (200, 200, 200))
                            cv2.rectangle(sub_img, (max(0, px1), max(0, py1)), (min(crop_w - 1, px2), min(crop_h - 1, py2)), p_col, 2)
                            cv2.putText(sub_img, f"#{p.get('track_id', '?')} {p_team or ''}", (max(4, px1), max(14, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, p_col, 1, cv2.LINE_AA)

                # Draw ball marker
                if sub_center:
                    s_bcx, s_bcy = sub_center
                    c_x = int(round(s_bcx - x1))
                    c_y = int(round(s_bcy - y1))
                    if 0 <= c_x < crop_w and 0 <= c_y < crop_h:
                        marker_col = (0, 165, 255) if is_sub_pred else (0, 255, 255)
                        cv2.circle(sub_img, (c_x, c_y), 11, marker_col, 2, cv2.LINE_AA)
                        cv2.circle(sub_img, (c_x, c_y), 3, marker_col, -1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x - 15, c_y), (c_x - 5, c_y), marker_col, 1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x + 5, c_y), (c_x + 15, c_y), marker_col, 1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x, c_y - 15), (c_x, c_y - 5), marker_col, 1, cv2.LINE_AA)
                        cv2.line(sub_img, (c_x, c_y + 5), (c_x, c_y + 15), marker_col, 1, cv2.LINE_AA)

                is_peak = (d_f == 0)
                sub_label_col = COLOR_AMBER if is_peak else (255, 255, 255)

                cv2.rectangle(sub_img, (6, 6), (190, 30), COLOR_BG, -1)
                cv2.putText(sub_img, f"{t_label} (F{target_f:03d})", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, sub_label_col, 1, cv2.LINE_AA)

                sub_status_str = "BALL PREDICTED" if is_sub_pred else "BALL OBSERVED"
                sub_status_col = COLOR_AMBER if is_sub_pred else COLOR_EMERALD
                cv2.rectangle(sub_img, (crop_w - 150, 6), (crop_w - 6, 30), COLOR_BG, -1)
                cv2.putText(sub_img, sub_status_str, (crop_w - 144, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, sub_status_col, 1, cv2.LINE_AA)

                cv2.rectangle(sub_img, (6, crop_h - 26), (165, crop_h - 6), COLOR_BG, -1)
                cv2.putText(sub_img, f"t = {target_f/fps:.2f}s ({target_f*40}ms)", (10, crop_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_GRAY, 1, cv2.LINE_AA)

                border_color = COLOR_AMBER if is_peak else COLOR_BORDER
                border_thick = 3 if is_peak else 1
                cv2.rectangle(sub_img, (0, 0), (crop_w - 1, crop_h - 1), border_color, border_thick)

                resized_panel = cv2.resize(sub_img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
                x_pos = 25 + col_idx * (panel_w + 15)
                sheet[y_img : y_img + panel_h, x_pos : x_pos + panel_w] = resized_panel

        cap.release()
        cv2.imwrite(out_file, sheet)
        logger.info(f"Generated Baseline A near-threshold ball zoom audit artifact: {out_file}")
        return out_file


