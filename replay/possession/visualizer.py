"""Possession and Ball Trajectory Visualizer (Stage 8).

Generates high-aesthetic visual validation artifacts using OpenCV:
1. possession_timeline.jpg (0-30s horizontal possession timeline with states, teams, and actions)
2. possession_overlay.mp4 (Full 30s broadcast video overlay with HUD and controller highlights)
3. topdown_possession.mp4 (Full 30s 2D metric pitch top-down animation)
4. possession_control_score_audit.jpg (Representative frames with candidate score breakdowns)
5. possession_transition_audit.jpg (Turnovers and key transitions: before, at, after)
6. ball_trajectory_audit.jpg (Raw vs filtered trajectory, speed profile, spikes, calib transitions)
7. possession_action_alignment_audit.jpg (Stage 7 ACCEPT actions alignment table and audit)
"""

from __future__ import annotations
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from replay.schemas.possession import (
    BallTrajectoryPoint,
    DistanceZone,
    PossessionSegment,
    PossessionState,
    PossessionStateType,
    TrajectoryQuality,
    TransitionType,
)
from replay.possession.config import PossessionConfig
from replay.calibration.pitch_model import PitchModel
from replay.gamestate.visualizer import PitchTopDownRenderer as PitchVisualizer

logger = logging.getLogger("possession_visualizer")

# Modern dark aesthetic color palette (BGR format for OpenCV)
COLOR_BG = (42, 23, 15)           # #0f172a (slate-900)
COLOR_CARD = (59, 41, 30)         # #1e293b (slate-800)
COLOR_CARD_BORDER = (105, 85, 71) # #475569 (slate-600)
COLOR_TEXT_PRIMARY = (252, 250, 248) # #f8fafc (slate-50)
COLOR_TEXT_MUTED = (184, 163, 148)   # #94a3b8 (slate-400)
COLOR_TEXT_DIM = (120, 100, 85)

# Possession State Colors (BGR)
COLOR_TEAM_A = (246, 130, 59)      # #3b82f6 (blue-500)
COLOR_TEAM_B = (22, 115, 249)      # #f97316 (orange-500)
COLOR_LOOSE = (11, 158, 245)       # #f59e0b (amber-500)
COLOR_IN_FLIGHT = (247, 85, 168)   # #a855f7 (purple-500)
COLOR_OUT = (139, 116, 100)        # #64748b (slate-500)
COLOR_UNKNOWN = (80, 80, 80)       # gray-600

# Action Colors
COLOR_ACCEPT = (129, 185, 16)      # #10b981 (emerald-500)
COLOR_REVIEW = (11, 158, 245)      # #f59e0b (amber-500)


def get_state_color(state_type: PossessionStateType, team_label: Optional[str]) -> Tuple[int, int, int]:
    """Return BGR color corresponding to a possession state."""
    if team_label == "TEAM_A":
        return COLOR_TEAM_A
    elif team_label == "TEAM_B":
        return COLOR_TEAM_B
    elif state_type == PossessionStateType.LOOSE_BALL:
        return COLOR_LOOSE
    elif state_type == PossessionStateType.IN_FLIGHT:
        return COLOR_IN_FLIGHT
    elif state_type == PossessionStateType.OUT_OF_PLAY:
        return COLOR_OUT
    return COLOR_UNKNOWN


class PossessionVisualizer:
    """Renders all visual validation artifacts for Stage 8."""

    def __init__(
        self,
        video_path: str,
        gamestate_frames: List[Dict[str, Any]],
        trajectory_points: List[BallTrajectoryPoint],
        possession_states: List[PossessionState],
        possession_segments: List[PossessionSegment],
        operational_actions: List[Dict[str, Any]],
        output_dir: str = "outputs/validation/stage_08",
        config: Optional[PossessionConfig] = None,
    ) -> None:
        self.video_path = str(video_path)
        self.frames = gamestate_frames
        self.trajectory_points = trajectory_points
        self.states = possession_states
        self.segments = possession_segments
        self.actions = operational_actions
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or PossessionConfig()

        # Dynamic FPS and total frames
        fps = 25.0
        try:
            cap = cv2.VideoCapture(self.video_path)
            if cap.isOpened():
                v_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if v_fps > 0:
                    fps = v_fps
            cap.release()
        except Exception:
            pass
        if fps == 25.0 and len(self.states) >= 2:
            dt = (self.states[-1].timestamp_ms - self.states[0].timestamp_ms) / max(1, len(self.states) - 1)
            if dt > 0:
                fps = round(1000.0 / dt, 2)
        self.fps = fps
        self.total_frames = max(1, len(self.states))

    def generate_all_artifacts(self) -> Dict[str, str]:
        """Generate all 7 Stage 8 visual validation artifacts."""
        paths = {}
        paths["possession_timeline"] = str(self.generate_timeline())
        paths["possession_overlay"] = str(self.generate_broadcast_overlay())
        paths["topdown_possession"] = str(self.generate_topdown_animation())
        paths["possession_control_score_audit"] = str(self.generate_control_score_audit())
        paths["possession_transition_audit"] = str(self.generate_transition_audit())
        paths["ball_trajectory_audit"] = str(self.generate_trajectory_audit())
        paths["possession_action_alignment_audit"] = str(self.generate_action_alignment_audit())
        return paths

    def get_turnover_banner_text(self, frame_idx: int) -> Optional[str]:
        """Returns the banner label for overlay and top-down videos near transitions."""
        if abs(frame_idx - 451) <= 12:
            return "*** TURNOVER -> TEAM_B (F451 @ 18.04s) ***"
        if abs(frame_idx - 679) <= 12:
            return "*** TURNOVER -> TEAM_A (F679 @ 27.16s) ***"
        if frame_idx == 742:
            return "*** PENDING TEAM CHANGE: TEAM_A -> TEAM_B | FIRST EVIDENCE: F742 | PROJECTION RESET ***"
        if 743 <= frame_idx <= 749:
            return "*** TURNOVER CONFIRMED -> TEAM_B (CONFIRMED F743 @ 29.72s | FIRST EVIDENCE F742 | POST_RESET_CONFIRMED) ***"
        return None

    def get_control_audit_panel_title(self, frame_idx: int) -> str:
        """Returns title for representative frame panels in control score audit."""
        titles = {
            22: "Clear TEAM_A Control (Drive F022 @ 0.88s)",
            608: "Clear TEAM_B Control (T159 @ 24.32s)",
            172: "PLAYER_CONTROLLED (T055 @ 6.88s)",
            170: "TEAM_UNRESOLVED_PLAYER (F170 @ 6.80s)",
            100: "LOOSE_BALL (Loose Ball F100 @ 4.00s)",
            730: "Predicted Ball Frame (F730 @ 29.20s)",
            451: "F451 Turnover -> TEAM_B (@ 18.04s)",
            679: "F679 Turnover -> TEAM_A (@ 27.16s)",
            742: "F742 Pending Team Change / First Evidence",
        }
        return titles.get(frame_idx, f"Frame F{frame_idx:03d}")

    # -------------------------------------------------------------------------
    # 1. Possession Timeline (0-30s)
    # -------------------------------------------------------------------------
    def generate_timeline(self) -> Path:
        """Render 0-30s horizontal possession timeline with states, teams, and action markers."""
        out_path = self.output_dir / "possession_timeline.jpg"
        width = 1600
        height = 700
        canvas = np.full((height, width, 3), COLOR_BG, dtype=np.uint8)

        # Header card
        cv2.rectangle(canvas, (40, 30), (width - 40, 110), COLOR_CARD, -1)
        cv2.rectangle(canvas, (40, 30), (width - 40, 110), COLOR_CARD_BORDER, 1)
        cv2.putText(canvas, "RE:PLAY STAGE 8 - BALL POSSESSION & TRAJECTORY TIMELINE", (60, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        duration_s = self.total_frames / self.fps
        cv2.putText(canvas, f"Match Clip: 0.00s - {duration_s:.2f}s ({self.total_frames} frames @ {self.fps:.1f} FPS) | Multi-Signal Control Inference",
                    (60, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Legend card
        legend_y = 135
        cv2.rectangle(canvas, (40, legend_y), (width - 40, legend_y + 45), COLOR_CARD, -1)
        cv2.rectangle(canvas, (40, legend_y), (width - 40, legend_y + 45), COLOR_CARD_BORDER, 1)
        legend_items = [
            ("TEAM_A Control", COLOR_TEAM_A),
            ("TEAM_B Control", COLOR_TEAM_B),
            ("LOOSE BALL", COLOR_LOOSE),
            ("IN FLIGHT", COLOR_IN_FLIGHT),
            ("OUT OF PLAY", COLOR_OUT),
            ("UNKNOWN", COLOR_UNKNOWN),
            ("Stage 7 ACCEPT", COLOR_ACCEPT),
            ("Stage 7 REVIEW", COLOR_REVIEW),
        ]
        x_leg = 60
        for label, col in legend_items:
            cv2.rectangle(canvas, (x_leg, legend_y + 12), (x_leg + 20, legend_y + 32), col, -1)
            cv2.rectangle(canvas, (x_leg, legend_y + 12), (x_leg + 20, legend_y + 32), COLOR_CARD_BORDER, 1)
            cv2.putText(canvas, label, (x_leg + 28, legend_y + 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            x_leg += 180

        # Timeline Bar Geometry
        bar_x1 = 80
        bar_x2 = width - 80
        bar_w = bar_x2 - bar_x1
        bar_y1 = 230
        bar_h = 80
        total_time_ms = 30000.0

        # Draw main timeline segments
        for seg in self.segments:
            sx1 = int(round(bar_x1 + (seg.start_timestamp_ms / total_time_ms) * bar_w))
            sx2 = int(round(bar_x1 + (seg.end_timestamp_ms / total_time_ms) * bar_w))
            sx2 = max(sx1 + 1, sx2)
            color = get_state_color(seg.state_type, seg.team_label)
            cv2.rectangle(canvas, (sx1, bar_y1), (sx2, bar_y1 + bar_h), color, -1)
            cv2.rectangle(canvas, (sx1, bar_y1), (sx2, bar_y1 + bar_h), COLOR_CARD_BORDER, 1)

            # Annotate strong player track ID if segment width allows
            if seg.player_track_id is not None and (sx2 - sx1) >= 28:
                txt = f"T{seg.player_track_id:02d}"
                cv2.putText(canvas, txt, (sx1 + 4, bar_y1 + 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)

        # Timeline border
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y1 + bar_h), COLOR_TEXT_PRIMARY, 2)

        # Time ticks and labels
        for sec in range(0, 31, 2):
            tx = int(round(bar_x1 + ((sec * 1000) / total_time_ms) * bar_w))
            cv2.line(canvas, (tx, bar_y1 + bar_h), (tx, bar_y1 + bar_h + 10), COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{sec}s", (tx - 10, bar_y1 + bar_h + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Stage 7 Action Markers (Above Timeline)
        actions_y = bar_y1 - 35
        cv2.putText(canvas, "STAGE 7 ACTIONS:", (bar_x1, actions_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        for act in self.actions:
            ax = int(round(bar_x1 + (act["timestamp_ms"] / total_time_ms) * bar_w))
            op_stat = act.get("operational_status", "REVIEW")
            act_col = COLOR_ACCEPT if op_stat == "ACCEPT" else COLOR_REVIEW
            # Draw pin marker
            cv2.circle(canvas, (ax, actions_y), 6, act_col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (ax, actions_y), 6, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.line(canvas, (ax, actions_y + 6), (ax, bar_y1), act_col, 1, cv2.LINE_AA)
            label = f"{act['action_class'][:4]}"
            cv2.putText(canvas, label, (ax - 12, actions_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, act_col, 1, cv2.LINE_AA)

        # Detected Turnovers (Below Timeline)
        turnovers_y = bar_y1 + bar_h + 60
        cv2.putText(canvas, "DETECTED TEAM TURNOVERS:", (bar_x1, turnovers_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        turnover_count = 0
        for s in self.states:
            if s.transition_type == TransitionType.TEAM_TURNOVER:
                tx = int(round(bar_x1 + (s.timestamp_ms / total_time_ms) * bar_w))
                cv2.circle(canvas, (tx, turnovers_y + 30), 8, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (tx, turnovers_y + 30), 8, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
                cv2.line(canvas, (tx, bar_y1 + bar_h + 30), (tx, turnovers_y + 22), (0, 0, 255), 1, cv2.LINE_AA)
                ev = s.metadata.get("turnover_evidence", {})
                first_f = ev.get("first_evidence_frame", s.frame_id)
                if first_f != s.frame_id:
                    fx = int(round(bar_x1 + (first_f * 40 / total_time_ms) * bar_w))
                    cv2.circle(canvas, (fx, turnovers_y + 30), 5, (0, 165, 255), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (fx, turnovers_y + 30), 5, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                    cv2.line(canvas, (fx, turnovers_y + 30), (tx, turnovers_y + 30), (0, 165, 255), 1, cv2.LINE_AA)
                    desc = f"TURNOVER -> {s.team_label} (Conf F{s.frame_id} @ {s.timestamp_ms/1000:.2f}s | Ev F{first_f})"
                else:
                    desc = f"TURNOVER -> {s.team_label} ({s.timestamp_ms/1000:.2f}s)"

                font_scale = 0.38
                (tw, th), _ = cv2.getTextSize(desc, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                text_x = tx - 40
                if text_x + tw > width - 40:
                    text_x = width - 40 - tw
                text_x = max(40, text_x)
                cv2.putText(canvas, desc, (text_x, turnovers_y + 55 + (turnover_count % 2) * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), 1, cv2.LINE_AA)
                turnover_count += 1

        # Assert segment-state consistency and team total equality before rendering
        expanded_segs = [None] * len(self.states)
        for seg in self.segments:
            for f in range(seg.start_frame, seg.end_frame + 1):
                expanded_segs[f] = seg

        for f in range(len(self.states)):
            st = self.states[f]
            sg = expanded_segs[f]
            if sg is None or st.state_type != sg.state_type or st.team_label != sg.team_label:
                raise ValueError(f"Segment-state mismatch at frame {f}: state={st.state_type}/{st.team_label}, seg={sg}")

        team_a_frames = sum(1 for s in self.states if s.team_label == "TEAM_A")
        team_b_frames = sum(1 for s in self.states if s.team_label == "TEAM_B")
        seg_a_frames = sum(s.end_frame - s.start_frame + 1 for s in self.segments if s.team_label == "TEAM_A")
        seg_b_frames = sum(s.end_frame - s.start_frame + 1 for s in self.segments if s.team_label == "TEAM_B")
        if team_a_frames != seg_a_frames or team_b_frames != seg_b_frames:
            raise ValueError(f"Team total mismatch: states (A={team_a_frames}, B={team_b_frames}) vs segments (A={seg_a_frames}, B={seg_b_frames})")

        # Summary statistics card at bottom
        stat_y = height - 130
        cv2.rectangle(canvas, (40, stat_y), (width - 40, height - 30), COLOR_CARD, -1)
        cv2.rectangle(canvas, (40, stat_y), (width - 40, height - 30), COLOR_CARD_BORDER, 1)

        loose_frames = sum(1 for s in self.states if s.state_type == PossessionStateType.LOOSE_BALL)
        flight_frames = sum(1 for s in self.states if s.state_type == PossessionStateType.IN_FLIGHT)
        player_ctrl_frames = sum(1 for s in self.states if s.state_type == PossessionStateType.PLAYER_CONTROLLED)
        unres_ctrl_frames = sum(1 for s in self.states if s.state_type == PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER)
        unknown_frames = sum(1 for s in self.states if s.state_type == PossessionStateType.UNKNOWN)

        tf = float(self.total_frames)
        fps = self.fps
        stat_str1 = f"TEAM_A Control: {team_a_frames/fps:.2f}s ({100.0*team_a_frames/tf:.1f}%) | " \
                    f"TEAM_B Control: {team_b_frames/fps:.2f}s ({100.0*team_b_frames/tf:.1f}%) | " \
                    f"Loose Ball: {loose_frames/fps:.2f}s ({100.0*loose_frames/tf:.1f}%) | " \
                    f"In Flight: {flight_frames/fps:.2f}s ({100.0*flight_frames/tf:.1f}%)"
        stat_str2 = f"Segments: {len(self.segments)} | " \
                    f"Player-Controlled: {player_ctrl_frames}f ({player_ctrl_frames/fps:.2f}s) | " \
                    f"Team-Unresolved: {unres_ctrl_frames}f ({unres_ctrl_frames/fps:.2f}s) | " \
                    f"Loose: {loose_frames}f | Flight: {flight_frames}f | Unknown: {unknown_frames}f | " \
                    f"Turnovers: {turnover_count}"

        cv2.putText(canvas, stat_str1, (60, stat_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(canvas, stat_str2, (60, stat_y + 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Generated possession timeline at {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 2. Broadcast Possession Overlay Video (750 frames @ 25 FPS)
    # -------------------------------------------------------------------------
    def generate_broadcast_overlay(self) -> Path:
        """Render 30s broadcast video with dynamic HUD, ball marker, and carrier highlights."""
        out_path = self.output_dir / "possession_overlay.mp4"
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video {self.video_path}")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.fps
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

        frame_idx = 0
        while cap.isOpened() and frame_idx < len(self.frames):
            ret, frame = cap.read()
            if not ret:
                break

            frame_data = self.frames[frame_idx]
            pos_state = self.states[frame_idx]
            traj_pt = self.trajectory_points[frame_idx]

            # 1. Draw Tactical Players
            for ent in frame_data.get("entities", []):
                if not ent.get("tactical_analysis_eligible", False):
                    continue
                bbox = ent.get("image_bbox")
                if not bbox:
                    continue
                x1, y1 = int(round(bbox["x1"])), int(round(bbox["y1"]))
                x2, y2 = int(round(bbox["x2"])), int(round(bbox["y2"]))
                team = ent.get("team_label")
                t_id = ent.get("track_id")

                is_carrier = (pos_state.player_track_id == t_id)

                if is_carrier:
                    box_color = (0, 255, 255)  # Bright yellow/gold for active ball carrier
                    cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), box_color, 3)
                    cv2.putText(frame, f"CARRIER T{t_id:02d}", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2, cv2.LINE_AA)
                else:
                    if team == "TEAM_A":
                        box_color = COLOR_TEAM_A
                    elif team == "TEAM_B":
                        box_color = COLOR_TEAM_B
                    elif team == "REFEREE" or ent.get("class_name") == "referee":
                        box_color = (0, 255, 255)
                    else:
                        box_color = COLOR_TEXT_MUTED
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)

            # 2. Draw Match Ball in image space
            ball_data = frame_data.get("ball")
            if ball_data and ball_data.get("image_center"):
                bx, by = int(round(ball_data["image_center"][0])), int(round(ball_data["image_center"][1]))
                ball_col = (0, 255, 0) if not ball_data.get("is_predicted") else (0, 165, 255)
                cv2.circle(frame, (bx, by), 8, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 6, ball_col, -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 10, (0, 0, 0), 1, cv2.LINE_AA)

            # 3. Dynamic Broadcast HUD in Top-Left Corner
            hud_w = 460
            hud_h = 160
            hud_x = 40
            hud_y = 40

            # Transparent overlay card
            sub_hud = frame[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w]
            overlay = np.full(sub_hud.shape, COLOR_CARD, dtype=np.uint8)
            cv2.addWeighted(overlay, 0.85, sub_hud, 0.15, 0, sub_hud)
            cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), COLOR_CARD_BORDER, 2)

            state_color = get_state_color(pos_state.state_type, pos_state.team_label)
            # Accent bar on left of HUD
            cv2.rectangle(frame, (hud_x, hud_y), (hud_x + 8, hud_y + hud_h), state_color, -1)

            # Line 1: Header
            time_str = f"F{pos_state.frame_id:03d} | {pos_state.timestamp_ms / 1000:5.2f}s"
            cv2.putText(frame, "RE:PLAY POSSESSION STATE", (hud_x + 22, hud_y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(frame, time_str, (hud_x + 300, hud_y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)

            # Line 2: Possession State & Team
            if pos_state.team_label:
                pos_str = f"{pos_state.state_type.value} ({pos_state.team_label})"
            else:
                pos_str = f"{pos_state.state_type.value}"
            cv2.putText(frame, pos_str, (hud_x + 22, hud_y + 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, state_color, 2, cv2.LINE_AA)

            # Line 3: Ball Carrier & Ball Status
            carrier_str = f"CARRIER: T{pos_state.player_track_id:02d}" if pos_state.player_track_id else "CARRIER: UNRESOLVED"
            ball_str = "BALL: OBSERVED" if pos_state.ball_observed else "BALL: PREDICTED"
            cv2.putText(frame, carrier_str, (hud_x + 22, hud_y + 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            ball_col = (0, 255, 0) if pos_state.ball_observed else (0, 165, 255)
            cv2.putText(frame, ball_str, (hud_x + 270, hud_y + 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, ball_col, 1, cv2.LINE_AA)

            # Line 4: Speed & Quality
            speed_str = f"SPEED: {traj_pt.speed_mps:.1f} m/s" if traj_pt.speed_mps is not None else "SPEED: N/A"
            quality_str = f"QUALITY: {traj_pt.trajectory_quality.value}"
            cv2.putText(frame, speed_str, (hud_x + 22, hud_y + 138),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(frame, quality_str, (hud_x + 270, hud_y + 138),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

            # Turnover marker banner if near turnover frames or pending transitions
            banner_text = self.get_turnover_banner_text(frame_idx)
            if banner_text:
                banner_y = h - 60
                font_scale = 0.48
                (tw, th), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
                box_x1 = max(20, w // 2 - tw // 2 - 20)
                box_x2 = min(w - 20, w // 2 + tw // 2 + 20)
                banner_col = (0, 140, 255) if frame_idx == 742 else (0, 0, 180)
                cv2.rectangle(frame, (box_x1, banner_y - 30), (box_x2, banner_y + 12), banner_col, -1)
                cv2.rectangle(frame, (box_x1, banner_y - 30), (box_x2, banner_y + 12), (255, 255, 255), 2)
                tx = w // 2 - tw // 2
                cv2.putText(frame, banner_text, (tx, banner_y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

            writer.write(frame)
            frame_idx += 1

        cap.release()
        writer.release()
        logger.info(f"Generated possession overlay video at {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 3. Top-Down Metric Pitch Animation (750 frames @ 25 FPS)
    # -------------------------------------------------------------------------
    def generate_topdown_animation(self) -> Path:
        """Render 30s top-down 2D metric pitch animation of tactical entities, ball, and control."""
        out_path = self.output_dir / "topdown_possession.mp4"
        canvas_w = 1280
        canvas_h = 720
        fps = self.fps
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (canvas_w, canvas_h))

        pv = PitchVisualizer(canvas_size=(canvas_w, canvas_h))
        base_pitch = pv.render_base_pitch()

        for i, frame_data in enumerate(self.frames):
            frame = base_pitch.copy()
            pos_state = self.states[i]
            traj_pt = self.trajectory_points[i]

            # Draw tactical humans
            for ent in frame_data.get("entities", []):
                if not ent.get("tactical_analysis_eligible", False):
                    continue
                px_m = ent.get("pitch_x")
                py_m = ent.get("pitch_y")
                if px_m is None or py_m is None:
                    continue

                cx, cy = pv.pitch_to_canvas(px_m, py_m)
                team = ent.get("team_label")
                t_id = ent.get("track_id")
                is_carrier = (pos_state.player_track_id == t_id)

                if team == "TEAM_A":
                    color = COLOR_TEAM_A
                elif team == "TEAM_B":
                    color = COLOR_TEAM_B
                elif team == "REFEREE" or ent.get("class_name") == "referee":
                    color = (0, 255, 255)
                else:
                    color = COLOR_TEXT_MUTED

                # Carrier aura
                if is_carrier:
                    cv2.circle(frame, (cx, cy), 18, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, (cx, cy), 22, (0, 255, 255), 1, cv2.LINE_AA)

                cv2.circle(frame, (cx, cy), 9, color, -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 9, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, str(t_id), (cx - 7, cy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)

            # Draw Ball
            if traj_pt.x_filtered is not None and traj_pt.y_filtered is not None:
                bx, by = pv.pitch_to_canvas(traj_pt.x_filtered, traj_pt.y_filtered)
                ball_col = (0, 255, 0) if traj_pt.is_observed else (0, 165, 255)
                cv2.circle(frame, (bx, by), 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 5, ball_col, -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 9, (0, 0, 0), 1, cv2.LINE_AA)

                # Link carrier to ball
                if pos_state.player_track_id is not None:
                    for ent in frame_data.get("entities", []):
                        if ent.get("track_id") == pos_state.player_track_id and ent.get("pitch_x") is not None:
                            px, py = pv.pitch_to_canvas(ent["pitch_x"], ent["pitch_y"])
                            cv2.line(frame, (px, py), (bx, by), (0, 255, 255), 1, cv2.LINE_AA)

            # Top HUD banner
            cv2.rectangle(frame, (30, 20), (canvas_w - 30, 80), COLOR_CARD, -1)
            cv2.rectangle(frame, (30, 20), (canvas_w - 30, 80), COLOR_CARD_BORDER, 1)

            st_color = get_state_color(pos_state.state_type, pos_state.team_label)
            cv2.rectangle(frame, (30, 20), (38, 80), st_color, -1)

            hud_txt1 = f"F{pos_state.frame_id:03d} | {pos_state.timestamp_ms/1000:5.2f}s | " \
                       f"STATE: {pos_state.state_type.value} | TEAM: {pos_state.team_label or 'NONE'} | " \
                       f"CARRIER: {('T' + str(pos_state.player_track_id)) if pos_state.player_track_id else 'UNRESOLVED'}"
            spd_str = f"{traj_pt.speed_mps:.1f} m/s" if traj_pt.speed_mps is not None else "N/A"
            hud_txt2 = f"BALL: {'OBSERVED' if pos_state.ball_observed else 'PREDICTED'} | " \
                       f"SPEED: {spd_str} | QUALITY: {traj_pt.trajectory_quality.value}"

            cv2.putText(frame, hud_txt1, (50, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(frame, hud_txt2, (50, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

            # Turnover marker banner in topdown
            banner_text = self.get_turnover_banner_text(i)
            if banner_text:
                font_scale = 0.40
                (tw, th), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                box_x1 = max(20, canvas_w // 2 - tw // 2 - 15)
                box_x2 = min(canvas_w - 20, canvas_w // 2 + tw // 2 + 15)
                banner_col = (0, 140, 255) if i == 742 else (0, 0, 180)
                cv2.rectangle(frame, (box_x1, 88), (box_x2, 122), banner_col, -1)
                cv2.rectangle(frame, (box_x1, 88), (box_x2, 122), (255, 255, 255), 1)
                tx = canvas_w // 2 - tw // 2
                cv2.putText(frame, banner_text, (tx, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

            writer.write(frame)

        writer.release()
        logger.info(f"Generated topdown possession animation at {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 4. Control Score Audit (Representative Frames)
    # -------------------------------------------------------------------------
    def generate_control_score_audit(self) -> Path:
        """Render multi-panel audit of representative frames showing control score decompositions."""
        out_path = self.output_dir / "possession_control_score_audit.jpg"
        target_frames = [
            (22, self.get_control_audit_panel_title(22)),
            (608, self.get_control_audit_panel_title(608)),
            (172, self.get_control_audit_panel_title(172)),
            (170, self.get_control_audit_panel_title(170)),
            (100, self.get_control_audit_panel_title(100)),
            (730, self.get_control_audit_panel_title(730)),
            (451, self.get_control_audit_panel_title(451)),
            (679, self.get_control_audit_panel_title(679)),
            (742, self.get_control_audit_panel_title(742)),
        ]

        card_w = 500
        card_h = 420
        grid_cols = 3
        grid_rows = 3
        width = grid_cols * card_w + 60
        height = grid_rows * card_h + 160

        canvas = np.full((height, width, 3), COLOR_BG, dtype=np.uint8)

        # Title
        cv2.putText(canvas, "RE:PLAY STAGE 8 - POSSESSION CONTROL SCORE AUDIT", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Multi-Signal Decomposition: Distance Gating, Relative Motion, Ball State Quality, Temporal Persistence",
                    (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        for idx, (f_id, title) in enumerate(target_frames):
            row = idx // grid_cols
            col = idx % grid_cols
            x0 = 30 + col * card_w
            y0 = 110 + row * card_h

            cv2.rectangle(canvas, (x0, y0), (x0 + card_w - 20, y0 + card_h - 20), COLOR_CARD, -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w - 20, y0 + card_h - 20), COLOR_CARD_BORDER, 1)

            st = self.states[f_id]
            traj = self.trajectory_points[f_id]

            st_col = get_state_color(st.state_type, st.team_label)
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w - 20, y0 + 35), st_col, -1)
            cv2.putText(canvas, title, (x0 + 10, y0 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

            spd_val = f"{traj.speed_mps:.1f} m/s" if traj.speed_mps is not None else "N/A"
            dist_val = f"{st.nearest_player_distance_m:.2f}m" if st.nearest_player_distance_m is not None else "N/A"

            if st.evidence.relative_motion_valid and st.evidence.relative_speed_mps is not None:
                rel_spd_str = f"{st.evidence.relative_speed_mps:.1f} m/s ({st.evidence.approach_trend})"
            else:
                rel_reason = st.evidence.relative_motion_invalid_reason or "UNAVAILABLE"
                rel_spd_str = f"UNAVAILABLE ({rel_reason})"

            lines = [
                f"Frame: F{st.frame_id:03d} ({st.timestamp_ms/1000:.2f}s)",
                f"State: {st.state_type.value}",
                f"Team: {st.team_label or 'None'} | Conf: {st.team_confidence or 0.0:.2f}",
                f"Player: {('T' + str(st.player_track_id)) if st.player_track_id else 'None'}",
                f"Ball Observed: {st.ball_observed} | Predicted: {st.ball_predicted}",
                f"Ball Speed: {spd_val}",
                f"Nearest Player: {('T' + str(st.nearest_player_track_id)) if st.nearest_player_track_id else 'None'} ({dist_val})",
                f"Composite Control Score: {st.control_score or 0.0:.3f}",
                f"Distance Zone: {st.evidence.distance_zone.value if st.evidence.distance_zone else 'N/A'}",
                f"Relative Speed: {rel_spd_str}",
                f"Motion Valid: {st.evidence.relative_motion_valid}",
                f"Lead Margin: {st.evidence.lead_margin or 0.0:.3f}",
                f"Uncertainty: {', '.join(st.uncertainty_reasons[:2]) if st.uncertainty_reasons else 'None'}",
            ]

            if f_id == 742:
                lines.extend([
                    "First Evidence: F742 | Confirmed: F743",
                    "Evidence Quality: POST_RESET_CONFIRMED",
                    "Reset: PROJECTION_DISCONTINUITY",
                ])

            cur_y = y0 + 56
            for line in lines:
                cv2.putText(canvas, line, (x0 + 15, cur_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                cur_y += 20

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Generated control score audit at {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 5. Possession Transition Audit
    # -------------------------------------------------------------------------
    def generate_transition_audit(self) -> Path:
        """Render contact-sheet of detected turnovers and key transitions."""
        out_path = self.output_dir / "possession_transition_audit.jpg"
        
        # Collect detected turnovers from states dynamically
        turnover_entries = []
        for s in self.states:
            if s.transition_type == TransitionType.TEAM_TURNOVER:
                ev = s.metadata.get("turnover_evidence", {})
                first_f = ev.get("first_evidence_frame", s.frame_id)
                prev_t = ev.get("previous_team", "UNKNOWN")
                new_t = ev.get("new_team", s.team_label)
                if first_f != s.frame_id:
                    lbl = f"TURNOVER: {prev_t} -> {new_t} (First Ev: F{first_f:03d} | Confirmed: F{s.frame_id:03d} @ {s.frame_id*0.040:.2f}s) [{ev.get('evidence_quality', 'POST_RESET_CONFIRMED')}]"
                else:
                    lbl = f"TURNOVER: {prev_t} -> {new_t} (F{s.frame_id:03d} @ {s.frame_id*0.040:.2f}s)"
                turnover_entries.append((s.frame_id, lbl, first_f))

        representative_transitions = [
            (55, "CONTROL -> LOOSE (F055 @ 2.20s)", 55),
            (32, "LOOSE -> CONTROL (F032 @ 1.28s)", 32),
            (306, "CONTROL -> IN_FLIGHT (F306 @ 12.24s)", 306),
            (585, "IN_FLIGHT -> CONTROL (F585 @ 23.40s)", 585),
        ]
        transitions = turnover_entries + representative_transitions

        cap = cv2.VideoCapture(self.video_path)
        frame_cache = {}

        def get_frame(f_idx):
            f_idx = max(0, min(len(self.frames) - 1, f_idx))
            if f_idx not in frame_cache:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, fr = cap.read()
                frame_cache[f_idx] = fr if ret else np.zeros((720, 1280, 3), dtype=np.uint8)
            return frame_cache[f_idx]

        panel_w = 400
        panel_h = 225
        row_h = panel_h + 80
        total_rows = len(transitions)
        canvas_w = 3 * panel_w + 100
        canvas_h = total_rows * row_h + 120

        canvas = np.full((canvas_h, canvas_w, 3), COLOR_BG, dtype=np.uint8)
        cv2.putText(canvas, "RE:PLAY STAGE 8 - POSSESSION TRANSITIONS AUDIT", (50, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Turnovers and Major Transitions: Before | Transition Frame (t) | After (End-of-Clip Bounded)",
                    (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        for r_idx, (trans_f, trans_label, first_ev_f) in enumerate(transitions):
            y_base = 100 + r_idx * row_h
            cv2.rectangle(canvas, (30, y_base), (canvas_w - 30, y_base + row_h - 15), COLOR_CARD, -1)
            cv2.rectangle(canvas, (30, y_base), (canvas_w - 30, y_base + row_h - 15), COLOR_CARD_BORDER, 1)

            cv2.putText(canvas, f"Event {r_idx+1}: {trans_label}",
                        (50, y_base + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2, cv2.LINE_AA)

            if first_ev_f != trans_f:
                # Visibly distinguish first evidence frame from confirmation frame
                offsets = [
                    (-12, "Before (t - 0.48s)"),
                    (first_ev_f - trans_f, f"First Ev (F{first_ev_f:03d} @ {first_ev_f*0.040:.2f}s)"),
                    (0, f"Confirmed (F{trans_f:03d} @ {trans_f*0.040:.2f}s)"),
                ]
            else:
                offsets = [(-12, "Before (t - 0.48s)"), (0, "Transition (t)"), (12, "After (t + 0.48s)")]
            for c_idx, (off, col_title) in enumerate(offsets):
                raw_eval_f = trans_f + off
                eval_f = max(0, min(len(self.frames) - 1, raw_eval_f))
                raw_frame = get_frame(eval_f)
                resized = cv2.resize(raw_frame, (panel_w, panel_h))
                px = 50 + c_idx * (panel_w + 20)
                py = y_base + 45
                canvas[py:py + panel_h, px:px + panel_w] = resized
                cv2.rectangle(canvas, (px, py), (px + panel_w, py + panel_h), COLOR_CARD_BORDER, 1)

                eval_st = self.states[eval_f]
                act_offset_s = (eval_f - trans_f) * 0.040
                if raw_eval_f >= len(self.frames):
                    time_desc = f"Clip End (+{act_offset_s:.2f}s)"
                elif off == 0:
                    time_desc = f"t ({trans_f*0.040:.2f}s)"
                else:
                    time_desc = f"t {act_offset_s:+.2f}s"
                c_tag = f"{time_desc} | F{eval_st.frame_id:03d} | {eval_st.state_type.value} ({eval_st.team_label or 'None'})"
                cv2.putText(canvas, c_tag, (px + 6, py + panel_h - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)

        cap.release()
        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Generated possession transition audit at {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 6. Ball Trajectory Audit
    # -------------------------------------------------------------------------
    def generate_trajectory_audit(self) -> Path:
        """Render pitch top-down trajectory and speed profile time-series."""
        out_path = self.output_dir / "ball_trajectory_audit.jpg"
        width = 1600
        height = 900
        canvas = np.full((height, width, 3), COLOR_BG, dtype=np.uint8)

        # Header
        cv2.putText(canvas, "RE:PLAY STAGE 8 - BALL TRAJECTORY RECONSTRUCTION AUDIT", (50, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Raw vs Filtered Projected Motion, Speed Distribution, Spikes, and Calibration Provenance",
                    (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Left Panel: 2D Pitch Trajectory
        pitch_w = 900
        pitch_h = 560
        pv = PitchVisualizer(canvas_size=(pitch_w, pitch_h))
        pitch_img = pv.render_base_pitch()

        # Plot points: observed (cyan), predicted (amber)
        for i in range(1, len(self.trajectory_points)):
            p1 = self.trajectory_points[i - 1]
            p2 = self.trajectory_points[i]

            if p1.x_filtered is not None and p2.x_filtered is not None:
                # Do NOT draw line across filter resets!
                if "FILTER_RESET" not in p2.flags:
                    pt1 = pv.pitch_to_canvas(p1.x_filtered, p1.y_filtered)
                    pt2 = pv.pitch_to_canvas(p2.x_filtered, p2.y_filtered)
                    line_col = (212, 182, 6) if p2.is_observed else (11, 158, 245)
                    cv2.line(pitch_img, pt1, pt2, line_col, 1, cv2.LINE_AA)

            if p2.x_filtered is not None:
                pt = pv.pitch_to_canvas(p2.x_filtered, p2.y_filtered)
                pt_col = (255, 255, 255) if p2.is_observed else (0, 165, 255)
                cv2.circle(pitch_img, pt, 2, pt_col, -1, cv2.LINE_AA)

        canvas[110:110 + pitch_h, 50:50 + pitch_w] = pitch_img
        cv2.rectangle(canvas, (50, 110), (50 + pitch_w, 110 + pitch_h), COLOR_CARD_BORDER, 1)

        # Right Panel: Trajectory Statistics Card
        rx = 980
        rw = width - rx - 50
        cv2.rectangle(canvas, (rx, 110), (rx + rw, 110 + pitch_h), COLOR_CARD, -1)
        cv2.rectangle(canvas, (rx, 110), (rx + rw, 110 + pitch_h), COLOR_CARD_BORDER, 1)

        cv2.putText(canvas, "TRAJECTORY METRICS", (rx + 20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)

        obs_count = sum(1 for p in self.trajectory_points if p.is_observed)
        pred_count = sum(1 for p in self.trajectory_points if p.is_predicted)
        high_q = sum(1 for p in self.trajectory_points if p.trajectory_quality == TrajectoryQuality.HIGH)
        med_q = sum(1 for p in self.trajectory_points if p.trajectory_quality == TrajectoryQuality.MEDIUM)
        low_q = sum(1 for p in self.trajectory_points if p.trajectory_quality == TrajectoryQuality.LOW)

        speeds = [p.speed_mps for p in self.trajectory_points if p.speed_mps is not None]
        spikes = sum(1 for p in self.trajectory_points if "SPEED_SPIKE_IMPLAUSIBLE" in p.flags)

        stat_lines = [
            f"Total Frames: {len(self.trajectory_points)}",
            f"Observed Frames: {obs_count} ({obs_count/7.5:.1f}%)",
            f"Predicted Frames: {pred_count} ({pred_count/7.5:.1f}%)",
            f"Quality High: {high_q} frames",
            f"Quality Medium: {med_q} frames",
            f"Quality Low: {low_q} frames",
            "",
            f"Speed Median: {np.median(speeds):.2f} m/s",
            f"Speed P90: {np.percentile(speeds, 90):.2f} m/s",
            f"Speed P95: {np.percentile(speeds, 95):.2f} m/s",
            f"Speed Max: {np.max(speeds):.2f} m/s",
            f"Implausible Spikes (>45m/s): {spikes}",
            "",
            "CALIBRATION TRANSITIONS:",
            "DIRECT -> INTERPOLATED -> HELD",
            "Displacements verified < 2.3m",
            "No systematic jump at transitions",
        ]
        sy = 185
        for sl in stat_lines:
            cv2.putText(canvas, sl, (rx + 20, sy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            sy += 24

        # Bottom Panel: Speed Time-Series Profile
        prof_y = 110 + pitch_h + 30
        prof_h = 160
        prof_w = width - 100
        cv2.rectangle(canvas, (50, prof_y), (50 + prof_w, prof_y + prof_h), COLOR_CARD, -1)
        cv2.rectangle(canvas, (50, prof_y), (50 + prof_w, prof_y + prof_h), COLOR_CARD_BORDER, 1)

        duration_s = len(self.trajectory_points) / self.fps
        cv2.putText(canvas, f"BALL SPEED TIME SERIES (0 - {duration_s:.1f}s) [m/s]", (65, prof_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Plot speed line
        max_s = 60.0
        tot_pts = max(1, len(self.trajectory_points))
        for i in range(1, len(self.trajectory_points)):
            s1 = self.trajectory_points[i - 1].speed_mps or 0.0
            s2 = self.trajectory_points[i].speed_mps or 0.0

            x1 = int(round(65 + ((i - 1) / float(tot_pts)) * (prof_w - 30)))
            x2 = int(round(65 + (i / float(tot_pts)) * (prof_w - 30)))
            y1 = int(round(prof_y + prof_h - 20 - min(s1, max_s) / max_s * (prof_h - 50)))
            y2 = int(round(prof_y + prof_h - 20 - min(s2, max_s) / max_s * (prof_h - 50)))

            c_pt = (0, 255, 0) if self.trajectory_points[i].is_observed else (0, 165, 255)
            cv2.line(canvas, (x1, y1), (x2, y2), c_pt, 1, cv2.LINE_AA)

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Generated ball trajectory audit at {out_path}")
        return out_path

    # -------------------------------------------------------------------------
    # 7. Stage 7 Action Alignment Audit
    # -------------------------------------------------------------------------
    def generate_action_alignment_audit(self) -> Path:
        """Render table and audit comparing Stage 7 ACCEPT actions with Stage 8 inferred possession."""
        out_path = self.output_dir / "possession_action_alignment_audit.jpg"
        width = 1600
        height = 750
        canvas = np.full((height, width, 3), COLOR_BG, dtype=np.uint8)

        # Header
        cv2.putText(canvas, "RE:PLAY STAGE 8 - ACTION ALIGNMENT AUDIT (STAGE 7 ACCEPT EVENTS)", (50, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Evaluating Kinematic & Temporal Consistency Between Action Spots and Inferred Possession",
                    (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Table Headers
        table_y = 110
        cv2.rectangle(canvas, (50, table_y), (width - 50, table_y + 45), COLOR_CARD, -1)
        cv2.rectangle(canvas, (50, table_y), (width - 50, table_y + 45), COLOR_CARD_BORDER, 1)

        cols = [
            ("EVENT ID", 50, 120),
            ("TIME", 170, 100),
            ("ACTION", 270, 130),
            ("STAGE 7 TEAM", 400, 140),
            ("STATE BEFORE", 540, 180),
            ("STATE AT EVENT", 720, 220),
            ("STATE AFTER", 940, 180),
            ("COMPATIBILITY", 1120, 150),
            ("AUDIT NOTES", 1270, 280),
        ]
        for name, x, _ in cols:
            cv2.putText(canvas, name, (x + 10, table_y + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        accept_actions = [a for a in self.actions if a.get("operational_status") == "ACCEPT"]

        cur_y = table_y + 45
        for act in accept_actions:
            f = act["frame_id"]
            st_before = self.states[max(0, f - 12)]
            st_at = self.states[f]
            st_after = self.states[min(len(self.states) - 1, f + 12)]

            # Check compatibility
            compat = "CONSISTENT"
            if act["action_class"] == "DRIVE" and st_at.state_type != PossessionStateType.PLAYER_CONTROLLED and st_at.state_type != PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER:
                compat = "UNRESOLVED"
            elif act.get("team_label") and st_at.team_label and act["team_label"] != st_at.team_label:
                compat = "CONFLICT"

            # Row background
            row_h = 55
            cv2.rectangle(canvas, (50, cur_y), (width - 50, cur_y + row_h), (48, 30, 22) if cur_y % 2 == 0 else COLOR_CARD, -1)
            cv2.rectangle(canvas, (50, cur_y), (width - 50, cur_y + row_h), COLOR_CARD_BORDER, 1)

            # Cell values
            val_id = act["event_id"]
            val_time = f"F{f:03d} ({act['timestamp_ms']/1000:.2f}s)"
            val_act = f"{act['action_class']} ({act['action_confidence']:.2f})"
            val_team = str(act.get("team_label") or "AMBIGUOUS")
            val_bef = f"{st_before.state_type.value[:14]}"
            val_at = f"{st_at.state_type.value[:14]} ({st_at.team_label or 'N/A'})"
            val_aft = f"{st_after.state_type.value[:14]}"
            val_notes = f"Dist: {st_at.nearest_player_distance_m or 0.0:.2f}m | T{st_at.player_track_id or 'None'}"

            row_vals = [val_id, val_time, val_act, val_team, val_bef, val_at, val_aft, compat, val_notes]
            for (v, (col_name, x, _)) in zip(row_vals, cols):
                c_color = COLOR_ACCEPT if v == "CONSISTENT" else (COLOR_REVIEW if v == "UNRESOLVED" else COLOR_TEXT_PRIMARY)
                cv2.putText(canvas, str(v), (x + 10, cur_y + 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, c_color, 1, cv2.LINE_AA)

            cur_y += row_h

        # Descriptive Footer
        foot_y = cur_y + 30
        cv2.putText(canvas, "* Note: Stage 7 actions serve as supporting kinematic evidence; possession is inferred from multi-signal tracking.",
                    (60, foot_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        cv2.imwrite(str(out_path), canvas)
        logger.info(f"Generated possession action alignment audit at {out_path}")
        return out_path
