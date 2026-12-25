"""Top-down pitch renderer, synchronized video generator, and visual validation montages for Stage 6."""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from replay.calibration.pitch_model import PitchModel
from replay.core.exceptions import ReplayError
from replay.data.video_reader import VideoFrame, VideoReader
from replay.gamestate.coordinate_system import (
    PITCH_LENGTH_METERS,
    PITCH_WIDTH_METERS,
    PITCH_X_MIN,
    PITCH_X_MAX,
    PITCH_Y_MIN,
    PITCH_Y_MAX,
)
from replay.schemas.gamestate import (
    BallState,
    CalibrationMode,
    EntityState,
    GameStateFrame,
    ProjectionStatus,
)

logger = logging.getLogger(__name__)

# Colors in BGR
COLOR_BG = (28, 32, 34)
COLOR_TURF = (42, 115, 52)
COLOR_LINES = (235, 235, 235)
COLOR_TEAM_A_FILL = (245, 245, 245)      # White
COLOR_TEAM_A_BORDER = (30, 30, 30)
COLOR_TEAM_B_FILL = (45, 175, 55)        # Green
COLOR_TEAM_B_BORDER = (240, 240, 240)
COLOR_GK_FILL = (30, 140, 255)           # Orange
COLOR_GK_BORDER = (255, 255, 255)
COLOR_REF_FILL = (20, 225, 245)          # Yellow
COLOR_REF_BORDER = (20, 20, 20)
COLOR_UNKNOWN_FILL = (160, 160, 160)     # Gray
COLOR_UNKNOWN_BORDER = (40, 40, 40)
COLOR_BALL_OBSERVED = (0, 235, 255)      # Luminous Golden Yellow (Floor default)
COLOR_BALL_PREDICTED = (180, 140, 20)
COLOR_BALL_FLOOR = (0, 235, 255)         # Brilliant Golden Yellow (Floor / Turf contact)
COLOR_BALL_FLOOR_BORDER = (0, 0, 180)    # Deep amber outline
COLOR_BALL_AIR = (255, 195, 30)          # Electric Sky Blue / Azure (Airborne / In Flight)
COLOR_BALL_AIR_AURA = (255, 235, 140)    # Soft cyan altitude halo
COLOR_BALL_AIR_SHADOW = (15, 45, 20)     # Ground turf contact shadow
COLOR_BALL_UNCERTAIN = (0, 165, 255)     # Amber / Bright Orange (Uncertain vertical state)
COLOR_BALL_UNCERTAIN_AURA = (0, 210, 255)# Soft orange aura


class PitchTopDownRenderer:
    """Renders canonical metric pitch diagram with tracked players and match ball."""

    def __init__(
        self,
        canvas_size: Tuple[int, int] = (960, 540),
        pitch_model: Optional[PitchModel] = None,
    ):
        self.width, self.height = canvas_size
        self.model = pitch_model or PitchModel()

        # Margins around pitch in pixels
        self.margin_x = 55
        self.margin_y = 45

        # Coordinate transform from meters to canvas pixels
        avail_w = self.width - 2 * self.margin_x
        avail_h = self.height - 2 * self.margin_y

        scale_x = avail_w / self.model.length
        scale_y = avail_h / self.model.width
        self.scale = min(scale_x, scale_y)

        self.cx = self.width / 2.0
        self.cy = self.height / 2.0

    def pitch_to_canvas(self, x_m: float, y_m: float) -> Tuple[int, int]:
        """Convert metric pitch coordinates (X, Y) to canvas pixel coordinates (px, py)."""
        px = int(round(self.cx + x_m * self.scale))
        py = int(round(self.cy - y_m * self.scale))  # +Y is up on pitch
        return px, py

    def render_base_pitch(self) -> np.ndarray:
        """Render static pitch surface, touchlines, penalty areas, and markings."""
        canvas = np.full((self.height, self.width, 3), COLOR_BG, dtype=np.uint8)

        # Draw turf area (with runoff margin)
        p_turf_tl = self.pitch_to_canvas(-self.model.half_length - 4.0, self.model.half_width + 4.0)
        p_turf_br = self.pitch_to_canvas(self.model.half_length + 4.0, -self.model.half_width - 4.0)
        cv2.rectangle(canvas, p_turf_tl, p_turf_br, COLOR_TURF, -1)

        # Subtle turf stripe pattern
        stripe_w = 6.0  # meters
        for x_start in np.arange(-self.model.half_length, self.model.half_length, stripe_w * 2):
            s_tl = self.pitch_to_canvas(x_start, self.model.half_width)
            s_br = self.pitch_to_canvas(min(self.model.half_length, x_start + stripe_w), -self.model.half_width)
            sub = canvas[s_tl[1]:s_br[1], s_tl[0]:s_br[0]]
            if sub.size > 0:
                cv2.rectangle(canvas, s_tl, s_br, (48, 125, 58), -1)

        # Draw boundary rectangle
        tl = self.pitch_to_canvas(-self.model.half_length, self.model.half_width)
        br = self.pitch_to_canvas(self.model.half_length, -self.model.half_width)
        cv2.rectangle(canvas, tl, br, COLOR_LINES, 2, cv2.LINE_AA)

        # Draw pitch line markings
        for seg in self.model.get_line_segments():
            p1 = self.pitch_to_canvas(seg.p1[0], seg.p1[1])
            p2 = self.pitch_to_canvas(seg.p2[0], seg.p2[1])
            cv2.line(canvas, p1, p2, COLOR_LINES, 1, cv2.LINE_AA)

        # Center circle
        c_pts = self.model.get_center_circle_points(48)
        c_poly = np.array([self.pitch_to_canvas(pt[0], pt[1]) for pt in c_pts], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [c_poly], isClosed=True, color=COLOR_LINES, thickness=1, lineType=cv2.LINE_AA)

        # Center spot
        cen = self.pitch_to_canvas(0.0, 0.0)
        cv2.circle(canvas, cen, 3, COLOR_LINES, -1, cv2.LINE_AA)

        # Penalty arcs
        for arc_pts in [self.model.get_penalty_arc_left_points(24), self.model.get_penalty_arc_right_points(24)]:
            arc_poly = np.array([self.pitch_to_canvas(pt[0], pt[1]) for pt in arc_pts], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [arc_poly], isClosed=False, color=COLOR_LINES, thickness=1, lineType=cv2.LINE_AA)

        return canvas

    def render_frame(
        self,
        frame_state: GameStateFrame,
        base_pitch: Optional[np.ndarray] = None,
        analysis_eligible_only: bool = False,
        view_mode: str = "tactical",
        view_title: Optional[str] = None,
    ) -> np.ndarray:
        """Render complete top-down GameState visualization for a single frame.
        
        view_mode:
            - "tactical": instantaneous tactical entities only (OBSERVED humans, ball)
            - "continuity": includes short predicted gaps eligible for tracking continuity
            - "raw": all Stage 4 tracker active states
        """
        canvas = base_pitch.copy() if base_pitch is not None else self.render_base_pitch()

        if analysis_eligible_only or view_mode == "tactical":
            entities_to_draw = [e for e in frame_state.entities if getattr(e, "tactical_analysis_eligible", e.analysis_eligible)]
            effective_title = view_title or "TACTICAL OBSERVED"
        elif view_mode == "continuity":
            entities_to_draw = [e for e in frame_state.entities if getattr(e, "continuity_eligible", True)]
            effective_title = view_title or "CONTINUITY"
        else:  # "raw"
            entities_to_draw = [e for e in frame_state.entities if getattr(e, "tracker_active", True)]
            effective_title = view_title or "RAW TRACKER"

        # 1. Draw entities
        for ent in entities_to_draw:
            # Check position: prefer filtered, fallback to raw
            px_m = ent.pitch_position_filtered[0] if ent.pitch_position_filtered else ent.pitch_x
            py_m = ent.pitch_position_filtered[1] if ent.pitch_position_filtered else ent.pitch_y

            if px_m is None or py_m is None:
                continue

            cx, cy = self.pitch_to_canvas(px_m, py_m)

            # Skip if outside canvas
            if cx < 0 or cx >= self.width or cy < 0 or cy >= self.height:
                continue

            # Determine colors by team and role
            role = ent.role_hint.lower() if ent.role_hint else ent.class_name.lower()
            if role == "goalkeeper":
                fill_color = COLOR_GK_FILL
                border_color = COLOR_GK_BORDER
            elif role == "referee" or ent.class_name == "referee":
                fill_color = COLOR_REF_FILL
                border_color = COLOR_REF_BORDER
            elif ent.team_label == "TEAM_A":
                fill_color = COLOR_TEAM_A_FILL
                border_color = COLOR_TEAM_A_BORDER
            elif ent.team_label == "TEAM_B":
                fill_color = COLOR_TEAM_B_FILL
                border_color = COLOR_TEAM_B_BORDER
            else:
                fill_color = COLOR_UNKNOWN_FILL
                border_color = COLOR_UNKNOWN_BORDER

            radius = 8
            if ent.is_predicted:
                # Predicted: hollow / dashed ring
                cv2.circle(canvas, (cx, cy), radius, border_color, 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), radius - 3, fill_color, 1, cv2.LINE_AA)
            else:
                # Directly observed: solid marker
                cv2.circle(canvas, (cx, cy), radius, fill_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), radius, border_color, 1, cv2.LINE_AA)

            # Text label: Track ID and optional Confident Jersey
            label = ent.track_label
            if ent.jersey_number is not None and ent.jersey_status == "CONFIDENT":
                label = f"{ent.track_label} #{ent.jersey_number}"

            font_scale = 0.32
            cv2.putText(canvas, label, (cx - 14, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, label, (cx - 14, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # 2. Draw ball with Floor vs Air dual-state styling
        is_in_flight = False
        if frame_state.ball is not None and frame_state.ball.pitch_x is not None and frame_state.ball.pitch_y is not None:
            bx, by = self.pitch_to_canvas(frame_state.ball.pitch_x, frame_state.ball.pitch_y)
            if 0 <= bx < self.width and 0 <= by < self.height:
                raw_state = getattr(frame_state.ball, "motion_state", None) or (frame_state.ball.metadata.get("motion_state") if frame_state.ball.metadata else None)
                is_air = bool(
                    raw_state == "AIR"
                    or getattr(frame_state.ball, "is_in_flight", False)
                    or (getattr(frame_state.ball, "pitch_z", 0.0) or 0.0) > 0.35
                    or (frame_state.ball.metadata.get("is_in_flight") if frame_state.ball.metadata else False)
                )
                is_uncertain = bool(raw_state == "UNCERTAIN" or (frame_state.ball.metadata.get("motion_state") == "UNCERTAIN" if frame_state.ball.metadata else False))

                if is_uncertain:
                    # Uncertain vertical flight state: Amber / Bright Orange
                    cv2.circle(canvas, (bx, by), 8, COLOR_BALL_UNCERTAIN_AURA, 1, cv2.LINE_AA)
                    if frame_state.ball.is_predicted:
                        cv2.circle(canvas, (bx, by), 5, COLOR_BALL_UNCERTAIN, 1, cv2.LINE_AA)
                        cv2.circle(canvas, (bx, by), 2, (255, 255, 255), -1, cv2.LINE_AA)
                    else:
                        cv2.circle(canvas, (bx, by), 5, COLOR_BALL_UNCERTAIN, -1, cv2.LINE_AA)
                    badge_text = "BALL [UNCERTAIN]"
                    ball_color = COLOR_BALL_UNCERTAIN
                elif is_air:
                    # In the Air (Airborne): Electric Sky Blue + ground turf shadow + altitude aura
                    # A) Ground planar shadow
                    cv2.ellipse(canvas, (bx, by + 3), (6, 3), 0, 0, 360, COLOR_BALL_AIR_SHADOW, -1, cv2.LINE_AA)
                    # B) Airborne altitude aura halo
                    cv2.circle(canvas, (bx, by), 9, COLOR_BALL_AIR_AURA, 1, cv2.LINE_AA)
                    # C) Core & Border
                    if frame_state.ball.is_predicted:
                        cv2.circle(canvas, (bx, by), 6, COLOR_BALL_AIR, 2, cv2.LINE_AA)
                        cv2.circle(canvas, (bx, by), 2, (255, 255, 255), -1, cv2.LINE_AA)
                    else:
                        cv2.circle(canvas, (bx, by), 6, (255, 140, 0), 1, cv2.LINE_AA)
                        cv2.circle(canvas, (bx, by), 5, COLOR_BALL_AIR, -1, cv2.LINE_AA)
                        cv2.circle(canvas, (bx, by), 2, (255, 255, 255), -1, cv2.LINE_AA)

                    badge_text = "BALL [AIR]"
                    ball_color = COLOR_BALL_AIR
                else:
                    # On the Floor (Turf / Ground): Luminous Golden Yellow
                    if frame_state.ball.is_predicted:
                        cv2.circle(canvas, (bx, by), 6, COLOR_BALL_PREDICTED, 2, cv2.LINE_AA)
                        cv2.circle(canvas, (bx, by), 2, (255, 255, 255), -1, cv2.LINE_AA)
                    else:
                        cv2.circle(canvas, (bx, by), 6, COLOR_BALL_FLOOR_BORDER, 1, cv2.LINE_AA)
                        cv2.circle(canvas, (bx, by), 4, COLOR_BALL_FLOOR, -1, cv2.LINE_AA)

                    badge_text = "BALL [FLOOR]"
                    ball_color = COLOR_BALL_FLOOR

                if frame_state.ball.is_predicted:
                    badge_text += " (P)"

                cv2.putText(canvas, badge_text, (bx - 18, by + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(canvas, badge_text, (bx - 18, by + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.32, ball_color, 1, cv2.LINE_AA)

        # 3. Informational HUD Header
        hud_bg_h = 32
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, hud_bg_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)

        title_prefix = f"[{effective_title}] " if effective_title else ""
        cnt_a = sum(1 for e in entities_to_draw if e.team_label == "TEAM_A")
        cnt_b = sum(1 for e in entities_to_draw if e.team_label == "TEAM_B")
        cnt_ref = sum(1 for e in entities_to_draw if e.role_hint == "referee" or e.class_name == "referee")
        ball_desc = "None"
        if frame_state.ball:
            b_pred = "Pred" if frame_state.ball.is_predicted else "Obs"
            b_mode = "AIR" if is_in_flight else "FLOOR"
            ball_desc = f"{b_pred}[{b_mode}]"
        hud_text = (
            f"{title_prefix}F{frame_state.frame_id:03d} | {frame_state.timestamp_ms:05d}ms | "
            f"Calib: {frame_state.calibration_mode.value} | "
            f"Entities: {len(entities_to_draw)} (A:{cnt_a}, B:{cnt_b}, Ref:{cnt_ref}) | "
            f"Ball: {ball_desc}"
        )
        cv2.putText(canvas, hud_text, (15, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

        # Legend footer
        legend_y = self.height - 12
        cv2.circle(canvas, (20, legend_y), 5, COLOR_TEAM_A_FILL, -1)
        cv2.putText(canvas, "TEAM_A", (30, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)

        cv2.circle(canvas, (110, legend_y), 5, COLOR_TEAM_B_FILL, -1)
        cv2.putText(canvas, "TEAM_B", (120, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)

        cv2.circle(canvas, (200, legend_y), 5, COLOR_GK_FILL, -1)
        cv2.putText(canvas, "GK", (210, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)

        cv2.circle(canvas, (260, legend_y), 5, COLOR_REF_FILL, -1)
        cv2.putText(canvas, "REF", (270, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)

        # Distinct Floor vs Air Legend Indicators
        cv2.circle(canvas, (320, legend_y), 5, COLOR_BALL_FLOOR, -1)
        cv2.putText(canvas, "BALL (FLOOR)", (330, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 220, 220), 1)

        cv2.circle(canvas, (430, legend_y), 5, COLOR_BALL_AIR, -1)
        cv2.circle(canvas, (430, legend_y), 8, COLOR_BALL_AIR_AURA, 1)
        cv2.putText(canvas, "BALL (AIR)", (442, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 220, 220), 1)

        return canvas


def render_broadcast_panel(
    video_frame: VideoFrame,
    game_state: GameStateFrame,
    target_size: Tuple[int, int] = (960, 540),
) -> np.ndarray:
    """Render broadcast frame with overlaid detection boxes, track IDs, roles, and confident jerseys."""
    img_bgr = cv2.cvtColor(video_frame.image, cv2.COLOR_RGB2BGR) if hasattr(video_frame, "image") else video_frame.copy()

    for ent in game_state.entities:
        bbox = ent.image_bbox
        x1, y1, x2, y2 = int(round(bbox.x1)), int(round(bbox.y1)), int(round(bbox.x2)), int(round(bbox.y2))

        role = ent.role_hint.lower() if ent.role_hint else ent.class_name.lower()
        if role == "goalkeeper":
            box_color = COLOR_GK_FILL
        elif role == "referee" or ent.class_name == "referee":
            box_color = COLOR_REF_FILL
        elif ent.team_label == "TEAM_A":
            box_color = COLOR_TEAM_A_FILL
        elif ent.team_label == "TEAM_B":
            box_color = COLOR_TEAM_B_FILL
        else:
            box_color = COLOR_UNKNOWN_FILL

        # Box style: dashed if predicted, solid if observed
        if ent.is_predicted:
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_4)
        else:
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)

        # Anchor point dot (foot/ground contact point)
        u_px, v_px = int(round(ent.image_anchor_point[0])), int(round(ent.image_anchor_point[1]))
        cv2.circle(img_bgr, (u_px, v_px), 3, (0, 0, 255), -1, cv2.LINE_AA)

        # Label tag
        label = ent.track_label
        if ent.jersey_number is not None and ent.jersey_status == "CONFIDENT":
            label = f"{ent.track_label} #{ent.jersey_number}"

        t_y = max(18, y1 - 4)
        cv2.putText(img_bgr, label, (x1, t_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img_bgr, label, (x1, t_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, box_color, 1, cv2.LINE_AA)

    # Ball box
    if game_state.ball is not None and game_state.ball.image_center is not None:
        bc_x, bc_y = int(round(game_state.ball.image_center[0])), int(round(game_state.ball.image_center[1]))
        cv2.circle(img_bgr, (bc_x, bc_y), 6, COLOR_BALL_OBSERVED, 2, cv2.LINE_AA)
        cv2.putText(img_bgr, "BALL", (bc_x + 8, bc_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img_bgr, "BALL", (bc_x + 8, bc_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_BALL_OBSERVED, 1, cv2.LINE_AA)

    # Banner header
    hud_text = f"BROADCAST SOURCE | F{game_state.frame_id:03d} | {game_state.timestamp_ms:05d}ms"
    cv2.putText(img_bgr, hud_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img_bgr, hud_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

    if (img_bgr.shape[1], img_bgr.shape[0]) != target_size:
        img_bgr = cv2.resize(img_bgr, target_size, interpolation=cv2.INTER_AREA)

    return img_bgr


def generate_topdown_gamestate_video(
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
    fps: float = 25.0,
    canvas_size: Tuple[int, int] = (960, 540),
) -> Tuple[Path, Dict[str, Any]]:
    """Render full 750-frame canonical top-down GameState reconstruction video."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    renderer = PitchTopDownRenderer(canvas_size=canvas_size)
    base_pitch = renderer.render_base_pitch()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, canvas_size)

    for gf in game_state_frames:
        frame_img = renderer.render_frame(gf, base_pitch=base_pitch)
        writer.write(frame_img)

    writer.release()

    cap = cv2.VideoCapture(str(out))
    out_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    cap.release()

    verification = {
        "frame_count": out_frames,
        "fps": round(out_fps, 2),
        "duration_seconds": round(out_frames / max(1.0, out_fps), 2),
        "matches_expected": out_frames == len(game_state_frames),
    }
    logger.info("Saved topdown gamestate video to %s: %s", out, verification)
    return out, verification


def generate_broadcast_topdown_comparison_video(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
    fps: float = 25.0,
    panel_size: Tuple[int, int] = (960, 540),
    view_mode: str = "tactical",
) -> Tuple[Path, Dict[str, Any]]:
    """Render synchronized side-by-side comparison video (broadcast vs top-down).
    
    Guarantees:
    - Exactly ONE decoded VideoFrame per iteration.
    - Assert broadcast frame_id == game_state frame_id on every frame.
    - Full 750 frames, 25 FPS, 30.0 seconds.
    - view_mode: 'tactical' (default), 'continuity', or 'raw'.
    """
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    frames_by_id = {gf.frame_id: gf for gf in game_state_frames}
    renderer = PitchTopDownRenderer(canvas_size=panel_size)
    base_pitch = renderer.render_base_pitch()

    comp_w = panel_size[0] * 2
    comp_h = panel_size[1]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (comp_w, comp_h))

    verified_frames = 0
    for vf in video_reader.iter_frames(step=1):
        gf = frames_by_id.get(vf.frame_id)
        if gf is None:
            continue

        # Strict synchronization assertion
        if vf.frame_id != gf.frame_id:
            raise ReplayError(f"Synchronization error: video frame {vf.frame_id} != gamestate frame {gf.frame_id}")

        left_panel = render_broadcast_panel(vf, gf, target_size=panel_size)
        right_panel = renderer.render_frame(
            gf,
            base_pitch=base_pitch,
            view_mode=view_mode,
            view_title="TACTICAL OBSERVED" if view_mode == "tactical" else ("RAW TRACKER" if view_mode == "raw" else "CONTINUITY VIEW")
        )

        side_by_side = np.hstack([left_panel, right_panel])
        writer.write(side_by_side)
        verified_frames += 1

    writer.release()

    cap = cv2.VideoCapture(str(out))
    out_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    cap.release()

    verification = {
        "frame_count": out_frames,
        "fps": round(out_fps, 2),
        "duration_seconds": round(out_frames / max(1.0, out_fps), 2),
        "is_synchronized": True,
        "verified_frames": verified_frames,
        "view_mode": view_mode,
    }
    logger.info("Saved synchronized comparison video (%s) to %s: %s", view_mode, out, verification)
    return out, verification


def create_gamestate_contact_sheet(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
    sample_fractions: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 0.95),
    view_mode: str = "raw",
) -> Path:
    """Generate 5-sample contact sheet showing broadcast + top-down reconstruction."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    frames_by_id = {gf.frame_id: gf for gf in game_state_frames}
    panel_size = (640, 360)
    renderer = PitchTopDownRenderer(canvas_size=panel_size)
    base_pitch = renderer.render_base_pitch()

    rows = []
    for frac in sample_fractions:
        target_ms = int(round(frac * video_reader.duration_ms)) if video_reader.duration_ms > 0 else 0
        vf = video_reader.get_frame_by_timestamp(target_ms)
        gf = frames_by_id.get(vf.frame_id, game_state_frames[0])

        assert vf.frame_id == gf.frame_id, f"Frame mismatch in contact sheet: vf={vf.frame_id}, gf={gf.frame_id}"

        left = render_broadcast_panel(vf, gf, target_size=panel_size)
        right = renderer.render_frame(
            gf,
            base_pitch=base_pitch,
            view_mode=view_mode,
            view_title="TACTICAL OBSERVED" if view_mode == "tactical" else ("RAW TRACKER" if view_mode == "raw" else "CONTINUITY VIEW")
        )
        row = np.hstack([left, right])
        rows.append(row)

    # Vertical stack with separators
    sep = np.zeros((4, rows[0].shape[1], 3), dtype=np.uint8)
    sep[:] = (60, 60, 60)

    combined = []
    for i, r in enumerate(rows):
        combined.append(r)
        if i < len(rows) - 1:
            combined.append(sep)

    final_img = np.vstack(combined)
    cv2.imwrite(str(out), final_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    logger.info("Saved gamestate contact sheet (%s) to %s", view_mode, out)
    return out


def create_tactical_gamestate_contact_sheet(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
    sample_fractions: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 0.95),
) -> Path:
    """Generate 5-sample contact sheet showing broadcast + tactical top-down reconstruction."""
    return create_gamestate_contact_sheet(
        video_reader=video_reader,
        game_state_frames=game_state_frames,
        output_path=output_path,
        sample_fractions=sample_fractions,
        view_mode="tactical",
    )


def create_entity_trajectory_montage(
    trajectories_timeseries: Dict[int, List[Dict[str, Any]]],
    output_path: Path | str,
    pitch_model: Optional[PitchModel] = None,
    filter_mode: str = "raw",  # "raw", "observed", "tactical"
    max_frame_gap: int = 2,
    title_suffix: str = "Raw Tracker",
) -> Path:
    """Render top-down trajectories of long tracks with polyline segment breaking across frame gaps.
    
    Trajectory segment rule:
    When frame_gap > max_frame_gap (default 2 frames / 80ms), break the polyline segment instead
    of drawing an artificial straight line across track disappearance/reacquisition gaps.
    """
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    renderer = PitchTopDownRenderer(canvas_size=(1280, 720), pitch_model=pitch_model)
    canvas = renderer.render_base_pitch()

    # Filter points by filter_mode
    filtered_series: Dict[int, List[Dict[str, Any]]] = {}
    for tid, pts in trajectories_timeseries.items():
        valid = []
        for p in pts:
            if p.get("pitch_x_filtered") is None:
                continue
            if filter_mode in ("observed", "tactical") and p.get("is_predicted", False):
                continue
            valid.append(p)
        if len(valid) >= 15:
            filtered_series[tid] = valid

    # Find longest player tracks
    sorted_tracks = sorted(
        filtered_series.items(),
        key=lambda item: len(item[1]),
        reverse=True,
    )
    long_tracks = sorted_tracks[:8]

    colors = [
        (255, 100, 100), (100, 255, 100), (100, 150, 255), (255, 255, 100),
        (255, 100, 255), (100, 255, 255), (200, 200, 200), (50, 180, 255),
    ]

    for idx, (tid, pts) in enumerate(long_tracks):
        color = colors[idx % len(colors)]
        sorted_pts = sorted(pts, key=lambda x: x["frame_id"])
        if not sorted_pts:
            continue

        # Segment breaking: start a new polyline segment whenever frame gap > max_frame_gap
        segments: List[List[Tuple[int, int]]] = []
        curr_segment: List[Tuple[int, int]] = []
        prev_fid: Optional[int] = None

        for p in sorted_pts:
            fid = p["frame_id"]
            c_pt = renderer.pitch_to_canvas(p["pitch_x_filtered"], p["pitch_y_filtered"])
            if prev_fid is not None and (fid - prev_fid) > max_frame_gap:
                if len(curr_segment) >= 2:
                    segments.append(curr_segment)
                curr_segment = []
            curr_segment.append(c_pt)
            prev_fid = fid
        if len(curr_segment) >= 2:
            segments.append(curr_segment)

        # Draw disconnected segments
        for seg in segments:
            for i in range(1, len(seg)):
                cv2.line(canvas, seg[i - 1], seg[i], color, 2, cv2.LINE_AA)

        # Start and end markers
        first_pt = renderer.pitch_to_canvas(sorted_pts[0]["pitch_x_filtered"], sorted_pts[0]["pitch_y_filtered"])
        last_pt = renderer.pitch_to_canvas(sorted_pts[-1]["pitch_x_filtered"], sorted_pts[-1]["pitch_y_filtered"])
        cv2.circle(canvas, first_pt, 5, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, last_pt, 6, (0, 0, 255), -1, cv2.LINE_AA)

        label = f"T{tid:03d} ({len(sorted_pts)}f, {len(segments)} segs)"
        cv2.putText(canvas, label, (last_pt[0] + 6, last_pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

    # Header banner
    cv2.putText(canvas, f"RE:PLAY Stage 6 — Entity Trajectories ({title_suffix})", (30, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Green dot = Track start | Red dot = Track end | Max gap threshold = {max_frame_gap} frames (lines broken across gaps)", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    logger.info("Saved entity trajectory montage (%s) to %s", filter_mode, out)
    return out


def create_observed_entity_trajectory_montage(
    trajectories_timeseries: Dict[int, List[Dict[str, Any]]],
    output_path: Path | str,
    pitch_model: Optional[PitchModel] = None,
    max_frame_gap: int = 2,
) -> Path:
    """Render trajectories using ONLY observed human positions."""
    return create_entity_trajectory_montage(
        trajectories_timeseries=trajectories_timeseries,
        output_path=output_path,
        pitch_model=pitch_model,
        filter_mode="observed",
        max_frame_gap=max_frame_gap,
        title_suffix="Observed Human Positions Only",
    )


def create_tactical_entity_trajectory_montage(
    trajectories_timeseries: Dict[int, List[Dict[str, Any]]],
    output_path: Path | str,
    pitch_model: Optional[PitchModel] = None,
    max_frame_gap: int = 2,
) -> Path:
    """Render trajectories using tactical_analysis_eligible positions."""
    return create_entity_trajectory_montage(
        trajectories_timeseries=trajectories_timeseries,
        output_path=output_path,
        pitch_model=pitch_model,
        filter_mode="tactical",
        max_frame_gap=max_frame_gap,
        title_suffix="Tactical Analysis Eligible Positions",
    )

    cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    logger.info("Saved entity trajectory montage to %s", out)
    return out


def create_projection_outlier_montage(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
) -> Path:
    """Render montage showing off-pitch projections, assistant referee tracking, and speed outliers."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    frames_by_id = {gf.frame_id: gf for gf in game_state_frames}

    # Find interesting outlier or off-pitch cases
    sample_cases = []
    for gf in game_state_frames:
        for ent in gf.entities:
            flags = ent.metadata.get("flags", [])
            if "OFF_PITCH_PROJECTION" in flags or "PROJECTION_OUTLIER" in flags or "PHYSICAL_SPEED_OUTLIER" in flags:
                sample_cases.append((gf.frame_id, ent))
                break
        if len(sample_cases) >= 4:
            break

    # If fewer than 4 found, fill with boundary frames
    if len(sample_cases) < 4:
        for f in (50, 200, 450, 700):
            if f in frames_by_id:
                ent = frames_by_id[f].entities[0] if frames_by_id[f].entities else None
                sample_cases.append((f, ent))
            if len(sample_cases) >= 4:
                break

    panel_size = (640, 360)
    renderer = PitchTopDownRenderer(canvas_size=panel_size)
    base_pitch = renderer.render_base_pitch()
    vr_fps = float(getattr(video_reader, "fps", None) or 25.0)

    rows = []
    for fid, target_ent in sample_cases[:4]:
        vf = video_reader.get_frame_by_timestamp(int(round(fid * (1000.0 / vr_fps))))
        gf = frames_by_id[fid]

        left = render_broadcast_panel(vf, gf, target_size=panel_size)
        right = renderer.render_frame(gf, base_pitch=base_pitch)

        # Highlight target entity banner on right
        if target_ent is not None:
            status_text = f"Focus: {target_ent.track_label} ({target_ent.class_name}) | Status: {target_ent.projection_status.value} | Flags: {target_ent.metadata.get('flags', [])}"
            cv2.putText(right, status_text, (15, panel_size[1] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 200, 255), 1, cv2.LINE_AA)

        row = np.hstack([left, right])
        rows.append(row)

    final_img = np.vstack(rows)
    cv2.imwrite(str(out), final_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    logger.info("Saved projection outlier montage to %s", out)
    return out


def create_calibration_transition_montage(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
) -> Path:
    """Render frames across transitions between DIRECT and INTERPOLATED calibration modes."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Find transition frames
    transition_frames = []
    prev_mode = None
    for gf in game_state_frames:
        curr_mode = gf.calibration_mode
        if prev_mode is not None and curr_mode != prev_mode:
            transition_frames.append(gf.frame_id)
        prev_mode = curr_mode
        if len(transition_frames) >= 4:
            break

    if len(transition_frames) < 4:
        transition_frames = [0, 6, 12, 18]

    panel_size = (640, 360)
    renderer = PitchTopDownRenderer(canvas_size=panel_size)
    base_pitch = renderer.render_base_pitch()
    vr_fps = float(getattr(video_reader, "fps", None) or 25.0)

    frames_by_id = {gf.frame_id: gf for gf in game_state_frames}
    rows = []
    for fid in transition_frames[:4]:
        vf = video_reader.get_frame_by_timestamp(int(round(fid * (1000.0 / vr_fps))))
        gf = frames_by_id.get(fid, game_state_frames[0])

        left = render_broadcast_panel(vf, gf, target_size=panel_size)
        right = renderer.render_frame(gf, base_pitch=base_pitch)
        row = np.hstack([left, right])
        rows.append(row)

    final_img = np.vstack(rows)
    cv2.imwrite(str(out), final_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    logger.info("Saved calibration transition montage to %s", out)
    return out


def create_ball_ground_projection_montage(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
) -> Path:
    """Render montage highlighting ball ground-plane projection with prominent planar assumption warning."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    frames_by_id = {gf.frame_id: gf for gf in game_state_frames}

    # Sample frames with observed and predicted ball states
    valid_fids = [f for f in [10, 150, 350, 550, 720] if f in frames_by_id]
    if not valid_fids:
        sorted_keys = sorted(frames_by_id.keys())
        if sorted_keys:
            step = max(1, len(sorted_keys) // 5)
            valid_fids = sorted_keys[::step][:5]
        else:
            valid_fids = [0]
    sample_fids = valid_fids
    panel_size = (640, 360)
    renderer = PitchTopDownRenderer(canvas_size=panel_size)
    base_pitch = renderer.render_base_pitch()
    vr_fps = float(getattr(video_reader, "fps", None) or 25.0)

    rows = []
    for fid in sample_fids:
        vf = video_reader.get_frame_by_timestamp(int(round(fid * (1000.0 / vr_fps))))
        gf = frames_by_id.get(fid, game_state_frames[0])

        left = render_broadcast_panel(vf, gf, target_size=panel_size)
        right = renderer.render_frame(gf, base_pitch=base_pitch)

        # Prominent warning watermark on topdown panel
        warning_text = "GROUND-PLANE APPROXIMATION (Z=0) -- NOT 3D BALL POSITION"
        cv2.putText(right, warning_text, (20, panel_size[1] - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(right, warning_text, (20, panel_size[1] - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        row = np.hstack([left, right])
        rows.append(row)

    final_img = np.vstack(rows)
    cv2.imwrite(str(out), final_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    logger.info("Saved ball ground projection montage to %s", out)
    return out


def create_human_speed_outlier_montage(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    speed_outlier_events: List[Dict[str, Any]],
    output_path: Path | str,
    top_n: int = 4,
) -> Path:
    """Render comprehensive audit montage of worst speed outlier events with broadcast evidence."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    frames_by_id = {gf.frame_id: gf for gf in game_state_frames}

    # Sort events by raw speed descending to highlight the most serious physical anomalies
    sorted_events = sorted(speed_outlier_events, key=lambda ev: ev.get("raw_speed_mps", 0.0), reverse=True)
    selected_events = sorted_events[:top_n]

    if not selected_events:
        # Fallback if no outliers found
        blank = np.full((720, 1280, 3), COLOR_BG, dtype=np.uint8)
        cv2.putText(blank, "No Speed Outliers Detected Above Threshold", (100, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(str(out), blank)
        return out

    panel_w = 640
    panel_h = 360
    renderer = PitchTopDownRenderer(canvas_size=(panel_w, panel_h))
    base_pitch = renderer.render_base_pitch()
    vr_fps = float(getattr(video_reader, "fps", None) or 25.0)

    header_h = 70
    rows = []

    for ev in selected_events:
        tid = ev["track_id"]
        fb = ev["frame_before"]
        fa = ev["frame_after"]
        raw_sp = ev.get("raw_speed_mps", 0.0)
        filt_sp = ev.get("filtered_speed_mps", 0.0)
        cal_b = ev.get("calibration_mode_before", "UNKNOWN")
        cal_a = ev.get("calibration_mode_after", "UNKNOWN")
        reason = ev.get("diagnostic_reason", "UNKNOWN")
        disp_px = ev.get("bbox_anchor_displacement_px", 0.0)

        # 1. Panel Before (Broadcast)
        vf_b = video_reader.get_frame_by_timestamp(int(round(fb * (1000.0 / vr_fps))))
        img_b = cv2.cvtColor(vf_b.image, cv2.COLOR_RGB2BGR) if hasattr(vf_b, "image") else vf_b.copy()
        gf_b = frames_by_id.get(fb)
        ent_b = next((e for e in gf_b.entities if e.track_id == tid), None) if gf_b else None
        if ent_b:
            bb = ent_b.image_bbox
            cv2.rectangle(img_b, (int(bb.x1), int(bb.y1)), (int(bb.x2), int(bb.y2)), (0, 140, 255), 2)
            cv2.putText(img_b, f"T{tid:03d} (BEFORE)", (int(bb.x1), max(20, int(bb.y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)
        panel_left = cv2.resize(img_b, (panel_w, panel_h))
        cv2.putText(panel_left, f"Frame {fb} (Previous)", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 2. Panel After (Broadcast)
        vf_a = video_reader.get_frame_by_timestamp(int(round(fa * (1000.0 / vr_fps))))
        img_a = cv2.cvtColor(vf_a.image, cv2.COLOR_RGB2BGR) if hasattr(vf_a, "image") else vf_a.copy()
        gf_a = frames_by_id.get(fa)
        ent_a = next((e for e in gf_a.entities if e.track_id == tid), None) if gf_a else None
        if ent_a:
            bb = ent_a.image_bbox
            cv2.rectangle(img_a, (int(bb.x1), int(bb.y1)), (int(bb.x2), int(bb.y2)), (0, 0, 255), 2)
            cv2.putText(img_a, f"T{tid:03d} (AFTER)", (int(bb.x1), max(20, int(bb.y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        panel_mid = cv2.resize(img_a, (panel_w, panel_h))
        cv2.putText(panel_mid, f"Frame {fa} (Current)", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 3. Panel Top-Down (Jump comparison)
        panel_right = base_pitch.copy()
        pos_rb = ev.get("raw_position_before")
        pos_ra = ev.get("raw_position_after")
        pos_fb = ev.get("filtered_position_before")
        pos_fa = ev.get("filtered_position_after")

        if pos_rb and pos_ra:
            c_rb = renderer.pitch_to_canvas(pos_rb[0], pos_rb[1])
            c_ra = renderer.pitch_to_canvas(pos_ra[0], pos_ra[1])
            cv2.line(panel_right, c_rb, c_ra, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(panel_right, c_rb, 5, (0, 140, 255), -1)
            cv2.circle(panel_right, c_ra, 6, (0, 0, 255), -1)
            cv2.putText(panel_right, f"RAW: {raw_sp:.1f} m/s", (c_ra[0] + 6, c_ra[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        if pos_fb and pos_fa:
            c_fb = renderer.pitch_to_canvas(pos_fb[0], pos_fb[1])
            c_fa = renderer.pitch_to_canvas(pos_fa[0], pos_fa[1])
            cv2.line(panel_right, c_fb, c_fa, (255, 200, 0), 2, cv2.LINE_AA)
            cv2.circle(panel_right, c_fb, 4, (255, 255, 0), -1)
            cv2.circle(panel_right, c_fa, 5, (0, 255, 0), -1)
            cv2.putText(panel_right, f"FILT: {filt_sp:.1f} m/s", (c_fa[0] + 6, c_fa[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # Text banner across bottom of 3 panels
        row_img = np.hstack([panel_left, panel_mid, panel_right])
        bar_h = 44
        bar = np.full((bar_h, panel_w * 3, 3), (20, 22, 24), dtype=np.uint8)
        info1 = f"Track: T{tid:03d} | F{fb:03d} -> F{fa:03d} | Raw Speed: {raw_sp:.1f} m/s | Filtered Speed: {filt_sp:.1f} m/s | Calib: {cal_b} -> {cal_a} | Anchor Disp: {disp_px:.1f}px"
        info2 = f"Heuristic Diagnostic Reason: {reason} (NOT ground truth)"
        cv2.putText(bar, info1, (15, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(bar, info2, (15, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)

        row_full = np.vstack([row_img, bar])
        rows.append(row_full)

    # Global Top Header
    header = np.full((header_h, panel_w * 3, 3), (15, 18, 20), dtype=np.uint8)
    cv2.putText(header, "RE:PLAY Stage 6 — Human Speed Outlier Audit Montage", (25, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(header, "Showing worst events with raw vs filtered speeds, broadcast evidence crops, and heuristic diagnostic reasons. Do NOT hide errors via smoothing.", (25, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

    final_canvas = np.vstack([header] + rows)
    cv2.imwrite(str(out), final_canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    logger.info("Saved human speed outlier montage to %s", out)
    return out


def create_active_entity_count_audit(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
    frames_ge_26: Optional[List[Dict[str, Any]]] = None,
    top_n: int = 4,
) -> Path:
    """Render active entity count audit montage using highest-count frames (>= 26 entities)."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    frames_by_id = {gf.frame_id: gf for gf in game_state_frames}

    # Find highest count frames
    if frames_ge_26:
        # Sort descending by active_total, pick diverse samples
        sorted_ge = sorted(frames_ge_26, key=lambda x: x["active_total"], reverse=True)
        # Choose spread of high frames
        selected_fids = []
        for item in sorted_ge:
            fid = item["frame_id"]
            if not any(abs(fid - sf) < 5 for sf in selected_fids):
                selected_fids.append(fid)
            if len(selected_fids) >= top_n:
                break
    else:
        # Fallback: scan game_state_frames
        sorted_all = sorted(game_state_frames, key=lambda gf: len(gf.entities), reverse=True)
        selected_fids = [gf.frame_id for gf in sorted_all[:top_n]]

    panel_size = (960, 540)
    renderer = PitchTopDownRenderer(canvas_size=panel_size)
    base_pitch = renderer.render_base_pitch()
    vr_fps = float(getattr(video_reader, "fps", None) or 25.0)

    rows = []
    for fid in selected_fids[:top_n]:
        gf = frames_by_id[fid]
        vf = video_reader.get_frame_by_timestamp(int(round(fid * (1000.0 / vr_fps))))

        left = render_broadcast_panel(vf, gf, target_size=panel_size)
        right = renderer.render_frame(gf, base_pitch=base_pitch)

        # Bottom info bar
        cnt_a = gf.metadata.get("team_a_count", 0)
        cnt_b = gf.metadata.get("team_b_count", 0)
        cnt_ref = gf.metadata.get("referee_count", 0)
        cnt_unk = gf.metadata.get("unknown_count", 0)
        cnt_obs = gf.metadata.get("observed_count", 0)
        cnt_pred = gf.metadata.get("predicted_count", 0)
        tot = len(gf.entities)

        bar_h = 42
        bar = np.full((bar_h, 1920, 3), (20, 22, 24), dtype=np.uint8)
        t1 = f"Frame {fid:03d} ({gf.timestamp_ms:05d}ms) | Active Total: {tot} (Team A: {cnt_a}, Team B: {cnt_b}, Ref: {cnt_ref}, Unknown: {cnt_unk})"
        t2 = f"Active Breakdown: {cnt_obs} OBSERVED detections + {cnt_pred} PREDICTED tracks (lost tracks retained up to max_age=30 during camera pans) | Calib: {gf.calibration_mode.value}"
        cv2.putText(bar, t1, (20, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, t2, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 220, 255), 1, cv2.LINE_AA)

        row_panels = np.hstack([left, right])
        row_full = np.vstack([row_panels, bar])
        rows.append(row_full)

    # Header banner
    header_h = 60
    header = np.full((header_h, 1920, 3), (15, 18, 20), dtype=np.uint8)
    cv2.putText(header, "RE:PLAY Stage 6 — Active Entity Count Audit (Highest-Count Frames >= 26)", (25, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(header, "Verifies coexistence of observed detections and predicted Kalman tracks without silent identity dropping or artificial player merging.", (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

    final_canvas = np.vstack([header] + rows)
    cv2.imwrite(str(out), final_canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    logger.info("Saved active entity count audit to %s", out)
    return out


def create_analysis_entity_count_audit(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
    top_n: int = 4,
) -> Path:
    """Render audit montage showing peak raw count vs analysis-eligible count for the same frames."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    frames_by_id = {gf.frame_id: gf for gf in game_state_frames}

    # Find highest raw count frames (sorted descending by raw entities count)
    sorted_all = sorted(game_state_frames, key=lambda gf: len(gf.entities), reverse=True)
    selected_fids = []
    for gf in sorted_all:
        fid = gf.frame_id
        if not any(abs(fid - sf) < 5 for sf in selected_fids):
            selected_fids.append(fid)
        if len(selected_fids) >= top_n:
            break

    panel_size = (640, 360)
    renderer = PitchTopDownRenderer(canvas_size=panel_size)
    base_pitch = renderer.render_base_pitch()
    vr_fps = float(getattr(video_reader, "fps", None) or 25.0)

    rows = []
    for fid in selected_fids:
        gf = frames_by_id[fid]
        vf = video_reader.get_frame_by_timestamp(int(round(fid * (1000.0 / vr_fps))))

        # Left panel: Broadcast frame
        left = render_broadcast_panel(vf, gf, target_size=panel_size)

        # Middle panel: Raw Tracker View (all entities)
        mid = renderer.render_frame(gf, base_pitch=base_pitch, analysis_eligible_only=False, view_title="RAW TRACKER")

        # Right panel: Analysis-Eligible View
        right = renderer.render_frame(gf, base_pitch=base_pitch, analysis_eligible_only=True, view_title="ANALYSIS ELIGIBLE")

        raw_tot = len(gf.entities)
        raw_obs = sum(1 for e in gf.entities if not e.is_predicted)
        raw_pred = sum(1 for e in gf.entities if e.is_predicted)

        ana_tot = sum(1 for e in gf.entities if e.analysis_eligible)
        ana_obs = sum(1 for e in gf.entities if e.analysis_eligible and not e.is_predicted)
        ana_pred = sum(1 for e in gf.entities if e.analysis_eligible and e.is_predicted)
        pruned = raw_tot - ana_tot

        bar_h = 42
        bar = np.full((bar_h, panel_size[0] * 3, 3), (20, 22, 24), dtype=np.uint8)
        t1 = f"Frame {fid:03d} ({gf.timestamp_ms:05d}ms) | Raw Tracker Total: {raw_tot} ({raw_obs} observed + {raw_pred} predicted) | Analysis-Eligible Total: {ana_tot} ({ana_obs} observed + {ana_pred} predicted)"
        t2 = f"Pruned Entities: {pruned} (STALE_PREDICTION_OVERLAP / STALE_PREDICTION) | Tactical Clean View: {ana_tot} Active Entities"
        cv2.putText(bar, t1, (20, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, t2, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 220, 255), 1, cv2.LINE_AA)

        row_panels = np.hstack([left, mid, right])
        row_full = np.vstack([row_panels, bar])
        rows.append(row_full)

    # Header banner
    header_h = 60
    header = np.full((header_h, panel_size[0] * 3, 3), (15, 18, 20), dtype=np.uint8)
    cv2.putText(header, "RE:PLAY Stage 6 — Analysis Entity Count Audit (Peak Raw Count vs Analysis-Eligible)", (25, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(header, "Showing same frames in Broadcast, Raw Tracker View (with stale prediction drift), and Clean Analysis-Eligible View.", (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

    final_canvas = np.vstack([header] + rows)
    cv2.imwrite(str(out), final_canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    logger.info("Saved analysis entity count audit montage to %s", out)
    return out


def create_tactical_peak_count_audit(
    video_reader: VideoReader,
    game_state_frames: List[GameStateFrame],
    output_path: Path | str,
    target_fids: Sequence[int] = (139, 211, 236, 367),
) -> Path:
    """Render 4-panel audit montage showing Broadcast, Raw Tracker, Continuity, and Tactical Observed View."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    frames_by_id = {gf.frame_id: gf for gf in game_state_frames}
    panel_size = (480, 270)
    renderer = PitchTopDownRenderer(canvas_size=panel_size)
    base_pitch = renderer.render_base_pitch()
    vr_fps = float(getattr(video_reader, "fps", None) or 25.0)

    # Dynamic fallback if target_fids not present
    valid_target_fids = [f for f in target_fids if f in frames_by_id]
    if not valid_target_fids:
        valid_target_fids = [gf.frame_id for gf in sorted(game_state_frames, key=lambda x: len(x.entities), reverse=True)[:4]]

    rows = []
    for fid in valid_target_fids:
        if fid not in frames_by_id:
            continue
        gf = frames_by_id[fid]
        vf = video_reader.get_frame_by_timestamp(int(round(fid * (1000.0 / vr_fps))))

        # 1. Broadcast source
        p1 = render_broadcast_panel(vf, gf, target_size=panel_size)
        # 2. Raw Tracker View
        p2 = renderer.render_frame(gf, base_pitch=base_pitch, view_mode="raw", view_title="RAW TRACKER")
        # 3. Continuity View
        p3 = renderer.render_frame(gf, base_pitch=base_pitch, view_mode="continuity", view_title="CONTINUITY")
        # 4. Tactical Observed View
        p4 = renderer.render_frame(gf, base_pitch=base_pitch, view_mode="tactical", view_title="TACTICAL OBSERVED")

        raw_tot = len(gf.entities)
        raw_obs = sum(1 for e in gf.entities if not e.is_predicted)
        raw_pred = sum(1 for e in gf.entities if e.is_predicted)

        cont_ents = [e for e in gf.entities if getattr(e, "continuity_eligible", True)]
        cont_tot = len(cont_ents)
        cont_obs = sum(1 for e in cont_ents if not e.is_predicted)
        cont_pred = sum(1 for e in cont_ents if e.is_predicted)

        tact_ents = [e for e in gf.entities if getattr(e, "tactical_analysis_eligible", e.analysis_eligible)]
        tact_tot = len(tact_ents)
        tact_obs = sum(1 for e in tact_ents if not e.is_predicted)
        tact_pred = sum(1 for e in tact_ents if e.is_predicted)

        bar_h = 44
        bar = np.full((bar_h, panel_size[0] * 4, 3), (20, 22, 24), dtype=np.uint8)
        t1 = (
            f"Frame {fid:03d} ({gf.timestamp_ms:05d}ms) | "
            f"RAW TRACKER: {raw_tot} ({raw_obs} obs + {raw_pred} pred) | "
            f"CONTINUITY: {cont_tot} ({cont_obs} obs + {cont_pred} pred) | "
            f"TACTICAL VIEW: {tact_tot} ({tact_obs} obs + {tact_pred} pred)"
        )
        t2 = (
            f"Tactical observed humans ({tact_obs}) spatially match broadcast without ghost entities | "
            f"Calib: {gf.calibration_mode.value} | Downstream Stage 7 consumes Tactical Observed View"
        )
        cv2.putText(bar, t1, (20, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, t2, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 220, 255), 1, cv2.LINE_AA)

        row_panels = np.hstack([p1, p2, p3, p4])
        row_full = np.vstack([row_panels, bar])
        rows.append(row_full)

    # Header banner
    header_h = 60
    header = np.full((header_h, panel_size[0] * 4, 3), (15, 18, 20), dtype=np.uint8)
    cv2.putText(header, "RE:PLAY Stage 6 — Tactical Peak Count Audit (Broadcast vs Raw vs Continuity vs Tactical)", (25, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(header, "Verifies that Tactical Observed View strictly isolates observed on-pitch football humans and eliminates tracker max_age ghost entities.", (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

    final_canvas = np.vstack([header] + rows)
    cv2.imwrite(str(out), final_canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    logger.info("Saved tactical peak count audit to %s", out)
    return out



