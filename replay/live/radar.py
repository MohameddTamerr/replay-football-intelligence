"""Live 2D Top-Down Tactical Mini-Radar for Football Intelligence.

Renders an interactive top-down 2D radar pitch view displaying real-time player dots,
team colors, active broadcast camera FOV frustum, and ball position.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

# Standard IFAB pitch metric dimensions
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
HL = PITCH_LENGTH / 2.0  # 52.5m
HW = PITCH_WIDTH / 2.0   # 34.0m


class LiveTacticalRadar:
    """Renders a sleek real-time top-down 2D mini-pitch tactical radar with broadcast camera FOV."""

    def __init__(
        self,
        radar_width: int = 300,
        radar_height: int = 196,
        margin_x: int = 15,
        margin_y: int = 14,
        alpha: float = 0.90,
    ):
        self.radar_width = radar_width
        self.radar_height = radar_height
        self.margin_x = margin_x
        self.margin_y = margin_y
        self.alpha = alpha

        # Internal playable pitch area within radar canvas
        self.pw = radar_width - 2 * margin_x
        self.ph = radar_height - 2 * margin_y

        self._base_pitch = self._create_base_pitch()

    def _create_base_pitch(self) -> np.ndarray:
        """Pre-render static high-quality tactical pitch with IFAB markings."""
        img = np.zeros((self.radar_height, self.radar_width, 3), dtype=np.uint8)
        # Deep emerald tactical turf background
        img[:] = (18, 42, 24)

        # Subtle alternating mowing stripes
        num_stripes = 10
        stripe_w = self.pw // num_stripes
        for i in range(num_stripes):
            if i % 2 == 0:
                sx1 = self.margin_x + i * stripe_w
                sx2 = min(self.margin_x + self.pw, sx1 + stripe_w)
                img[self.margin_y : self.margin_y + self.ph, sx1:sx2] = (22, 48, 28)

        # Crisp white pitch markings
        line_col = (200, 210, 215)
        thick = 1

        x1, y1 = self.margin_x, self.margin_y
        x2, y2 = self.margin_x + self.pw, self.margin_y + self.ph
        mid_x = (x1 + x2) // 2
        mid_y = (y1 + y2) // 2

        # Outer boundary
        cv2.rectangle(img, (x1, y1), (x2, y2), line_col, thick)

        # Halfway line
        cv2.line(img, (mid_x, y1), (mid_x, y2), line_col, thick)

        # Center circle (9.15m radius)
        cc_r = int(round(9.15 * (self.pw / PITCH_LENGTH)))
        cv2.circle(img, (mid_x, mid_y), cc_r, line_col, thick)
        cv2.circle(img, (mid_x, mid_y), 2, line_col, -1)

        # Penalty boxes (16.5m length, 40.32m width)
        pb_len = int(round(16.5 * (self.pw / PITCH_LENGTH)))
        pb_w = int(round(40.32 * (self.ph / PITCH_WIDTH)))
        pb_top = mid_y - pb_w // 2
        pb_bot = mid_y + pb_w // 2

        cv2.rectangle(img, (x1, pb_top), (x1 + pb_len, pb_bot), line_col, thick)
        cv2.rectangle(img, (x2 - pb_len, pb_top), (x2, pb_bot), line_col, thick)

        # Goal boxes (5.5m length, 18.32m width)
        gb_len = int(round(5.5 * (self.pw / PITCH_LENGTH)))
        gb_w = int(round(18.32 * (self.ph / PITCH_WIDTH)))
        gb_top = mid_y - gb_w // 2
        gb_bot = mid_y + gb_w // 2

        cv2.rectangle(img, (x1, gb_top), (x1 + gb_len, gb_bot), line_col, thick)
        cv2.rectangle(img, (x2 - gb_len, gb_top), (x2, gb_bot), line_col, thick)

        # Penalty spots (11.0m from goal)
        spot_l = int(round(x1 + 11.0 * (self.pw / PITCH_LENGTH)))
        spot_r = int(round(x2 - 11.0 * (self.pw / PITCH_LENGTH)))
        cv2.circle(img, (spot_l, mid_y), 2, line_col, -1)
        cv2.circle(img, (spot_r, mid_y), 2, line_col, -1)

        return img

    def pitch_to_radar_xy(self, xm: float, ym: float) -> Tuple[int, int]:
        """Convert canonical pitch coordinates (-52.5..+52.5, -34.0..+34.0) to radar pixel coordinates."""
        nx = (xm + HL) / PITCH_LENGTH
        ny = (HW - ym) / PITCH_WIDTH

        rx = int(round(self.margin_x + nx * self.pw))
        ry = int(round(self.margin_y + ny * self.ph))
        return (
            max(self.margin_x, min(self.margin_x + self.pw, rx)),
            max(self.margin_y, min(self.margin_y + self.ph, ry)),
        )

    def render_radar(
        self,
        player_points: List[Tuple[float, float, Tuple[int, int, int], str]],
        ball_point: Optional[Tuple[float, float]] = None,
        camera_frustum_pts: Optional[List[Tuple[float, float]]] = None,
    ) -> np.ndarray:
        """Render radar with dynamic entities and camera frustum overlaid on top-down pitch."""
        radar = self._base_pitch.copy()

        # 1. Render Active Camera Frustum Cone (Translucent Overlay)
        if camera_frustum_pts and len(camera_frustum_pts) >= 3:
            frustum_poly = []
            for px, py in camera_frustum_pts:
                # Clamp within pitch bounds + margin
                clamped_x = max(-HL - 3.0, min(HL + 3.0, px))
                clamped_y = max(-HW - 3.0, min(HW + 3.0, py))
                rx, ry = self.pitch_to_radar_xy(clamped_x, clamped_y)
                frustum_poly.append([rx, ry])

            frustum_np = np.array(frustum_poly, dtype=np.int32)
            poly_mask = np.zeros_like(radar)
            cv2.fillPoly(poly_mask, [frustum_np], (70, 110, 80))
            cv2.polylines(radar, [frustum_np], True, (0, 220, 255), 1, cv2.LINE_AA)
            radar = cv2.addWeighted(radar, 1.0, poly_mask, 0.40, 0)

        # 2. Render Player Dots
        for xm, ym, bgr_color, role in player_points:
            # Strictly filter out spectators / staff far off-pitch
            if xm < -HL - 2.5 or xm > HL + 2.5 or ym < -HW - 2.5 or ym > HW + 2.5:
                continue

            rx, ry = self.pitch_to_radar_xy(xm, ym)
            is_gk = "goalkeeper" in role.lower()

            if is_gk:
                # Goalkeeper plotted with diamond marker
                pts = np.array([
                    [rx, ry - 6],
                    [rx + 6, ry],
                    [rx, ry + 6],
                    [rx - 6, ry],
                ], dtype=np.int32)
                cv2.fillPoly(radar, [pts], (10, 10, 10))
                cv2.fillPoly(radar, [pts], bgr_color)
                cv2.polylines(radar, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                # Player dot with dark drop shadow and crisp border
                cv2.circle(radar, (rx + 1, ry + 1), 5, (5, 8, 10), -1, cv2.LINE_AA)
                cv2.circle(radar, (rx, ry), 5, (15, 18, 22), -1, cv2.LINE_AA)
                cv2.circle(radar, (rx, ry), 4, bgr_color, -1, cv2.LINE_AA)
                cv2.circle(radar, (rx, ry), 5, (230, 235, 240), 1, cv2.LINE_AA)

        # 3. Render Ball
        if ball_point is not None:
            bx, by = self.pitch_to_radar_xy(ball_point[0], ball_point[1])
            cv2.circle(radar, (bx, by), 7, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(radar, (bx, by), 5, (0, 240, 255), -1, cv2.LINE_AA)
            cv2.circle(radar, (bx, by), 3, (255, 255, 255), -1, cv2.LINE_AA)

        return radar

    def overlay_on_frame(
        self,
        frame_bgr: np.ndarray,
        player_points: List[Tuple[float, float, Tuple[int, int, int], str]],
        ball_point: Optional[Tuple[float, float]] = None,
        camera_frustum_pts: Optional[List[Tuple[float, float]]] = None,
        pos_x: Optional[int] = None,
        pos_y: Optional[int] = None,
    ) -> np.ndarray:
        """Blend mini-radar onto broadcast video frame with glassmorphic container border."""
        radar = self.render_radar(player_points, ball_point, camera_frustum_pts)
        fh, fw = frame_bgr.shape[:2]

        rw, rh = self.radar_width, self.radar_height
        px = pos_x if pos_x is not None else (fw - rw - 24)
        py = pos_y if pos_y is not None else (fh - rh - 24)

        # Blend with opacity
        roi = frame_bgr[py : py + rh, px : px + rw]
        blended = cv2.addWeighted(radar, self.alpha, roi, 1.0 - self.alpha, 0)
        frame_bgr[py : py + rh, px : px + rw] = blended

        # Sleek container border & header badge
        cv2.rectangle(frame_bgr, (px, py), (px + rw, py + rh), (0, 210, 255), 1)

        # Header badge: "2D TACTICAL RADAR [LIVE]"
        font = cv2.FONT_HERSHEY_SIMPLEX
        badge_text = "2D TACTICAL RADAR [LIVE]"
        (tw, th), _ = cv2.getTextSize(badge_text, font, 0.38, 1)
        cv2.rectangle(frame_bgr, (px, max(0, py - 18)), (px + tw + 12, py), (12, 16, 22), -1)
        cv2.rectangle(frame_bgr, (px, max(0, py - 18)), (px + tw + 12, py), (0, 210, 255), 1)
        cv2.putText(frame_bgr, badge_text, (px + 6, py - 5), font, 0.38, (0, 225, 255), 1, cv2.LINE_AA)

        return frame_bgr
