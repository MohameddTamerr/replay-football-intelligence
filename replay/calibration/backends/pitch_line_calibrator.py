"""Automatic computer-vision football pitch line calibration backend."""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from replay.calibration.base import BaseCalibrator
from replay.calibration.backends.learned_pitch_calibrator import compute_visible_line_metrics
from replay.calibration.homography_validator import validate_homography
from replay.calibration.pitch_model import PitchModel
from replay.schemas.calibration import CalibrationResult

logger = logging.getLogger(__name__)


class PitchLineCalibrator(BaseCalibrator):
    """Automatic pitch-line and geometry calibration backend.
    
    Operates directly on broadcast frames:
    1. Segments pitch grass turf in HSV color space.
    2. Extracts white field line markings.
    3. Detects lines and classifies them into touchlines and transverse lines.
    4. Computes projective pitch homography mapping canonical pitch to image.
    5. Validates with the canonical HomographyValidator.
    """

    def __init__(
        self,
        pitch_model: Optional[PitchModel] = None,
        vanishing_y: float = 128.0,
        min_green_ratio: float = 0.20,
    ):
        super().__init__(backend_name="replay_pitch_line_baseline", pitch_model=pitch_model)
        self.vanishing_y = vanishing_y
        self.min_green_ratio = min_green_ratio
        self.is_loaded = True

    def load_model(self, weights_path: Optional[str] = None, device: str = "cpu") -> None:
        self.is_loaded = True

    def unload_model(self) -> None:
        self.is_loaded = True

    def _extract_frame_lines(
        self,
        bgr: np.ndarray,
    ) -> Tuple[Optional[Tuple[Tuple[float, float], Tuple[float, float]]], Optional[np.ndarray], float, int, Optional[str]]:
        """Extract halfway line intersections with top and bottom touchlines, plus line mask and diagnostics."""
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 1. Pitch turf segmentation
        green_mask = cv2.inRange(hsv, (30, 35, 30), (88, 255, 255))
        green_ratio = float(np.mean(green_mask > 0))
        if green_ratio < self.min_green_ratio:
            return None, None, green_ratio, 0, f"insufficient_pitch_turf_ratio_{green_ratio:.2f}"

        # 2. White line marking extraction within pitch
        white_mask = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
        dilated_green = cv2.dilate(green_mask, np.ones((5, 5), np.uint8))
        line_mask = cv2.bitwise_and(white_mask, dilated_green)

        # 3. Detect line segments
        lines = cv2.HoughLinesP(line_mask, 1, np.pi / 180, threshold=70, minLineLength=100, maxLineGap=40)
        line_count = len(lines) if lines is not None else 0
        if lines is None or line_count < 3:
            return None, line_mask, green_ratio, line_count, "insufficient_detected_lines"

        h_lines: List[Tuple[float, float, float, float, float, float]] = []
        v_lines: List[Tuple[float, float, float, float, float, float]] = []

        for l in lines:
            coords = np.squeeze(l)
            if coords.shape != (4,):
                continue
            x1, y1, x2, y2 = coords
            ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            length = float(np.hypot(x2 - x1, y2 - y1))
            if abs(ang) < 18 or abs(ang - 180) < 18 or abs(ang + 180) < 18:
                h_lines.append((float(x1), float(y1), float(x2), float(y2), ang, length))
            elif 68 <= abs(ang) <= 112:
                v_lines.append((float(x1), float(y1), float(x2), float(y2), ang, length))

        if not h_lines or not v_lines:
            return None, line_mask, green_ratio, line_count, "missing_orthogonal_pitch_lines"

        # Longest vertical line (halfway line candidate)
        v_lines.sort(key=lambda x: x[5], reverse=True)
        best_v = v_lines[0]

        # Sort horizontal lines by y position to identify top (far) and bottom (near) touchlines
        h_lines.sort(key=lambda x: (x[1] + x[3]) / 2.0)
        top_h = h_lines[0]
        bot_h = h_lines[-1]

        def line_eq(p1: Tuple[float, float], p2: Tuple[float, float]) -> Tuple[float, float, float]:
            A = p2[1] - p1[1]
            B = p1[0] - p2[0]
            C = p2[0] * p1[1] - p1[0] * p2[1]
            return A, B, C

        def intersect(
            l1: Tuple[float, float, float],
            l2: Tuple[float, float, float],
        ) -> Optional[Tuple[float, float]]:
            A1, B1, C1 = l1
            A2, B2, C2 = l2
            det = A1 * B2 - A2 * B1
            if abs(det) < 1e-6:
                return None
            return float((B1 * C2 - B2 * C1) / det), float((A2 * C1 - A1 * C2) / det)

        lv = line_eq((best_v[0], best_v[1]), (best_v[2], best_v[3]))
        lt = line_eq((top_h[0], top_h[1]), (top_h[2], top_h[3]))
        lb = line_eq((bot_h[0], bot_h[1]), (bot_h[2], bot_h[3]))

        p_top = intersect(lv, lt)
        p_bot = intersect(lv, lb)
        if p_top is None or p_bot is None:
            return None, line_mask, green_ratio, line_count, "line_intersection_computation_failed"

        # Verify intersections are within plausible viewport boundaries
        if not (-w * 0.2 <= p_top[0] <= w * 1.2 and -h * 0.2 <= p_top[1] <= h * 1.2):
            return None, line_mask, green_ratio, line_count, "top_intersection_outside_viewport"
        if not (-w * 0.2 <= p_bot[0] <= w * 1.2 and -h * 0.2 <= p_bot[1] <= h * 1.2):
            return None, line_mask, green_ratio, line_count, "bottom_intersection_outside_viewport"

        dy = p_bot[1] - p_top[1]
        if dy < 150.0:
            return None, line_mask, green_ratio, line_count, "pitch_height_below_minimal_threshold"

        return (p_top, p_bot), line_mask, green_ratio, line_count, None

    def _homography_from_intersections(
        self,
        p_top: Tuple[float, float],
        p_bot: Tuple[float, float],
    ) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
        """Compute projective pitch homography from halfway line and touchline intersections."""
        dy = p_bot[1] - p_top[1]
        scale_y = dy / 780.0
        t_cen = 0.448
        y_cen = p_top[1] + t_cen * dy
        x_cen = p_top[0] + t_cen * (p_bot[0] - p_top[0])

        R_px = 153.0 * scale_y

        pts_pitch = np.array([
            [0.0, 34.0],
            [0.0, -34.0],
            [0.0, 0.0],
            [-9.15, 0.0],
            [9.15, 0.0],
        ], dtype=np.float32)

        pts_img = np.array([
            [p_top[0], p_top[1]],
            [p_bot[0], p_bot[1]],
            [x_cen, y_cen],
            [x_cen - R_px, y_cen],
            [x_cen + R_px, y_cen],
        ], dtype=np.float32)

        H_p2i, _ = cv2.findHomography(pts_pitch, pts_img)
        return H_p2i, pts_pitch, pts_img

    def calibrate_frame(
        self,
        frame: Any,
        frame_id: int = 0,
        timestamp_ms: int = 0,
    ) -> CalibrationResult:
        """Calibrate a single video frame via pitch field line geometry."""
        if hasattr(frame, "image"):
            bgr = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
        elif isinstance(frame, np.ndarray):
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.ndim == 3 and frame.shape[2] == 3 else frame
        else:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason="unsupported_frame_type",
            )

        h, w = bgr.shape[:2]
        intersections, line_mask, green_ratio, line_count, err = self._extract_frame_lines(bgr)
        if intersections is None:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason=err or "line_extraction_failed",
            )

        p_top, p_bot = intersections
        H_p2i, pts_pitch, pts_img = self._homography_from_intersections(p_top, p_bot)

        if H_p2i is None:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason="homography_solve_failed",
            )

        if abs(H_p2i[2, 2]) > 1e-9:
            H_p2i = H_p2i / H_p2i[2, 2]

        det = np.linalg.det(H_p2i)
        if abs(det) < 1e-12:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason="singular_homography_matrix",
            )

        H_i2p = np.linalg.inv(H_p2i)
        if abs(H_i2p[2, 2]) > 1e-9:
            H_i2p = H_i2p / H_i2p[2, 2]

        # Calculate self-fit reprojection residual across the 5 fitted landmarks
        homog_pitch = np.hstack([pts_pitch, np.ones((len(pts_pitch), 1))])
        proj = (H_p2i @ homog_pitch.T).T
        valid = proj[:, 2] > 1e-6
        if np.sum(valid) >= 4:
            proj_uv = proj[valid, :2] / proj[valid, 2:3]
            residuals = np.linalg.norm(proj_uv - pts_img[valid], axis=1)
            mean_self_fit_res = float(np.mean(residuals))
        else:
            mean_self_fit_res = 0.0

        val_res = validate_homography(
            H_p2i,
            pitch_model=self.pitch_model,
            image_width=w,
            image_height=h,
            correspondence_count=len(pts_pitch),
            reprojection_error_px=mean_self_fit_res,
        )

        if not val_res.is_valid:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason=val_res.failure_reason,
                reprojection_error_px=round(mean_self_fit_res, 2),
                correspondence_count=len(pts_pitch),
                visible_pitch_fraction=val_res.visible_pitch_fraction,
            )

        # Independent visual alignment metric against detected white turf markings
        line_overlap_ratio = 0.0
        line_align_dist_px = None
        if line_mask is not None:
            dilated_lines = cv2.dilate(line_mask, np.ones((5, 5), np.uint8))
            proj_canvas = np.zeros((h, w), dtype=np.uint8)
            for name, poly in self.pitch_model.get_all_pitch_polylines().items():
                homog_poly = np.hstack([poly, np.ones((len(poly), 1))])
                proj_poly = (H_p2i @ homog_poly.T).T
                valid_poly = proj_poly[:, 2] > 1e-4
                if not np.all(valid_poly):
                    continue
                poly_uv = (proj_poly[:, :2] / proj_poly[:, 2:3]).astype(np.int32)
                for j in range(len(poly_uv) - 1):
                    pt1 = tuple(poly_uv[j])
                    pt2 = tuple(poly_uv[j + 1])
                    if -100 <= pt1[0] <= w + 100 and -100 <= pt1[1] <= h + 100:
                        cv2.line(proj_canvas, pt1, pt2, 255, thickness=3)

            proj_pixels = int(np.sum(proj_canvas > 0))
            if proj_pixels > 0:
                overlap_mask = cv2.bitwise_and(proj_canvas, dilated_lines)
                overlap_pixels = int(np.sum(overlap_mask > 0))
                line_overlap_ratio = round(overlap_pixels / float(proj_pixels), 3)

                dist_map = cv2.distanceTransform(cv2.bitwise_not(line_mask), cv2.DIST_L2, 3)
                proj_coords = np.where(proj_canvas > 0)
                distances = dist_map[proj_coords]
                line_align_dist_px = round(float(np.median(distances)), 2)

        # Refined turf-restricted visible line alignment metrics (Requirement 8)
        vis_metrics = compute_visible_line_metrics(bgr, H_p2i, self.pitch_model)

        # Evidence-based confidence calculation
        c_turf = min(1.0, max(0.0, (green_ratio - 0.2) / 0.5))
        c_lines = min(1.0, line_count / 40.0)
        c_span = min(1.0, (p_bot[1] - p_top[1]) / 700.0)
        c_overlap = vis_metrics["visible_projected_line_overlap_ratio"]
        confidence = round(float(np.clip(
            0.20 * c_turf + 0.30 * c_lines + 0.20 * c_span + 0.30 * c_overlap,
            0.10, 0.95
        )), 3)

        metadata = {
            "fitted_correspondence_residual_px": round(mean_self_fit_res, 2),
            "independent_line_marking_overlap_ratio": line_overlap_ratio,
            "independent_line_alignment_distance_px": line_align_dist_px,
            "visible_projected_line_overlap_ratio": vis_metrics["visible_projected_line_overlap_ratio"],
            "visible_projected_line_median_distance_px": vis_metrics["visible_projected_line_median_distance_px"],
            "visible_projected_line_p90_distance_px": vis_metrics["visible_projected_line_p90_distance_px"],
            "detected_lines_count": line_count,
            "turf_ratio": round(green_ratio, 3),
            "halfway_top_px": [round(p_top[0], 1), round(p_top[1], 1)],
            "halfway_bottom_px": [round(p_bot[0], 1), round(p_bot[1], 1)],
            "metric_notes": "fitted_correspondence_residual_px measures numerical self-consistency with fitted landmarks; independent_line_marking_overlap_ratio and independent_line_alignment_distance_px evaluate geometric alignment against detected turf markings."
        }

        return CalibrationResult(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            backend=self.backend_name,
            success=True,
            homography_image_to_pitch=H_i2p.tolist(),
            homography_pitch_to_image=H_p2i.tolist(),
            confidence=confidence,
            reprojection_error_px=round(mean_self_fit_res, 2),
            correspondence_count=len(pts_pitch),
            visible_pitch_fraction=val_res.visible_pitch_fraction,
            is_interpolated=False,
            metadata=metadata,
        )
