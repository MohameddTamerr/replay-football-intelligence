"""Visual validation renderers for camera calibration overlays and top-down FoV."""

from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

from replay.calibration.pitch_model import PitchModel
from replay.core.exceptions import ReplayError
from replay.data.frame import VideoFrame
from replay.schemas.calibration import CalibrationResult


def draw_pitch_overlay(
    image: np.ndarray,
    result: CalibrationResult,
    pitch_model: Optional[PitchModel] = None,
    pct: Optional[float] = None,
    line_color: Tuple[int, int, int] = (0, 255, 255),  # BGR Cyan/Yellow
    line_thickness: int = 2,
) -> np.ndarray:
    """Project and draw canonical pitch geometry onto broadcast image frame."""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    model = pitch_model or PitchModel()

    banner_height = max(34, int(round(h * 0.045)))
    cv2.rectangle(canvas, (0, 0), (w, banner_height), (20, 20, 20), -1)

    pct_str = f"[{int(round(pct * 100))}%] " if pct is not None else ""

    if result.success and result.homography_pitch_to_image is not None:
        H = result.to_h_pitch_to_image_matrix()

        def project_pt(pt: Tuple[float, float]) -> Optional[Tuple[int, int]]:
            p = H @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
            if p[2] <= 1e-4:
                return None
            u = p[0] / p[2]
            v = p[1] / p[2]
            # Clip extreme coordinates to avoid overflow in cv2 drawing
            if not (-w * 2.0 <= u <= w * 3.0 and -h * 2.0 <= v <= h * 3.0):
                return None
            return int(round(u)), int(round(v))

        # 1. Draw straight line segments
        for seg in model.get_line_segments():
            p1 = project_pt(seg.p1)
            p2 = project_pt(seg.p2)
            if p1 is not None and p2 is not None:
                cv2.line(canvas, p1, p2, line_color, line_thickness, cv2.LINE_AA)

        # 2. Draw center circle polyline
        circle_pts = model.get_center_circle_points(64)
        c_proj: List[Tuple[int, int]] = []
        for pt in circle_pts:
            p_uv = project_pt((pt[0], pt[1]))
            if p_uv is not None:
                c_proj.append(p_uv)
        if len(c_proj) >= 8:
            pts_arr = np.array(c_proj, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts_arr], isClosed=True, color=line_color, thickness=line_thickness, lineType=cv2.LINE_AA)

        # 3. Draw penalty arcs
        for arc_pts in [model.get_penalty_arc_left_points(32), model.get_penalty_arc_right_points(32)]:
            arc_proj = []
            for pt in arc_pts:
                p_uv = project_pt((pt[0], pt[1]))
                if p_uv is not None:
                    arc_proj.append(p_uv)
            if len(arc_proj) >= 4:
                pts_arr = np.array(arc_proj, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts_arr], isClosed=False, color=line_color, thickness=line_thickness, lineType=cv2.LINE_AA)

        # 4. Draw center spot
        cen = project_pt((0.0, 0.0))
        if cen is not None and 0 <= cen[0] < w and 0 <= cen[1] < h:
            cv2.circle(canvas, cen, 4, (0, 0, 255), -1, cv2.LINE_AA)

        interp_tag = " [INTERPOLATED]" if result.is_interpolated else " [RAW]"
        res_tag = f" | Res: {result.reprojection_error_px}px" if result.reprojection_error_px is not None else ""
        label = (
            f"{pct_str}Frame {result.frame_id:05d} | {result.timestamp_ms}ms ({result.timestamp_ms/1000.0:.2f}s) | "
            f"{result.backend.upper()}{interp_tag} | Conf: {result.confidence:.2f}{res_tag}"
        )
        text_color = (0, 255, 0)
    else:
        label = (
            f"{pct_str}Frame {result.frame_id:05d} | {result.timestamp_ms}ms ({result.timestamp_ms/1000.0:.2f}s) | "
            f"[CALIBRATION FAILED] - {result.failure_reason}"
        )
        text_color = (0, 0, 255)
        # Center warning banner
        cw_h = 50
        cy = h // 2
        cv2.rectangle(canvas, (w // 4, cy - cw_h // 2), (3 * w // 4, cy + cw_h // 2), (0, 0, 160), -1)
        cv2.putText(
            canvas,
            f"CALIBRATION FAILED: {result.failure_reason}",
            (w // 4 + 20, cy + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Top banner text
    font_scale = 0.55 * (w / 1920.0)
    font_scale = max(0.40, min(0.75, font_scale))
    cv2.putText(canvas, label, (12, banner_height - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1, cv2.LINE_AA)

    return canvas


def draw_topdown_view(
    result: CalibrationResult,
    pitch_model: Optional[PitchModel] = None,
    image_width: int = 1920,
    image_height: int = 1080,
    canvas_size: Tuple[int, int] = (640, 480),
    pct: Optional[float] = None,
) -> np.ndarray:
    """Render canonical top-down tactical pitch with estimated camera Field of View."""
    cw, ch = canvas_size
    canvas = np.full((ch, cw, 3), (35, 95, 45), dtype=np.uint8)  # Rich pitch green
    model = pitch_model or PitchModel()

    # Margins and scale
    margin_x = 40
    margin_y = 60
    pitch_w_px = cw - 2 * margin_x
    pitch_h_px = ch - 2 * margin_y

    scale_x = pitch_w_px / model.length
    scale_y = pitch_h_px / model.width
    scale = min(scale_x, scale_y)

    origin_px_x = int(round(cw / 2.0))
    origin_px_y = int(round((ch + margin_y - 20) / 2.0))

    def p2c(x_m: float, y_m: float) -> Tuple[int, int]:
        px = int(round(origin_px_x + x_m * scale))
        py = int(round(origin_px_y - y_m * scale))  # +Y is up
        return px, py

    # Draw pitch turf boundary
    p_tl = p2c(-model.half_length, model.half_width)
    p_br = p2c(model.half_length, -model.half_width)
    cv2.rectangle(canvas, p_tl, p_br, (45, 120, 55), -1)

    # Draw pitch lines
    white = (255, 255, 255)
    for seg in model.get_line_segments():
        p1 = p2c(seg.p1[0], seg.p1[1])
        p2 = p2c(seg.p2[0], seg.p2[1])
        cv2.line(canvas, p1, p2, white, 1, cv2.LINE_AA)

    # Center circle
    c_pts = model.get_center_circle_points(48)
    c_poly = np.array([p2c(pt[0], pt[1]) for pt in c_pts], dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [c_poly], isClosed=True, color=white, thickness=1, lineType=cv2.LINE_AA)

    # Center spot
    cen = p2c(0.0, 0.0)
    cv2.circle(canvas, cen, 3, (0, 0, 255), -1, cv2.LINE_AA)

    # Penalty arcs
    for arc_pts in [model.get_penalty_arc_left_points(24), model.get_penalty_arc_right_points(24)]:
        arc_poly = np.array([p2c(pt[0], pt[1]) for pt in arc_pts], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [arc_poly], isClosed=False, color=white, thickness=1, lineType=cv2.LINE_AA)

    # Draw Camera Frustum / Visible Field of View polygon if calibrated
    if result.success and result.homography_image_to_pitch is not None:
        try:
            # 4 camera viewport corners in pixels: top-left, top-right, bottom-right, bottom-left
            corners_img = np.array([
                [0.0, 0.0],
                [float(image_width), 0.0],
                [float(image_width), float(image_height)],
                [0.0, float(image_height)],
            ], dtype=np.float64)

            pts_pitch = result.project_image_to_pitch(corners_img)

            # Clamp extreme frustum rays for clean visualization
            frustum_poly = []
            for p in pts_pitch:
                cx_clamped = max(-model.half_length * 1.5, min(model.half_length * 1.5, p[0]))
                cy_clamped = max(-model.half_width * 1.5, min(model.half_width * 1.5, p[1]))
                frustum_poly.append(p2c(cx_clamped, cy_clamped))

            frustum_arr = np.array(frustum_poly, dtype=np.int32).reshape((-1, 1, 2))

            # Translucent FoV fill
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [frustum_arr], (0, 240, 255))
            cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)
            cv2.polylines(canvas, [frustum_arr], isClosed=True, color=(0, 200, 255), thickness=2, lineType=cv2.LINE_AA)
        except Exception:
            pass

    # Top banner
    banner_height = 36
    cv2.rectangle(canvas, (0, 0), (cw, banner_height), (20, 20, 20), -1)
    pct_str = f"[{int(round(pct * 100))}%] " if pct is not None else ""

    if result.success:
        cov_pct = int(round((result.visible_pitch_fraction or 0.0) * 100))
        label = f"{pct_str}Top-Down Pitch | Frame {result.frame_id:05d} | Visible: {cov_pct}% | {result.backend}"
        text_color = (0, 255, 0)
    else:
        label = f"{pct_str}Top-Down Pitch | Frame {result.frame_id:05d} | CALIBRATION FAILED"
        text_color = (0, 0, 255)

    cv2.putText(canvas, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, text_color, 1, cv2.LINE_AA)
    return canvas


def create_calibration_contact_sheet(
    frames_and_results: Sequence[Tuple[float, VideoFrame, CalibrationResult]],
    output_path: Path | str,
    pitch_model: Optional[PitchModel] = None,
    target_width_per_tile: int = 400,
) -> Path:
    """Generate multi-panel contact sheet showing projected pitch overlays."""
    tiles: List[np.ndarray] = []
    for pct, vf, res in frames_and_results:
        overlaid = draw_pitch_overlay(vf.image, res, pitch_model=pitch_model, pct=pct)
        # Scale to tile width
        scale = target_width_per_tile / max(1, overlaid.shape[1])
        th = int(round(overlaid.shape[0] * scale))
        resized = cv2.resize(cv2.cvtColor(overlaid, cv2.COLOR_RGB2BGR), (target_width_per_tile, th), interpolation=cv2.INTER_AREA)
        tiles.append(resized)

    if not tiles:
        raise ReplayError("Failed to extract any tiles for calibration contact sheet")

    # Combine with separators
    sep = np.zeros((tiles[0].shape[0], 4, 3), dtype=np.uint8)
    sep[:] = (80, 80, 80)
    h_tiles = []
    for i, t in enumerate(tiles):
        h_tiles.append(t)
        if i < len(tiles) - 1:
            h_tiles.append(sep)
    combined = np.hstack(h_tiles)

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(out), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ReplayError(f"Failed to write calibration contact sheet: {out}")
    return out


def create_topdown_contact_sheet(
    frames_and_results: Sequence[Tuple[float, VideoFrame, CalibrationResult]],
    output_path: Path | str,
    pitch_model: Optional[PitchModel] = None,
    target_width_per_tile: int = 400,
) -> Path:
    """Generate multi-panel contact sheet showing top-down camera Field of View."""
    tiles: List[np.ndarray] = []
    for pct, vf, res in frames_and_results:
        topdown = draw_topdown_view(res, pitch_model=pitch_model, image_width=vf.width, image_height=vf.height, canvas_size=(400, 300), pct=pct)
        tiles.append(topdown)

    if not tiles:
        raise ReplayError("Failed to extract any tiles for topdown contact sheet")

    sep = np.zeros((tiles[0].shape[0], 4, 3), dtype=np.uint8)
    sep[:] = (80, 80, 80)
    h_tiles = []
    for i, t in enumerate(tiles):
        h_tiles.append(t)
        if i < len(tiles) - 1:
            h_tiles.append(sep)
    combined = np.hstack(h_tiles)

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(out), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ReplayError(f"Failed to write topdown contact sheet: {out}")
    return out


def validate_comparison_frame_synchronization(
    source_frame_id: int,
    source_timestamp_ms: int,
    res_a: CalibrationResult,
    res_b: CalibrationResult,
) -> Dict[str, Any]:
    """Strictly assert identical source frame ID and presentation timestamp for both baselines.
    
    Raises:
        ReplayError: If frame IDs or timestamps diverge between source, Baseline A, or Baseline B.
    """
    if res_a.frame_id != res_b.frame_id:
        raise ReplayError(
            f"Comparison frame synchronization mismatch: Baseline A frame_id ({res_a.frame_id}) "
            f"!= Baseline B frame_id ({res_b.frame_id})"
        )
    if res_a.timestamp_ms != res_b.timestamp_ms:
        raise ReplayError(
            f"Comparison frame synchronization mismatch: Baseline A timestamp ({res_a.timestamp_ms}ms) "
            f"!= Baseline B timestamp ({res_b.timestamp_ms}ms)"
        )
    if source_frame_id != res_a.frame_id:
        raise ReplayError(
            f"Comparison frame synchronization mismatch: source_frame_id ({source_frame_id}) "
            f"!= Baseline A frame_id ({res_a.frame_id})"
        )
    if source_timestamp_ms != res_a.timestamp_ms:
        raise ReplayError(
            f"Comparison frame synchronization mismatch: source_timestamp_ms ({source_timestamp_ms}ms) "
            f"!= Baseline A timestamp ({res_a.timestamp_ms}ms)"
        )

    return {
        "source_frame_id": source_frame_id,
        "source_timestamp_ms": source_timestamp_ms,
        "baseline_a_result_frame_id": res_a.frame_id,
        "baseline_b_result_frame_id": res_b.frame_id,
        "synchronized": True,
    }


def render_comparison_panel(
    source_bgr: np.ndarray,
    result: CalibrationResult,
    backend_label: str,
    pitch_model: Optional[PitchModel] = None,
    line_color: Tuple[int, int, int] = (0, 255, 255),
    line_thickness: int = 2,
    target_size: Optional[Tuple[int, int]] = (960, 540),
) -> np.ndarray:
    """Render pitch lines and top label onto an independent copy of source_bgr.
    
    Guarantees:
    - Never mutates the input source_bgr.
    - Displays strict shared label: Frame XXXXX | Timestamp XXXXX ms
    - Displays separate backend-specific data: {backend_label} | distance = ...
    """
    canvas = source_bgr.copy()
    h, w = canvas.shape[:2]
    model = pitch_model or PitchModel()

    if result.success and result.homography_pitch_to_image is not None:
        H = result.to_h_pitch_to_image_matrix()

        def project_pt(pt: Tuple[float, float]) -> Optional[Tuple[int, int]]:
            p = H @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
            if p[2] <= 1e-4:
                return None
            u = p[0] / p[2]
            v = p[1] / p[2]
            if not (-w * 2.0 <= u <= w * 3.0 and -h * 2.0 <= v <= h * 3.0):
                return None
            return int(round(u)), int(round(v))

        # Straight lines
        for seg in model.get_line_segments():
            p1 = project_pt(seg.p1)
            p2 = project_pt(seg.p2)
            if p1 is not None and p2 is not None:
                cv2.line(canvas, p1, p2, line_color, line_thickness, cv2.LINE_AA)

        # Center circle
        circle_pts = model.get_center_circle_points(64)
        c_proj = [p for pt in circle_pts if (p := project_pt((pt[0], pt[1]))) is not None]
        if len(c_proj) >= 8:
            pts_arr = np.array(c_proj, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts_arr], isClosed=True, color=line_color, thickness=line_thickness, lineType=cv2.LINE_AA)

        # Penalty arcs
        for arc_pts in [model.get_penalty_arc_left_points(32), model.get_penalty_arc_right_points(32)]:
            arc_proj = [p for pt in arc_pts if (p := project_pt((pt[0], pt[1]))) is not None]
            if len(arc_proj) >= 4:
                pts_arr = np.array(arc_proj, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts_arr], isClosed=False, color=line_color, thickness=line_thickness, lineType=cv2.LINE_AA)

        # Center spot
        cen = project_pt((0.0, 0.0))
        if cen is not None and 0 <= cen[0] < w and 0 <= cen[1] < h:
            cv2.circle(canvas, cen, 4, (0, 0, 255), -1, cv2.LINE_AA)

    # Top banner layout (height 54px)
    banner_height = 54
    cv2.rectangle(canvas, (0, 0), (w, banner_height), (20, 20, 20), -1)

    # Line 1: EXACT SAME label on both panels (Requirement 2)
    # Frame XXXXX    Timestamp XXXXX ms
    label_shared = f"Frame {result.frame_id:05d}    Timestamp {result.timestamp_ms:05d} ms"
    cv2.putText(canvas, label_shared, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)

    # Line 2: Backend-specific data separately (Requirement 2)
    dist = (
        result.metadata.get("visible_projected_line_median_distance_px")
        or result.metadata.get("independent_line_alignment_distance_px")
    )
    dist_str = f"{dist:.2f} px" if dist is not None else "N/A"
    label_backend = f"{backend_label}    distance = {dist_str}"
    cv2.putText(canvas, label_backend, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.65, line_color, 2, cv2.LINE_AA)

    if target_size is not None and (w != target_size[0] or h != target_size[1]):
        canvas = cv2.resize(canvas, target_size, interpolation=cv2.INTER_AREA)

    return canvas


def create_comparison_frame(
    source_bgr: np.ndarray,
    frame_id: int,
    timestamp_ms: int,
    res_a: CalibrationResult,
    res_b: CalibrationResult,
    pitch_model: Optional[PitchModel] = None,
    panel_size: Tuple[int, int] = (960, 540),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Produce one concatenated comparison frame from ONE decoded source frame.
    
    Required logic:
    source_frame = decode(frame_id)
    overlay_a = render(source_frame.copy(), result_a_for_same_frame_id)
    overlay_b = render(source_frame.copy(), result_b_for_same_frame_id)
    comparison = concatenate(overlay_a, overlay_b)
    """
    # 1. Strict synchronization assertion (Requirement 3)
    sync_meta = validate_comparison_frame_synchronization(frame_id, timestamp_ms, res_a, res_b)

    # 2. Render overlays onto separate copies of the same source frame
    overlay_a = render_comparison_panel(
        source_bgr.copy(),
        res_a,
        backend_label="Baseline A (replay_pitch_line_baseline)",
        pitch_model=pitch_model,
        line_color=(0, 255, 255),
        target_size=panel_size,
    )
    overlay_b = render_comparison_panel(
        source_bgr.copy(),
        res_b,
        backend_label="Baseline B (learned_yolo_pitch_baseline)",
        pitch_model=pitch_model,
        line_color=(50, 255, 50),
        target_size=panel_size,
    )

    # 3. Concatenate side-by-side
    comparison = np.hstack([overlay_a, overlay_b])
    # Crisp 2px vertical divider
    divider_x = panel_size[0]
    comparison[:, divider_x - 1 : divider_x + 1] = (255, 255, 255)

    return comparison, sync_meta


def propagate_or_interpolate_results(
    video_reader: Any,
    results: Sequence[CalibrationResult],
) -> Dict[int, CalibrationResult]:
    """Map calibration results to all continuous frame IDs in video, interpolating homographies.
    
    Guarantees every output frame has res.frame_id == frame_id and res.timestamp_ms == timestamp_ms.
    """
    total_frames = video_reader.frame_count or 750
    fps = video_reader.fps or 25.0

    from replay.data.timestamps import frame_to_timestamp

    sorted_res = sorted([r for r in results if r.success and r.homography_pitch_to_image is not None], key=lambda r: r.frame_id)
    if not sorted_res:
        res_dict = {}
        for i in range(total_frames):
            ts = frame_to_timestamp(i, fps)
            res_dict[i] = CalibrationResult(
                frame_id=i,
                timestamp_ms=ts,
                backend=results[0].backend if results else "unknown",
                success=False,
                failure_reason="no_valid_calibration_results",
            )
        return res_dict

    res_by_id = {r.frame_id: r for r in results}
    output_dict: Dict[int, CalibrationResult] = {}

    for i in range(total_frames):
        ts = frame_to_timestamp(i, fps)
        if i in res_by_id and res_by_id[i].success:
            orig = res_by_id[i]
            output_dict[i] = orig.model_copy(update={"frame_id": i, "timestamp_ms": ts})
        else:
            if i <= sorted_res[0].frame_id:
                base = sorted_res[0]
                output_dict[i] = base.model_copy(update={"frame_id": i, "timestamp_ms": ts, "is_interpolated": True})
            elif i >= sorted_res[-1].frame_id:
                base = sorted_res[-1]
                output_dict[i] = base.model_copy(update={"frame_id": i, "timestamp_ms": ts, "is_interpolated": True})
            else:
                idx = 0
                while idx + 1 < len(sorted_res) and sorted_res[idx + 1].frame_id < i:
                    idx += 1
                r_prev = sorted_res[idx]
                r_next = sorted_res[idx + 1]

                alpha = float(i - r_prev.frame_id) / float(max(1, r_next.frame_id - r_prev.frame_id))
                H_prev = np.array(r_prev.homography_pitch_to_image, dtype=np.float64)
                H_next = np.array(r_next.homography_pitch_to_image, dtype=np.float64)

                H_interp = (1.0 - alpha) * H_prev + alpha * H_next
                H_interp = H_interp / H_interp[2, 2]
                try:
                    H_i2p = np.linalg.inv(H_interp)
                    H_i2p = H_i2p / H_i2p[2, 2]
                    h_i2p_list = H_i2p.tolist()
                except Exception:
                    h_i2p_list = None

                dist_prev = r_prev.metadata.get("visible_projected_line_median_distance_px")
                dist_next = r_next.metadata.get("visible_projected_line_median_distance_px")
                interp_dist = (1.0 - alpha) * dist_prev + alpha * dist_next if (dist_prev is not None and dist_next is not None) else (dist_prev or dist_next)

                output_dict[i] = CalibrationResult(
                    frame_id=i,
                    timestamp_ms=ts,
                    backend=r_prev.backend,
                    success=True,
                    homography_pitch_to_image=H_interp.tolist(),
                    homography_image_to_pitch=h_i2p_list,
                    confidence=round(min(r_prev.confidence, r_next.confidence) * 0.95, 2),
                    reprojection_error_px=r_prev.reprojection_error_px,
                    correspondence_count=r_prev.correspondence_count,
                    is_interpolated=True,
                    metadata={
                        "visible_projected_line_median_distance_px": interp_dist,
                        "interpolated_between": [r_prev.frame_id, r_next.frame_id],
                    },
                )

    return output_dict


def create_backend_comparison_contact_sheet(
    comparison_samples: Sequence[Tuple[float, VideoFrame, CalibrationResult, CalibrationResult]],
    output_path: Path | str,
    pitch_model: Optional[PitchModel] = None,
    tile_width: int = 800,
) -> Path:
    """Generate side-by-side contact sheet comparing Baseline A vs Baseline B across sampled frames.
    
    Each sample row contains:
    - LEFT: Baseline A overlay rendered on source_frame.copy()
    - RIGHT: Baseline B overlay rendered on source_frame.copy()
    Asserts strict identical frame ID and timestamp.
    """
    rows: List[np.ndarray] = []
    model = pitch_model or PitchModel()

    tile_h = int(round(tile_width * (9.0 / 16.0)))
    panel_size = (tile_width, tile_h)

    for pct, vf, res_a, res_b in comparison_samples:
        img_bgr = cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR) if hasattr(vf, "image") else vf

        # Build comparison row using strict single-source frame logic and synchronization assert
        row, _ = create_comparison_frame(
            img_bgr,
            frame_id=vf.frame_id,
            timestamp_ms=vf.timestamp_ms,
            res_a=res_a,
            res_b=res_b,
            pitch_model=model,
            panel_size=panel_size,
        )
        rows.append(row)

    if not rows:
        raise ReplayError("Failed to render comparison contact sheet: no samples provided")

    # Stack rows vertically with row separators
    row_sep = np.zeros((6, rows[0].shape[1], 3), dtype=np.uint8)
    row_sep[:] = (80, 80, 80)

    combined_rows = []
    for i, r in enumerate(rows):
        combined_rows.append(r)
        if i < len(rows) - 1:
            combined_rows.append(row_sep)

    final_image = np.vstack(combined_rows)

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(out), final_image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise ReplayError(f"Failed to write backend comparison contact sheet: {out}")
    return out


def create_backend_comparison_video(
    video_reader: Any,
    results_a: Sequence[CalibrationResult],
    results_b: Sequence[CalibrationResult],
    output_path: Path | str,
    pitch_model: Optional[PitchModel] = None,
    panel_size: Tuple[int, int] = (960, 540),
) -> Tuple[Path, Dict[str, Any]]:
    """Render full-duration side-by-side comparison video covering source video duration.
    
    Guarantees:
    - Exactly ONE decoded VideoFrame per iteration.
    - overlay_a and overlay_b rendered on independent copies of the SAME source frame.
    - Underlying football image on LEFT and RIGHT is 100% visibly identical.
    - Synchronized frame IDs and timestamps validated on every single frame.
    - Returns output path and verification metadata.
    """
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    fps = video_reader.fps
    model = pitch_model or PitchModel()

    # Pre-build continuous result maps ensuring 1:1 frame alignment
    dict_a = propagate_or_interpolate_results(video_reader, results_a)
    dict_b = propagate_or_interpolate_results(video_reader, results_b)

    out_w = panel_size[0] * 2
    out_h = panel_size[1]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (out_w, out_h))

    frame_counter = 0
    verified_sync_count = 0

    for vf in video_reader.iter_frames(step=1):
        frame_counter += 1
        img_bgr = cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR)

        res_a = dict_a.get(vf.frame_id)
        res_b = dict_b.get(vf.frame_id)

        if res_a is None or res_b is None:
            raise ReplayError(f"Missing calibration result for frame {vf.frame_id}")

        comparison_frame, sync_meta = create_comparison_frame(
            img_bgr,
            frame_id=vf.frame_id,
            timestamp_ms=vf.timestamp_ms,
            res_a=res_a,
            res_b=res_b,
            pitch_model=model,
            panel_size=panel_size,
        )
        verified_sync_count += 1
        writer.write(comparison_frame)

    writer.release()

    # Verify output properties
    cap = cv2.VideoCapture(str(out))
    out_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    cap.release()

    out_dur = out_frames / max(1.0, out_fps)
    src_dur = float(video_reader.duration_seconds) if hasattr(video_reader, "duration_seconds") else float(video_reader.frame_count / max(1.0, video_reader.fps))

    verification = {
        "output_path": str(out),
        "frame_count": out_frames,
        "fps": round(out_fps, 2),
        "duration_seconds": round(out_dur, 2),
        "source_duration_seconds": round(src_dur, 2),
        "verified_sync_count": verified_sync_count,
        "is_synchronized": verified_sync_count == frame_counter and frame_counter > 0,
        "duration_matches": abs(out_dur - src_dur) <= 1.0,
    }

    return out, verification
