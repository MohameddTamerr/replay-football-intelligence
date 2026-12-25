"""Field-masked line observation and local pitch-lock registration.

Tracking refinement is deliberately local: it corrects a predicted camera
state in image space and is not a global camera re-estimation mechanism.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from replay.calibration.pitch_model import PitchModel


def observe_pitch_lines(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    field = cv2.inRange(hsv, (30, 25, 25), (95, 255, 255))
    field = cv2.morphologyEx(field, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(field)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        field = np.where(labels == largest, 255, 0).astype(np.uint8)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    local = cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 9))
    paint = ((gray > 145) & (hsv[:, :, 1] < 110) & (local > 8) & (field > 0)).astype(np.uint8) * 255
    paint = cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # Long paint geometry rejects isolated player/kit blobs and text fragments.
    segments = cv2.HoughLinesP(paint, 1, np.pi / 180, threshold=28, minLineLength=28, maxLineGap=10)
    structured = np.zeros_like(paint)
    if segments is not None:
        for x1, y1, x2, y2 in segments[:, 0]:
            cv2.line(structured, (x1, y1), (x2, y2), 255, 2)
    paint = structured
    return field, paint, cv2.distanceTransform(255 - paint, cv2.DIST_L2, 3)


def visible_matched_check_error(H: np.ndarray, dist: np.ndarray, field: np.ndarray, samples: np.ndarray, match_radius_px: float = 12.0) -> dict:
    """Withheld image-evidence metric; invisible samples never become error."""
    h, w = dist.shape
    q = _project(H, samples)
    x, y = q[:, 0], q[:, 1]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    support = np.zeros(len(q), dtype=bool)
    ix, iy = np.rint(x[inside]).astype(int), np.rint(y[inside]).astype(int)
    support[inside] = field[iy, ix] > 0
    visible = inside & support
    residual = np.full(len(q), np.nan)
    if np.any(visible):
        residual[visible] = map_coordinates(dist, [y[visible], x[visible]], order=1, mode="nearest")
    matched = visible & (residual <= match_radius_px)
    return {"visible_check_samples": int(visible.sum()), "matched_check_samples": int(matched.sum()), "unmatched_check_samples": int(visible.sum() - matched.sum()), "visibility_coverage": float(visible.mean()), "match_coverage": float(matched.sum() / visible.sum()) if visible.any() else 0.0, "pixel_error": float(np.mean(residual[matched])) if matched.any() else float("nan"), "residuals": residual}


def canonical_samples(model: PitchModel | None = None) -> np.ndarray:
    model = model or PitchModel()
    points: list[np.ndarray] = []
    for segment in model.get_line_segments():
        t = np.linspace(0, 1, 40)
        points.extend(np.c_[segment.p1[0] + t * (segment.p2[0] - segment.p1[0]), segment.p1[1] + t * (segment.p2[1] - segment.p1[1])])
    points.extend(model.get_center_circle_points(96))
    return np.asarray(points, dtype=float)


def _project(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    projected = (homography @ np.c_[points, np.ones(len(points))].T).T
    return projected[:, :2] / projected[:, 2:3]


def _evidence_trust_radius(dist: np.ndarray, field: np.ndarray) -> float:
    """Estimate a local correction radius from current-frame line spacing."""
    values = dist[field > 0]
    spacing = float(np.percentile(values, 10)) if values.size else 0.0
    return float(np.clip(max(12.0, 2.0 * spacing), 12.0, 20.0))


def _local_delta(theta: np.ndarray, center: tuple[float, float], translation_only: bool) -> np.ndarray:
    tx, ty = theta[:2]
    if translation_only:
        return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])
    log_sx, log_sy, angle = theta[2:]
    sx, sy = np.exp(log_sx), np.exp(log_sy)
    c, s = np.cos(angle), np.sin(angle)
    cx, cy = center
    linear = np.array([[c * sx, -s * sy], [s * sx, c * sy]])
    offset = np.array([tx, ty]) + np.array([cx, cy]) - linear @ np.array([cx, cy])
    return np.array([[linear[0, 0], linear[0, 1], offset[0]], [linear[1, 0], linear[1, 1], offset[1]], [0.0, 0.0, 1.0]])


def refine_homography(
    H: np.ndarray,
    dist: np.ndarray,
    field: np.ndarray,
    samples: np.ndarray | None = None,
    *,
    translation_only: bool = False,
):
    """Refine ``H`` only in a local image-space TRACKING trust region.

    SEARCHING/reacquisition must supply a new semantic homography candidate;
    this function never turns a tracking update into a global homography fit.
    """
    H = np.asarray(H, dtype=float)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        return H, False, float("inf"), float("inf")
    H = H / H[2, 2]
    points = canonical_samples() if samples is None else np.asarray(samples, dtype=float)
    trust_anchors = canonical_samples()
    height, width = dist.shape
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    trust_px = _evidence_trust_radius(dist, field)
    base_q = _project(H, points)
    bx, by = base_q[:, 0], base_q[:, 1]
    in_frame = (bx >= 0) & (bx <= width - 1) & (by >= 0) & (by <= height - 1)
    support = np.zeros(len(points), dtype=bool)
    support[in_frame] = field[np.rint(by[in_frame]).astype(int), np.rint(bx[in_frame]).astype(int)] > 0
    # Fit only real, currently visible field evidence; off-frame pitch geometry
    # is coverage information, not an optimization penalty.
    if int(support.sum()) < 12:
        return H, False, float("inf"), float("inf")
    points, base_q = points[support], base_q[support]
    if translation_only:
        x0 = np.zeros(2)
        lower, upper = np.array([-trust_px, -trust_px]), np.array([trust_px, trust_px])
        x_scale = np.array([max(1.0, trust_px / 4.0), max(1.0, trust_px / 4.0)])
    else:
        x0 = np.zeros(5)
        scale_bound = 0.05
        angle_bound = np.deg2rad(3.0)
        lower = np.array([-trust_px, -trust_px, -scale_bound, -scale_bound, -angle_bound])
        upper = -lower
        x_scale = np.array([max(1.0, trust_px / 4.0), max(1.0, trust_px / 4.0), 0.02, 0.02, np.deg2rad(1.0)])

    def candidate(theta: np.ndarray) -> np.ndarray:
        return _local_delta(theta, center, translation_only) @ H

    # Associations are established at the prediction and remain local: every
    # canonical point may only search in the neighborhood induced by the
    # bounded delta, not anywhere in the image.
    association_radius = trust_px + (0.05 + np.sin(np.deg2rad(3.0))) * np.linalg.norm(base_q - np.asarray(center), axis=1)

    def residual(theta: np.ndarray) -> np.ndarray:
        q = _project(candidate(theta), points)
        x, y = q[:, 0], q[:, 1]
        inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        result = np.hypot(np.maximum(0, -x) + np.maximum(0, x - (width - 1)), np.maximum(0, -y) + np.maximum(0, y - (height - 1)))
        if np.any(inside):
            # Continuous bilinear sampling: no rounded/integer lookup exists in
            # the optimizer-time image-evidence residual.
            result[inside] = map_coordinates(dist, [y[inside], x[inside]], order=1, mode="nearest")
        local_excess = np.maximum(0.0, np.linalg.norm(q - base_q, axis=1) - association_radius)
        return result + local_excess

    # Mean evidence error remains sensitive to the transverse line samples;
    # a median can be exactly zero when an offset happens to lie on a long
    # parallel line, despite a real registration error elsewhere.
    before = float(np.mean(residual(x0)))
    solution = least_squares(residual, x0, bounds=(lower, upper), x_scale=x_scale, loss="soft_l1", max_nfev=20)
    optimized = candidate(solution.x)
    after = float(np.mean(residual(solution.x)))
    anchor_shift = float(np.max(np.linalg.norm(_project(optimized, trust_anchors) - _project(H, trust_anchors), axis=1)))
    # The local contract is enforced in actual image coordinates, not merely
    # parameter space: scale/rotation may not turn into a large edge motion.
    allowed_shift = float(trust_px * 1.5)
    det = float(np.linalg.det(optimized))
    try:
        inverse_stable = np.linalg.cond(optimized) < 1e8
    except np.linalg.LinAlgError:
        inverse_stable = False
    accepted = bool(
        np.all(np.isfinite(optimized))
        and abs(det) >= 1e-12
        and inverse_stable
        and anchor_shift <= allowed_shift + 1e-6
        and np.isfinite(after)
        and after <= before
    )
    if not accepted:
        return H, False, before, after
    return optimized / optimized[2, 2], True, before, after
