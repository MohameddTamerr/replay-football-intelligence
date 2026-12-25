"""Geometric utility functions for pitch-plane tactical analysis."""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial import Voronoi
from replay.schemas.tactics import AttackDirection


def point_to_segment_distance(
    *args: Any,
) -> Tuple[float, float]:
    """Compute the perpendicular distance from point to line segment.
    
    Accepts either:
        point_to_segment_distance(px, py, x1, y1, x2, y2)
        point_to_segment_distance(point, seg_start, seg_end)
    
    Returns:
        (distance_m, t_projection):
            distance_m: shortest Euclidean distance from point to segment in meters.
            t_projection: normalized projection scalar along the segment [0.0 = at (x1,y1), 1.0 = at (x2,y2)].
    """
    if len(args) == 3:
        p, s1, s2 = args
        px, py = float(p[0]), float(p[1])
        x1, y1 = float(s1[0]), float(s1[1])
        x2, y2 = float(s2[0]), float(s2[1])
    elif len(args) == 6:
        px, py, x1, y1, x2, y2 = (float(a) for a in args)
    else:
        raise ValueError(f"Expected 3 or 6 arguments, got {len(args)}")
    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-8:
        dist = math.hypot(px - x1, py - y1)
        return dist, 0.0

    # Projection parameter
    t = ((px - x1) * dx + (py - y1) * dy) / seg_len_sq
    t_clamped = max(0.0, min(1.0, t))
    proj_x = x1 + t_clamped * dx
    proj_y = y1 + t_clamped * dy
    dist = math.hypot(px - proj_x, py - proj_y)
    return dist, float(t)


def polygon_area(vertices: np.ndarray) -> float:
    """Compute the 2D polygon area using the Shoelace formula."""
    if len(vertices) < 3:
        return 0.0
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * float(np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def clip_polygon_to_half_plane(
    poly: np.ndarray,
    a: float, b: float, c: float,
) -> np.ndarray:
    """Clip a 2D convex/simple polygon against half-plane a*x + b*y + c >= 0 using Sutherland-Hodgman."""
    if len(poly) == 0:
        return poly

    out_pts = []
    n = len(poly)
    for i in range(n):
        curr_pt = poly[i]
        prev_pt = poly[(i - 1) % n]

        curr_in = (a * curr_pt[0] + b * curr_pt[1] + c) >= -1e-9
        prev_in = (a * prev_pt[0] + b * prev_pt[1] + c) >= -1e-9

        if curr_in:
            if not prev_in:
                # Compute intersection
                d_prev = a * prev_pt[0] + b * prev_pt[1] + c
                d_curr = a * curr_pt[0] + b * curr_pt[1] + c
                if abs(d_curr - d_prev) > 1e-9:
                    t = -d_prev / (d_curr - d_prev)
                    inter = [
                        float(prev_pt[0]) + t * (float(curr_pt[0]) - float(prev_pt[0])),
                        float(prev_pt[1]) + t * (float(curr_pt[1]) - float(prev_pt[1])),
                    ]
                    out_pts.append(inter)
            out_pts.append([float(curr_pt[0]), float(curr_pt[1])])
        elif prev_in:
            # Leaving half-plane
            d_prev = a * prev_pt[0] + b * prev_pt[1] + c
            d_curr = a * curr_pt[0] + b * curr_pt[1] + c
            if abs(d_curr - d_prev) > 1e-9:
                t = -d_prev / (d_curr - d_prev)
                inter = [
                    float(prev_pt[0]) + t * (float(curr_pt[0]) - float(prev_pt[0])),
                    float(prev_pt[1]) + t * (float(curr_pt[1]) - float(prev_pt[1])),
                ]
                out_pts.append(inter)

    return np.array(out_pts, dtype=float) if len(out_pts) >= 3 else np.empty((0, 2), dtype=float)


def clip_polygon_to_box(
    poly: np.ndarray,
    x_min: float = -52.5,
    x_max: float = 52.5,
    y_min: float = -34.0,
    y_max: float = 34.0,
) -> np.ndarray:
    """Clip polygon to rectangular pitch boundary [x_min, x_max] x [y_min, y_max]."""
    if len(poly) < 3:
        return np.empty((0, 2), dtype=float)

    # 4 half-planes:
    # 1: x >= x_min => 1*x + 0*y - x_min >= 0
    p = clip_polygon_to_half_plane(poly, 1.0, 0.0, -x_min)
    # 2: x <= x_max => -1*x + 0*y + x_max >= 0
    p = clip_polygon_to_half_plane(p, -1.0, 0.0, x_max)
    # 3: y >= y_min => 0*x + 1*y - y_min >= 0
    p = clip_polygon_to_half_plane(p, 0.0, 1.0, -y_min)
    # 4: y <= y_max => 0*x - 1*y + y_max >= 0
    p = clip_polygon_to_half_plane(p, 0.0, -1.0, y_max)
    return p


def compute_bounded_voronoi(
    points: np.ndarray,
    x_min: float = -52.5,
    x_max: float = 52.5,
    y_min: float = -34.0,
    y_max: float = 34.0,
) -> Dict[int, np.ndarray]:
    """Compute Voronoi tessellation bounded and clipped to pitch dimensions.
    
    Args:
        points: (N, 2) array of player (x, y) coordinates.
        x_min, x_max, y_min, y_max: pitch boundary limits.
        
    Returns:
        Dict mapping original point index (0 to N-1) to (M, 2) polygon vertex array.
    """
    n_pts = len(points)
    if n_pts == 0:
        return {}
    if n_pts == 1:
        # Single player owns entire pitch
        pitch_box = np.array([
            [x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]
        ])
        return {0: pitch_box}

    # Jitter slightly to avoid Qhull coincident-point issues
    rng = np.random.RandomState(42)
    jittered = points.astype(float, copy=True)
    jittered += rng.normal(0, 1e-5, jittered.shape)

    # Anchor boundary box to force finite cells for all internal points
    pad = max(x_max - x_min, y_max - y_min) * 2.0
    bounding_anchors = np.array([
        [x_min - pad, y_min - pad],
        [x_min - pad, y_max + pad],
        [x_max + pad, y_min - pad],
        [x_max + pad, y_max + pad],
        [x_min - pad, 0.0],
        [x_max + pad, 0.0],
        [0.0, y_min - pad],
        [0.0, y_max + pad],
    ])
    all_points = np.vstack([jittered, bounding_anchors])

    try:
        vor = Voronoi(all_points)
    except Exception:
        return {}

    cells: Dict[int, np.ndarray] = {}
    for idx in range(n_pts):
        region_idx = vor.point_region[idx]
        region = vor.regions[region_idx]
        if -1 in region or len(region) < 3:
            continue
        poly_verts = vor.vertices[region]
        clipped = clip_polygon_to_box(poly_verts, x_min, x_max, y_min, y_max)
        if len(clipped) >= 3:
            cells[idx] = clipped

    return cells


def compute_forward_space(
    cell: np.ndarray,
    player_x: float,
    attack_direction: AttackDirection,
) -> float:
    """Compute the portion of a player's Voronoi space that is in the forward attacking half-plane."""
    if len(cell) < 3:
        return 0.0
    if attack_direction == AttackDirection.POSITIVE_X:
        # Half-plane: x >= player_x => 1*x + 0*y - player_x >= 0
        fwd_poly = clip_polygon_to_half_plane(cell, 1.0, 0.0, -player_x)
        return polygon_area(fwd_poly)
    elif attack_direction == AttackDirection.NEGATIVE_X:
        # Half-plane: x <= player_x => -1*x + 0*y + player_x >= 0
        fwd_poly = clip_polygon_to_half_plane(cell, -1.0, 0.0, player_x)
        return polygon_area(fwd_poly)
    return 0.0


def compute_carry_sectors(
    px: float, py: float,
    opponents: List[Tuple[float, float]],
    num_sectors: int = 8,
    max_range: float = 12.0,
    x_min: float = -52.5, x_max: float = 52.5,
    y_min: float = -34.0, y_max: float = 34.0,
) -> Dict[str, Any]:
    """Estimate available dribble/carry space in angular directional sectors around a player."""
    sector_width = 360.0 / num_sectors
    sectors_free_dist: List[float] = [max_range] * num_sectors

    # Check boundaries in each direction
    for s_idx in range(num_sectors):
        angle_deg = s_idx * sector_width + (sector_width / 2.0)
        rad = math.radians(angle_deg)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)

        # Distance to pitch boundaries along ray
        dist_to_boundary = max_range
        if cos_a > 1e-4:
            dist_to_boundary = min(dist_to_boundary, (x_max - px) / cos_a)
        elif cos_a < -1e-4:
            dist_to_boundary = min(dist_to_boundary, (x_min - px) / cos_a)
        if sin_a > 1e-4:
            dist_to_boundary = min(dist_to_boundary, (y_max - py) / sin_a)
        elif sin_a < -1e-4:
            dist_to_boundary = min(dist_to_boundary, (y_min - py) / sin_a)

        sectors_free_dist[s_idx] = max(0.0, min(max_range, dist_to_boundary))

    # Restrict by opponents in sector
    for ox, oy in opponents:
        dx = ox - px
        dy = oy - py
        dist = math.hypot(dx, dy)
        if dist > max_range or dist < 1e-4:
            continue
        angle = math.degrees(math.atan2(dy, dx)) % 360.0
        s_idx = int(angle // sector_width) % num_sectors
        sectors_free_dist[s_idx] = min(sectors_free_dist[s_idx], dist)

    return {
        "num_sectors": num_sectors,
        "free_distances_m": [round(d, 2) for d in sectors_free_dist],
        "max_free_sector_m": round(max(sectors_free_dist), 2) if sectors_free_dist else 0.0,
        "mean_free_distance_m": round(float(np.mean(sectors_free_dist)), 2) if sectors_free_dist else 0.0,
    }


def classify_pitch_zone(
    x: float, y: float,
    attack_direction: AttackDirection = AttackDirection.UNKNOWN,
) -> str:
    """Classify 2D pitch coordinates into standard tactical third and lateral corridor."""
    # Lateral zone
    if y > 15.0:
        lat = "LEFT" if attack_direction == AttackDirection.POSITIVE_X else "RIGHT"
    elif y < -15.0:
        lat = "RIGHT" if attack_direction == AttackDirection.POSITIVE_X else "LEFT"
    else:
        lat = "CENTER"

    # Longitudinal third
    if attack_direction == AttackDirection.POSITIVE_X:
        if x < -17.5:
            third = "DEFENSIVE_THIRD"
        elif x > 17.5:
            third = "ATTACKING_THIRD"
        else:
            third = "MIDDLE_THIRD"
    elif attack_direction == AttackDirection.NEGATIVE_X:
        if x > 17.5:
            third = "DEFENSIVE_THIRD"
        elif x < -17.5:
            third = "ATTACKING_THIRD"
        else:
            third = "MIDDLE_THIRD"
    else:
        # Absolute geometric third
        if abs(x) < 17.5:
            third = "MIDDLE_THIRD"
        elif x < 0:
            third = "LEFT_HALF_THIRD"
        else:
            third = "RIGHT_HALF_THIRD"

    return f"{third}_{lat}"
