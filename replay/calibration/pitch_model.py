"""Parametric football pitch geometry model following canonical RE:PLAY coordinates."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class PitchLineSegment:
    """A straight 2D line segment on the pitch plane."""
    name: str
    p1: Tuple[float, float]
    p2: Tuple[float, float]

    @property
    def length(self) -> float:
        return float(np.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]))


class PitchModel:
    """Parametric IFAB football pitch geometry model.
    
    Coordinates follow RE:PLAY canonical convention:
    - Origin (0.0, 0.0) is at the center spot on the grass surface.
    - X axis: pitch length [-length_m/2, +length_m/2] (left goal line to right goal line).
    - Y axis: pitch width [-width_m/2, +width_m/2] (near touchline to far touchline).
    - Units: meters.
    """

    def __init__(
        self,
        pitch_length_m: float = 105.0,
        pitch_width_m: float = 68.0,
    ):
        if pitch_length_m <= 0.0 or pitch_width_m <= 0.0:
            raise ValueError(f"Pitch dimensions must be positive, got length={pitch_length_m}, width={pitch_width_m}")

        self.length = float(pitch_length_m)
        self.width = float(pitch_width_m)

        self.half_length = self.length / 2.0
        self.half_width = self.width / 2.0

        # Standard IFAB dimensions (constant across football regulations)
        self.center_circle_radius = 9.15
        self.penalty_box_length = 16.5
        self.penalty_box_width = 40.32
        self.goal_area_length = 5.5
        self.goal_area_width = 18.32
        self.penalty_spot_distance = 11.0
        self.penalty_arc_radius = 9.15
        self.corner_arc_radius = 1.0
        self.goal_width = 7.32

    # -------------------------------------------------------------------------
    # Landmarks
    # -------------------------------------------------------------------------
    def get_landmarks(self) -> Dict[str, Tuple[float, float]]:
        """Return canonical landmark point coordinates (X, Y) in meters."""
        hl = self.half_length
        hw = self.half_width
        pb_half_w = self.penalty_box_width / 2.0
        ga_half_w = self.goal_area_width / 2.0
        p_dist = self.penalty_spot_distance

        return {
            # Pitch boundary corners
            "corner_top_left": (-hl, hw),
            "corner_bottom_left": (-hl, -hw),
            "corner_top_right": (hl, hw),
            "corner_bottom_right": (hl, -hw),
            # Center points
            "center_spot": (0.0, 0.0),
            "halfway_top": (0.0, hw),
            "halfway_bottom": (0.0, -hw),
            # Center circle extremities
            "center_circle_top": (0.0, self.center_circle_radius),
            "center_circle_bottom": (0.0, -self.center_circle_radius),
            "center_circle_left": (-self.center_circle_radius, 0.0),
            "center_circle_right": (self.center_circle_radius, 0.0),
            # Penalty spots
            "penalty_spot_left": (-hl + p_dist, 0.0),
            "penalty_spot_right": (hl - p_dist, 0.0),
            # Left penalty box corners
            "penalty_box_left_top_goal": (-hl, pb_half_w),
            "penalty_box_left_top_outer": (-hl + self.penalty_box_length, pb_half_w),
            "penalty_box_left_bottom_outer": (-hl + self.penalty_box_length, -pb_half_w),
            "penalty_box_left_bottom_goal": (-hl, -pb_half_w),
            # Right penalty box corners
            "penalty_box_right_top_goal": (hl, pb_half_w),
            "penalty_box_right_top_outer": (hl - self.penalty_box_length, pb_half_w),
            "penalty_box_right_bottom_outer": (hl - self.penalty_box_length, -pb_half_w),
            "penalty_box_right_bottom_goal": (hl, -pb_half_w),
            # Left goal area corners
            "goal_area_left_top_goal": (-hl, ga_half_w),
            "goal_area_left_top_outer": (-hl + self.goal_area_length, ga_half_w),
            "goal_area_left_bottom_outer": (-hl + self.goal_area_length, -ga_half_w),
            "goal_area_left_bottom_goal": (-hl, -ga_half_w),
            # Right goal area corners
            "goal_area_right_top_goal": (hl, ga_half_w),
            "goal_area_right_top_outer": (hl - self.goal_area_length, ga_half_w),
            "goal_area_right_bottom_outer": (hl - self.goal_area_length, -ga_half_w),
            "goal_area_right_bottom_goal": (hl, -ga_half_w),
        }

    # -------------------------------------------------------------------------
    # Straight Line Segments
    # -------------------------------------------------------------------------
    def get_line_segments(self) -> List[PitchLineSegment]:
        """Return list of straight boundary and field line segments."""
        hl = self.half_length
        hw = self.half_width
        pb_half_w = self.penalty_box_width / 2.0
        ga_half_w = self.goal_area_width / 2.0
        pb_len = self.penalty_box_length
        ga_len = self.goal_area_length

        return [
            # Main boundary lines
            PitchLineSegment("touchline_top", (-hl, hw), (hl, hw)),
            PitchLineSegment("touchline_bottom", (-hl, -hw), (hl, -hw)),
            PitchLineSegment("goal_line_left", (-hl, -hw), (-hl, hw)),
            PitchLineSegment("goal_line_right", (hl, -hw), (hl, hw)),
            PitchLineSegment("halfway_line", (0.0, -hw), (0.0, hw)),
            # Left penalty box
            PitchLineSegment("penalty_box_left_top", (-hl, pb_half_w), (-hl + pb_len, pb_half_w)),
            PitchLineSegment("penalty_box_left_front", (-hl + pb_len, -pb_half_w), (-hl + pb_len, pb_half_w)),
            PitchLineSegment("penalty_box_left_bottom", (-hl, -pb_half_w), (-hl + pb_len, -pb_half_w)),
            # Right penalty box
            PitchLineSegment("penalty_box_right_top", (hl - pb_len, pb_half_w), (hl, pb_half_w)),
            PitchLineSegment("penalty_box_right_front", (hl - pb_len, -pb_half_w), (hl - pb_len, pb_half_w)),
            PitchLineSegment("penalty_box_right_bottom", (hl - pb_len, -pb_half_w), (hl, -pb_half_w)),
            # Left goal area (6-yard box)
            PitchLineSegment("goal_area_left_top", (-hl, ga_half_w), (-hl + ga_len, ga_half_w)),
            PitchLineSegment("goal_area_left_front", (-hl + ga_len, -ga_half_w), (-hl + ga_len, ga_half_w)),
            PitchLineSegment("goal_area_left_bottom", (-hl, -ga_half_w), (-hl + ga_len, -ga_half_w)),
            # Right goal area (6-yard box)
            PitchLineSegment("goal_area_right_top", (hl - ga_len, ga_half_w), (hl, ga_half_w)),
            PitchLineSegment("goal_area_right_front", (hl - ga_len, -ga_half_w), (hl - ga_len, ga_half_w)),
            PitchLineSegment("goal_area_right_bottom", (hl - ga_len, -ga_half_w), (hl, -ga_half_w)),
        ]

    # -------------------------------------------------------------------------
    # Curved Elements (Polylines)
    # -------------------------------------------------------------------------
    def get_center_circle_points(self, num_points: int = 64) -> np.ndarray:
        """Return Nx2 array of points forming the center circle."""
        angles = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=True)
        x = self.center_circle_radius * np.cos(angles)
        y = self.center_circle_radius * np.sin(angles)
        return np.column_stack([x, y])

    def get_penalty_arc_left_points(self, num_points: int = 32) -> np.ndarray:
        """Return Nx2 array of points for the left penalty arc (outside penalty box)."""
        # Arc centered at left penalty spot, for x > -hl + pb_len
        spot_x = -self.half_length + self.penalty_spot_distance
        dx = (-self.half_length + self.penalty_box_length) - spot_x
        # theta range where x = spot_x + R * cos(theta) >= -hl + pb_len
        cos_limit = min(1.0, max(-1.0, dx / self.penalty_arc_radius))
        max_angle = np.arccos(cos_limit)
        angles = np.linspace(-max_angle, max_angle, num_points)
        x = spot_x + self.penalty_arc_radius * np.cos(angles)
        y = self.penalty_arc_radius * np.sin(angles)
        return np.column_stack([x, y])

    def get_penalty_arc_right_points(self, num_points: int = 32) -> np.ndarray:
        """Return Nx2 array of points for the right penalty arc (outside penalty box)."""
        spot_x = self.half_length - self.penalty_spot_distance
        dx = spot_x - (self.half_length - self.penalty_box_length)
        cos_limit = min(1.0, max(-1.0, dx / self.penalty_arc_radius))
        max_angle = np.arccos(cos_limit)
        angles = np.linspace(np.pi - max_angle, np.pi + max_angle, num_points)
        x = spot_x + self.penalty_arc_radius * np.cos(angles)
        y = self.penalty_arc_radius * np.sin(angles)
        return np.column_stack([x, y])

    def get_corner_arc_points(self, corner: str, num_points: int = 16) -> np.ndarray:
        """Return points for one of 4 corner arcs: 'top_left', 'bottom_left', 'top_right', 'bottom_right'."""
        r = self.corner_arc_radius
        hl = self.half_length
        hw = self.half_width

        if corner == "top_left":
            angles = np.linspace(1.5 * np.pi, 2.0 * np.pi, num_points)
            return np.column_stack([-hl + r * np.cos(angles), hw + r * np.sin(angles)])
        elif corner == "bottom_left":
            angles = np.linspace(0.0, 0.5 * np.pi, num_points)
            return np.column_stack([-hl + r * np.cos(angles), -hw + r * np.sin(angles)])
        elif corner == "top_right":
            angles = np.linspace(np.pi, 1.5 * np.pi, num_points)
            return np.column_stack([hl + r * np.cos(angles), hw + r * np.sin(angles)])
        elif corner == "bottom_right":
            angles = np.linspace(0.5 * np.pi, np.pi, num_points)
            return np.column_stack([hl + r * np.cos(angles), -hw + r * np.sin(angles)])
        else:
            raise ValueError(f"Unknown corner: {corner}")

    def get_all_pitch_polylines(self) -> Dict[str, np.ndarray]:
        """Return mapping of feature names to Nx2 coordinate arrays for all pitch elements."""
        polylines: Dict[str, np.ndarray] = {}

        # Straight segments as 2-point arrays
        for seg in self.get_line_segments():
            polylines[seg.name] = np.array([seg.p1, seg.p2], dtype=np.float64)

        # Center circle
        polylines["center_circle"] = self.get_center_circle_points()

        # Penalty arcs
        polylines["penalty_arc_left"] = self.get_penalty_arc_left_points()
        polylines["penalty_arc_right"] = self.get_penalty_arc_right_points()

        # Corner arcs
        for c in ["top_left", "bottom_left", "top_right", "bottom_right"]:
            polylines[f"corner_arc_{c}"] = self.get_corner_arc_points(c)

        return polylines
