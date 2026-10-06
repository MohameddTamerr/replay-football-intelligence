"""Unit tests for parametric football pitch model."""

import pytest
import numpy as np
from replay.calibration.pitch_model import PitchModel, PitchLineSegment


class TestPitchModel:
    def test_default_ifab_dimensions(self):
        pm = PitchModel()
        assert pm.length == 105.0
        assert pm.width == 68.0
        assert pm.half_length == 52.5
        assert pm.half_width == 34.0
        assert pm.center_circle_radius == 9.15
        assert pm.penalty_box_length == 16.5
        assert pm.penalty_box_width == 40.32
        assert pm.goal_area_length == 5.5
        assert pm.goal_area_width == 18.32
        assert pm.penalty_spot_distance == 11.0

    def test_configurable_dimensions(self):
        pm = PitchModel(pitch_length_m=100.0, pitch_width_m=64.0)
        assert pm.length == 100.0
        assert pm.width == 64.0
        assert pm.half_length == 50.0
        assert pm.half_width == 32.0

        with pytest.raises(ValueError):
            PitchModel(pitch_length_m=-105.0, pitch_width_m=68.0)
        with pytest.raises(ValueError):
            PitchModel(pitch_length_m=105.0, pitch_width_m=0.0)

    def test_canonical_landmarks(self):
        pm = PitchModel(pitch_length_m=105.0, pitch_width_m=68.0)
        landmarks = pm.get_landmarks()

        # Center spot must be exact origin (0, 0)
        assert landmarks["center_spot"] == (0.0, 0.0)

        # Boundary corners
        assert landmarks["corner_top_left"] == (-52.5, 34.0)
        assert landmarks["corner_bottom_left"] == (-52.5, -34.0)
        assert landmarks["corner_top_right"] == (52.5, 34.0)
        assert landmarks["corner_bottom_right"] == (52.5, -34.0)

        # Halfway line extremities
        assert landmarks["halfway_top"] == (0.0, 34.0)
        assert landmarks["halfway_bottom"] == (0.0, -34.0)

        # Penalty spots
        assert landmarks["penalty_spot_left"] == (-52.5 + 11.0, 0.0)
        assert landmarks["penalty_spot_right"] == (52.5 - 11.0, 0.0)

        # Center circle extremities
        assert landmarks["center_circle_top"] == (0.0, 9.15)
        assert landmarks["center_circle_bottom"] == (0.0, -9.15)
        assert landmarks["center_circle_left"] == (-9.15, 0.0)
        assert landmarks["center_circle_right"] == (9.15, 0.0)

    def test_line_segments(self):
        pm = PitchModel()
        segments = pm.get_line_segments()
        assert len(segments) >= 11

        names = {seg.name for seg in segments}
        assert "touchline_top" in names
        assert "touchline_bottom" in names
        assert "goal_line_left" in names
        assert "goal_line_right" in names
        assert "halfway_line" in names
        assert "penalty_box_left_front" in names
        assert "penalty_box_right_front" in names

        # Halfway line length must equal pitch width
        hw_seg = next(s for s in segments if s.name == "halfway_line")
        assert np.isclose(hw_seg.length, 68.0)

    def test_curved_elements(self):
        pm = PitchModel()
        cc_pts = pm.get_center_circle_points(num_points=64)
        assert cc_pts.shape == (64, 2)
        # All points on center circle should be at distance 9.15m from origin
        radii = np.hypot(cc_pts[:, 0], cc_pts[:, 1])
        assert np.allclose(radii, 9.15, atol=1e-5)

        # Penalty arcs
        arc_l = pm.get_penalty_arc_left_points(num_points=32)
        assert arc_l.shape == (32, 2)
        # All left arc points must be outside penalty box: x > -52.5 + 16.5 = -36.0
        assert np.all(arc_l[:, 0] >= -36.001)

        # Corner arcs
        c_tl = pm.get_corner_arc_points("top_left", num_points=16)
        assert c_tl.shape == (16, 2)
        with pytest.raises(ValueError):
            pm.get_corner_arc_points("invalid_corner")

    def test_all_pitch_polylines(self):
        pm = PitchModel()
        polylines = pm.get_all_pitch_polylines()
        assert "halfway_line" in polylines
        assert "center_circle" in polylines
        assert "penalty_arc_left" in polylines
        assert "corner_arc_top_left" in polylines
        for name, pts in polylines.items():
            assert pts.ndim == 2
            assert pts.shape[1] == 2
