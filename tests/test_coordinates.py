"""Unit tests for coordinate conventions and pitch dimensions."""

import pytest
from replay.core.config import PitchConfig
from replay.schemas.common import BoundingBox, PitchPoint


class TestCoordinateConventions:
    def test_pitch_config_defaults(self):
        pitch = PitchConfig()
        assert pitch.length_m == 105.0
        assert pitch.width_m == 68.0
        assert pitch.origin == "center"

    def test_pitch_point_validation(self):
        # Center spot
        pt = PitchPoint(x=0.0, y=0.0, z=0.0)
        assert pt.x == 0.0
        assert pt.y == 0.0
        assert pt.z == 0.0

        # Goal line extrema
        pt_goal_left = PitchPoint(x=-52.5, y=0.0)
        pt_goal_right = PitchPoint(x=52.5, y=0.0)
        assert pt_goal_left.x == -52.5
        assert pt_goal_right.x == 52.5

    def test_foot_contact_point(self):
        # Bbox covering x from 0.4 to 0.6, y from 0.2 to 0.8
        bbox = BoundingBox(x1=0.4, y1=0.2, x2=0.6, y2=0.8)
        u_contact, v_contact = bbox.bottom_center
        assert round(u_contact, 2) == 0.5
        assert round(v_contact, 2) == 0.8
