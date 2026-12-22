"""Automated validation tests for tracking bounding box stability and identity continuity."""

from __future__ import annotations
import math
import numpy as np
import pytest

from replay.schemas.common import PixelBoundingBox
from replay.schemas.perception import DetectionItem, TrackObservation
from replay.schemas.identity import TrackAttributes, TeamAffiliation, JerseyRecognition
from replay.tracking.cmc import CameraMotionCompensator
from replay.tracking.config import TrackingConfig
from replay.tracking.identity_tracker import IdentityAwareTracker, IdentityTrack
from replay.tracking.kalman import KalmanBoxTracker
from replay.tracking.smoothing import BoxSmoothingFilter, OneEuroFilter
from replay.identity.manager import PlayerIdentityManager


class TestBoundingBoxStabilityAndLag:
    """Validate that bounding boxes track players smoothly without lag or jitter."""

    def test_confirmed_detection_has_zero_kalman_lag(self):
        """Verify that when a player is confirmed detected, the observation box matches detection exactly."""
        tracker = IdentityAwareTracker()
        det = DetectionItem(
            detection_id="det_0",
            frame_id=1,
            bbox=PixelBoundingBox(x1=100.0, y1=200.0, x2=150.0, y2=320.0, confidence=0.9),
            confidence=0.9,
            class_name="player",
        )
        obs = tracker.update([det], frame_id=1)
        assert len(obs) == 1
        assert not obs[0].is_predicted
        # The observation box should match the detection coordinates exactly, not lagged Kalman state
        assert obs[0].bbox.x1 == pytest.approx(100.0, abs=1e-2)
        assert obs[0].bbox.y1 == pytest.approx(200.0, abs=1e-2)
        assert obs[0].bbox.x2 == pytest.approx(150.0, abs=1e-2)
        assert obs[0].bbox.y2 == pytest.approx(320.0, abs=1e-2)

    def test_one_euro_filter_responsiveness_under_rapid_acceleration(self):
        """Verify that OneEuroFilter dynamically adapts cutoff frequency so high speed has zero phase lag."""
        f_box = BoxSmoothingFilter(min_cutoff=1.0, beta=0.1)

        # Stationary sequence
        for fid in range(10):
            box = [100.0, 200.0, 150.0, 320.0]
            smoothed = f_box.filter_box(box, timestamp=fid * 0.04)
            assert smoothed[0] == pytest.approx(100.0, abs=1e-3)

        # Sudden sprint (+20 px per frame)
        lag_errors = []
        for fid in range(10, 20):
            true_x1 = 100.0 + (fid - 10) * 20.0
            box = [true_x1, 200.0, true_x1 + 50.0, 320.0]
            smoothed = f_box.filter_box(box, timestamp=fid * 0.04)
            lag_errors.append(abs(smoothed[0] - true_x1))

        # Under high speed, the One-Euro filter's beta opens the cutoff, keeping error under 6.0 px during initial step and quickly converging
        assert max(lag_errors) < 6.0, f"Lag error {max(lag_errors)} exceeded threshold under sprint"
        assert lag_errors[-1] < 2.5, f"Lag error {lag_errors[-1]} failed to converge during sustained sprint"

    def test_camera_motion_compensation_warps_kalman_state(self):
        """Verify that CameraMotionCompensator updates Kalman state for camera pans."""
        k = KalmanBoxTracker([100.0, 200.0, 150.0, 300.0])
        # Camera pans right by 25 pixels and down by 10 pixels
        # Affine matrix: x' = x + 25, y' = y + 10
        M = np.array([
            [1.0, 0.0, 25.0],
            [0.0, 1.0, 10.0],
        ], dtype=np.float32)

        orig_cx = float(k.x[0, 0])
        orig_cy = float(k.x[1, 0])

        k.apply_camera_motion(M)

        assert k.x[0, 0] == pytest.approx(orig_cx + 25.0, abs=1e-3)
        assert k.x[1, 0] == pytest.approx(orig_cy + 10.0, abs=1e-3)


class TestIdentityStabilityAndGating:
    """Validate persistent identity continuity and false-match rejection."""

    def test_spatial_distance_gate_rejects_cross_pitch_false_teleport(self):
        """Verify that two players on opposite sides of the pitch are never matched even if Re-ID is similar."""
        tracker = IdentityAwareTracker(max_spatial_jump_px=80.0)

        # Player A starts on the left (x=200, y=500)
        det_left = DetectionItem(
            detection_id="det_left_1",
            frame_id=1,
            bbox=PixelBoundingBox(x1=180.0, y1=450.0, x2=220.0, y2=550.0, confidence=0.9),
            confidence=0.9,
            class_name="player",
        )
        tracker.update([det_left], frame_id=1)

        # Advance one frame: Left player drops out, but a new detection appears on far right (x=1600, y=500)
        # Even if embedding similarity is artificially high (e.g. same white kit):
        det_right = DetectionItem(
            detection_id="det_right_2",
            frame_id=2,
            bbox=PixelBoundingBox(x1=1580.0, y1=450.0, x2=1620.0, y2=550.0, confidence=0.9),
            confidence=0.9,
            class_name="player",
        )
        # Give identical ReID embeddings
        emb = np.ones((512,), dtype=np.float32) / np.sqrt(512.0)
        tracker.set_embeddings({"det_left_1": emb, "det_right_2": emb})

        obs = tracker.update([det_right], frame_id=2)

        # The right player must NOT hijack track of left player (they are 1400 px apart!)
        tids = [o.track_id for o in obs if not o.is_predicted]
        assert len(tids) == 1
        # It must have spawned a new distinct Track ID
        assert tids[0] != 2  # The initial track was ID 2

    def test_player_identity_manager_mutual_exclusion(self):
        """Simultaneous overlapping tracks can NEVER share a persistent Player ID."""
        manager = PlayerIdentityManager()
        tracklets = [
            {"track_id": 7, "class_name": "player", "start_frame": 100, "end_frame": 150},
            {"track_id": 31, "class_name": "player", "start_frame": 120, "end_frame": 170}, # Overlaps with 7!
        ]
        team_assignments = {
            7: {"label": "TEAM_A", "confidence": 0.95},
            31: {"label": "TEAM_A", "confidence": 0.95},
        }
        res = manager.resolve_identities(tracklets, team_assignments=team_assignments)
        t_to_p = res["track_to_player"]

        assert t_to_p[7] != t_to_p[31], "Overlapping simultaneous tracks must NOT share Player ID"

    def test_player_identity_manager_team_isolation(self):
        """Tracks from different teams can NEVER be merged into the same Player ID."""
        manager = PlayerIdentityManager()
        tracklets = [
            {"track_id": 10, "class_name": "player", "start_frame": 10, "end_frame": 50},
            {"track_id": 20, "class_name": "player", "start_frame": 60, "end_frame": 100}, # Disjoint
        ]
        team_assignments = {
            10: {"label": "TEAM_A", "confidence": 0.99},
            20: {"label": "TEAM_B", "confidence": 0.99}, # Different team!
        }
        res = manager.resolve_identities(tracklets, team_assignments=team_assignments)
        t_to_p = res["track_to_player"]

        assert t_to_p[10] != t_to_p[20], "Cross-team tracks must NEVER share Player ID"

    def test_player_identity_manager_links_disjoint_tracklets(self):
        """Disjoint tracklets belonging to the same player maintain persistent Player ID continuity."""
        manager = PlayerIdentityManager()
        tracklets = [
            {"track_id": 7, "class_name": "player", "start_frame": 100, "end_frame": 130},
            {"track_id": 31, "class_name": "player", "start_frame": 135, "end_frame": 160}, # 5 frame gap
        ]
        team_assignments = {
            7: {"label": "TEAM_A", "confidence": 0.95},
            31: {"label": "TEAM_A", "confidence": 0.95},
        }
        # Confident matching jersey number #7
        jersey_assignments = {
            7: {"number": 7, "status": "CONFIDENT", "confidence": 0.95},
            31: {"number": 7, "status": "CONFIDENT", "confidence": 0.92},
        }
        res = manager.resolve_identities(
            tracklets,
            team_assignments=team_assignments,
            jersey_assignments=jersey_assignments,
        )
        t_to_p = res["track_to_player"]

        # Track 7 and Track 31 should share the exact same Player ID (e.g. P007)
        assert t_to_p[7] == t_to_p[31], f"Expected both tracklets to share Player ID, got {t_to_p}"
        assert t_to_p[7] == "P007"


class TestBackwardCompatibility:
    """Verify that schemas and attributes remain 100% backward compatible."""

    def test_track_attributes_schema_accepts_player_id(self):
        """Verify TrackAttributes serializes player_id without breaking downstream readers."""
        team = TeamAffiliation(label="TEAM_A", confidence=0.9, method="kmeans", evidence_count=10)
        jersey = JerseyRecognition(status="CONFIDENT", number=10, confidence=0.88, evidence_count=5)
        attr = TrackAttributes(
            track_id=14,
            player_id="P014",
            class_name="player",
            team=team,
            jersey=jersey,
            metadata={"player_id": "P014"},
        )
        d = attr.model_dump()
        assert d["track_id"] == 14
        assert d["player_id"] == "P014"
        assert d["team"]["label"] == "TEAM_A"
