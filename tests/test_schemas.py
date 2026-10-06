"""Unit tests validating canonical schemas, serialization, and constraints."""

import pytest
from pydantic import ValidationError
from replay.schemas.common import (
    BoundingBox,
    EntityRole,
    PitchPoint,
    TeamSide,
    Velocity2D,
)
from replay.schemas.perception import (
    CameraParameters,
    DetectionItem,
    PerceptionState,
    TrackedEntity,
)
from replay.schemas.gamestate import (
    BallState,
    EventContext,
    GameState,
    PlayerState,
    PossessionInfo,
)
from replay.schemas.tactical import (
    PassingLane,
    TacticalState,
    TeamShape,
)
from replay.schemas.decision import (
    AlternativeDecision,
    DecisionAssessment,
)


class TestCommonPrimitives:
    def test_valid_bounding_box(self):
        bbox = BoundingBox(x1=0.1, y1=0.2, x2=0.4, y2=0.8, confidence=0.95)
        assert bbox.x1 == 0.1
        assert bbox.y2 == 0.8
        assert bbox.confidence == 0.95
        assert round(bbox.width, 2) == 0.3
        assert round(bbox.height, 2) == 0.6
        assert bbox.center == (0.25, 0.5)
        assert bbox.bottom_center == (0.25, 0.8)

    def test_invalid_bbox_inverted_x(self):
        with pytest.raises(ValidationError):
            BoundingBox(x1=0.5, y1=0.1, x2=0.2, y2=0.8)

    def test_invalid_bbox_inverted_y(self):
        with pytest.raises(ValidationError):
            BoundingBox(x1=0.1, y1=0.9, x2=0.4, y2=0.3)

    def test_invalid_bbox_out_of_bounds(self):
        with pytest.raises(ValidationError):
            BoundingBox(x1=-0.1, y1=0.1, x2=0.4, y2=0.8)
        with pytest.raises(ValidationError):
            BoundingBox(x1=0.1, y1=0.1, x2=1.2, y2=0.8)

    def test_invalid_confidence(self):
        with pytest.raises(ValidationError):
            BoundingBox(x1=0.1, y1=0.1, x2=0.4, y2=0.8, confidence=-0.1)
        with pytest.raises(ValidationError):
            BoundingBox(x1=0.1, y1=0.1, x2=0.4, y2=0.8, confidence=1.5)

    def test_velocity_auto_speed(self):
        v = Velocity2D(vx=3.0, vy=4.0)
        assert v.speed == 5.0
        assert v.speed_kmh == 18.0


class TestPerceptionState:
    def test_valid_perception_state(self):
        cam = CameraParameters(
            is_calibrated=True,
            backend="tvcalib",
            homography=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            confidence=0.9,
            reprojection_error=0.35,
        )
        det = DetectionItem(
            detection_id=1,
            class_name="player",
            bbox=BoundingBox(x1=0.1, y1=0.2, x2=0.2, y2=0.5, confidence=0.9),
            confidence=0.9,
            backend="yolov8",
            role=EntityRole.PLAYER,
        )
        trk = TrackedEntity(
            track_id=101,
            class_name="player",
            bbox=BoundingBox(x1=0.1, y1=0.2, x2=0.2, y2=0.5, confidence=0.9),
            confidence=0.9,
            age_frames=15,
            backend="bytetrack",
        )
        state = PerceptionState(
            match_id="match_001",
            clip_id="clip_001",
            frame_id=42,
            timestamp_ms=1680,
            image_width=1920,
            image_height=1080,
            camera=cam,
            detections=[det],
            tracks=[trk],
        )

        assert state.frame_id == 42
        assert len(state.detections) == 1
        assert state.camera.is_calibrated is True

        # Test clean JSON serialization
        json_data = state.model_dump_json()
        restored = PerceptionState.model_validate_json(json_data)
        assert restored.match_id == state.match_id
        assert restored.camera.homography == cam.homography

    def test_uncalibrated_camera_without_homography(self):
        cam = CameraParameters(is_calibrated=False, backend="uncalibrated", homography=None)
        assert cam.is_calibrated is False
        assert cam.homography is None

    def test_invalid_homography_shape_rejected(self):
        with pytest.raises(ValidationError):
            CameraParameters(
                is_calibrated=True,
                homography=[[1.0, 0.0], [0.0, 1.0]],  # Not 3x3
            )


class TestGameState:
    def test_valid_game_state_with_unresolved_identities(self):
        player = PlayerState(
            track_id=10,
            role=EntityRole.PLAYER,
            pitch_x=12.5,
            pitch_y=-5.0,
            confidence=0.92,
            # player_id, team_id, jersey_number intentionally omitted
        )
        assert player.player_id is None
        assert player.team_id is None
        assert player.jersey_number is None

        ball = BallState(
            pitch_x=14.0,
            pitch_y=-4.5,
            pitch_z=0.0,
            is_in_flight=False,
        )

        game_state = GameState(
            match_id="match_001",
            clip_id="clip_001",
            frame_id=100,
            timestamp_ms=4000,
            players=[player],
            ball=ball,
            possession=PossessionInfo(controlling_player_track_id=10, state="open_play"),
        )

        assert game_state.players[0].pitch_x == 12.5
        assert game_state.ball.is_in_flight is False
        assert game_state.possession.controlling_player_track_id == 10

        # Validate round-trip JSON
        dumped = game_state.model_dump()
        restored = GameState(**dumped)
        assert restored.frame_id == 100


class TestTacticalAndDecisionSchemas:
    def test_tactical_state_contract(self):
        lane = PassingLane(
            source_track_id=5,
            target_track_id=9,
            openness=0.85,
            interception_risk=0.15,
            projected_xt_gain=0.045,
        )
        shape = TeamShape(
            centroid_x=-10.0,
            centroid_y=2.0,
            width=45.0,
            length=30.0,
            defensive_line_height=-25.0,
            compactness=650.0,
        )
        tactical = TacticalState(
            match_id="match_001",
            frame_id=200,
            timestamp_ms=8000,
            possession_team=TeamSide.HOME,
            pressure_on_ball_carrier=0.75,
            passing_lanes=[lane],
            home_shape=shape,
        )
        assert len(tactical.passing_lanes) == 1
        assert tactical.passing_lanes[0].openness == 0.85

    def test_decision_assessment_contract(self):
        alt = AlternativeDecision(
            action_type="progressive_pass",
            target_player_track_id=9,
            target_x=25.0,
            target_y=10.0,
            projected_success_probability=0.88,
            projected_xt_gain=0.062,
            rationale="Unmarked winger breaking into final third",
        )
        assess = DecisionAssessment(
            assessment_id="assess_001",
            match_id="match_001",
            timestamp_ms=12500,
            actor_track_id=5,
            observed_action="backward_pass",
            is_mistake=True,
            mistake_score=0.82,
            mistake_severity="major",
            category="missed_open_runner",
            explanation="Failed to spot winger in space, choosing safe backpass under low pressure",
            alternatives=[alt],
        )
        assert assess.is_mistake is True
        assert len(assess.alternatives) == 1
        assert assess.alternatives[0].projected_success_probability == 0.88
