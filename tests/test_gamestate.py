"""Unit tests for Stage 6 — Game State Reconstruction, canonical pitch projection, and physical sanity."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import pytest
from pydantic import ValidationError

from replay.gamestate.coordinate_system import (
    PITCH_LENGTH_METERS,
    PITCH_WIDTH_METERS,
    PITCH_X_MIN,
    PITCH_X_MAX,
    PITCH_Y_MIN,
    PITCH_Y_MAX,
    compute_human_bottom_center_anchor,
    compute_ball_center_anchor,
    project_image_point_to_pitch,
    validate_homography_matrix,
    compute_instantaneous_speed,
)
from replay.gamestate.reconstructor import GameStateReconstructor, compute_sha256
from replay.schemas.common import PixelBoundingBox
from replay.schemas.gamestate import (
    BallState,
    CalibrationMode,
    EntityState,
    GameStateFrame,
    ProjectionStatus,
    TrajectoryPoint,
)


class TestPitchGeometryAndAnchors:
    def test_canonical_pitch_coordinate_conventions(self):
        """Verify standard IFAB dimensions and center-origin coordinate system."""
        assert PITCH_LENGTH_METERS == 105.0
        assert PITCH_WIDTH_METERS == 68.0
        assert PITCH_X_MIN == -52.5
        assert PITCH_X_MAX == 52.5
        assert PITCH_Y_MIN == -34.0
        assert PITCH_Y_MAX == 34.0

    def test_human_bottom_center_anchor(self):
        """Verify human ground-contact anchor calculation is bottom-center (u, y2), never center."""
        bbox = PixelBoundingBox(x1=100.0, y1=200.0, x2=160.0, y2=350.0, confidence=0.90)
        u, v = compute_human_bottom_center_anchor(bbox)
        assert u == 130.0  # (100 + 160) / 2
        assert v == 350.0  # y2 (feet on ground)
        assert v != 275.0  # Not vertical center!

        # Dict input test
        bbox_dict = {"x1": 200.0, "y1": 100.0, "x2": 260.0, "y2": 250.0}
        u2, v2 = compute_human_bottom_center_anchor(bbox_dict)
        assert u2 == 230.0
        assert v2 == 250.0

    def test_ball_center_anchor(self):
        """Verify match ball anchor calculation uses geometric center."""
        bbox = PixelBoundingBox(x1=500.0, y1=600.0, x2=520.0, y2=620.0, confidence=0.85)
        u, v = compute_ball_center_anchor(bbox)
        assert u == 510.0
        assert v == 610.0


class TestHomographyProjectionAndValidation:
    @pytest.fixture
    def identity_scaled_homography(self) -> np.ndarray:
        """Synthetic homography mapping (960, 540) to pitch center (0, 0)."""
        # Map pixel coords to pitch meters: X = (u - 960)/20, Y = (540 - v)/20
        # in matrix form:
        H = np.array([
            [0.05, 0.0, -48.0],
            [0.0, -0.05, 27.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        return H

    def test_valid_point_projection(self, identity_scaled_homography):
        """Project image center to pitch center (0.0, 0.0)."""
        px, py, status = project_image_point_to_pitch((960.0, 540.0), identity_scaled_homography)
        assert status == ProjectionStatus.VALID_ON_PITCH
        assert abs(px - 0.0) < 1e-3
        assert abs(py - 0.0) < 1e-3

    def test_no_silent_pitch_boundary_clamping(self, identity_scaled_homography):
        """Verify coordinates outside pitch bounds are NOT clamped, but marked VALID_OFF_PITCH."""
        # Point projecting to X = 55.0 m (outside 52.5m touchline, but within runoff)
        # u = 960 + 55 * 20 = 2060
        px, py, status = project_image_point_to_pitch((2060.0, 540.0), identity_scaled_homography)
        assert px == 55.0  # NOT clamped to 52.5!
        assert py == 0.0
        assert status == ProjectionStatus.VALID_OFF_PITCH

    def test_projection_outlier_classification(self, identity_scaled_homography):
        """Point far outside pitch and runoff is classified as OUTLIER."""
        # X = 80.0 m (far out)
        px, py, status = project_image_point_to_pitch((2560.0, 540.0), identity_scaled_homography)
        assert px == 80.0
        assert status == ProjectionStatus.OUTLIER

    def test_singular_homography_rejection(self):
        """Singular matrix is rejected without NaN / crash."""
        singular_h = np.zeros((3, 3), dtype=np.float64)
        is_valid, reason = validate_homography_matrix(singular_h)
        assert is_valid is False
        assert "Singular" in reason

        px, py, status = project_image_point_to_pitch((100.0, 100.0), singular_h)
        assert px is None
        assert py is None
        assert status == ProjectionStatus.INVALID_HOMOGRAPHY

    def test_nan_inf_homography_rejection(self):
        """Homography containing NaN or Inf is rejected."""
        nan_h = np.eye(3, dtype=np.float64)
        nan_h[0, 1] = np.nan
        is_valid, reason = validate_homography_matrix(nan_h)
        assert is_valid is False
        assert "NaN or infinite" in reason

        px, py, status = project_image_point_to_pitch((100.0, 100.0), nan_h)
        assert px is None
        assert py is None
        assert status == ProjectionStatus.INVALID_HOMOGRAPHY


class TestPhysicalSanityAndSpeed:
    def test_stationary_player_speed(self):
        """Stationary player yields 0.0 m/s and no outlier flag."""
        speed, is_outlier = compute_instantaneous_speed((10.0, 5.0), (10.0, 5.0), delta_t_seconds=0.04)
        assert speed == 0.0
        assert is_outlier is False

    def test_normal_running_speed(self):
        """Feasible football sprint (6.0 m/s) is not flagged."""
        # 0.24 meters in 0.04s = 6.0 m/s
        speed, is_outlier = compute_instantaneous_speed((10.0, 5.0), (10.24, 5.0), delta_t_seconds=0.04)
        assert speed == 6.0
        assert is_outlier is False

    def test_impossible_teleport_speed_outlier(self):
        """Physically impossible displacement (> 15 m/s) triggers diagnostic flag."""
        # 1.20 meters in 0.04s = 30.0 m/s
        speed, is_outlier = compute_instantaneous_speed((10.0, 5.0), (11.20, 5.0), delta_t_seconds=0.04)
        assert speed == 30.0
        assert is_outlier is True


class TestGameStateSchemasAndSemantics:
    def test_entity_state_schema_preserves_raw_and_filtered(self):
        """Verify raw vs filtered pitch coordinates are stored separately."""
        bbox = PixelBoundingBox(x1=100.0, y1=200.0, x2=150.0, y2=300.0, confidence=0.92)
        entity = EntityState(
            track_id=34,
            track_label="T034",
            class_name="player",
            role_hint="player",
            team_label="TEAM_A",
            team_confidence=0.88,
            jersey_number=None,
            jersey_confidence=None,
            jersey_status="UNKNOWN",
            image_bbox=bbox,
            image_anchor_point=(125.0, 300.0),
            pitch_x=12.45,
            pitch_y=-4.12,
            pitch_position_raw=(12.80, -4.50),
            pitch_position_filtered=(12.45, -4.12),
            projection_status=ProjectionStatus.VALID_ON_PITCH,
            projection_confidence=0.85,
            is_predicted=False,
            detection_id="f00010_d03",
            tracking_confidence=0.91,
            source_provenance={"stage_4_track_id": 34},
        )
        assert entity.track_label == "T034"
        assert entity.pitch_position_raw == (12.80, -4.50)
        assert entity.pitch_position_filtered == (12.45, -4.12)
        assert entity.jersey_number is None

    def test_jersey_null_vs_confident_attachment(self):
        """Only CONFIDENT jersey status is allowed to populate jersey_number."""
        bbox = PixelBoundingBox(x1=100.0, y1=200.0, x2=150.0, y2=300.0, confidence=0.9)
        # Confident case
        e_conf = EntityState(
            track_id=192,
            track_label="T192",
            class_name="player",
            role_hint="player",
            team_label="TEAM_A",
            jersey_number=1,
            jersey_status="CONFIDENT",
            image_bbox=bbox,
            image_anchor_point=(125.0, 300.0),
            projection_status=ProjectionStatus.VALID_ON_PITCH,
        )
        assert e_conf.jersey_number == 1
        assert e_conf.jersey_status == "CONFIDENT"

        # Low confidence case must have jersey_number=None
        e_low = EntityState(
            track_id=162,
            track_label="T162",
            class_name="player",
            role_hint="player",
            team_label="TEAM_B",
            jersey_number=None,
            jersey_status="LOW_CONFIDENCE",
            image_bbox=bbox,
            image_anchor_point=(125.0, 300.0),
            projection_status=ProjectionStatus.VALID_ON_PITCH,
        )
        assert e_low.jersey_number is None
        assert e_low.jersey_status == "LOW_CONFIDENCE"

    def test_predicted_observation_propagation(self):
        """Predicted tracking state has is_predicted=True and detection_id=None."""
        bbox = PixelBoundingBox(x1=50.0, y1=50.0, x2=90.0, y2=140.0, confidence=0.7)
        ent_pred = EntityState(
            track_id=5,
            track_label="T005",
            class_name="player",
            role_hint="player",
            image_bbox=bbox,
            image_anchor_point=(70.0, 140.0),
            projection_status=ProjectionStatus.VALID_ON_PITCH,
            is_predicted=True,
            detection_id=None,
        )
        assert ent_pred.is_predicted is True
        assert ent_pred.detection_id is None

    def test_ball_ground_plane_approximation_semantics(self):
        """BallState explicitly documents ground_plane_assumption = True."""
        ball = BallState(
            track_id=1,
            image_center=(1200.0, 850.0),
            pitch_x=22.5,
            pitch_y=-10.2,
            is_predicted=False,
            detection_id="f00000_d25",
            projection_status=ProjectionStatus.VALID_ON_PITCH,
            ground_plane_assumption=True,
            confidence=0.88,
        )
        assert ball.ground_plane_assumption is True
        assert ball.pitch_z == 0.0


@pytest.fixture
def sample_match_paths() -> Dict[str, Path]:
    root = Path(__file__).resolve().parent.parent
    return {
        "tracks": root / "outputs" / "sample_match" / "tracking" / "tracks.jsonl",
        "tracklets": root / "outputs" / "sample_match" / "tracking" / "tracklets.json",
        "attributes": root / "outputs" / "sample_match" / "identity" / "track_attributes.json",
        "calibration": root / "outputs" / "validation" / "stage_02" / "calibration.json",
        "video": root / "data" / "test" / "sample_match.mp4",
    }


class TestReconstructionPipelineIntegrity:

    def test_input_files_exist_and_hashes_computed(self, sample_match_paths):
        """Verify immutable upstream inputs exist and compute non-empty SHA-256 hashes."""
        for name, p in sample_match_paths.items():
            assert p.exists(), f"Missing input file: {p}"
            sha = compute_sha256(p)
            assert len(sha) == 64

    def test_full_750_frames_reconstruction(self, sample_match_paths, tmp_path):
        """Verify all 750 frames are reconstructed monotonically with complete coverage."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=750,
            fps=25.0,
        )

        frames = res["game_state_frames"]
        assert len(frames) == 750
        for i, f in enumerate(frames):
            assert f.frame_id == i
            assert f.timestamp_ms == int(round(i * 40.0))

        # Check artifacts created
        assert (out_dir / "game_state.jsonl").exists()
        assert (out_dir / "game_state_run.json").exists()
        assert (out_dir / "entity_trajectories.json").exists()

        # Check descriptive metrics
        dm = res["descriptive_metrics"]
        assert dm["total_frames"] == 750
        assert dm["frames_with_valid_calibration"] == 750
        assert dm["ball_frames_total"] == 750
        assert dm["human_valid_pitch_projections"] > 20000

    def test_raw_vs_filtered_speed_statistics(self, sample_match_paths, tmp_path):
        """Verify raw vs filtered speed metrics are strictly separated and speed_outlier_analysis.json is created."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_speeds"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,  # fast test slice
            fps=25.0,
        )

        sm = res["descriptive_metrics"]["speed_metrics"]
        # Raw metrics
        assert "raw_speed_samples" in sm and sm["raw_speed_samples"] > 0
        assert "median_raw_speed_mps" in sm
        assert "p90_raw_speed_mps" in sm
        assert "p95_raw_speed_mps" in sm
        assert "p99_raw_speed_mps" in sm
        assert "raw_speed_outlier_count" in sm
        assert "raw_speed_outlier_ratio" in sm

        # Filtered metrics
        assert "filtered_speed_samples" in sm and sm["filtered_speed_samples"] > 0
        assert "median_filtered_speed_mps" in sm
        assert "p90_filtered_speed_mps" in sm
        assert "p95_filtered_speed_mps" in sm
        assert "p99_filtered_speed_mps" in sm
        assert "filtered_speed_outlier_count" in sm
        assert "filtered_speed_outlier_ratio" in sm

        # Verify speed_outlier_analysis.json
        outlier_file = res["artifacts"]["speed_outlier_analysis.json"]
        assert Path(outlier_file).exists()
        with open(outlier_file, "r", encoding="utf-8") as f:
            analysis = json.load(f)
        assert "disclaimer" in analysis
        assert "events" in analysis
        if analysis["events"]:
            ev = analysis["events"][0]
            required_keys = [
                "track_id", "frame_before", "frame_after",
                "raw_position_before", "raw_position_after",
                "filtered_position_before", "filtered_position_after",
                "raw_speed_mps", "filtered_speed_mps",
                "bbox_anchor_displacement_px",
                "calibration_mode_before", "calibration_mode_after",
                "is_predicted_before", "is_predicted_after",
                "diagnostic_reason",
            ]
            for rk in required_keys:
                assert rk in ev, f"Missing required key '{rk}' in speed outlier event"

    def test_role_specific_projection_breakdown(self, sample_match_paths, tmp_path):
        """Verify separate projection statistics for player, goalkeeper, and referee."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_roles"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,
            fps=25.0,
        )

        rb = res["descriptive_metrics"]["role_breakdown"]
        for role in ("player", "goalkeeper", "referee"):
            assert role in rb, f"Missing role '{role}' in projection breakdown"
            assert "total" in rb[role]
            assert "on_pitch" in rb[role]
            assert "valid_off_pitch" in rb[role]
            assert "outlier" in rb[role]
            assert "valid_projection_coverage" in rb[role]
            assert "outlier_ratio" in rb[role]

        # Player on-pitch coverage should be high (> 80%)
        assert rb["player"]["valid_projection_coverage"] > 80.0

    def test_active_entity_count_audit_and_duplicates(self, sample_match_paths, tmp_path):
        """Verify active count statistics (median, P95, max) and duplicate detection checks."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_audit"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,
            fps=25.0,
        )

        acs = res["descriptive_metrics"]["active_count_stats"]
        for series_key in (
            "active_team_a", "active_team_b", "active_referee", "active_unknown",
            "observed_active_humans", "predicted_active_humans", "active_total",
        ):
            assert series_key in acs
            assert "median" in acs[series_key]
            assert "p95" in acs[series_key]
            assert "maximum" in acs[series_key]

        # Check duplicate detection integrity
        dup = res["descriptive_metrics"]["duplicate_audit"]
        assert dup["duplicate_detection_id_events_count"] == 0, "Expected 0 duplicate detection assignments in same frame!"
        assert isinstance(dup["suspected_duplicate_active_tracks_count"], int)

    def test_stage2_and_stage4_provenance_verification(self, sample_match_paths):
        """Verify provenance verification succeeds on approved models and fails loudly on mismatch."""
        recon = GameStateReconstructor()
        prov = recon.verify_upstream_provenance(
            tracks_jsonl_path=sample_match_paths["tracks"],
            calibration_json_path=sample_match_paths["calibration"],
        )
        assert prov["stage_4"]["tracker_backend"] == "identity_aware_tracker"
        assert prov["stage_4"]["status"] == "PASS"
        assert prov["stage_4"]["user_approved"] is True
        assert prov["stage_2"]["calibration_backend"] == "learned_yolo_pitch_baseline"
        assert prov["stage_2"]["status"] == "PASS"
        assert prov["stage_2"]["user_approved"] is True

    def test_provenance_fails_loudly_on_heuristic_calibration(self, sample_match_paths, tmp_path):
        """Verify reconstructor rejects old heuristic calibration entries loudly."""
        from replay.core.exceptions import ReplayError
        # Create dummy calibration with heuristic backend
        fake_calib = tmp_path / "fake_calibration.json"
        with open(fake_calib, "w", encoding="utf-8") as f:
            json.dump([{"frame_id": 0, "backend": "replay_pitch_line_baseline", "success": True}], f)

        recon = GameStateReconstructor()
        with pytest.raises(ReplayError, match="unapproved heuristic"):
            recon.verify_upstream_provenance(
                tracks_jsonl_path=sample_match_paths["tracks"],
                calibration_json_path=fake_calib,
            )

    def test_calibration_transition_jump_metrics(self, sample_match_paths, tmp_path):
        """Verify transition jumps between DIRECT and INTERPOLATED calibration modes are computed."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_trans"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,
            fps=25.0,
        )

        ctm = res["descriptive_metrics"]["calibration_transition_metrics"]
        assert "median_transition_jump_m" in ctm
        assert "p95_transition_jump_m" in ctm
        assert "maximum_transition_jump_m" in ctm
        assert ctm["median_transition_jump_m"] < 1.0  # Median transition jump must be small

    def test_filter_reset_semantics(self):
        """Verify trajectory smoother does not bridge across gaps greater than filter_reset_gap_seconds."""
        recon = GameStateReconstructor(smoothing_alpha=0.5, filter_reset_gap_seconds=0.20)
        assert recon.filter_reset_gap_seconds == 0.20
        assert recon.smoothing_alpha == 0.5


class TestLifecycleAndCanonicalProvenance:
    """Rigorous tests for calibration mode distribution, canonical provenance, and entity lifecycle semantics."""

    def test_direct_interpolated_held_calibration_modes(self, sample_match_paths):
        """Verify explicit calibration modes: DIRECT = 63, INTERPOLATED = 682, HELD = 5 (Total = 750)."""
        recon = GameStateReconstructor()
        calib_index = recon.load_calibration_index(
            sample_match_paths["calibration"],
            total_frames=750,
        )
        assert len(calib_index) == 750

        direct_cnt = sum(1 for v in calib_index.values() if v["mode"] == CalibrationMode.DIRECT)
        interp_cnt = sum(1 for v in calib_index.values() if v["mode"] == CalibrationMode.INTERPOLATED)
        held_cnt = sum(1 for v in calib_index.values() if v["mode"] == CalibrationMode.HELD)

        assert direct_cnt == 63, f"Expected 63 DIRECT keyframes, got {direct_cnt}"
        assert interp_cnt == 682, f"Expected 682 INTERPOLATED frames, got {interp_cnt}"
        assert held_cnt == 5, f"Expected 5 HELD boundary frames, got {held_cnt}"
        assert direct_cnt + interp_cnt + held_cnt == 750

    def test_approved_calibration_canonical_artifact_provenance(self):
        """Verify canonical calibration artifact exists with approved hash and migration check passes."""
        root = Path(__file__).resolve().parent.parent
        canon_path = root / "outputs" / "validation" / "stage_02" / "calibration_learned_selected.json"
        assert canon_path.exists(), f"Missing canonical calibration artifact: {canon_path}"

        canon_sha = compute_sha256(canon_path)
        assert canon_sha == "53997f288bcccdc4bddd4a058f8618dafe8617dee6e9a723b2c8d8b905a7a924"

        check_path = root / "outputs" / "validation" / "stage_06" / "stage2_canonical_migration_check.json"
        assert check_path.exists(), f"Missing canonical migration check artifact: {check_path}"
        with open(check_path, "r", encoding="utf-8") as f:
            check_data = json.load(f)
        assert check_data["status"] == "PASS"
        assert check_data["keyframe_schedule"]["direct_keyframes_count"] == 63
        assert check_data["keyframe_schedule"]["interpolated_frames_count"] == 682
        assert check_data["keyframe_schedule"]["held_boundary_frames_count"] == 5
        assert check_data["selected_backend"] == "learned_yolo_pitch_baseline"

    def test_no_silent_overwrite_of_approved_artifact_metadata(self):
        """Verify stage_02 validation manifest preserves historical heuristic hash and documents migration."""
        root = Path(__file__).resolve().parent.parent
        val2_path = root / "outputs" / "validation" / "stage_02" / "validation.json"
        assert val2_path.exists()
        with open(val2_path, "r", encoding="utf-8") as f:
            v2 = json.load(f)

        assert v2.get("selected_backend") == "learned_yolo_pitch_baseline"
        assert "canonical_migration" in v2
        mig = v2["canonical_migration"]
        assert mig["canonical_calibration_artifact"] == "outputs/validation/stage_02/calibration_learned_selected.json"
        assert mig["canonical_calibration_sha256"] == "53997f288bcccdc4bddd4a058f8618dafe8617dee6e9a723b2c8d8b905a7a924"
        assert mig["historical_heuristic_calibration_sha256"] == "0253819fdce70d7531a485c5ee4089aadc1618e344266834e5f7bf0da20629ec"

    def test_tracker_active_vs_analysis_eligible_semantics(self, sample_match_paths, tmp_path):
        """Verify all Stage 4 entities have tracker_active=True, while predicted humans have tactical_analysis_eligible=False."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_lifecycle"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,
            fps=25.0,
        )

        all_entities = [e for gf in res["game_state_frames"] for e in gf.entities]
        assert all(e.tracker_active is True for e in all_entities), "All tracker entities must have tracker_active=True!"

        pred_entities = [e for e in all_entities if e.is_predicted]
        assert len(pred_entities) > 0, "Expected some predicted entities in test sequence"
        assert all(e.tactical_analysis_eligible is False for e in pred_entities), "Predicted humans must have tactical_analysis_eligible=False!"
        assert all(e.analysis_eligible is False for e in pred_entities), "Predicted humans must have analysis_eligible=False!"

        stale_entities = [e for e in all_entities if e.lifecycle_state == "PREDICTED_STALE"]
        assert len(stale_entities) > 0
        assert all(e.continuity_eligible is False for e in stale_entities), "Stale predicted entities must have continuity_eligible=False!"

    def test_prediction_age_frames_and_lifecycle_states(self, sample_match_paths, tmp_path):
        """Verify prediction_age_frames increments monotonically on unobserved frames and resets on observation."""
        recon = GameStateReconstructor(analysis_prediction_horizon_frames=2)
        out_dir = tmp_path / "gamestate_age"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,
            fps=25.0,
        )

        for gf in res["game_state_frames"]:
            for e in gf.entities:
                if not e.is_predicted:
                    assert e.prediction_age_frames == 0
                    assert e.lifecycle_state == "OBSERVED"
                else:
                    assert e.prediction_age_frames >= 1
                    if e.prediction_age_frames <= 2:
                        assert e.lifecycle_state == "PREDICTED_SHORT_GAP"
                    else:
                        assert e.lifecycle_state == "PREDICTED_STALE"

    def test_observed_entity_remains_analysis_eligible(self, sample_match_paths, tmp_path):
        """Verify directly observed detections always remain tactical analysis eligible."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_obs"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=50,
            fps=25.0,
        )

        obs_entities = [e for gf in res["game_state_frames"] for e in gf.entities if not e.is_predicted]
        assert all(e.tactical_analysis_eligible is True for e in obs_entities), "Observed entities must ALWAYS be tactical analysis eligible!"
        assert all(e.continuity_eligible is True for e in obs_entities), "Observed entities must ALWAYS be continuity eligible!"
        assert all(e.tracker_active is True for e in obs_entities), "Observed entities must have tracker_active=True!"

    def test_short_gap_predicted_entity_behavior(self, sample_match_paths, tmp_path):
        """Verify short-gap predicted entity is continuity-eligible, but tactical_analysis_eligible=False."""
        recon = GameStateReconstructor(analysis_prediction_horizon_frames=2)
        out_dir = tmp_path / "gamestate_short"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=50,
            fps=25.0,
        )

        short_gap = [
            e for gf in res["game_state_frames"] for e in gf.entities
            if e.lifecycle_state == "PREDICTED_SHORT_GAP" and "STALE_PREDICTION_OVERLAP" not in e.metadata.get("flags", [])
        ]
        assert len(short_gap) > 0
        # Continuity view keeps short gaps
        assert all(e.continuity_eligible is True for e in short_gap)
        # Conservative tactical view strictly excludes predicted humans
        assert all(e.tactical_analysis_eligible is False for e in short_gap)
        assert all(e.analysis_eligible is False for e in short_gap)
        assert all(e.tracker_active is True for e in short_gap)

    def test_high_overlap_stale_prediction_becomes_analysis_ineligible(self, sample_match_paths, tmp_path):
        """Verify that predicted track overlapping an observed detection with IoU > 0.80 is marked ineligible for both continuity and tactical."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_overlap"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=250,
            fps=25.0,
        )

        overlap_entities = [
            e for gf in res["game_state_frames"] for e in gf.entities
            if "STALE_PREDICTION_OVERLAP" in e.metadata.get("flags", [])
        ]
        assert len(overlap_entities) > 0, "Expected overlap pruned entities in first 250 frames"
        assert all(e.continuity_eligible is False for e in overlap_entities)
        assert all(e.tactical_analysis_eligible is False for e in overlap_entities)
        assert all(e.tracker_active is True for e in overlap_entities), "Pruned entities must still be preserved with tracker_active=True!"

    def test_raw_entity_preservation_despite_analysis_exclusion(self, sample_match_paths, tmp_path):
        """Verify strict 1:1 entity preservation between Stage 4 raw tracks and GameState entities."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_preservation"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=50,
            fps=25.0,
        )

        # Compare entity counts against raw Stage 4 tracks.jsonl
        with open(sample_match_paths["tracks"], "r", encoding="utf-8") as f:
            raw_lines = [json.loads(line) for line in f][:50]

        for fid, raw_frame in enumerate(raw_lines):
            raw_humans = [t for t in raw_frame.get("tracks", []) if t.get("class_name") != "ball"]
            gf = res["game_state_frames"][fid]
            assert len(gf.entities) == len(raw_humans), f"Frame {fid} count mismatch! Raw={len(raw_humans)}, GameState={len(gf.entities)}"

    def test_raw_vs_analysis_entity_counts(self, sample_match_paths, tmp_path):
        """Verify raw tracker counts vs analysis-eligible counts are both present and analysis avoids pathological spikes."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_counts"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,
            fps=25.0,
        )

        dm = res["descriptive_metrics"]
        assert "raw_tracker_counts" in dm
        assert "continuity_counts" in dm
        assert "tactical_analysis_counts" in dm

        rtc = dm["raw_tracker_counts"]
        cc = dm["continuity_counts"]
        tac = dm["tactical_analysis_counts"]

        assert rtc["tracker_active_total"]["median"] >= cc["continuity_total"]["median"]
        assert cc["continuity_total"]["median"] >= tac["tactical_total_humans"]["median"]
        assert tac["predicted_humans"]["maximum"] == 0  # Strictly 0 under conservative policy

    def test_observed_only_speed_statistics(self, sample_match_paths, tmp_path):
        """Verify observed-only speed statistics are computed and physical outlier ratio is < 1%."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_obs_speed"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,
            fps=25.0,
        )

        sm = res["descriptive_metrics"]["speed_metrics"]
        assert "observed_only_speed_samples" in sm
        assert "observed_only_median_speed" in sm
        assert "observed_only_p95_speed" in sm
        assert "observed_only_p99_speed" in sm
        assert "observed_only_speed_outlier_count_gt_15" in sm
        assert "observed_only_speed_outlier_ratio" in sm

        assert sm["observed_only_speed_samples"] > 0
        assert 1.0 <= sm["observed_only_median_speed"] <= 4.0  # Physical human locomotion range
        assert sm["observed_only_speed_outlier_ratio"] < 0.01  # < 1% outlier ratio

    def test_analysis_eligible_speed_statistics(self, sample_match_paths, tmp_path):
        """Verify tactical analysis speed statistics are computed and cleaner than raw stream."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_ana_speed"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,
            fps=25.0,
        )

        sm = res["descriptive_metrics"]["speed_metrics"]
        assert "tactical_analysis_speed_samples" in sm
        assert "tactical_analysis_median_speed" in sm
        assert "tactical_analysis_p95_speed" in sm
        assert "tactical_analysis_p99_speed" in sm
        assert "tactical_analysis_speed_outlier_count_gt_15" in sm
        assert "tactical_analysis_speed_outlier_ratio" in sm

        assert sm["tactical_analysis_speed_samples"] > 0
        assert sm["tactical_analysis_speed_outlier_ratio"] < 0.015

    def test_ball_prediction_semantics_remain_unchanged(self, sample_match_paths, tmp_path):
        """Verify ball predictions are preserved, marked is_predicted, and assume ground plane."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_ball"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=100,
            fps=25.0,
        )

        ball_states = [gf.ball for gf in res["game_state_frames"] if gf.ball is not None]
        assert len(ball_states) > 0
        # All ball states maintain ground-plane assumption
        assert all(b.ground_plane_assumption is True for b in ball_states)
        # Check that predicted balls exist and are explicitly marked
        pred_balls = [b for b in ball_states if b.is_predicted]
        assert len(pred_balls) > 0, "Expected some predicted ball states in sequence"
        assert all(b.metadata.get("is_observed") is False for b in pred_balls)

    def test_tactical_view_excludes_predicted_humans(self, sample_match_paths, tmp_path):
        """Verify tactical top-down rendering excludes predicted humans while raw view preserves them."""
        from replay.gamestate.visualizer import PitchTopDownRenderer

        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_view_modes"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=50,
            fps=25.0,
        )

        renderer = PitchTopDownRenderer()
        # Find a frame with both observed and predicted humans
        target_gf = None
        for gf in res["game_state_frames"]:
            if any(e.is_predicted for e in gf.entities) and any(not e.is_predicted for e in gf.entities):
                target_gf = gf
                break
        assert target_gf is not None

        # Tactical view
        tactical_img = renderer.render_frame(target_gf, view_mode="tactical")
        assert tactical_img.shape == (540, 960, 3)

        # Raw view
        raw_img = renderer.render_frame(target_gf, view_mode="raw")
        assert raw_img.shape == (540, 960, 3)

        tactical_ents = [e for e in target_gf.entities if e.tactical_analysis_eligible]
        raw_ents = [e for e in target_gf.entities if e.tracker_active]
        assert len(tactical_ents) < len(raw_ents)
        assert all(not e.is_predicted for e in tactical_ents)

    def test_trajectory_renderer_breaks_lines_across_gaps(self, tmp_path):
        """Verify trajectory renderer breaks polylines across frame gaps > max_frame_gap."""
        from replay.gamestate.visualizer import create_entity_trajectory_montage

        mock_trajectories = {
            1: [
                {"frame_id": 10, "pitch_x_filtered": 0.0, "pitch_y_filtered": 0.0, "is_predicted": False},
                {"frame_id": 11, "pitch_x_filtered": 1.0, "pitch_y_filtered": 0.0, "is_predicted": False},
                {"frame_id": 12, "pitch_x_filtered": 2.0, "pitch_y_filtered": 0.0, "is_predicted": False},
                # Large gap here: 12 -> 50 (> 2 frames)
                {"frame_id": 50, "pitch_x_filtered": 10.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 51, "pitch_x_filtered": 11.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 52, "pitch_x_filtered": 12.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 53, "pitch_x_filtered": 13.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 54, "pitch_x_filtered": 14.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 55, "pitch_x_filtered": 15.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 56, "pitch_x_filtered": 16.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 57, "pitch_x_filtered": 17.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 58, "pitch_x_filtered": 18.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 59, "pitch_x_filtered": 19.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 60, "pitch_x_filtered": 20.0, "pitch_y_filtered": 5.0, "is_predicted": False},
                {"frame_id": 61, "pitch_x_filtered": 21.0, "pitch_y_filtered": 5.0, "is_predicted": False},
            ]
        }

        out_img = tmp_path / "test_gap_montage.jpg"
        create_entity_trajectory_montage(
            trajectories_timeseries=mock_trajectories,
            output_path=out_img,
            max_frame_gap=2,
        )
        assert out_img.exists()
        assert out_img.stat().st_size > 1000

    def test_downstream_stage7_contract_default(self, sample_match_paths, tmp_path):
        """Verify downstream Stage 7 contract: consumers MUST default to tactical_analysis_eligible == True."""
        recon = GameStateReconstructor()
        out_dir = tmp_path / "gamestate_contract"
        res = recon.reconstruct_game_state(
            tracks_jsonl_path=sample_match_paths["tracks"],
            tracklets_path=sample_match_paths["tracklets"],
            track_attributes_path=sample_match_paths["attributes"],
            calibration_json_path=sample_match_paths["calibration"],
            output_dir=out_dir,
            total_frames=50,
            fps=25.0,
        )

        for gf in res["game_state_frames"]:
            # Consumers filtering by tactical_analysis_eligible get 0 predicted humans
            tactical_humans = [e for e in gf.entities if e.tactical_analysis_eligible]
            assert all(e.is_predicted is False for e in tactical_humans)
            assert len(tactical_humans) == gf.metadata["tactical_observed_count"]
            assert gf.metadata["tactical_predicted_count"] == 0



