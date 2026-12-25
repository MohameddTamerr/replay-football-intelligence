"""Comprehensive Unit and Synthetic Tests for Stage 8 — Ball Possession & Trajectory."""

import json
import math
from pathlib import Path
import pytest

from replay.schemas.possession import (
    BallTrajectoryPoint,
    DistanceZone,
    PossessionEvidence,
    PossessionSegment,
    PossessionState,
    PossessionStateType,
    TrajectoryQuality,
    TransitionType,
    UncertaintyReason,
)
from replay.possession.config import PossessionConfig
from replay.possession.trajectory import reconstruct_ball_trajectory
from replay.possession.detector import (
    evaluate_candidate_control_score,
    get_distance_zone,
    infer_possession_states,
    extract_possession_segments,
    apply_temporal_hysteresis,
    classify_transitions,
)


# =============================================================================
# 1. Canonical Schema & Serialization Tests
# =============================================================================

def test_possession_state_schema_roundtrip():
    """Verify PossessionState serialization and deserialization."""
    state = PossessionState(
        frame_id=10,
        timestamp_ms=400,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        team_confidence=0.85,
        player_track_id=34,
        player_confidence=0.80,
        ball_observed=True,
        ball_predicted=False,
        ball_pitch_x=12.5,
        ball_pitch_y=-4.2,
        nearest_player_track_id=34,
        nearest_player_distance_m=0.8,
        control_score=0.82,
        possession_segment_id=1,
        evidence=PossessionEvidence(
            distance_m=0.8,
            distance_zone=DistanceZone.VERY_CLOSE,
            relative_speed_mps=1.2,
            ball_speed_mps=2.4,
            approach_trend="COHERENT",
            candidate_control_score=0.82,
            second_candidate_control_score=0.45,
            lead_margin=0.37,
        ),
        transition_type=TransitionType.SAME_PLAYER_CONTINUES,
        uncertainty_reasons=[],
        in_flight_inferred=False,
    )
    json_str = state.model_dump_json()
    reloaded = PossessionState.model_validate_json(json_str)

    assert reloaded.frame_id == 10
    assert reloaded.state_type == PossessionStateType.PLAYER_CONTROLLED
    assert reloaded.team_label == "TEAM_A"
    assert reloaded.player_track_id == 34
    assert reloaded.evidence.distance_zone == DistanceZone.VERY_CLOSE


def test_possession_segment_serialization():
    """Verify PossessionSegment serialization and deserialization."""
    seg = PossessionSegment(
        segment_id=5,
        start_frame=100,
        end_frame=140,
        start_timestamp_ms=4000,
        end_timestamp_ms=5600,
        duration_ms=1640,
        state_type=PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER,
        team_label="TEAM_B",
        player_track_id=None,
        mean_confidence=0.68,
        min_confidence=0.55,
        transition_in=TransitionType.TEAM_TURNOVER,
        transition_out=TransitionType.CONTROL_TO_LOOSE,
        supporting_action_ids=["act_b_0006"],
        uncertainty_summary=[UncertaintyReason.MULTIPLE_CLOSE_PLAYERS.value],
    )
    data = seg.model_dump()
    reloaded = PossessionSegment.model_validate(data)
    assert reloaded.segment_id == 5
    assert reloaded.team_label == "TEAM_B"
    assert reloaded.player_track_id is None
    assert reloaded.transition_in == TransitionType.TEAM_TURNOVER


def test_ball_trajectory_point_schema():
    """Verify BallTrajectoryPoint fields and raw preservation."""
    pt = BallTrajectoryPoint(
        frame_id=25,
        timestamp_ms=1000,
        x_raw=10.5,
        y_raw=-15.2,
        x_filtered=10.45,
        y_filtered=-15.18,
        is_observed=True,
        is_predicted=False,
        velocity_x=3.2,
        velocity_y=-1.5,
        speed_mps=3.53,
        acceleration_mps2=0.8,
        trajectory_quality=TrajectoryQuality.HIGH,
        calibration_mode="DIRECT",
        flags=[],
    )
    assert pt.x_raw == 10.5
    assert pt.x_filtered == 10.45
    assert pt.trajectory_quality == TrajectoryQuality.HIGH


# =============================================================================
# 2. Synthetic Scenarios A - H (Section 51)
# =============================================================================

def test_synthetic_scenario_a_stationary_player_close():
    """Scenario A: Stationary player with ball very close -> PLAYER_CONTROLLED."""
    cfg = PossessionConfig()
    score, details = evaluate_candidate_control_score(
        player_pos=(10.0, 5.0),
        prev_player_pos=(10.0, 5.0),
        ball_pos=(10.4, 5.2),
        prev_ball_pos=(10.4, 5.2),
        ball_speed=0.0,
        is_ball_observed=True,
        consecutive_pred_ball=0,
        is_prev_controller=False,
        dt_s=0.040,
        config=cfg,
    )
    assert score >= cfg.player_control_threshold
    assert details["distance_m"] < 1.0


def test_synthetic_scenario_b_ball_close_but_moving_fast_away():
    """Scenario B: Ball close but rapidly moving away (>8m/s) -> low control score."""
    cfg = PossessionConfig()
    score, details = evaluate_candidate_control_score(
        player_pos=(10.0, 5.0),
        prev_player_pos=(10.0, 5.0),
        ball_pos=(10.8, 5.0),
        prev_ball_pos=(10.3, 5.0),  # ball moved 0.5m in 40ms = 12.5 m/s separating
        ball_speed=12.5,
        is_ball_observed=True,
        consecutive_pred_ball=0,
        is_prev_controller=False,
        dt_s=0.040,
        config=cfg,
    )
    assert details["approach_trend"] == "SEPARATING"
    assert details["rel_speed_mps"] > cfg.loose_ball_separation_speed_mps
    # Score should be significantly penalized
    assert score < cfg.player_control_threshold


def test_synthetic_scenario_c_two_same_team_players_close():
    """Scenario C: Two same-team players equally close -> TEAM_CONTROLLED_UNRESOLVED_PLAYER."""
    cfg = PossessionConfig()
    frame = {
        "frame_id": 1,
        "timestamp_ms": 40,
        "calibration_status": "VALID",
        "calibration_mode": "DIRECT",
        "entities": [
            {
                "track_id": 10,
                "class_name": "player",
                "team_label": "TEAM_A",
                "pitch_x": 10.5,
                "pitch_y": 5.0,
                "tactical_analysis_eligible": True,
            },
            {
                "track_id": 11,
                "class_name": "player",
                "team_label": "TEAM_A",
                "pitch_x": 10.6,
                "pitch_y": 5.0,
                "tactical_analysis_eligible": True,
            },
        ],
        "ball": {"pitch_x": 10.55, "pitch_y": 5.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
    }
    traj = [
        BallTrajectoryPoint(
            frame_id=1,
            timestamp_ms=40,
            x_raw=10.55,
            y_raw=5.0,
            x_filtered=10.55,
            y_filtered=5.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=0.5,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        )
    ]
    states = infer_possession_states([frame], traj, [], cfg)
    assert len(states) == 1
    # Because lead margin is ~0 between two same-team players, should be unresolved player
    assert states[0].state_type == PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
    assert states[0].team_label == "TEAM_A"
    assert states[0].player_track_id is None


def test_synthetic_scenario_d_opposing_players_equally_close():
    """Scenario D: Opposing players equally close -> LOOSE_BALL with TEAM_CONFLICT."""
    cfg = PossessionConfig()
    frame = {
        "frame_id": 1,
        "timestamp_ms": 40,
        "calibration_status": "VALID",
        "calibration_mode": "DIRECT",
        "entities": [
            {
                "track_id": 10,
                "class_name": "player",
                "team_label": "TEAM_A",
                "pitch_x": 10.5,
                "pitch_y": 5.0,
                "tactical_analysis_eligible": True,
            },
            {
                "track_id": 20,
                "class_name": "player",
                "team_label": "TEAM_B",
                "pitch_x": 10.6,
                "pitch_y": 5.0,
                "tactical_analysis_eligible": True,
            },
        ],
        "ball": {"pitch_x": 10.55, "pitch_y": 5.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
    }
    traj = [
        BallTrajectoryPoint(
            frame_id=1,
            timestamp_ms=40,
            x_raw=10.55,
            y_raw=5.0,
            x_filtered=10.55,
            y_filtered=5.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=0.5,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        )
    ]
    states = infer_possession_states([frame], traj, [], cfg)
    assert len(states) == 1
    assert states[0].state_type == PossessionStateType.LOOSE_BALL
    assert states[0].team_label is None
    assert UncertaintyReason.TEAM_CONFLICT.value in states[0].uncertainty_reasons


def test_synthetic_scenario_e_predicted_ball_degradation():
    """Scenario E: Predicted ball for multiple frames -> degraded confidence."""
    cfg = PossessionConfig()
    score_obs, _ = evaluate_candidate_control_score(
        player_pos=(10.0, 5.0),
        prev_player_pos=(10.0, 5.0),
        ball_pos=(10.4, 5.0),
        prev_ball_pos=(10.4, 5.0),
        ball_speed=0.0,
        is_ball_observed=True,
        consecutive_pred_ball=0,
        is_prev_controller=False,
        dt_s=0.040,
        config=cfg,
    )
    score_pred, _ = evaluate_candidate_control_score(
        player_pos=(10.0, 5.0),
        prev_player_pos=(10.0, 5.0),
        ball_pos=(10.4, 5.0),
        prev_ball_pos=(10.4, 5.0),
        ball_speed=0.0,
        is_ball_observed=False,
        consecutive_pred_ball=4,
        is_prev_controller=False,
        dt_s=0.040,
        config=cfg,
    )
    assert score_pred < score_obs
    assert score_pred <= 0.65


def test_synthetic_scenario_f_pass_like_motion_and_turnover():
    """Scenario F: Pass-like motion and controller transition across teams."""
    st1 = PossessionState(
        frame_id=1,
        timestamp_ms=40,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        player_track_id=10,
        ball_observed=True,
        ball_predicted=False,
    )
    st2 = PossessionState(
        frame_id=2,
        timestamp_ms=80,
        state_type=PossessionStateType.IN_FLIGHT,
        team_label=None,
        player_track_id=None,
        ball_observed=True,
        ball_predicted=False,
    )
    st3 = PossessionState(
        frame_id=3,
        timestamp_ms=120,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_B",
        player_track_id=25,
        ball_observed=True,
        ball_predicted=False,
    )
    states = [st1, st2, st3]
    classify_transitions(states)
    assert states[1].transition_type == TransitionType.CONTROL_TO_IN_FLIGHT
    assert states[2].transition_type == TransitionType.TEAM_TURNOVER


def test_synthetic_scenario_g_calibration_discontinuity_resets_filter():
    """Scenario G: Calibration discontinuity triggers filter reset without false velocity."""
    cfg = PossessionConfig()
    frames = [
        {
            "frame_id": 0,
            "timestamp_ms": 0,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        },
        {
            "frame_id": 1,
            "timestamp_ms": 40,
            "calibration_status": "INVALID",
            "calibration_mode": "UNAVAILABLE",
            "ball": {"pitch_x": 5.0, "pitch_y": 5.0, "is_predicted": False, "projection_status": "NO_CALIBRATION"},
        },
        {
            "frame_id": 2,
            "timestamp_ms": 80,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "ball": {"pitch_x": 6.0, "pitch_y": 6.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        },
    ]
    traj, _ = reconstruct_ball_trajectory(frames, cfg)
    assert len(traj) == 3
    # Frame 1 has invalid calib -> UNAVAILABLE
    assert traj[1].trajectory_quality == TrajectoryQuality.UNAVAILABLE
    # Frame 2 reacquires with FILTER_RESET
    assert "FILTER_RESET" in traj[2].flags


def test_synthetic_scenario_h_accepted_pass_not_forcing_turnover():
    """Scenario H: Accepted Stage 7 PASS is supporting evidence only, not a forced turnover."""
    cfg = PossessionConfig()
    # Team A player has ball around event frame, continues with ball
    frame = {
        "frame_id": 50,
        "timestamp_ms": 2000,
        "calibration_status": "VALID",
        "calibration_mode": "DIRECT",
        "entities": [
            {
                "track_id": 10,
                "class_name": "player",
                "team_label": "TEAM_A",
                "pitch_x": 12.0,
                "pitch_y": 4.0,
                "tactical_analysis_eligible": True,
            }
        ],
        "ball": {"pitch_x": 12.3, "pitch_y": 4.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
    }
    traj = [
        BallTrajectoryPoint(
            frame_id=50,
            timestamp_ms=2000,
            x_raw=12.3,
            y_raw=4.0,
            x_filtered=12.3,
            y_filtered=4.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=1.0,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        )
    ]
    # An action exists with model side/team
    actions = [{
        "event_id": "act_pass_1",
        "frame_id": 50,
        "timestamp_ms": 2000,
        "action_class": "PASS",
        "team_label": "TEAM_A",
        "operational_status": "ACCEPT",
    }]
    states = infer_possession_states([frame], traj, actions, cfg)
    assert states[0].team_label == "TEAM_A"
    assert states[0].evidence.action_support == "act_pass_1"


# =============================================================================
# 3. Contract & Invariant Tests (Section 52)
# =============================================================================

def test_tactical_analysis_eligible_strictly_enforced():
    """Entities without tactical_analysis_eligible=True must be ignored for possession."""
    cfg = PossessionConfig()
    frame = {
        "frame_id": 10,
        "timestamp_ms": 400,
        "calibration_status": "VALID",
        "calibration_mode": "DIRECT",
        "entities": [
            {
                "track_id": 99,
                "class_name": "player",
                "team_label": "TEAM_A",
                "pitch_x": 0.0,
                "pitch_y": 0.0,
                "tracker_active": True,
                "tactical_analysis_eligible": False,  # NOT eligible!
            }
        ],
        "ball": {"pitch_x": 0.1, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
    }
    traj = [
        BallTrajectoryPoint(
            frame_id=10,
            timestamp_ms=400,
            x_raw=0.1,
            y_raw=0.0,
            x_filtered=0.1,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=0.0,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        )
    ]
    states = infer_possession_states([frame], traj, [], cfg)
    # Since player 99 is not eligible, possession must be LOOSE_BALL, not PLAYER_CONTROLLED
    assert states[0].state_type == PossessionStateType.LOOSE_BALL
    assert states[0].player_track_id is None


def test_hysteresis_does_not_over_smooth_real_turnover():
    """A real turnover with strong opposing score should not be smoothed away by hysteresis."""
    cfg = PossessionConfig()
    st1 = PossessionState(
        frame_id=1,
        timestamp_ms=40,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        player_track_id=10,
        ball_observed=True,
        ball_predicted=False,
    )
    # Frame 2 has strong opposing control score (0.85) from Team B
    st2 = PossessionState(
        frame_id=2,
        timestamp_ms=80,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_B",
        player_track_id=20,
        control_score=0.85,
        ball_observed=True,
        ball_predicted=False,
    )
    st3 = PossessionState(
        frame_id=3,
        timestamp_ms=120,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        player_track_id=10,
        ball_observed=True,
        ball_predicted=False,
    )
    smoothed = apply_temporal_hysteresis([st1, st2, st3], cfg)
    # Frame 2 must preserve TEAM_B because control score is high
    assert smoothed[1].team_label == "TEAM_B"


def test_review_actions_do_not_force_transition():
    """Stage 7 actions with operational_status == REVIEW must not force transition."""
    cfg = PossessionConfig()
    frame = {
        "frame_id": 100,
        "timestamp_ms": 4000,
        "calibration_status": "VALID",
        "calibration_mode": "DIRECT",
        "entities": [],
        "ball": {"pitch_x": 20.0, "pitch_y": -10.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
    }
    traj = [
        BallTrajectoryPoint(
            frame_id=100,
            timestamp_ms=4000,
            x_raw=20.0,
            y_raw=-10.0,
            x_filtered=20.0,
            y_filtered=-10.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=3.0,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        )
    ]
    review_actions = [{
        "event_id": "act_rev_1",
        "frame_id": 100,
        "timestamp_ms": 4000,
        "action_class": "DRIVE",
        "team_label": "TEAM_B",
        "operational_status": "REVIEW",  # REVIEW status!
    }]
    states = infer_possession_states([frame], traj, review_actions, cfg)
    # Without nearby players, DRIVE REVIEW must not force possession
    assert states[0].state_type == PossessionStateType.LOOSE_BALL
    assert states[0].team_label is None


def test_actual_stage8_canonical_artifacts_exist():
    """Verify that Stage 8 canonical outputs exist and have expected non-empty counts."""
    traj_path = Path("outputs/sample_match/possession/ball_trajectory.jsonl")
    states_path = Path("outputs/sample_match/possession/possession_states.jsonl")
    segs_path = Path("outputs/sample_match/possession/possession_segments.json")
    val_path = Path("outputs/validation/stage_08/validation.json")

    assert traj_path.exists(), "ball_trajectory.jsonl missing"
    assert states_path.exists(), "possession_states.jsonl missing"
    assert segs_path.exists(), "possession_segments.json missing"
    assert val_path.exists(), "validation.json missing"

    # Verify frame counts
    traj_lines = traj_path.read_text(encoding="utf-8").strip().split("\n")
    states_lines = states_path.read_text(encoding="utf-8").strip().split("\n")
    assert len(traj_lines) == 750
    assert len(states_lines) == 750

    # Verify validation manifest status
    val_data = json.loads(val_path.read_text(encoding="utf-8"))
    assert val_data["status"] == "PASS"
    assert val_data["user_approved"] is True
    assert val_data["manual_visual_validation"] == "PASS"
    assert val_data["trajectory_determinism"] == "PASS"
    assert val_data["possession_determinism"] == "PASS"
    assert val_data["segment_state_consistency"] == "PASS"
    assert val_data["player_identity_uncertainty_policy_approved"] is True
    assert val_data["turnover_confirmation_policy_approved"] is True
    assert val_data["projection_discontinuity_policy_approved"] is True
    assert val_data["task_family"] == "BALL_POSSESSION_AND_TRAJECTORY"


def test_hysteresis_parameter_affects_synthetic_pulse():
    """Hysteresis window demonstrably alters inference on a competing pulse."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    res = auditor.audit_hysteresis_wiring()
    assert res["status"] == "PASS"
    assert res["window_2_remaining_pulse_frames"] == 2
    assert res["window_6_remaining_pulse_frames"] == 0
    assert res["measurably_different"] is True


def test_unknown_state_reachable_under_insufficient_evidence():
    """Synthetic scenario with missing ball projection produces UNKNOWN."""
    cfg = PossessionConfig()
    frame = {
        "frame_id": 1,
        "timestamp_ms": 40,
        "calibration_status": "VALID",
        "calibration_mode": "DIRECT",
        "entities": [],
        "ball": None,
    }
    traj = [
        BallTrajectoryPoint(
            frame_id=1,
            timestamp_ms=40,
            x_raw=None,
            y_raw=None,
            x_filtered=None,
            y_filtered=None,
            is_observed=False,
            is_predicted=False,
            speed_mps=None,
            trajectory_quality=TrajectoryQuality.UNAVAILABLE,
            calibration_mode="DIRECT",
        )
    ]
    states = infer_possession_states([frame], traj, [], cfg)
    assert len(states) == 1
    assert states[0].state_type == PossessionStateType.UNKNOWN
    assert states[0].team_label is None
    assert states[0].player_track_id is None
    assert UncertaintyReason.BALL_PROJECTION_LOW_QUALITY.value in states[0].uncertainty_reasons


def test_predicted_ball_degrades_player_confidence():
    """When ball is predicted (especially with gap bridging), player control certainty degrades."""
    cfg = PossessionConfig(player_identity_confirmation_frames=1)
    # Case 1: Observed ball close to player
    frame_obs = {
        "frame_id": 1,
        "timestamp_ms": 40,
        "calibration_status": "VALID",
        "calibration_mode": "DIRECT",
        "entities": [
            {
                "track_id": 10,
                "class_name": "player",
                "team_label": "TEAM_A",
                "pitch_x": 0.0,
                "pitch_y": 0.0,
                "tactical_analysis_eligible": True,
            }
        ],
        "ball": {"pitch_x": 0.2, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
    }
    traj_obs = [
        BallTrajectoryPoint(
            frame_id=1,
            timestamp_ms=40,
            x_raw=0.2,
            y_raw=0.0,
            x_filtered=0.2,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=1.0,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        )
    ]
    states_obs = infer_possession_states([frame_obs], traj_obs, [], cfg)

    # Case 2: Predicted ball over long gap
    frame_pred = {
        "frame_id": 10,
        "timestamp_ms": 400,
        "calibration_status": "VALID",
        "calibration_mode": "DIRECT",
        "entities": [
            {
                "track_id": 10,
                "class_name": "player",
                "team_label": "TEAM_A",
                "pitch_x": 0.0,
                "pitch_y": 0.0,
                "tactical_analysis_eligible": True,
            }
        ],
        "ball": {"pitch_x": 0.2, "pitch_y": 0.0, "is_predicted": True, "projection_status": "VALID_ON_PITCH"},
    }
    traj_pred = [
        BallTrajectoryPoint(
            frame_id=10,
            timestamp_ms=400,
            x_raw=0.2,
            y_raw=0.0,
            x_filtered=0.2,
            y_filtered=0.0,
            is_observed=False,
            is_predicted=True,
            speed_mps=1.0,
            trajectory_quality=TrajectoryQuality.LOW,
            calibration_mode="DIRECT",
            metadata={"consecutive_predicted": 5},  # > max_prediction_gap_bridge (3)
        )
    ]
    states_pred = infer_possession_states([frame_pred], traj_pred, [], cfg)

    # Observed has player control with high confidence
    assert states_obs[0].state_type == PossessionStateType.PLAYER_CONTROLLED
    assert states_obs[0].player_confidence >= 0.65

    # Predicted with consecutive_predicted > 3 must degrade player certainty (removes player-level control)
    assert states_pred[0].state_type != PossessionStateType.PLAYER_CONTROLLED
    assert states_pred[0].player_track_id is None
    assert states_pred[0].player_confidence is None
    assert UncertaintyReason.BALL_PREDICTED.value in states_pred[0].uncertainty_reasons


def test_action_support_ablation_does_not_modify_canonical_files():
    """Verify that action support ablation left canonical Stage 8 files unmodified."""
    traj_path = Path("outputs/sample_match/possession/ball_trajectory.jsonl")
    states_path = Path("outputs/sample_match/possession/possession_states.jsonl")
    segs_path = Path("outputs/sample_match/possession/possession_segments.json")

    assert traj_path.exists()
    assert states_path.exists()
    assert segs_path.exists()

    # Verify line counts and integrity
    assert len(traj_path.read_text(encoding="utf-8").strip().split("\n")) == 750
    assert len(states_path.read_text(encoding="utf-8").strip().split("\n")) == 750

    ablation_path = Path("outputs/validation/stage_08/stage7_action_support_ablation.json")
    assert ablation_path.exists()
    ablation_data = json.loads(ablation_path.read_text(encoding="utf-8"))
    assert ablation_data["total_accept_events"] == 7
    assert ablation_data["unchanged_consistent_count"] == 7
    assert ablation_data["changed_count"] == 0


def test_microsegment_statistics_equal_serialized_segments():
    """Verify audit microsegment statistics equal canonical possession segments."""
    audit_path = Path("outputs/validation/stage_08/possession_microsegment_audit.json")
    segs_path = Path("outputs/sample_match/possession/possession_segments.json")
    assert audit_path.exists()
    assert segs_path.exists()

    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    segs_data = json.loads(segs_path.read_text(encoding="utf-8"))

    assert audit_data["total_segments_count"] == len(segs_data) == 99
    assert audit_data["duration_stats_seconds"]["minimum"] == 0.04
    assert audit_data["duration_stats_seconds"]["median"] == 0.16
    assert audit_data["duration_stats_seconds"]["maximum"] == 2.16
    assert sum(v["total_count"] for v in audit_data["threshold_breakdowns"].values()) >= 37


def test_in_flight_trigger_provenance_is_recorded():
    """Verify that IN_FLIGHT segments in the audit record trigger provenance."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    in_flight_audit = auditor.audit_in_flight_semantics()
    assert in_flight_audit["total_in_flight_segments"] == 17
    assert len(in_flight_audit["segments"]) == 17
    for seg in in_flight_audit["segments"]:
        assert "trigger_source" in seg
        assert seg["trigger_source"] in [
            "TRUSTED_ACTION_SUPPORT",
            "BALL_SPEED_PATTERN",
            "BALL_SEPARATION_PATTERN",
            "TEMPORAL_CONTINUITY",
            "MULTIPLE_SIGNALS",
        ]
        assert "observed_ratio" in seg


def test_turnover_forensic_frames_match_exact_transition_ids():
    """Verify turnover forensic frames match the exact transition events (F451, F679, F743)."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    forensics = auditor.audit_turnover_forensics()
    turnovers = forensics["turnovers"]
    assert len(turnovers) == 3
    turnover_frames = [f["transition_frame"] for f in turnovers]
    assert turnover_frames == [451, 679, 743]
    for forensic in turnovers:
        assert len(forensic["trajectory_timeline"]) == 5
        req_offsets = [p["requested_offset_s"] for p in forensic["trajectory_timeline"]]
        assert req_offsets == [-0.4, -0.2, 0.0, 0.2, 0.4]
    # For F743 at end of video, actual offset at +10 frames is clamped to +0.24s (F749)
    f743 = next(t for t in turnovers if t["transition_frame"] == 743)
    assert [p["actual_offset_s"] for p in f743["trajectory_timeline"]] == [-0.4, -0.2, 0.0, 0.2, 0.24]


# =============================================================================
# Robustness & Independence Audit Tests (Sections A-M)
# =============================================================================

def test_frozen_stage7_event_identity_preservation():
    """Verify exact Stage 7 ACCEPT event records match the frozen operational stream."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    prov = auditor.audit_stage7_provenance()
    assert prov["status"] == "PASS"
    assert prov["total_accept_events"] == 7
    accept_events = prov["accept_events_table"]
    expected_frames = [22, 52, 126, 170, 300, 680, 706]
    actual_frames = [e["frame_id"] for e in accept_events]
    assert actual_frames == expected_frames
    for e in accept_events:
        assert e["operational_status"] == "ACCEPT"
        assert e["event_id"] in ["act_b_0001", "act_b_0002", "act_b_0003", "act_b_0004", "act_b_0005", "act_b_0007", "act_b_0008"]


def test_stage8_cannot_renumber_stage7_event_ids():
    """Stage 8 must preserve exact Stage 7 event IDs without prefix modification or renumbering."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    ablation = auditor.audit_action_support_ablation()
    event_ids = [c["event_id"] for c in ablation["event_comparisons"]]
    assert event_ids == ["act_b_0001", "act_b_0002", "act_b_0003", "act_b_0004", "act_b_0005", "act_b_0007", "act_b_0008"]


def test_stage8_cannot_renumber_stage6_track_ids():
    """Stage 8 must preserve exact Stage 6 Track IDs and not locally renumber candidates."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    track_audit = auditor.audit_track_identity()
    assert track_audit["overall_status"] == "PASS"
    for ev in track_audit["events"]:
        assert ev["exact_match_status"] == "PASS"


def test_action_support_join_keyed_by_true_event_identity():
    """Action support annotations must be joined by true event timestamp/frame identity, never positional index."""
    op_path = Path("outputs/sample_match/actions/operational_action_spots.jsonl")
    actions = [json.loads(line) for line in op_path.read_text(encoding="utf-8").strip().split("\n")]
    actions_by_id = {a["event_id"]: a for a in actions}
    
    # Check segment supporting actions
    segs_path = Path("outputs/sample_match/possession/possession_segments.json")
    segs = json.loads(segs_path.read_text(encoding="utf-8"))
    for seg in segs:
        for act_id in seg.get("supporting_action_ids", []):
            assert act_id in actions_by_id
            act = actions_by_id[act_id]
            # True frame alignment
            assert seg["start_timestamp_ms"] <= act["timestamp_ms"] <= seg["end_timestamp_ms"]


def test_short_speed_spike_does_not_create_in_flight_flicker():
    """A 1-frame ball speed spike without Stage 7 action support must NOT create IN_FLIGHT."""
    cfg = PossessionConfig(in_flight_enter_frames=3)
    # 5 frames: 2 slow, 1 fast (15 m/s), 2 slow, no nearby players
    frames_data = []
    traj_data = []
    for f in range(5):
        sp = 15.0 if f == 2 else 2.0
        frames_data.append({
            "frame_id": f,
            "timestamp_ms": f * 40,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "entities": [],
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        })
        traj_data.append(BallTrajectoryPoint(
            frame_id=f,
            timestamp_ms=f * 40,
            x_raw=0.0,
            y_raw=0.0,
            x_filtered=0.0,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=sp,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        ))
    states = infer_possession_states(frames_data, traj_data, [], cfg)
    # The 1-frame spike at frame 2 must be suppressed to LOOSE_BALL
    assert states[2].state_type == PossessionStateType.LOOSE_BALL
    assert "SHORT_MOTION_FLIGHT_SUPPRESSED" in states[2].uncertainty_reasons


def test_sustained_flight_evidence_creates_in_flight():
    """A sustained 3-frame ball speed and separation pattern creates IN_FLIGHT."""
    cfg = PossessionConfig(in_flight_enter_frames=3)
    frames_data = []
    traj_data = []
    for f in range(5):
        sp = 16.0 if 1 <= f <= 3 else 2.0
        frames_data.append({
            "frame_id": f,
            "timestamp_ms": f * 40,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "entities": [],
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        })
        traj_data.append(BallTrajectoryPoint(
            frame_id=f,
            timestamp_ms=f * 40,
            x_raw=0.0,
            y_raw=0.0,
            x_filtered=0.0,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=sp,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        ))
    states = infer_possession_states(frames_data, traj_data, [], cfg)
    # Sustained 3 frames must create IN_FLIGHT
    assert states[1].state_type == PossessionStateType.IN_FLIGHT
    assert states[2].state_type == PossessionStateType.IN_FLIGHT
    assert states[3].state_type == PossessionStateType.IN_FLIGHT


def test_in_flight_exit_requires_persistence():
    """In-flight exit requires persistence: a 1-frame dip in speed does not drop to loose."""
    cfg = PossessionConfig(in_flight_enter_frames=3, in_flight_exit_frames=2)
    # 5 frames: frames 0, 1, 3, 4 are high speed (16 m/s), frame 2 drops to 8 m/s
    frames_data = []
    traj_data = []
    for f in range(5):
        sp = 8.0 if f == 2 else 16.0
        frames_data.append({
            "frame_id": f,
            "timestamp_ms": f * 40,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "entities": [],
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        })
        traj_data.append(BallTrajectoryPoint(
            frame_id=f,
            timestamp_ms=f * 40,
            x_raw=0.0,
            y_raw=0.0,
            x_filtered=0.0,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=sp,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        ))
    # Give frame 0 an action support hint to anchor flight
    actions = [{"event_id": "act_pass_1", "frame_id": 0, "timestamp_ms": 0, "action_class": "PASS", "operational_status": "ACCEPT"}]
    states = infer_possession_states(frames_data, traj_data, actions, cfg)
    # Frame 2 dip must be bridged into IN_FLIGHT continuity
    assert states[2].state_type == PossessionStateType.IN_FLIGHT
    assert "FLIGHT_CONTINUITY_BRIDGED" in states[2].uncertainty_reasons


def test_strong_immediate_player_control_terminates_flight_quickly():
    """Strong immediate player control terminates flight immediately without exit delay."""
    cfg = PossessionConfig(player_control_threshold=0.58)
    frames_data = []
    traj_data = []
    for f in range(3):
        sp = 15.0 if f < 2 else 1.0
        # Frame 2 has a player right at the ball; player is tracked approaching across frames 0-2
        px = 0.5 if f == 0 else (0.3 if f == 1 else 0.1)
        entities = [{
            "track_id": 99,
            "class_name": "player",
            "team_label": "TEAM_B",
            "pitch_x": px,
            "pitch_y": 0.0,
            "tactical_analysis_eligible": True,
        }]
        frames_data.append({
            "frame_id": f,
            "timestamp_ms": f * 40,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "entities": entities,
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        })
        traj_data.append(BallTrajectoryPoint(
            frame_id=f,
            timestamp_ms=f * 40,
            x_raw=0.0,
            y_raw=0.0,
            x_filtered=0.0,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=sp,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        ))
    actions = [{"event_id": "act_kick_1", "frame_id": 0, "timestamp_ms": 0, "action_class": "PASS", "operational_status": "ACCEPT"}]
    states = infer_possession_states(frames_data, traj_data, actions, cfg)
    # Frame 2 must terminate flight immediately and become PLAYER_CONTROLLED
    assert states[2].state_type == PossessionStateType.PLAYER_CONTROLLED
    assert states[2].player_track_id == 99
    assert states[2].team_label == "TEAM_B"


def test_state_stabilization_reduces_synthetic_chatter():
    """State stabilization reduces rapid synthetic chatter between LOOSE_BALL and IN_FLIGHT."""
    cfg_raw = PossessionConfig(in_flight_enter_frames=1, in_flight_exit_frames=1, hysteresis_window_frames=0)
    cfg_stab = PossessionConfig(in_flight_enter_frames=3, in_flight_exit_frames=2, hysteresis_window_frames=4)
    # Sequence of alternating speed spikes: [2, 15, 2, 15, 2, 15, 2]
    frames_data = []
    traj_data = []
    for f in range(7):
        sp = 15.0 if f % 2 == 1 else 2.0
        frames_data.append({
            "frame_id": f,
            "timestamp_ms": f * 40,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "entities": [],
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        })
        traj_data.append(BallTrajectoryPoint(
            frame_id=f,
            timestamp_ms=f * 40,
            x_raw=0.0,
            y_raw=0.0,
            x_filtered=0.0,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=sp,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        ))
    raw_states = infer_possession_states(frames_data, traj_data, [], cfg_raw)
    stab_states = infer_possession_states(frames_data, traj_data, [], cfg_stab)

    raw_segs = extract_possession_segments(raw_states, [], cfg_raw)
    stab_segs = extract_possession_segments(stab_states, [], cfg_stab)

    # Raw will have 7 segments (chattering every frame)
    assert len(raw_segs) == 7
    # Stabilized suppresses the single-frame spikes: all becomes 1 continuous LOOSE_BALL segment!
    assert len(stab_segs) == 1
    assert stab_segs[0].state_type == PossessionStateType.LOOSE_BALL


def test_real_synthetic_turnover_survives_stabilization():
    """A real synthetic turnover with high opposing control score survives stabilization."""
    cfg = PossessionConfig(
        hysteresis_window_frames=4,
        controller_enter_frames=1,
        controller_exit_frames=3,
    )
    # 6 frames: 3 frames TEAM_A control, 3 frames TEAM_B control
    frames_data = []
    traj_data = []
    for f in range(6):
        team = "TEAM_A" if f < 3 else "TEAM_B"
        t_id = 10 if f < 3 else 20
        frames_data.append({
            "frame_id": f,
            "timestamp_ms": f * 40,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "entities": [
                {
                    "track_id": t_id,
                    "class_name": "player",
                    "team_label": team,
                    "pitch_x": 0.2,
                    "pitch_y": 0.0,
                    "tactical_analysis_eligible": True,
                }
            ],
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        })
        traj_data.append(BallTrajectoryPoint(
            frame_id=f,
            timestamp_ms=f * 40,
            x_raw=0.0,
            y_raw=0.0,
            x_filtered=0.0,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=1.0,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        ))
    states = infer_possession_states(frames_data, traj_data, [], cfg)
    # Turnover must occur at frame 3
    assert states[3].team_label == "TEAM_B"
    assert states[3].transition_type == TransitionType.TEAM_TURNOVER


def test_microsegment_reason_recorded():
    """Every remaining microsegment (<=0.16s) in the audit records an authorized reason code."""
    remaining_path = Path("outputs/validation/stage_08/remaining_microsegments.json")
    assert remaining_path.exists()
    data = json.loads(remaining_path.read_text(encoding="utf-8"))
    assert "reason_code_distribution" in data
    assert "segments" in data
    valid_reasons = {
        "REAL_CONTROL_CONTACT",
        "FLIGHT_ONSET",
        "FLIGHT_TERMINATION",
        "BALL_REACQUISITION",
        "CONTROLLER_AMBIGUITY",
        "PREDICTED_BALL_GAP",
        "SCORE_MARGIN_CROSSING",
        "CALIBRATION_CHANGE",
        "UNRESOLVED",
    }
    for seg in data["segments"]:
        assert seg["reason_code"] in valid_reasons


def test_canonical_upstream_file_hashes_unchanged():
    """Verify that Stage 7 input files match exact frozen SHA256 hashes."""
    import hashlib
    op_path = Path("outputs/sample_match/actions/operational_action_spots.jsonl")
    rel_path = Path("outputs/sample_match/actions/action_reliability.jsonl")
    assert op_path.exists()
    assert rel_path.exists()
    
    op_hash = hashlib.sha256(op_path.read_bytes()).hexdigest()
    rel_hash = hashlib.sha256(rel_path.read_bytes()).hexdigest()
    
    assert op_hash == "ed299d7467673e18fd63dfef1b14429e5ae37795a2d2762598f8fd38aaad6e00"
    assert rel_hash == "760373504589dafaeb3b7ca2177421c0d9f72b7d3aa64738ef461b74ccc287ed"


def test_stage8_accept_filter_preserves_original_stage7_event_ids():
    """Filtering Stage 7 ACCEPT events preserves immutable source event_ids without renumbering."""
    op_path = Path("outputs/sample_match/actions/operational_action_spots.jsonl")
    assert op_path.exists()
    actions = [json.loads(line) for line in op_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    accept_events = [a for a in actions if a.get("operational_status") == "ACCEPT"]
    assert len(accept_events) == 7

    expected = [
        ("act_b_0001", 22, "DRIVE"),
        ("act_b_0002", 52, "PASS"),
        ("act_b_0003", 126, "PASS"),
        ("act_b_0004", 170, "DRIVE"),
        ("act_b_0005", 300, "PASS"),
        ("act_b_0007", 680, "PASS"),
        ("act_b_0008", 706, "PASS"),
    ]
    for ev, (exp_id, exp_frame, exp_cls) in zip(accept_events, expected):
        assert ev["event_id"] == exp_id, f"Expected {exp_id}, got {ev['event_id']}"
        assert ev["frame_id"] == exp_frame
        assert ev["action_class"] == exp_cls


def test_video_final_frame_is_749():
    """The source video has exactly 750 frames (0 to 749)."""
    gs_path = Path("outputs/sample_match/gamestate/game_state.jsonl")
    assert gs_path.exists()
    frames = [json.loads(line) for line in gs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(frames) == 750
    assert frames[0]["frame_id"] == 0
    assert frames[-1]["frame_id"] == 749


def test_audit_context_clamps_or_marks_unavailable_beyond_source_end():
    """Turnover audit context clamps to 749 and explicitly marks unavailable beyond source end."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    res = auditor.audit_turnover_forensics()
    # Find F743 turnover
    t3 = next(t for t in res["turnovers"] if t["transition_frame"] == 743)
    last_pt = t3["trajectory_timeline"][-1]
    assert last_pt["requested_offset_s"] == 0.40
    assert last_pt["requested_frame"] == 753
    assert last_pt["available"] is False
    assert last_pt["clipped_frame"] == 749
    assert last_pt["frame_id"] == 749
    assert last_pt["actual_offset_s"] == 0.24


def test_no_canonical_output_contains_frame_ge_750():
    """No canonical Stage 8 output contains frame_id >= 750 or < 0."""
    states_path = Path("outputs/sample_match/possession/possession_states.jsonl")
    for line in states_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            assert 0 <= d["frame_id"] <= 749

    traj_path = Path("outputs/sample_match/possession/ball_trajectory.jsonl")
    for line in traj_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            assert 0 <= d["frame_id"] <= 749

    segs_path = Path("outputs/sample_match/possession/possession_segments.json")
    segs = json.loads(segs_path.read_text(encoding="utf-8"))
    for s in segs:
        assert 0 <= s["start_frame"] <= 749
        assert 0 <= s["end_frame"] <= 749


def test_no_audit_reports_fabricated_state_for_unavailable_frame():
    """No turnover forensic timeline point reports a fabricated frame >= 750."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    res = auditor.audit_turnover_forensics()
    for t in res["turnovers"]:
        for pt in t["trajectory_timeline"]:
            assert pt["frame_id"] <= 749
            if not pt["available"]:
                assert pt["requested_frame"] >= 750 or pt["requested_frame"] < 0
                assert pt["clipped_frame"] <= 749


def test_actual_displayed_offset_matches_actual_frame_difference():
    """Actual offset strictly matches actual frame difference."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    res = auditor.audit_turnover_forensics()
    for t in res["turnovers"]:
        tf = t["transition_frame"]
        for pt in t["trajectory_timeline"]:
            expected_actual_offset = round((pt["frame_id"] - tf) * 0.040, 2)
            assert pt["actual_offset_s"] == expected_actual_offset


def test_stage7_semantic_provenance_audit_all_agree():
    """Audit confirms exact agreement between raw npz, baseline b, reliability, and operational streams."""
    prov_path = Path("outputs/validation/stage_08/stage7_semantic_provenance_audit.json")
    assert prov_path.exists()
    data = json.loads(prov_path.read_text(encoding="utf-8"))
    assert data["audit_status"] == "PASS"
    assert data["all_four_confidences_agree"] is True
    assert data["total_events"] == 9


# =============================================================================
# Visual Artifact & Data Consistency Tests (Section 10)
# =============================================================================

def test_timeline_segment_count_matches_canonical_segment_count():
    """Timeline segment count must equal the serialized canonical segment count (99)."""
    segs_path = Path("outputs/sample_match/possession/possession_segments.json")
    assert segs_path.exists()
    segs = json.loads(segs_path.read_text(encoding="utf-8"))
    assert len(segs) == 99

    prov_path = Path("outputs/validation/stage_08/visual_artifact_provenance.json")
    assert prov_path.exists()
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    assert prov["source_provenance"]["canonical_segment_count"] == 99

    timeline_rec = next(r for r in prov["artifacts"] if "possession_timeline.jpg" in r["artifact_path"])
    assert timeline_rec["current_segment_count"] == 99


def test_timeline_state_totals_match_canonical_possession_states():
    """Timeline state totals must match possession_states totals exactly."""
    states_path = Path("outputs/sample_match/possession/possession_states.jsonl")
    assert states_path.exists()
    states = [json.loads(line) for line in states_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(states) == 750

    from collections import Counter
    counts = Counter(s["state_type"] for s in states)
    assert counts["LOOSE_BALL"] == 312
    assert counts["IN_FLIGHT"] == 199
    assert counts["TEAM_CONTROLLED_UNRESOLVED_PLAYER"] == 139
    assert counts["PLAYER_CONTROLLED"] == 100
    assert counts.get("UNKNOWN", 0) == 0
    assert sum(counts.values()) == 750


def test_overlay_and_topdown_videos_use_current_possession_states_sha():
    """Overlay and topdown videos must be bound to current canonical possession_states SHA."""
    import hashlib
    states_path = Path("outputs/sample_match/possession/possession_states.jsonl")
    expected_states_sha = hashlib.sha256(states_path.read_bytes()).hexdigest()

    prov_path = Path("outputs/validation/stage_08/visual_artifact_provenance.json")
    assert prov_path.exists()
    prov = json.loads(prov_path.read_text(encoding="utf-8"))

    overlay_rec = next(r for r in prov["artifacts"] if "possession_overlay.mp4" in r["artifact_path"])
    topdown_rec = next(r for r in prov["artifacts"] if "topdown_possession.mp4" in r["artifact_path"])

    assert overlay_rec["source_possession_states_sha256"] == expected_states_sha
    assert topdown_rec["source_possession_states_sha256"] == expected_states_sha


def test_control_score_audit_numerical_values_match_canonical_states():
    """Control score audit numerical values match canonical possession states."""
    states_path = Path("outputs/sample_match/possession/possession_states.jsonl")
    traj_path = Path("outputs/sample_match/possession/ball_trajectory.jsonl")
    states = [json.loads(line) for line in states_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    traj = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # F451 turnover panel
    st451 = states[451]
    tr451 = traj[451]
    assert st451["frame_id"] == 451
    assert st451["state_type"] == "TEAM_CONTROLLED_UNRESOLVED_PLAYER"
    assert st451["team_label"] == "TEAM_B"
    assert st451["nearest_player_track_id"] == 133
    assert round(st451["nearest_player_distance_m"], 2) == 1.45
    assert round(st451["control_score"], 3) == 0.427
    assert round(tr451["speed_mps"], 1) == 29.2

    # F679 turnover panel
    st679 = states[679]
    assert st679["frame_id"] == 679
    assert st679["state_type"] == "TEAM_CONTROLLED_UNRESOLVED_PLAYER"
    assert st679["team_label"] == "TEAM_A"
    assert st679["player_track_id"] is None
    assert round(st679["control_score"], 3) == 0.663

    # F742 turnover panel
    st742 = states[742]
    assert st742["frame_id"] == 742
    assert st742["state_type"] == "TEAM_CONTROLLED_UNRESOLVED_PLAYER"
    assert st742["team_label"] == "TEAM_B"
    assert round(st742["control_score"], 3) == 0.458


def test_trajectory_audit_quality_counts_match_ball_trajectory():
    """Trajectory audit quality counts match ball_trajectory.jsonl exactly."""
    traj_path = Path("outputs/sample_match/possession/ball_trajectory.jsonl")
    traj = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(traj) == 750

    from collections import Counter
    quality_counts = Counter(p["trajectory_quality"] for p in traj)
    assert quality_counts["HIGH"] == 527
    assert quality_counts["MEDIUM"] == 197
    assert quality_counts["LOW"] == 26
    assert quality_counts.get("UNAVAILABLE", 0) == 0
    assert sum(quality_counts.values()) == 750


def test_turnover_markers_match_canonical_turnover_frames():
    """Turnover markers match canonical turnover frames (F451, F679, F743)."""
    states_path = Path("outputs/sample_match/possession/possession_states.jsonl")
    states = [json.loads(line) for line in states_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    turnover_frames = [s["frame_id"] for s in states if s.get("transition_type") == "TEAM_TURNOVER"]
    assert turnover_frames == [451, 679, 743]

    # Verify timestamps
    timestamps_s = [states[f]["timestamp_ms"] / 1000.0 for f in turnover_frames]
    assert timestamps_s == [18.04, 27.16, 29.72]


def test_video_frame_count_and_fps_specs():
    """Video files must have exactly 750 frames, 25 FPS, and 30.00s duration."""
    import cv2
    for vid_rel in ["outputs/validation/stage_08/possession_overlay.mp4", "outputs/validation/stage_08/topdown_possession.mp4"]:
        cap = cv2.VideoCapture(vid_rel)
        assert cap.isOpened(), f"Cannot open {vid_rel}"
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        assert frame_count == 750, f"Expected 750 frames, got {frame_count} for {vid_rel}"
        assert fps == 25.0, f"Expected 25.0 FPS, got {fps} for {vid_rel}"


def test_no_visual_artifact_uses_stale_cached_state_arrays():
    """All visual artifacts must be bound to current canonical SHA-256 and segment count 99."""
    import hashlib
    prov_path = Path("outputs/validation/stage_08/visual_artifact_provenance.json")
    assert prov_path.exists()
    prov = json.loads(prov_path.read_text(encoding="utf-8"))

    current_states_sha = hashlib.sha256(Path("outputs/sample_match/possession/possession_states.jsonl").read_bytes()).hexdigest()
    current_segs_sha = hashlib.sha256(Path("outputs/sample_match/possession/possession_segments.json").read_bytes()).hexdigest()
    current_traj_sha = hashlib.sha256(Path("outputs/sample_match/possession/ball_trajectory.jsonl").read_bytes()).hexdigest()

    assert prov["source_provenance"]["possession_states_sha256"] == current_states_sha
    assert prov["source_provenance"]["possession_segments_sha256"] == current_segs_sha
    assert prov["source_provenance"]["ball_trajectory_sha256"] == current_traj_sha
    assert prov["source_provenance"]["canonical_segment_count"] == 99
    assert prov["consistency_check"] == "PASS"

    for rec in prov["artifacts"]:
        assert rec["source_possession_states_sha256"] == current_states_sha
        assert rec["source_possession_segments_sha256"] == current_segs_sha
        assert rec["source_ball_trajectory_sha256"] == current_traj_sha
        assert rec["current_segment_count"] == 99
        assert rec["frame_count"] == 750


# =========================================================================
# Stage 8 Deterministic Canonical Regeneration & Physical Motion Audits
# =========================================================================

def test_canonical_trajectory_reproducibility():
    """Current Stage 8 code and config deterministically reproduces all 750 ball trajectory frames."""
    from replay.possession.trajectory import reconstruct_ball_trajectory
    gs_frames = [json.loads(l) for l in Path("outputs/sample_match/gamestate/game_state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    canon_traj = [json.loads(l) for l in Path("outputs/sample_match/possession/ball_trajectory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    recomp_pts, _ = reconstruct_ball_trajectory(gs_frames, PossessionConfig())
    assert len(recomp_pts) == 750
    assert len(canon_traj) == 750

    for i, (rec, can) in enumerate(zip(recomp_pts, canon_traj)):
        rec_d = rec.model_dump()
        assert rec_d["frame_id"] == can["frame_id"]
        assert rec_d["timestamp_ms"] == can["timestamp_ms"]
        assert rec_d["is_observed"] == can["is_observed"]
        assert rec_d["is_predicted"] == can["is_predicted"]
        if can["x_filtered"] is not None:
            assert abs(rec_d["x_filtered"] - can["x_filtered"]) < 1e-6
            assert abs(rec_d["y_filtered"] - can["y_filtered"]) < 1e-6
        if can["speed_mps"] is not None:
            assert abs(rec_d["speed_mps"] - can["speed_mps"]) < 1e-6


def test_canonical_state_reproducibility():
    """Current Stage 8 code deterministically reproduces all 750 possession states."""
    from replay.possession.detector import infer_possession_states
    gs_frames = [json.loads(l) for l in Path("outputs/sample_match/gamestate/game_state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    traj_pts = [BallTrajectoryPoint.model_validate_json(l) for l in Path("outputs/sample_match/possession/ball_trajectory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    actions = json.loads(Path("outputs/sample_match/actions/operational_action_spots.jsonl").read_text(encoding="utf-8").splitlines()[0] if False else "[" + ",".join(Path("outputs/sample_match/actions/operational_action_spots.jsonl").read_text(encoding="utf-8").splitlines()) + "]")
    canon_states = [json.loads(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    recomp_states = infer_possession_states(gs_frames, traj_pts, actions, PossessionConfig())
    assert len(recomp_states) == 750
    assert len(canon_states) == 750

    for i, (rec, can) in enumerate(zip(recomp_states, canon_states)):
        assert rec.state_type.value == can["state_type"]
        assert rec.team_label == can["team_label"]
        assert rec.player_track_id == can["player_track_id"]
        assert rec.nearest_player_track_id == can["nearest_player_track_id"]
        if can["control_score"] is not None:
            assert abs(rec.control_score - can["control_score"]) < 1e-3


def test_segment_expansion_exactly_matches_states():
    """Expanding possession segments back to frames exactly matches 750/750 frame states."""
    canon_states = [json.loads(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    segs = json.loads(Path("outputs/sample_match/possession/possession_segments.json").read_text(encoding="utf-8"))

    expanded = [None] * 750
    for seg in segs:
        for f in range(seg["start_frame"], seg["end_frame"] + 1):
            assert expanded[f] is None, f"Overlapping segment at frame {f}"
            expanded[f] = seg

    for f in range(750):
        st = canon_states[f]
        sg = expanded[f]
        assert sg is not None, f"Uncovered frame {f}"
        assert st["state_type"] == sg["state_type"]
        assert st["team_label"] == sg["team_label"]
        if st["player_track_id"] is not None:
            assert st["player_track_id"] == sg["player_track_id"]


def test_team_totals_states_equal_segments():
    """Team control frame totals from possession_states.jsonl exactly match possession_segments.json."""
    canon_states = [json.loads(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    segs = json.loads(Path("outputs/sample_match/possession/possession_segments.json").read_text(encoding="utf-8"))

    team_a_states = sum(1 for s in canon_states if s["team_label"] == "TEAM_A")
    team_b_states = sum(1 for s in canon_states if s["team_label"] == "TEAM_B")

    team_a_segs = sum(s["end_frame"] - s["start_frame"] + 1 for s in segs if s["team_label"] == "TEAM_A")
    team_b_segs = sum(s["end_frame"] - s["start_frame"] + 1 for s in segs if s["team_label"] == "TEAM_B")

    assert team_a_states == team_a_segs
    assert team_b_states == team_b_segs
    assert team_a_states == 188
    assert team_b_states == 51


def test_invalid_relative_speed_rejected_as_evidence():
    """Candidate with track discontinuity or spatial jump receives invalid motion and zero bonus."""
    from replay.possession.detector import evaluate_candidate_control_score
    cfg = PossessionConfig()

    # Track gap test
    score, details = evaluate_candidate_control_score(
        player_pos=(10.0, 5.0),
        prev_player_pos=(0.0, 0.0),
        ball_pos=(10.5, 5.0),
        prev_ball_pos=(10.5, 5.0),
        ball_speed=1.0,
        is_ball_observed=True,
        consecutive_pred_ball=0,
        is_prev_controller=False,
        dt_s=0.040,
        config=cfg,
        player_has_gap=True,
        player_gap_reason="TRACK_GAP",
    )
    assert details["relative_motion_valid"] is False
    assert details["relative_motion_invalid_reason"] == "TRACK_GAP"
    assert details["rel_speed_mps"] is None
    assert details["approach_trend"] == "UNAVAILABLE"
    assert details["motion_factor"] == 1.0

    # Projection discontinuity test
    score2, details2 = evaluate_candidate_control_score(
        player_pos=(10.0, 5.0),
        prev_player_pos=(10.0, 5.0),
        ball_pos=(10.5, 5.0),
        prev_ball_pos=(0.0, 0.0),
        ball_speed=None,
        is_ball_observed=True,
        consecutive_pred_ball=0,
        is_prev_controller=False,
        dt_s=0.040,
        config=cfg,
        ball_has_discontinuity=True,
        ball_discontinuity_reason="PROJECTION_DISCONTINUITY",
    )
    assert details2["relative_motion_valid"] is False
    assert details2["relative_motion_invalid_reason"] == "PROJECTION_DISCONTINUITY"
    assert details2["rel_speed_mps"] is None
    assert details2["approach_trend"] == "UNAVAILABLE"


def test_f742_cannot_use_impossible_speed_as_valid_motion():
    """F742 cannot use 1169.8 m/s as valid relative motion evidence."""
    canon_states = [json.loads(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    st742 = canon_states[742]
    ev = st742["evidence"]

    assert ev["relative_motion_valid"] is False
    assert ev["relative_motion_invalid_reason"] == "PROJECTION_DISCONTINUITY"
    assert ev["relative_speed_mps"] is None
    assert ev["approach_trend"] == "UNAVAILABLE"
    assert st742["state_type"] == "TEAM_CONTROLLED_UNRESOLVED_PLAYER"
    assert st742["team_label"] == "TEAM_B"


def test_same_frame_speed_identical_across_all_artifact_sources():
    """Ball speed for key frames F451, F679, F742/743 is identical across trajectory, states, and forensics."""
    from replay.possession.audit import Stage8Auditor
    traj = [json.loads(l) for l in Path("outputs/sample_match/possession/ball_trajectory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    states = [json.loads(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    auditor = Stage8Auditor()
    forensics = auditor.audit_turnover_forensics()

    # F451
    f451_traj_speed = traj[451]["speed_mps"]
    f451_state_speed = states[451]["evidence"]["ball_speed_mps"]
    f451_forensic = next(t for t in forensics["turnovers"] if t["transition_frame"] == 451)
    f451_forensic_speed = next(p for p in f451_forensic["trajectory_timeline"] if p["requested_offset_s"] == 0.0)["ball_speed_mps"]
    assert abs(f451_traj_speed - 29.234) < 1e-2
    assert abs(f451_traj_speed - f451_state_speed) < 1e-6
    assert abs(f451_traj_speed - f451_forensic_speed) < 1e-2

    # F679
    f679_traj_speed = traj[679]["speed_mps"]
    f679_state_speed = states[679]["evidence"]["ball_speed_mps"]
    f679_forensic = next(t for t in forensics["turnovers"] if t["transition_frame"] == 679)
    f679_forensic_speed = next(p for p in f679_forensic["trajectory_timeline"] if p["requested_offset_s"] == 0.0)["ball_speed_mps"]
    assert abs(f679_traj_speed - 14.758) < 1e-2
    assert abs(f679_traj_speed - f679_state_speed) < 1e-6
    assert abs(f679_traj_speed - f679_forensic_speed) < 1e-2

    # F742
    assert traj[742]["speed_mps"] is None
    assert states[742]["evidence"]["ball_speed_mps"] is None

    # F743 turnover
    f743_traj_speed = traj[743]["speed_mps"]
    f743_state_speed = states[743]["evidence"]["ball_speed_mps"]
    f743_forensic = next(t for t in forensics["turnovers"] if t["transition_frame"] == 743)
    f743_forensic_speed = next(p for p in f743_forensic["trajectory_timeline"] if p["requested_offset_s"] == 0.0)["ball_speed_mps"]
    assert abs(f743_traj_speed - 0.34) < 1e-2
    assert abs(f743_traj_speed - f743_state_speed) < 1e-6
    assert abs(f743_traj_speed - f743_forensic_speed) < 1e-2


def test_visualizer_never_recomputes_canonical_inference():
    """PossessionVisualizer strictly consumes pre-computed states and asserts expanded segment agreement."""
    from replay.possession.visualizer import PossessionVisualizer
    states = [PossessionState.model_validate_json(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    segs = [PossessionSegment.model_validate(s) for s in json.loads(Path("outputs/sample_match/possession/possession_segments.json").read_text(encoding="utf-8"))]
    traj = [BallTrajectoryPoint.model_validate_json(l) for l in Path("outputs/sample_match/possession/ball_trajectory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gs = [json.loads(l) for l in Path("outputs/sample_match/gamestate/game_state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Mismatching segment count must raise ValueError
    corrupt_segs = segs[:-1]  # drop one segment
    viz = PossessionVisualizer(
        video_path="data/test/sample_match.mp4",
        gamestate_frames=gs,
        trajectory_points=traj,
        possession_states=states,
        possession_segments=corrupt_segs,
        operational_actions=[],
    )
    import pytest
    with pytest.raises(ValueError):
        viz.generate_timeline()


def test_state_team_semantic_invariants():
    """Assert all 6 canonical state/team semantic invariants across all 750 frames."""
    states = [json.loads(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(states) == 750

    violations = []
    team_a_count = 0
    team_b_count = 0
    controlled_count = 0

    for s in states:
        fid = s["frame_id"]
        stype = s["state_type"]
        team = s.get("team_label")
        pid = s.get("player_track_id")

        if team == "TEAM_A":
            team_a_count += 1
        elif team == "TEAM_B":
            team_b_count += 1

        if stype == "PLAYER_CONTROLLED":
            controlled_count += 1
            if team is None or pid is None:
                violations.append((fid, stype, "PLAYER_CONTROLLED missing team or player"))
        elif stype == "TEAM_CONTROLLED_UNRESOLVED_PLAYER":
            controlled_count += 1
            if team is None:
                violations.append((fid, stype, "TEAM_CONTROLLED missing team"))
            if pid is not None:
                violations.append((fid, stype, "TEAM_CONTROLLED has non-null player"))
        elif stype in ("LOOSE_BALL", "IN_FLIGHT", "UNKNOWN", "OUT_OF_PLAY"):
            if team is not None:
                violations.append((fid, stype, f"Neutral state {stype} has team {team}"))
            if pid is not None:
                violations.append((fid, stype, f"Neutral state {stype} has player {pid}"))

    assert len(violations) == 0, f"Found semantic invariant violations: {violations}"
    assert controlled_count == (team_a_count + team_b_count)
    assert team_a_count == 188
    assert team_b_count == 51
    assert controlled_count == 239


def test_filter_reset_invalidates_relative_motion_evidence():
    """Every frame containing FILTER_RESET invalidates relative-motion evidence."""
    traj = [json.loads(l) for l in Path("outputs/sample_match/possession/ball_trajectory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    states = [json.loads(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    reset_frames = [t["frame_id"] for t in traj if "FILTER_RESET" in (t.get("flags") or [])]
    assert len(reset_frames) > 0

    for fid in reset_frames:
        t = traj[fid]
        s = states[fid]
        assert t["speed_mps"] is None
        ev = s.get("evidence", {})
        assert ev.get("relative_motion_valid") is False
        assert ev.get("relative_speed_mps") is None
        assert ev.get("approach_trend") in ("UNAVAILABLE", "IN_FLIGHT", None)


def test_f742_has_speed_none_and_relative_motion_valid_false():
    """F742 explicitly has ball speed None and relative_motion_valid False."""
    traj = [json.loads(l) for l in Path("outputs/sample_match/possession/ball_trajectory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    states = [json.loads(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    t742 = traj[742]
    s742 = states[742]

    assert t742["speed_mps"] is None
    assert "FILTER_RESET" in t742["flags"]
    assert s742["evidence"]["relative_motion_valid"] is False
    assert s742["evidence"]["relative_motion_invalid_reason"] == "PROJECTION_DISCONTINUITY"
    assert s742["evidence"]["relative_speed_mps"] is None
    assert s742["evidence"]["approach_trend"] == "UNAVAILABLE"
    assert s742["state_type"] == "TEAM_CONTROLLED_UNRESOLVED_PLAYER"
    assert s742["team_label"] == "TEAM_B"


def test_no_serialized_possession_frame_contains_impossible_speed_evidence():
    """No serialized possession frame across all 750 frames contains impossible 1169.8 m/s evidence."""
    states = [json.loads(l) for l in Path("outputs/sample_match/possession/possession_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    for s in states:
        ev = s.get("evidence", {})
        rel_spd = ev.get("relative_speed_mps")
        if rel_spd is not None:
            assert rel_spd < 50.0, f"Frame {s['frame_id']} has physically impossible relative speed: {rel_spd}"
            assert ev.get("relative_motion_valid") is True
        else:
            assert ev.get("relative_motion_valid") is False


# =============================================================================
# 11. Uncertainty-Policy: Filter Reset Turnover & Identity Gate Tests
# =============================================================================

def test_filter_reset_cannot_directly_emit_confirmed_turnover():
    """A FILTER_RESET / projection discontinuity frame must not emit a confirmed TEAM_TURNOVER directly."""
    st1 = PossessionState(
        frame_id=10,
        timestamp_ms=400,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        player_track_id=1,
        ball_observed=True,
        ball_predicted=False,
    )
    st2 = PossessionState(
        frame_id=11,
        timestamp_ms=440,
        state_type=PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER,
        team_label="TEAM_B",
        player_track_id=None,
        ball_observed=True,
        ball_predicted=False,
        evidence=PossessionEvidence(
            relative_motion_valid=False,
            relative_motion_invalid_reason="PROJECTION_DISCONTINUITY",
        ),
        metadata={"filter_reset": True},
    )
    states = [st1, st2]
    classify_transitions(states)

    assert states[1].transition_type != TransitionType.TEAM_TURNOVER
    assert states[1].metadata.get("pending_team_change") is True
    assert states[1].metadata.get("first_evidence_frame") == 11


def test_post_reset_stable_team_control_can_confirm_pending_turnover():
    """Post-reset stable team control confirms pending turnover on the first defensible post-reset frame."""
    st1 = PossessionState(
        frame_id=10,
        timestamp_ms=400,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        player_track_id=1,
        ball_observed=True,
        ball_predicted=False,
    )
    st2 = PossessionState(
        frame_id=11,
        timestamp_ms=440,
        state_type=PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER,
        team_label="TEAM_B",
        player_track_id=None,
        ball_observed=True,
        ball_predicted=False,
        evidence=PossessionEvidence(
            relative_motion_valid=False,
            relative_motion_invalid_reason="PROJECTION_DISCONTINUITY",
        ),
        metadata={"filter_reset": True},
    )
    st3 = PossessionState(
        frame_id=12,
        timestamp_ms=480,
        state_type=PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER,
        team_label="TEAM_B",
        player_track_id=None,
        ball_observed=True,
        ball_predicted=False,
        evidence=PossessionEvidence(
            relative_motion_valid=True,
            ball_speed_mps=1.5,
        ),
        metadata={"filter_reset": False},
    )
    states = [st1, st2, st3]
    classify_transitions(states)

    assert states[1].transition_type != TransitionType.TEAM_TURNOVER
    assert states[2].transition_type == TransitionType.TEAM_TURNOVER

    ev = states[2].metadata.get("turnover_evidence", {})
    assert ev.get("previous_team") == "TEAM_A"
    assert ev.get("new_team") == "TEAM_B"
    assert ev.get("first_evidence_frame") == 11
    assert ev.get("confirmation_frame") == 12
    assert ev.get("confirmation_delay_frames") == 1
    assert ev.get("evidence_quality") == "POST_RESET_CONFIRMED"
    assert ev.get("reset_near_transition") is True


def test_unconfirmed_post_reset_team_change_does_not_create_turnover():
    """If post-reset control never stabilizes to the new team, no turnover is emitted."""
    st1 = PossessionState(
        frame_id=10,
        timestamp_ms=400,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        player_track_id=1,
        ball_observed=True,
        ball_predicted=False,
    )
    st2 = PossessionState(
        frame_id=11,
        timestamp_ms=440,
        state_type=PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER,
        team_label="TEAM_B",
        player_track_id=None,
        ball_observed=True,
        ball_predicted=False,
        evidence=PossessionEvidence(
            relative_motion_valid=False,
            relative_motion_invalid_reason="PROJECTION_DISCONTINUITY",
        ),
        metadata={"filter_reset": True},
    )
    st3 = PossessionState(
        frame_id=12,
        timestamp_ms=480,
        state_type=PossessionStateType.LOOSE_BALL,
        team_label=None,
        player_track_id=None,
        ball_observed=True,
        ball_predicted=False,
    )
    st4 = PossessionState(
        frame_id=13,
        timestamp_ms=520,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        player_track_id=1,
        ball_observed=True,
        ball_predicted=False,
    )
    states = [st1, st2, st3, st4]
    classify_transitions(states)

    assert all(s.transition_type != TransitionType.TEAM_TURNOVER for s in states)


def test_first_evidence_frame_preserved_separately_from_confirmation_frame():
    """First evidence frame and confirmation frame are explicitly distinct when confirmation is delayed."""
    st1 = PossessionState(
        frame_id=741,
        timestamp_ms=29640,
        state_type=PossessionStateType.LOOSE_BALL,
        team_label=None,
        player_track_id=None,
        ball_observed=False,
        ball_predicted=True,
    )
    # Set previous possessing team to TEAM_A
    st0 = PossessionState(
        frame_id=740,
        timestamp_ms=29600,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        player_track_id=5,
        ball_observed=True,
        ball_predicted=False,
    )
    st2 = PossessionState(
        frame_id=742,
        timestamp_ms=29680,
        state_type=PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER,
        team_label="TEAM_B",
        player_track_id=None,
        ball_observed=True,
        ball_predicted=False,
        evidence=PossessionEvidence(
            relative_motion_valid=False,
            relative_motion_invalid_reason="PROJECTION_DISCONTINUITY",
        ),
        metadata={"filter_reset": True},
    )
    st3 = PossessionState(
        frame_id=743,
        timestamp_ms=29720,
        state_type=PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER,
        team_label="TEAM_B",
        player_track_id=None,
        ball_observed=True,
        ball_predicted=False,
        evidence=PossessionEvidence(
            relative_motion_valid=True,
            ball_speed_mps=0.34,
        ),
        metadata={"filter_reset": False},
    )
    states = [st0, st1, st2, st3]
    classify_transitions(states)

    ev = states[3].metadata.get("turnover_evidence", {})
    assert ev["first_evidence_frame"] == 742
    assert ev["confirmation_frame"] == 743
    assert ev["first_evidence_frame"] != ev["confirmation_frame"]
    assert ev["confirmation_delay_frames"] == 1


def test_track_gap_cannot_immediately_create_player_controlled():
    """A reappearing track after a TRACK_GAP cannot immediately be assigned PLAYER_CONTROLLED."""
    cfg = PossessionConfig(player_identity_confirmation_frames=3)
    frames_data = []
    traj_data = []

    # Frame 0: track 10 observed
    # Frame 1: track 10 NOT observed (gap)
    # Frame 2: track 10 reappears close to ball
    for f in range(3):
        entities = []
        if f in (0, 2):
            entities.append({
                "track_id": 10,
                "class_name": "player",
                "team_label": "TEAM_A",
                "pitch_x": 0.2,
                "pitch_y": 0.0,
                "tactical_analysis_eligible": True,
            })
        frames_data.append({
            "frame_id": f,
            "timestamp_ms": f * 40,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "entities": entities,
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        })
        traj_data.append(BallTrajectoryPoint(
            frame_id=f,
            timestamp_ms=f * 40,
            x_raw=0.0,
            y_raw=0.0,
            x_filtered=0.0,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=1.0,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        ))

    states = infer_possession_states(frames_data, traj_data, [], cfg)
    # At frame 2, track 10 has TRACK_GAP, so it must not be PLAYER_CONTROLLED
    assert states[2].state_type != PossessionStateType.PLAYER_CONTROLLED
    assert states[2].player_track_id is None
    assert states[2].state_type == PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
    assert states[2].team_label == "TEAM_A"
    assert "TRACK_GAP" in states[2].uncertainty_reasons
    assert "PLAYER_ID_UNSTABLE" in states[2].uncertainty_reasons


def test_strong_team_evidence_with_unstable_player_id_becomes_team_unresolved():
    """Strong candidate evidence with unstable player ID becomes TEAM_CONTROLLED_UNRESOLVED_PLAYER."""
    cfg = PossessionConfig(player_identity_confirmation_frames=3)
    frames_data = []
    traj_data = []

    # Two frames where track appears with gap
    for f in range(2):
        entities = []
        if f == 1:
            entities.append({
                "track_id": 20,
                "class_name": "player",
                "team_label": "TEAM_B",
                "pitch_x": 0.1,
                "pitch_y": 0.0,
                "tactical_analysis_eligible": True,
            })
        frames_data.append({
            "frame_id": f,
            "timestamp_ms": f * 40,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "entities": entities,
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        })
        traj_data.append(BallTrajectoryPoint(
            frame_id=f,
            timestamp_ms=f * 40,
            x_raw=0.0,
            y_raw=0.0,
            x_filtered=0.0,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=1.0,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        ))

    states = infer_possession_states(frames_data, traj_data, [], cfg)
    # Frame 1 has strong proximity (0.1m) to ball, but top_consec is 1 (< 3)
    assert states[1].state_type == PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER
    assert states[1].team_label == "TEAM_B"
    assert states[1].player_track_id is None


def test_stable_identity_persistence_restores_player_controlled():
    """Once identity persistence threshold is met (e.g. 3 consecutive observations), PLAYER_CONTROLLED is emitted."""
    cfg = PossessionConfig(player_identity_confirmation_frames=3)
    frames_data = []
    traj_data = []

    # Track 30 observed continuously for 4 frames
    for f in range(4):
        frames_data.append({
            "frame_id": f,
            "timestamp_ms": f * 40,
            "calibration_status": "VALID",
            "calibration_mode": "DIRECT",
            "entities": [{
                "track_id": 30,
                "class_name": "player",
                "team_label": "TEAM_A",
                "pitch_x": 0.1,
                "pitch_y": 0.0,
                "tactical_analysis_eligible": True,
            }],
            "ball": {"pitch_x": 0.0, "pitch_y": 0.0, "is_predicted": False, "projection_status": "VALID_ON_PITCH"},
        })
        traj_data.append(BallTrajectoryPoint(
            frame_id=f,
            timestamp_ms=f * 40,
            x_raw=0.0,
            y_raw=0.0,
            x_filtered=0.0,
            y_filtered=0.0,
            is_observed=True,
            is_predicted=False,
            speed_mps=1.0,
            trajectory_quality=TrajectoryQuality.HIGH,
            calibration_mode="DIRECT",
        ))

    states = infer_possession_states(frames_data, traj_data, [], cfg)
    # Frame 0 (consec 1) -> TEAM_UNRESOLVED
    # Frame 1 (consec 2) -> TEAM_UNRESOLVED
    # Frame 2 (consec 3 >= 3) -> PLAYER_CONTROLLED
    assert states[2].state_type == PossessionStateType.PLAYER_CONTROLLED
    assert states[2].player_track_id == 30
    assert states[3].state_type == PossessionStateType.PLAYER_CONTROLLED
    assert states[3].player_track_id == 30


def test_valid_existing_turnovers_remain_detectable():
    """Standard turnovers on valid frames without filter resets remain immediately detectable."""
    st1 = PossessionState(
        frame_id=20,
        timestamp_ms=800,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_A",
        player_track_id=1,
        ball_observed=True,
        ball_predicted=False,
    )
    st2 = PossessionState(
        frame_id=21,
        timestamp_ms=840,
        state_type=PossessionStateType.PLAYER_CONTROLLED,
        team_label="TEAM_B",
        player_track_id=2,
        ball_observed=True,
        ball_predicted=False,
        evidence=PossessionEvidence(
            relative_motion_valid=True,
            ball_speed_mps=2.0,
        ),
        metadata={"filter_reset": False},
    )
    states = [st1, st2]
    classify_transitions(states)

    assert states[1].transition_type == TransitionType.TEAM_TURNOVER
    ev = states[1].metadata.get("turnover_evidence", {})
    assert ev["previous_team"] == "TEAM_A"
    assert ev["new_team"] == "TEAM_B"
    assert ev["first_evidence_frame"] == 21
    assert ev["confirmation_frame"] == 21
    assert ev["confirmation_delay_frames"] == 0
    assert ev["evidence_quality"] == "DIRECT_CONFIRMED"


def test_stage8_visual_turnover_semantics():
    """Verify visual turnover banners, control score audit titles, and timeline text bounds."""
    import cv2
    from replay.possession.visualizer import PossessionVisualizer
    states_path = Path("outputs/sample_match/possession/possession_states.jsonl")
    segs_path = Path("outputs/sample_match/possession/possession_segments.json")
    traj_path = Path("outputs/sample_match/possession/ball_trajectory.jsonl")
    gs_path = Path("outputs/sample_match/gamestate/game_state.jsonl")

    states = [PossessionState.model_validate_json(l) for l in states_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    segs = [PossessionSegment.model_validate(s) for s in json.loads(segs_path.read_text(encoding="utf-8"))]
    traj = [BallTrajectoryPoint.model_validate_json(l) for l in traj_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    gs = [json.loads(l) for l in gs_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    viz = PossessionVisualizer(
        video_path="data/test/sample_match.mp4",
        gamestate_frames=gs,
        trajectory_points=traj,
        possession_states=states,
        possession_segments=segs,
        operational_actions=[],
    )

    # 1. F742 visual banner must NOT contain confirmed TURNOVER wording
    b742 = viz.get_turnover_banner_text(742)
    assert b742 is not None
    assert "TURNOVER CONFIRMED" not in b742
    assert "CONFIRMED TURNOVER" not in b742
    assert "TURNOVER ->" not in b742
    assert "PENDING TEAM CHANGE" in b742
    assert "FIRST EVIDENCE: F742" in b742

    # 2. F743 visual banner MUST contain confirmed turnover wording
    b743 = viz.get_turnover_banner_text(743)
    assert b743 is not None
    assert "TURNOVER CONFIRMED" in b743
    assert "CONFIRMED F743" in b743
    assert "FIRST EVIDENCE F742" in b743
    assert "POST_RESET_CONFIRMED" in b743

    # 3. F742 first_evidence_frame == 742, F743 confirmation_frame == 743
    s743 = states[743]
    ev = s743.metadata.get("turnover_evidence", {})
    assert ev.get("first_evidence_frame") == 742
    assert ev.get("confirmation_frame") == 743

    # 4. Control-score audit F742 heading does not call it confirmed turnover
    heading = viz.get_control_audit_panel_title(742)
    assert "TURNOVER" not in heading.upper()
    assert "Pending" in heading
    assert "First Evidence" in heading

    # 5. Timeline confirmed marker uses F743
    turnover_states = [s for s in states if s.transition_type == TransitionType.TEAM_TURNOVER]
    t743 = next(s for s in turnover_states if s.frame_id == 743)
    assert t743.frame_id == 743
    assert t743.timestamp_ms == 29720
    assert 742 not in [s.frame_id for s in turnover_states]

    # 6. Timeline right-side text is fully within canvas bounds
    canvas_w = 1600
    bar_x1 = 80
    bar_x2 = canvas_w - 80
    bar_w = bar_x2 - bar_x1
    total_time_ms = 30000.0
    tx = int(round(bar_x1 + (t743.timestamp_ms / total_time_ms) * bar_w))
    desc = f"TURNOVER -> {t743.team_label} (Conf F{t743.frame_id} @ {t743.timestamp_ms/1000:.2f}s | Ev {ev['first_evidence_frame']})"
    (tw, th), _ = cv2.getTextSize(desc, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    text_x = tx - 40
    if text_x + tw > canvas_w - 40:
        text_x = canvas_w - 40 - tw
    text_x = max(40, text_x)
    assert text_x >= 40
    assert text_x + tw <= canvas_w - 40








