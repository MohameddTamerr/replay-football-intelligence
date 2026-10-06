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
    assert val_data["status"] == "USER_VALIDATION_PENDING"
    assert val_data["user_approved"] is False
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
    cfg = PossessionConfig()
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

    assert audit_data["total_segments_count"] == len(segs_data) == 128
    assert audit_data["duration_stats_seconds"]["minimum"] == 0.04
    assert audit_data["duration_stats_seconds"]["median"] == 0.12
    assert audit_data["duration_stats_seconds"]["maximum"] == 2.16
    assert sum(v["total_count"] for v in audit_data["threshold_breakdowns"].values()) >= 57


def test_in_flight_trigger_provenance_is_recorded():
    """Verify that IN_FLIGHT segments in the audit record trigger provenance."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    in_flight_audit = auditor.audit_in_flight_semantics()
    assert in_flight_audit["total_in_flight_segments"] == 30
    assert len(in_flight_audit["segments"]) == 30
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
    """Verify turnover forensic frames match the exact transition events (F451, F679, F742)."""
    from replay.possession.audit import Stage8Auditor
    auditor = Stage8Auditor()
    forensics = auditor.audit_turnover_forensics()
    turnovers = forensics["turnovers"]
    assert len(turnovers) == 3
    turnover_frames = [f["transition_frame"] for f in turnovers]
    assert turnover_frames == [451, 679, 742]
    for forensic in turnovers:
        assert len(forensic["trajectory_timeline"]) == 5
        offsets = [p["offset_s"] for p in forensic["trajectory_timeline"]]
        assert offsets == [-0.4, -0.2, 0.0, 0.2, 0.4]


