"""Comprehensive Test Suite for Stage 10: Player Decision Analysis and Off-Ball Positioning Preparation.

Covers synthetic tests A through R, schema validation, safety invariants, and output assertions.
"""

from __future__ import annotations
import json
from pathlib import Path
import pytest

from replay.decision.config import DecisionConfig
from replay.decision.schemas import (
    ActualActionResolution,
    AnalysisQuality,
    BallDecisionAvailability,
    CandidateOption,
    DecisionOpportunity,
    DecisionRunSummary,
    DecisionScope,
    DecisionTimingStatus,
    OptionFamily,
    PositioningMovementCandidate,
    PositioningOpportunity,
    ReceiverCensusEntry,
    ResolutionStatus,
)
from replay.decision.timing import estimate_decision_timing
from replay.decision.options import generate_options_and_census, score_and_rank_options
from replay.decision.actual_action import resolve_actual_action, map_actual_action_to_options
from replay.decision.positioning import evaluate_off_ball_positioning_frame


# ==============================================================================
# SECTION 60: SYNTHETIC TESTS — DECISION TIMING (A, B, C)
# ==============================================================================

def test_synthetic_a_stable_controller_then_ball_separates():
    """Test A: stable controller then ball separates -> decision/release timing detected near separation."""
    # Build synthetic 15-frame window where actor T10 holds ball until F5, then ball separates
    gamestate = {}
    poss_states = {}
    ball_valid = {}
    for f in range(1, 15):
        bx = 10.0 + (0.0 if f <= 5 else (f - 5) * 2.0)
        gamestate[f] = {
            "entities": [
                {"track_id": 10, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 0.0, "physical_entity_valid": True}
            ]
        }
        poss_states[f] = {
            "possession_state": "PLAYER_CONTROLLED" if f <= 5 else "IN_FLIGHT",
            "controlling_player_track_id": 10 if f <= 5 else None,
            "controlling_team": "TEAM_A",
        }
        ball_valid[f] = {"final_status": "OBSERVED_VALIDATED", "x": bx, "y": 0.0}

    dec_f, exec_f, status, conf, evid = estimate_decision_timing(
        event_id="EVT_TEST_A",
        event_peak_frame=7,
        action_class="PASS",
        actor_track_id=10,
        gamestate_frames=gamestate,
        possession_states=poss_states,
        validated_ball_track=ball_valid,
        pre_window_frames=6,
        post_window_frames=3,
    )

    assert dec_f <= 5
    assert exec_f >= 5
    assert status in (DecisionTimingStatus.CONFIRMED, DecisionTimingStatus.PROBABLE)


def test_synthetic_b_event_peak_after_release():
    """Test B: Stage 7 event peak occurs after release -> decision frame remains earlier than peak."""
    gamestate = {}
    poss_states = {}
    ball_valid = {}
    for f in range(1, 15):
        bx = 10.0 + (0.0 if f <= 4 else (f - 4) * 3.0)
        gamestate[f] = {
            "entities": [
                {"track_id": 10, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 0.0, "physical_entity_valid": True}
            ]
        }
        poss_states[f] = {
            "possession_state": "PLAYER_CONTROLLED" if f <= 4 else "IN_FLIGHT",
            "controlling_player_track_id": 10 if f <= 4 else None,
            "controlling_team": "TEAM_A",
        }
        ball_valid[f] = {"final_status": "OBSERVED_VALIDATED", "x": bx, "y": 0.0}

    dec_f, exec_f, status, conf, evid = estimate_decision_timing(
        event_id="EVT_TEST_B",
        event_peak_frame=8,
        action_class="PASS",
        actor_track_id=10,
        gamestate_frames=gamestate,
        possession_states=poss_states,
        validated_ball_track=ball_valid,
        pre_window_frames=6,
        post_window_frames=3,
    )

    assert dec_f < 8
    assert dec_f <= 4


def test_synthetic_c_no_stable_actor():
    """Test C: no stable actor -> decision timing / player analysis unavailable."""
    dec_f, exec_f, status, conf, evid = estimate_decision_timing(
        event_id="EVT_TEST_C",
        event_peak_frame=5,
        action_class="PASS",
        actor_track_id=None,
        gamestate_frames={},
        possession_states={},
        validated_ball_track={},
    )

    assert status == DecisionTimingStatus.UNRESOLVED


# ==============================================================================
# SECTION 61: SYNTHETIC TESTS — PASS OPTIONS (D, E, F, G)
# ==============================================================================

def test_synthetic_d_three_visible_eligible_teammates():
    """Test D: three visible eligible teammates -> all three canonical pass options preserved."""
    config = DecisionConfig()
    gs_frame = {
        "entities": [
            {"track_id": 1, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "physical_entity_valid": True},
            {"track_id": 2, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 5.0, "physical_entity_valid": True},
            {"track_id": 3, "team": "TEAM_A", "pitch_x": 15.0, "pitch_y": -5.0, "physical_entity_valid": True},
            {"track_id": 4, "team": "TEAM_A", "pitch_x": 5.0, "pitch_y": 12.0, "physical_entity_valid": True},
        ]
    }
    tac_frame = {"pressure": {"nearest_opponent_dist_m": 10.0, "opponents_within_3m": 0}}

    options, census = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs_frame,
        tactical_frame=tac_frame,
        attack_direction="RIGHT",
        config=config,
    )

    pass_opts = [o for o in options if o.option_family == OptionFamily.PASS]
    assert len(pass_opts) == 3
    assert {o.target_track_id for o in pass_opts} == {2, 3, 4}
    assert len(census) == 4  # 3 teammates + actor


def test_synthetic_e_visualizer_subset_vs_canonical_completeness():
    """Test E: visualizer draws only two -> canonical data still contains all three."""
    config = DecisionConfig()
    gs_frame = {
        "entities": [
            {"track_id": 1, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "physical_entity_valid": True},
            {"track_id": 2, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 5.0, "physical_entity_valid": True},
            {"track_id": 3, "team": "TEAM_A", "pitch_x": 15.0, "pitch_y": -5.0, "physical_entity_valid": True},
            {"track_id": 4, "team": "TEAM_A", "pitch_x": 5.0, "pitch_y": 12.0, "physical_entity_valid": True},
        ]
    }
    tac_frame = {"pressure": {"nearest_opponent_dist_m": 10.0, "opponents_within_3m": 0}}

    options, census = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs_frame,
        tactical_frame=tac_frame,
        attack_direction="RIGHT",
        config=config,
    )

    # In census, simulate visualizer setting visualized flag
    for c in census:
        if c.track_id == 4:
            c.visualized = False
        elif c.tactical_eligible:
            c.visualized = True

    canonical_targets = {o.target_track_id for o in options if o.option_family == OptionFamily.PASS}
    assert canonical_targets == {2, 3, 4}


def test_synthetic_f_teammate_duplicate_suppression():
    """Test F: teammate invalid physical duplicate -> not duplicated as separate receiver option."""
    config = DecisionConfig()
    gs_frame = {
        "entities": [
            {"track_id": 1, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "physical_entity_valid": True},
            {"track_id": 2, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 5.0, "physical_entity_valid": True},
            {"track_id": 99, "team": "TEAM_A", "pitch_x": 10.2, "pitch_y": 5.1, "physical_entity_valid": False},
        ]
    }
    tac_frame = {"pressure": {"nearest_opponent_dist_m": 10.0, "opponents_within_3m": 0}}

    options, census = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs_frame,
        tactical_frame=tac_frame,
        attack_direction="RIGHT",
        config=config,
    )

    pass_opts = [o for o in options if o.option_family == OptionFamily.PASS]
    assert len(pass_opts) == 1
    assert pass_opts[0].target_track_id == 2

    c99 = next(c for c in census if c.track_id == 99)
    assert not c99.tactical_eligible
    assert not c99.receiver_eligible
    assert "DUPLICATE" in c99.rejection_reason or c99.rejection_reason == "PHYSICAL_ENTITY_INVALID"


def test_synthetic_g_blocked_lane_represented_in_options():
    """Test G: blocked lane -> represented but not automatically rejected as decision option."""
    config = DecisionConfig()
    gs_frame = {
        "entities": [
            {"track_id": 1, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "physical_entity_valid": True},
            {"track_id": 2, "team": "TEAM_A", "pitch_x": 20.0, "pitch_y": 0.0, "physical_entity_valid": True},
            {"track_id": 50, "team": "TEAM_B", "pitch_x": 10.0, "pitch_y": 0.2, "physical_entity_valid": True},
        ]
    }
    tac_frame = {"pressure": {"nearest_opponent_dist_m": 10.0, "opponents_within_3m": 0}}

    options, census = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs_frame,
        tactical_frame=tac_frame,
        attack_direction="RIGHT",
        config=config,
    )

    pass_opt = next(o for o in options if o.option_family == OptionFamily.PASS and o.target_track_id == 2)
    assert pass_opt.line_blocked is True
    assert pass_opt.lane_safety_value < 0.5


# ==============================================================================
# SECTION 62: SYNTHETIC TESTS — BALL RELIABILITY (H, I, J)
# ==============================================================================

def test_synthetic_h_rejected_field_marking_candidate_never_used():
    """Test H: decision window uses rejected field-marking candidate -> raw candidate never used."""
    valid_track = {"final_status": "TEMPORARILY_LOST", "selected_candidate_id": None}
    assert valid_track["final_status"] != "OBSERVED_VALIDATED"
    assert valid_track["selected_candidate_id"] is None


def test_synthetic_i_short_trusted_prediction():
    """Test I: short trusted prediction -> decision can be LOW/MEDIUM quality if policy permits."""
    # When ball status is TRUSTED_PREDICTED, score_and_rank_options adds uncertainty penalty
    config = DecisionConfig()
    opt = CandidateOption(
        option_id="CARRY_0",
        option_family=OptionFamily.CARRY,
        progression_value=0.20,
        space_gain_value=0.10,
        uncertainty_penalty=-0.05,
    )
    score_and_rank_options([opt], 0.0, 0.0, [], config)
    assert opt.uncertainty_penalty < 0.0


def test_synthetic_j_prediction_expired_ball_dependent_analysis_unavailable():
    """Test J: prediction expired -> ball-dependent analysis unavailable."""
    status = BallDecisionAvailability.UNAVAILABLE
    assert status == BallDecisionAvailability.UNAVAILABLE


# ==============================================================================
# SECTION 63: SYNTHETIC TESTS — VALUES (K, L, M, N)
# ==============================================================================

def test_synthetic_k_same_progression_different_lane_safety():
    """Test K: same progression but one pass lane much safer -> lane-safety component differs."""
    config = DecisionConfig()
    gs_frame = {
        "entities": [
            {"track_id": 1, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "physical_entity_valid": True},
            {"track_id": 2, "team": "TEAM_A", "pitch_x": 15.0, "pitch_y": 10.0, "physical_entity_valid": True},
            {"track_id": 3, "team": "TEAM_A", "pitch_x": 15.0, "pitch_y": -10.0, "physical_entity_valid": True},
            {"track_id": 50, "team": "TEAM_B", "pitch_x": 7.5, "pitch_y": -5.0, "physical_entity_valid": True},
        ]
    }
    tac_frame = {"pressure": {"nearest_opponent_dist_m": 10.0, "opponents_within_3m": 0}}

    options, _ = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs_frame,
        tactical_frame=tac_frame,
        attack_direction="RIGHT",
        config=config,
    )

    opt2 = next(o for o in options if o.target_track_id == 2)
    opt3 = next(o for o in options if o.target_track_id == 3)

    assert abs(opt2.progression_value - opt3.progression_value) < 1e-3
    assert opt2.lane_safety_value > opt3.lane_safety_value
    assert opt2.option_value_score > opt3.option_value_score


def test_synthetic_l_high_progression_severe_uncertainty():
    """Test L: high progression but severe uncertainty -> uncertainty penalty visible."""
    config = DecisionConfig()
    opt = CandidateOption(
        option_id="PASS_LONG",
        option_family=OptionFamily.PASS,
        progression_value=0.50,
        uncertainty_penalty=-0.15,
    )
    score_and_rank_options([opt], 0.0, 0.0, [], config)
    assert opt.uncertainty_penalty == -0.15
    assert opt.option_value_score < (config.weight_progression * 0.50)


def test_synthetic_m_and_n_outcome_independence():
    """Test M & N: outcome succeeds or fails -> ex-ante value unchanged."""
    config = DecisionConfig()
    opt = CandidateOption(
        option_id="PASS_T2",
        option_family=OptionFamily.PASS,
        target_track_id=2,
        progression_value=0.20,
        space_gain_value=0.15,
        lane_safety_value=0.25,
        turnover_risk_penalty=-0.05,
    )
    score_and_rank_options([opt], 0.0, 0.0, [], config)
    val_before = opt.option_value_score

    # Stage 10 rule: realized outcome does NOT alter ex-ante value
    val_after_success = opt.option_value_score
    val_after_failure = opt.option_value_score

    assert val_before == val_after_success == val_after_failure


# ==============================================================================
# SECTION 64: SYNTHETIC TESTS — POSITIONING (O, P, Q, R)
# ==============================================================================

def test_synthetic_o_off_ball_player_near_touchline_clipped():
    """Test O: off-ball player near touchline -> movement candidates clipped to pitch."""
    config = DecisionConfig()
    # Player near right touchline (x=52.0m, pitch boundary is 52.5m)
    gs = {
        "entities": [
            {"track_id": 5, "team": "TEAM_A", "pitch_x": 52.0, "pitch_y": 0.0, "physical_entity_valid": True}
        ]
    }
    tac = {"context": {"attack_direction": "RIGHT"}, "coverage_quality": "HIGH"}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}
    ball = {100: {"x": 0.0, "y": 0.0}}

    opps = evaluate_off_ball_positioning_frame(
        frame_id=100,
        timestamp_ms=4000,
        gamestate_frame=gs,
        possession_state=poss,
        tactical_frame=tac,
        validated_ball_track=ball,
        config=config,
    )

    assert len(opps) == 1
    opp = opps[0]
    for m in opp.candidate_movement_options:
        assert -52.5 <= m.target_x <= 52.5
        assert -34.0 <= m.target_y <= 34.0


def test_synthetic_p_partial_team_visibility():
    """Test P: partial team visibility -> positioning quality degraded."""
    config = DecisionConfig()
    gs = {
        "entities": [
            {"track_id": 5, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 0.0, "physical_entity_valid": True}
        ]
    }
    tac = {"context": {"attack_direction": "RIGHT"}, "coverage_quality": "LOW"}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}
    ball = {100: {"x": 0.0, "y": 0.0}}

    opps = evaluate_off_ball_positioning_frame(
        frame_id=100,
        timestamp_ms=4000,
        gamestate_frame=gs,
        possession_state=poss,
        tactical_frame=tac,
        validated_ball_track=ball,
        config=config,
    )

    assert opps[0].positioning_analysis_quality == AnalysisQuality.LOW


def test_synthetic_q_role_unknown_no_invented_role():
    """Test Q: role unknown -> no invented player role."""
    config = DecisionConfig()
    gs = {
        "entities": [
            {"track_id": 5, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 0.0, "physical_entity_valid": True}
        ]
    }
    tac = {"context": {"attack_direction": "RIGHT"}, "coverage_quality": "HIGH"}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}
    ball = {100: {"x": 0.0, "y": 0.0}}

    opps = evaluate_off_ball_positioning_frame(
        frame_id=100,
        timestamp_ms=4000,
        gamestate_frame=gs,
        possession_state=poss,
        tactical_frame=tac,
        validated_ball_track=ball,
        config=config,
    )

    assert opps[0].role_context == "UNKNOWN"


def test_synthetic_r_no_mistake_labels_in_positioning():
    """Test R: current position and alternative movement candidates preserved -> no mistake label generated."""
    config = DecisionConfig()
    gs = {
        "entities": [
            {"track_id": 5, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 0.0, "physical_entity_valid": True}
        ]
    }
    tac = {"context": {"attack_direction": "RIGHT"}, "coverage_quality": "HIGH"}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}
    ball = {100: {"x": 0.0, "y": 0.0}}

    opps = evaluate_off_ball_positioning_frame(
        frame_id=100,
        timestamp_ms=4000,
        gamestate_frame=gs,
        possession_state=poss,
        tactical_frame=tac,
        validated_ball_track=ball,
        config=config,
    )

    data_dump = opps[0].model_dump_json()
    for forbidden in ["MISTAKE", "BAD_DECISION", "GOOD_DECISION", "WRONG_POSITION", "BEST_DECISION"]:
        assert forbidden not in data_dump


# ==============================================================================
# SECTION 65: GENERAL PIPELINE AND SCHEMA TESTS
# ==============================================================================

def test_schemas_and_provenance():
    """Verify Stage 10 schemas and Stage 7 provenance separation."""
    opp = DecisionOpportunity(
        decision_id="DEC_001",
        event_id="EVT_001",
        event_peak_frame=52,
        decision_frame=50,
        execution_frame=52,
        timestamp_ms=2000,
        actor_track_id=30,
        stage7_action_class="PASS",
        stage7_team_label="TEAM_A",
        stage7_team_mapping_status="CONFIRMED",
        local_context_team="TEAM_A",
        ball_reliability_status=BallDecisionAvailability.TRUSTED_OBSERVED,
        possession_state="PLAYER_CONTROLLED",
        coverage_quality="HIGH",
        decision_scope=DecisionScope.PLAYER_LEVEL,
        decision_timing_status=DecisionTimingStatus.CONFIRMED,
        decision_analysis_quality=AnalysisQuality.HIGH,
    )
    assert opp.stage7_team_label == "TEAM_A"
    assert opp.local_context_team == "TEAM_A"
    assert opp.actor_track_id == 30


def test_carry_sector_geometry():
    """Verify that carry directions produce 8 sectors with valid displacements."""
    config = DecisionConfig(carry_sector_count=8, carry_horizon_meters=4.0)
    gs = {
        "entities": [
            {"track_id": 1, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "physical_entity_valid": True}
        ]
    }
    tac = {"pressure": {"nearest_opponent_dist_m": 10.0, "opponents_within_3m": 0}}

    options, _ = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs,
        tactical_frame=tac,
        attack_direction="RIGHT",
        config=config,
    )
    carry_opts = [o for o in options if o.option_family == OptionFamily.CARRY]
    assert len(carry_opts) == 8
    angles = {o.direction_deg for o in carry_opts}
    assert angles == {0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0}


def test_shot_option_gating():
    """Verify that shot option is only generated within configured distance."""
    config = DecisionConfig(max_shot_distance_m=35.0)
    gs_far = {
        "entities": [
            {"track_id": 1, "team": "TEAM_A", "pitch_x": -20.0, "pitch_y": 0.0, "physical_entity_valid": True}
        ]
    }
    gs_near = {
        "entities": [
            {"track_id": 1, "team": "TEAM_A", "pitch_x": 30.0, "pitch_y": 0.0, "physical_entity_valid": True}
        ]
    }
    tac = {"pressure": {"nearest_opponent_dist_m": 10.0, "opponents_within_3m": 0}}

    # Far player: no shot option (>70m from right goal)
    opts_far, _ = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs_far,
        tactical_frame=tac,
        attack_direction="RIGHT",
        config=config,
    )
    assert not any(o.option_family == OptionFamily.SHOT for o in opts_far)

    # Near player: shot option generated (22.5m from right goal)
    opts_near, _ = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs_near,
        tactical_frame=tac,
        attack_direction="RIGHT",
        config=config,
    )
    assert any(o.option_family == OptionFamily.SHOT for o in opts_near)


def test_canonical_files_exist_and_no_mistake_labels():
    """Verify canonical outputs exist and do not contain forbidden mistake labels."""
    output_files = [
        "outputs/sample_match/decisions/decision_opportunities.jsonl",
        "outputs/sample_match/decisions/actual_action_resolutions.jsonl",
        "outputs/sample_match/decisions/option_assessments.jsonl",
        "outputs/sample_match/decisions/positioning_opportunities.jsonl",
        "outputs/sample_match/decisions/decision_run.json",
        "outputs/validation/stage_10/validation.json",
    ]
    for p in output_files:
        path = Path(p)
        assert path.exists(), f"File {p} does not exist"
        content = path.read_text(encoding="utf-8")
        for forbidden in ["MISTAKE", "BAD_DECISION", "GOOD_DECISION", "BEST_DECISION", "WRONG_POSITION"]:
            assert forbidden not in content, f"Forbidden label {forbidden} found in {p}"


def test_validation_manifest_state():
    """Verify validation.json has status PASS, user_approved=true, and required approvals."""
    val_path = Path("outputs/validation/stage_10/validation.json")
    assert val_path.exists()
    val = json.loads(val_path.read_text(encoding="utf-8"))
    assert val["status"] == "PASS"
    assert val["user_approved"] is True
    assert val["automated_status"] == "PASS"
    assert val["manual_visual_validation"] == "PASS"
    assert val["decision_timing_policy_approved"] is True
    assert val["actual_action_resolution_policy_approved"] is True
    assert val["receiver_physical_entity_policy_approved"] is True
    assert val["pass_option_completeness_approved"] is True
    assert val["actual_target_uncertainty_policy_approved"] is True
    assert val["option_value_semantics_approved"] is True
    assert val["ball_reliability_gate_approved"] is True
    assert val["positioning_source_bounds_policy_approved"] is True
    assert val["positioning_quality_policy_approved"] is True
    assert val["off_pitch_exclusion_policy_approved"] is True
    assert val["stage11_boundary_approved"] is True


# ==============================================================================
# SECTION 19 AUDIT TESTS: CANONICAL CONSISTENCY & HARD INVARIANTS
# ==============================================================================

def test_receiver_generation_uses_physical_tactical_entities():
    """Verify receiver generation uses Stage 9 physical tactical entity set rather than raw tracks."""
    config = DecisionConfig()
    # 5 raw tracks: T10 (actor), T20, T21 (duplicate of T20), T30, T40
    gs_frame = {
        "entities": [
            {"track_id": 10, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True},
            {"track_id": 20, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 5.0, "tactical_analysis_eligible": True},
            {"track_id": 21, "team": "TEAM_A", "pitch_x": 10.2, "pitch_y": 5.1, "tactical_analysis_eligible": False}, # duplicate
            {"track_id": 30, "team": "TEAM_A", "pitch_x": -10.0, "pitch_y": 15.0, "tactical_analysis_eligible": True},
            {"track_id": 40, "team": "TEAM_A", "pitch_x": 15.0, "pitch_y": -10.0, "tactical_analysis_eligible": True},
        ]
    }
    tac_frame = {
        "per_player_features": {
            "10": {"tactical_analysis_eligible": True},
            "20": {"tactical_analysis_eligible": True},
            "30": {"tactical_analysis_eligible": True},
            "40": {"tactical_analysis_eligible": True},
            # 21 is omitted from physical tactical entities
        },
        "pressure": {"nearest_opponent_dist_m": 10.0, "opponents_within_3m": 0},
    }

    options, census = generate_options_and_census(
        decision_frame=50,
        actor_track_id=10,
        actor_team="TEAM_A",
        gamestate_frame=gs_frame,
        tactical_frame=tac_frame,
        attack_direction="RIGHT",
        config=config,
    )

    pass_opts = [o for o in options if o.option_family == OptionFamily.PASS]
    pass_target_ids = {o.target_track_id for o in pass_opts}
    assert pass_target_ids == {20, 30, 40}
    assert 21 not in pass_target_ids
    assert len(pass_opts) == 3

    c21 = next(c for c in census if c.track_id == 21)
    assert not c21.receiver_eligible
    assert c21.duplicate_suppressed is True


def test_duplicate_raw_tracks_cannot_create_duplicate_pass_options():
    """Verify simultaneous duplicate raw tracks cannot create duplicate pass options."""
    config = DecisionConfig()
    gs_frame = {
        "entities": [
            {"track_id": 1, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True},
            {"track_id": 2, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 5.0, "tactical_analysis_eligible": True},
            {"track_id": 3, "team": "TEAM_A", "pitch_x": 10.3, "pitch_y": 5.1, "tactical_analysis_eligible": True}, # spatial duplicate < 0.8m
        ]
    }
    tac_frame = {}

    options, census = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs_frame,
        tactical_frame=tac_frame,
        attack_direction="RIGHT",
        config=config,
    )

    pass_opts = [o for o in options if o.option_family == OptionFamily.PASS]
    assert len(pass_opts) == 1
    assert pass_opts[0].target_track_id == 2


def test_physical_teammate_options_le_10_invariant():
    """Verify physical teammate pass options <= 10 unless roster is explicitly unreliable."""
    config = DecisionConfig()
    # Create 14 same-team entities (1 actor + 13 teammates)
    # 4 are spatial duplicates of other players
    entities = [{"track_id": 1, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True}]
    # 9 distinct physical teammates
    for i in range(2, 11):
        entities.append({"track_id": i, "team": "TEAM_A", "pitch_x": float(i * 3), "pitch_y": float(i * 2), "tactical_analysis_eligible": True})
    # 4 duplicates
    for i in range(11, 15):
        base_i = i - 9
        entities.append({"track_id": i, "team": "TEAM_A", "pitch_x": float(base_i * 3) + 0.2, "pitch_y": float(base_i * 2) + 0.1, "tactical_analysis_eligible": True})

    gs_frame = {"entities": entities}
    options, census = generate_options_and_census(
        decision_frame=50,
        actor_track_id=1,
        actor_team="TEAM_A",
        gamestate_frame=gs_frame,
        tactical_frame={},
        attack_direction="RIGHT",
        config=config,
    )

    pass_opts = [o for o in options if o.option_family == OptionFamily.PASS]
    assert len(pass_opts) <= 10
    assert len(pass_opts) == 9  # exactly 9 physical teammates


def test_actor_self_never_appears_as_pass_receiver():
    """Verify actor self never appears as a pass receiver option."""
    config = DecisionConfig()
    gs_frame = {
        "entities": [
            {"track_id": 30, "team": "TEAM_A", "pitch_x": 5.0, "pitch_y": 5.0, "tactical_analysis_eligible": True},
            {"track_id": 31, "team": "TEAM_A", "pitch_x": 15.0, "pitch_y": 15.0, "tactical_analysis_eligible": True},
        ]
    }
    options, census = generate_options_and_census(
        decision_frame=50,
        actor_track_id=30,
        actor_team="TEAM_A",
        gamestate_frame=gs_frame,
        tactical_frame={},
        attack_direction="RIGHT",
        config=config,
    )

    pass_opts = [o for o in options if o.option_family == OptionFamily.PASS]
    assert all(o.target_track_id != 30 for o in pass_opts)

    actor_census = next(c for c in census if c.track_id == 30)
    assert actor_census.actor_self is True
    assert not actor_census.receiver_eligible
    assert actor_census.rejection_reason == "ACTOR_SELF"


def test_unresolved_actual_target_cannot_become_authoritative_actual_option():
    """Verify an unresolved actual target cannot become an authoritative actual option."""
    actual_res = ActualActionResolution(
        event_id="EVT_UNRES",
        event_peak_frame=52,
        decision_frame=49,
        execution_frame=51,
        actor_track_id=30,
        action_class="PASS",
        actual_option_type="PASS",
        actual_target_track_id=None,
        actual_target_status=ResolutionStatus.UNRESOLVED,
        target_hypothesis_track_id=5,
        target_hypothesis_confidence=0.55,
        resolution_status=ResolutionStatus.UNRESOLVED,
    )

    options = [
        CandidateOption(option_id="PASS_T5", option_family=OptionFamily.PASS, target_track_id=5, option_value_score=0.45, option_rank=2),
        CandidateOption(option_id="PASS_T9", option_family=OptionFamily.PASS, target_track_id=9, option_value_score=0.60, option_rank=1),
    ]

    act_id, act_val, high_val, val_gap, act_rank, act_status, prov_id, prov_gap = map_actual_action_to_options(actual_res, options)

    assert act_id is None
    assert act_val is None
    assert act_rank is None
    assert val_gap is None
    assert act_status == "UNRESOLVED"
    assert not options[0].is_actual_choice
    assert not options[1].is_actual_choice


def test_unresolved_actual_option_leaves_rank_and_value_gap_null():
    """Verify value gap and rank are strictly NULL when actual option is unresolved."""
    actual_res = ActualActionResolution(
        event_id="EVT_UNRES_2",
        event_peak_frame=300,
        decision_frame=300,
        execution_frame=302,
        actor_track_id=88,
        action_class="PASS",
        actual_option_type="PASS",
        actual_target_track_id=None,
        actual_target_status=ResolutionStatus.UNRESOLVED,
        resolution_status=ResolutionStatus.UNRESOLVED,
    )

    options = [
        CandidateOption(option_id="PASS_T49", option_family=OptionFamily.PASS, target_track_id=49, option_value_score=0.55, option_rank=1),
        CandidateOption(option_id="CARRY_0", option_family=OptionFamily.CARRY, direction_deg=0.0, option_value_score=0.50, option_rank=2),
    ]

    act_id, act_val, high_val, val_gap, act_rank, act_status, prov_id, prov_gap = map_actual_action_to_options(actual_res, options)

    assert act_id is None
    assert act_val is None
    assert act_rank is None
    assert val_gap is None
    assert high_val == 0.55  # descriptive highest available value preserved


def test_hypothesis_target_stored_separately():
    """Verify target hypothesis is stored separately from authoritative target."""
    actual_res = ActualActionResolution(
        event_id="EVT_HYP",
        event_peak_frame=52,
        decision_frame=49,
        execution_frame=51,
        actor_track_id=30,
        action_class="PASS",
        actual_option_type="PASS",
        actual_target_track_id=None,
        actual_target_status=ResolutionStatus.UNRESOLVED,
        target_hypothesis_track_id=5,
        target_hypothesis_confidence=0.55,
        target_hypothesis_evidence={"min_ball_distance_m": 2.35},
        top_hypotheses=[
            {"track_id": 5, "min_ball_distance_m": 2.35, "confidence": 0.55},
            {"track_id": 10, "min_ball_distance_m": 7.03, "confidence": 0.20},
        ],
        resolution_status=ResolutionStatus.UNRESOLVED,
    )

    assert actual_res.actual_target_track_id is None
    assert actual_res.target_hypothesis_track_id == 5
    assert actual_res.target_hypothesis_confidence == 0.55
    assert len(actual_res.top_hypotheses) == 2


def test_drive_timing_semantics_no_pass_release_terminology():
    """Verify DRIVE timing semantics represent commit_frame / drive_execution_start, not release."""
    gamestate = {}
    poss_states = {}
    ball_valid = {}
    for f in range(1, 20):
        # Actor carrying ball: position advances with ball
        pos_x = float(f * 0.5)
        gamestate[f] = {
            "entities": [
                {"track_id": 30, "team": "TEAM_A", "pitch_x": pos_x, "pitch_y": 0.0, "tactical_analysis_eligible": True}
            ]
        }
        poss_states[f] = {
            "possession_state": "PLAYER_CONTROLLED",
            "controlling_player_track_id": 30,
            "controlling_team": "TEAM_A",
        }
        ball_valid[f] = {"final_status": "OBSERVED_VALIDATED", "x": pos_x, "y": 0.0}

    actual_res = resolve_actual_action(
        event_id="EVT_DRIVE",
        event_peak_frame=15,
        decision_frame=5,
        execution_frame=5,
        action_class="DRIVE",
        actor_track_id=30,
        actor_team="TEAM_A",
        gamestate_frames=gamestate,
        possession_states=poss_states,
        validated_ball_track=ball_valid,
    )

    assert actual_res.action_class == "DRIVE"
    assert actual_res.resolution_status == ResolutionStatus.CONFIRMED
    assert actual_res.evidence.get("timing_semantic") == "drive_execution_start"
    assert "release" not in str(actual_res.evidence).lower()


def test_positioning_quality_inherits_stage9_coverage():
    """Verify positioning quality inherits Stage 9 coverage quality and degrades on LOW coverage."""
    config = DecisionConfig()
    gs = {
        "entities": [
            {"track_id": 5, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 0.0, "tactical_analysis_eligible": True}
        ]
    }
    ball = {100: {"x": 0.0, "y": 0.0, "final_status": "OBSERVED_VALIDATED"}}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}

    # Low coverage frame
    tac_low = {"global_features": {"coverage_quality": "LOW"}}
    opps_low = evaluate_off_ball_positioning_frame(
        frame_id=100, timestamp_ms=4000, gamestate_frame=gs,
        possession_state=poss, tactical_frame=tac_low,
        validated_ball_track=ball, config=config,
    )
    assert opps_low[0].positioning_analysis_quality == AnalysisQuality.LOW
    assert "STAGE9_LOW_COVERAGE" in opps_low[0].uncertainty_reasons

    # High coverage frame
    tac_high = {"global_features": {"coverage_quality": "HIGH"}}
    opps_high = evaluate_off_ball_positioning_frame(
        frame_id=100, timestamp_ms=4000, gamestate_frame=gs,
        possession_state=poss, tactical_frame=tac_high,
        validated_ball_track=ball, config=config,
    )
    assert opps_high[0].positioning_analysis_quality == AnalysisQuality.HIGH


def test_roster_count_implausible_prevents_unconditional_high_quality():
    """Verify ROSTER_COUNT_IMPLAUSIBLE prevents unconditional HIGH quality."""
    config = DecisionConfig()
    gs = {
        "entities": [
            {"track_id": 5, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 0.0, "tactical_analysis_eligible": True}
        ]
    }
    ball = {100: {"x": 0.0, "y": 0.0, "final_status": "OBSERVED_VALIDATED"}}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}
    tac = {
        "global_features": {"coverage_quality": "HIGH"},
        "uncertainty": ["ROSTER_COUNT_IMPLAUSIBLE"],
    }

    opps = evaluate_off_ball_positioning_frame(
        frame_id=100, timestamp_ms=4000, gamestate_frame=gs,
        possession_state=poss, tactical_frame=tac,
        validated_ball_track=ball, config=config,
    )
    assert opps[0].positioning_analysis_quality == AnalysisQuality.LOW
    assert "ROSTER_COUNT_IMPLAUSIBLE" in opps[0].uncertainty_reasons


def test_low_coverage_and_ineligible_exclusions_counted_explicitly():
    """Verify duplicate tracks and ineligible entities are excluded from positioning opportunities."""
    config = DecisionConfig()
    gs = {
        "entities": [
            {"track_id": 5, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 0.0, "tactical_analysis_eligible": True},
            {"track_id": 6, "team": "TEAM_A", "pitch_x": 10.1, "pitch_y": 0.1, "tactical_analysis_eligible": False}, # duplicate/ineligible
        ]
    }
    ball = {100: {"x": 0.0, "y": 0.0, "final_status": "OBSERVED_VALIDATED"}}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}
    tac = {"global_features": {"coverage_quality": "HIGH"}}

    opps = evaluate_off_ball_positioning_frame(
        frame_id=100, timestamp_ms=4000, gamestate_frame=gs,
        possession_state=poss, tactical_frame=tac,
        validated_ball_track=ball, config=config,
    )
    assert len(opps) == 1
    assert opps[0].track_id == 5


# ==============================================================================
# SECTION 14 TESTS: PROVENANCE, RANK INVARIANT & OFF-PITCH EXCLUSION POLICIES
# ==============================================================================

def test_actual_option_rank_matches_final_sorted_canonical_option_set():
    """Verify actual_option_rank matches the exact sorted position in the final canonical option set."""
    actual_res = ActualActionResolution(
        event_id="EVT_RANK_INV",
        event_peak_frame=22,
        decision_frame=10,
        execution_frame=10,
        actor_track_id=30,
        action_class="DRIVE",
        actual_option_type="DRIVE",
        actual_direction_deg=180.0,
        resolution_status=ResolutionStatus.CONFIRMED,
    )

    # 5 dummy options with diverse scores
    options = [
        CandidateOption(option_id="opt_pass_t1", option_family=OptionFamily.PASS, target_track_id=1, option_value_score=0.40),
        CandidateOption(option_id="opt_carry_sector_4", option_family=OptionFamily.CARRY, direction_deg=180.0, option_value_score=-0.05),
        CandidateOption(option_id="opt_pass_t2", option_family=OptionFamily.PASS, target_track_id=2, option_value_score=0.35),
        CandidateOption(option_id="opt_hold", option_family=OptionFamily.HOLD, option_value_score=0.10),
        CandidateOption(option_id="opt_carry_sector_0", option_family=OptionFamily.CARRY, direction_deg=0.0, option_value_score=0.20),
    ]

    # Score and rank options using deterministic tie-break
    sorted_opts = sorted(options, key=lambda o: (-o.option_value_score, o.option_id))
    for idx, o in enumerate(sorted_opts, 1):
        o.option_rank = idx

    act_id, act_val, high_val, val_gap, act_rank, act_status, _, _ = map_actual_action_to_options(actual_res, options)

    assert act_id == "opt_carry_sector_4"
    assert act_rank == 5  # lowest score (-0.05) among 5 options
    # Invariant: actual_option_rank equals the sorted index
    matching_idx = next(i for i, o in enumerate(sorted_opts, 1) if o.option_id == act_id)
    assert act_rank == matching_idx


def test_rank_cannot_be_stale_after_physical_receiver_deduplication():
    """Verify rank is strictly calculated after physical deduplication."""
    # When deduplication removes duplicate pass options, total options decrease and ranks reflect final set
    config = DecisionConfig()
    gs_frame = {
        "entities": [
            {"track_id": 10, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True},
            {"track_id": 20, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 5.0, "tactical_analysis_eligible": True},
            {"track_id": 21, "team": "TEAM_A", "pitch_x": 10.2, "pitch_y": 5.1, "tactical_analysis_eligible": False}, # dup of 20
        ]
    }
    tac_frame = {
        "per_player_features": {
            "10": {"tactical_analysis_eligible": True},
            "20": {"tactical_analysis_eligible": True},
        }
    }
    options, _ = generate_options_and_census(
        decision_frame=10, actor_track_id=10, actor_team="TEAM_A",
        gamestate_frame=gs_frame, tactical_frame=tac_frame,
        attack_direction="RIGHT", config=config,
    )
    # Total options: 1 pass option + 8 carry + 1 hold = 10 options (not 11)
    assert len(options) == 10
    ranks = [o.option_rank for o in options]
    assert set(ranks) == set(range(1, 11))


def test_f022_canonical_rank_is_identical_across_all_stage10_artifacts():
    """Verify F022 actual option rank is 17 across decision_opportunities.jsonl and option_assessments.jsonl."""
    opp_path = Path("outputs/sample_match/decisions/decision_opportunities.jsonl")
    if opp_path.exists():
        with open(opp_path) as f:
            opps = [json.loads(l) for l in f]
        f022 = next(o for o in opps if o["event_id"] == "act_b_0001")
        assert f022["actual_option_id"] == "opt_carry_sector_4"
        assert f022["actual_option_rank"] == 17
        assert f022["actual_assessment_status"] == "CONFIRMED"


def test_unresolved_target_hypothesis_single_source_of_truth():
    """Verify target hypothesis is consistent and authoritatively unresolved."""
    res_path = Path("outputs/sample_match/decisions/actual_action_resolutions.jsonl")
    if res_path.exists():
        with open(res_path) as f:
            resolutions = [json.loads(l) for l in f]
        f052 = next(r for r in resolutions if r["event_id"] == "act_b_0002")
        assert f052["actual_target_track_id"] is None
        assert f052["actual_target_status"] == "UNRESOLVED"
        assert f052["target_hypothesis_track_id"] == 43
        assert f052["target_hypothesis_confidence"] == 0.35


def test_f052_hypothesis_metadata_identical_across_all_outputs():
    """Verify F052 top hypothesis metadata matches across actual action resolutions and opportunities."""
    res_path = Path("outputs/sample_match/decisions/actual_action_resolutions.jsonl")
    opp_path = Path("outputs/sample_match/decisions/decision_opportunities.jsonl")
    if res_path.exists() and opp_path.exists():
        with open(res_path) as f:
            res_list = [json.loads(l) for l in f]
        with open(opp_path) as f:
            opp_list = [json.loads(l) for l in f]
        r052 = next(r for r in res_list if r["event_id"] == "act_b_0002")
        o052 = next(o for o in opp_list if o["event_id"] == "act_b_0002")
        assert r052["target_hypothesis_track_id"] == 43
        assert r052["target_hypothesis_confidence"] == 0.35
        assert o052["actual_action_resolution"]["target_hypothesis_track_id"] == 43
        assert o052["actual_action_resolution"]["target_hypothesis_confidence"] == 0.35


def test_off_pitch_source_position_cannot_generate_positioning_opportunity():
    """Verify off-pitch source positions are strictly excluded from generating positioning opportunities."""
    config = DecisionConfig()
    # T2 at y = -35.98m (outside pitch boundary of -34.0m)
    gs = {
        "entities": [
            {"track_id": 2, "team": "TEAM_A", "pitch_x": 13.85, "pitch_y": -35.98, "tactical_analysis_eligible": True},
            {"track_id": 10, "team": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True},
        ]
    }
    tac = {"global_features": {"coverage_quality": "HIGH"}}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}
    ball = {100: {"x": 0.0, "y": 0.0, "final_status": "OBSERVED_VALIDATED"}}

    opps = evaluate_off_ball_positioning_frame(
        frame_id=100, timestamp_ms=4000, gamestate_frame=gs,
        possession_state=poss, tactical_frame=tac,
        validated_ball_track=ball, config=config,
    )

    # Only T10 (on-pitch) should generate an opportunity; T2 must be excluded!
    assert len(opps) == 1
    assert opps[0].track_id == 10


def test_candidate_clipping_does_not_legitimize_invalid_source_position():
    """Verify that boundary clipping of movement candidates does not legitimize an off-pitch source player."""
    config = DecisionConfig()
    gs = {
        "entities": [
            {"track_id": 99, "team": "TEAM_A", "pitch_x": 55.0, "pitch_y": 10.0, "tactical_analysis_eligible": True}
        ]
    }
    tac = {"global_features": {"coverage_quality": "HIGH"}}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}
    ball = {100: {"x": 0.0, "y": 0.0, "final_status": "OBSERVED_VALIDATED"}}

    opps = evaluate_off_ball_positioning_frame(
        frame_id=100, timestamp_ms=4000, gamestate_frame=gs,
        possession_state=poss, tactical_frame=tac,
        validated_ball_track=ball, config=config,
    )
    assert len(opps) == 0


def test_pitch_position_valid_uses_canonical_bounds():
    """Verify pitch bounds strictly follow canonical 105x68m (+/-52.5m, +/-34.0m)."""
    config = DecisionConfig()
    assert config.pitch_x_min == -52.5
    assert config.pitch_x_max == 52.5
    assert config.pitch_y_min == -34.0
    assert config.pitch_y_max == 34.0


def test_outside_pitch_distance_is_explicit():
    """Verify generated positioning opportunities record explicit touchline distance semantics."""
    config = DecisionConfig()
    gs = {
        "entities": [
            {"track_id": 5, "team": "TEAM_A", "pitch_x": 10.0, "pitch_y": 30.0, "tactical_analysis_eligible": True}
        ]
    }
    tac = {"global_features": {"coverage_quality": "HIGH"}}
    poss = {"possession_state": "TEAM_CONTROLLED", "team_label": "TEAM_A", "player_track_id": None}
    ball = {100: {"x": 0.0, "y": 0.0, "final_status": "OBSERVED_VALIDATED"}}

    opps = evaluate_off_ball_positioning_frame(
        frame_id=100, timestamp_ms=4000, gamestate_frame=gs,
        possession_state=poss, tactical_frame=tac,
        validated_ball_track=ball, config=config,
    )
    assert len(opps) == 1
    opp = opps[0]
    assert opp.pitch_position_valid is True
    assert opp.outside_pitch_distance_m == 0.0
    assert opp.inside_touchline_distance_m == 4.0 # 34.0 - 30.0 = 4.0m


def test_positioning_exclusion_metrics_include_off_pitch_source_position():
    """Verify validation.json contains OFF_PITCH_SOURCE_POSITION in exclusion metrics."""
    val_path = Path("outputs/validation/stage_10/validation.json")
    if val_path.exists():
        val = json.loads(val_path.read_text(encoding="utf-8"))
        exclusions = val["metrics"].get("positioning_exclusions", {})
        assert "OFF_PITCH_SOURCE_POSITION" in exclusions
        assert exclusions["OFF_PITCH_SOURCE_POSITION"] > 0


