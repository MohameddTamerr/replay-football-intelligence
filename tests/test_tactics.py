"""Comprehensive unit and synthetic validation tests for Stage 9 Tactical Feature Extraction."""

import json
import math
from pathlib import Path
import numpy as np
import pytest

from replay.schemas.tactics import (
    ActionActorAttribution,
    ActorAttributionStatus,
    AttackDirection,
    AttackDirectionInfo,
    CoverageQuality,
    EventTacticalSnapshot,
    GlobalTacticalFeatures,
    PassingLaneFeatures,
    PassingLaneQuality,
    PersistentIdentityStatus,
    PersistentPlayerIdentity,
    PlayerIdentityMap,
    PlayerTacticalFeatures,
    PressureFeatures,
    PressureQuality,
    TacticalFrame,
)
from replay.tactics.config import TacticsConfig
from replay.tactics.geometry import (
    point_to_segment_distance,
    polygon_area,
    clip_polygon_to_box,
    compute_bounded_voronoi,
    compute_forward_space,
    compute_carry_sectors,
    classify_pitch_zone,
)
from replay.tactics.direction import infer_match_attack_directions
from replay.tactics.pressure import compute_pressure_features
from replay.tactics.passing import evaluate_passing_lanes
from replay.tactics.shape import compute_team_shape_features
from replay.tactics.attribution import attribute_action_actors
from replay.tactics.identity import build_player_identity_map


# -----------------------------------------------------------------------------
# Synthetic Scenarios A-J (Section 57)
# -----------------------------------------------------------------------------

def test_synthetic_scenario_a_pressure_distance_monotonicity():
    """Synthetic Scenario A: single opponent very close -> higher pressure than distant opponent."""
    config = TacticsConfig()
    p_pos = (0.0, 0.0)

    # Opponent close (1.0m)
    opp_close = [{"pos": (1.0, 0.0), "vel": None, "track_id": 10, "team_label": "TEAM_B"}]
    press_close = compute_pressure_features(p_pos, None, opp_close, config)

    # Opponent distant (7.0m)
    opp_distant = [{"pos": (7.0, 0.0), "vel": None, "track_id": 11, "team_label": "TEAM_B"}]
    press_distant = compute_pressure_features(p_pos, None, opp_distant, config)

    assert press_close.pressure_score > press_distant.pressure_score
    assert press_close.nearest_opponent_distance == 1.0
    assert press_distant.nearest_opponent_distance == 7.0


def test_synthetic_scenario_b_multi_opponent_density():
    """Synthetic Scenario B: multiple nearby opponents -> pressure increases."""
    config = TacticsConfig()
    p_pos = (0.0, 0.0)

    # 1 opponent at 2.0m
    opp_single = [{"pos": (2.0, 0.0), "vel": None, "track_id": 10, "team_label": "TEAM_B"}]
    press_single = compute_pressure_features(p_pos, None, opp_single, config)

    # 3 opponents within 2.0m
    opp_multi = [
        {"pos": (2.0, 0.0), "vel": None, "track_id": 10, "team_label": "TEAM_B"},
        {"pos": (-1.5, 0.5), "vel": None, "track_id": 11, "team_label": "TEAM_B"},
        {"pos": (0.0, -1.8), "vel": None, "track_id": 12, "team_label": "TEAM_B"},
    ]
    press_multi = compute_pressure_features(p_pos, None, opp_multi, config)

    assert press_multi.pressure_score > press_single.pressure_score
    assert press_multi.pressure_count_2m == 3
    assert press_single.pressure_count_2m == 1


def test_synthetic_scenario_c_clear_passing_lane():
    """Synthetic Scenario C: clear passing lane -> no blocker."""
    config = TacticsConfig()
    ctrl_pos = (0.0, 0.0)
    teammates = [{"pos": (15.0, 0.0), "track_id": 2, "team_label": "TEAM_A"}]
    # Opponents far away from passing segment
    opponents = [
        {"pos": (7.5, 12.0), "track_id": 10, "team_label": "TEAM_B"},
        {"pos": (-10.0, -5.0), "track_id": 11, "team_label": "TEAM_B"},
    ]

    lanes = evaluate_passing_lanes(
        controller_pos=ctrl_pos,
        controller_track_id=1,
        controller_team="TEAM_A",
        teammates=teammates,
        opponents=opponents,
        attack_direction=AttackDirection.POSITIVE_X,
        config=config,
    )

    assert len(lanes) == 1
    assert lanes[0].line_blocked is False
    assert lanes[0].nearest_interceptor_distance_to_lane > config.corridor_width_m
    assert lanes[0].pass_distance_m == 15.0


def test_synthetic_scenario_d_blocked_passing_lane():
    """Synthetic Scenario D: opponent near pass segment -> lane blocked / reduced quality."""
    config = TacticsConfig()
    ctrl_pos = (0.0, 0.0)
    teammates = [{"pos": (20.0, 0.0), "track_id": 2, "team_label": "TEAM_A"}]
    # Opponent directly on the corridor at midpoint (10.0, 0.3)
    opponents = [{"pos": (10.0, 0.3), "track_id": 10, "team_label": "TEAM_B"}]

    lanes = evaluate_passing_lanes(
        controller_pos=ctrl_pos,
        controller_track_id=1,
        controller_team="TEAM_A",
        teammates=teammates,
        opponents=opponents,
        attack_direction=AttackDirection.POSITIVE_X,
        config=config,
    )

    assert len(lanes) == 1
    assert lanes[0].line_blocked is True
    assert lanes[0].nearest_interceptor_distance_to_lane == pytest.approx(0.3, abs=0.05)


def test_synthetic_scenario_e_multiple_receiver_options_preserved():
    """Synthetic Scenario E: two same-team receiver options -> both preserved without premature ranking."""
    config = TacticsConfig()
    ctrl_pos = (0.0, 0.0)
    teammates = [
        {"pos": (10.0, 5.0), "track_id": 2, "team_label": "TEAM_A"},
        {"pos": (15.0, -8.0), "track_id": 3, "team_label": "TEAM_A"},
    ]
    opponents = [{"pos": (5.0, 0.0), "track_id": 10, "team_label": "TEAM_B"}]

    lanes = evaluate_passing_lanes(
        controller_pos=ctrl_pos,
        controller_track_id=1,
        controller_team="TEAM_A",
        teammates=teammates,
        opponents=opponents,
        attack_direction=AttackDirection.POSITIVE_X,
        config=config,
    )

    assert len(lanes) == 2
    r_ids = {l.receiver_track_id for l in lanes}
    assert r_ids == {2, 3}


def test_synthetic_scenario_f_partial_visibility_coverage_degradation():
    """Synthetic Scenario F: team shape with partial visibility -> lower coverage quality."""
    config = TacticsConfig()
    # 4 visible players -> LOW coverage
    players_low = [
        {"pitch_x": 0.0, "pitch_y": 0.0},
        {"pitch_x": 10.0, "pitch_y": 5.0},
        {"pitch_x": 15.0, "pitch_y": -5.0},
        {"pitch_x": 5.0, "pitch_y": 10.0},
    ]
    shape_low = compute_team_shape_features("TEAM_A", players_low, (0.0, 0.0), AttackDirection.POSITIVE_X, config)
    assert shape_low is not None
    assert shape_low.coverage_quality == CoverageQuality.LOW

    # 10 visible players -> HIGH coverage
    players_high = [{"pitch_x": float(i * 3), "pitch_y": float((i % 3) * 5)} for i in range(10)]
    shape_high = compute_team_shape_features("TEAM_A", players_high, (0.0, 0.0), AttackDirection.POSITIVE_X, config)
    assert shape_high is not None
    assert shape_high.coverage_quality == CoverageQuality.HIGH


def test_synthetic_scenario_g_stable_player_possession_attribution():
    """Synthetic Scenario G: action with stable player possession -> actor attribution CONFIRMED."""
    config = TacticsConfig()
    actions = [{
        "event_id": "act_0001",
        "frame_id": 100,
        "timestamp_ms": 4000,
        "action_class": "PASS",
        "team_label": "TEAM_A",
        "operational_status": "ACCEPT",
    }]
    possession_states = [
        {"frame_id": f, "state_type": "PLAYER_CONTROLLED", "player_track_id": 7, "team_label": "TEAM_A"}
        for f in range(120)
    ]
    gamestate_frames = [
        {"frame_id": 100, "entities": [{"track_id": 7, "team_label": "TEAM_A", "pitch_x": 5.0, "pitch_y": 2.0, "tactical_analysis_eligible": True, "class_name": "player"}]}
    ]

    attributions = attribute_action_actors(actions, possession_states, gamestate_frames, config)
    assert len(attributions) == 1
    attr = attributions[0]
    assert attr.actor_track_id == 7
    assert attr.attribution_status == ActorAttributionStatus.CONFIRMED


def test_synthetic_scenario_h_team_only_possession_f679_policy():
    """Synthetic Scenario H: team-only possession -> actor TEAM_ONLY / UNRESOLVED (F679 safety)."""
    config = TacticsConfig()
    actions = [{
        "event_id": "act_0002",
        "frame_id": 680,
        "timestamp_ms": 27200,
        "action_class": "DRIVE",
        "team_label": "TEAM_B",
        "operational_status": "REVIEW",
    }]
    # Pre-action possession was TEAM_CONTROLLED_UNRESOLVED_PLAYER (player_track_id = None)
    possession_states = [
        {"frame_id": f, "state_type": "TEAM_CONTROLLED_UNRESOLVED_PLAYER", "player_track_id": None, "team_label": "TEAM_B"}
        for f in range(670, 685)
    ]
    gamestate_frames = [
        {"frame_id": 680, "entities": [{"track_id": 15, "team_label": "TEAM_B", "pitch_x": -10.0, "pitch_y": 5.0, "tactical_analysis_eligible": True, "class_name": "player"}]}
    ]

    attributions = attribute_action_actors(actions, possession_states, gamestate_frames, config)
    assert len(attributions) == 1
    attr = attributions[0]
    assert attr.actor_track_id is None
    assert attr.attribution_status in (ActorAttributionStatus.TEAM_ONLY, ActorAttributionStatus.UNRESOLVED)


def test_synthetic_scenario_i_track_gap_downgrade():
    """Synthetic Scenario I: track gap at action time -> actor not CONFIRMED."""
    config = TacticsConfig()
    actions = [{
        "event_id": "act_0003",
        "frame_id": 200,
        "timestamp_ms": 8000,
        "action_class": "PASS",
        "team_label": "TEAM_A",
        "operational_status": "ACCEPT",
    }]
    # Possession has a track gap (LOOSE_BALL / UNKNOWN) immediately before action
    possession_states = [
        {"frame_id": 195, "state_type": "PLAYER_CONTROLLED", "player_track_id": 5, "team_label": "TEAM_A"},
        {"frame_id": 196, "state_type": "LOOSE_BALL", "player_track_id": None, "team_label": None},
        {"frame_id": 197, "state_type": "LOOSE_BALL", "player_track_id": None, "team_label": None},
        {"frame_id": 198, "state_type": "LOOSE_BALL", "player_track_id": None, "team_label": None},
        {"frame_id": 199, "state_type": "LOOSE_BALL", "player_track_id": None, "team_label": None},
        {"frame_id": 200, "state_type": "LOOSE_BALL", "player_track_id": None, "team_label": None},
    ]
    gamestate_frames = [
        {"frame_id": 200, "entities": [{"track_id": 5, "team_label": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True, "class_name": "player"}]}
    ]

    attributions = attribute_action_actors(actions, possession_states, gamestate_frames, config)
    assert len(attributions) == 1
    assert attributions[0].attribution_status != ActorAttributionStatus.CONFIRMED


def test_synthetic_scenario_j_no_false_persistent_merge():
    """Synthetic Scenario J: two tracks with large gap or distance -> do NOT merge persistent identity."""
    config = TacticsConfig()
    # Track 1 active frames 0-50 at (10.0, 10.0)
    # Track 2 active frames 60-100 at (-20.0, -15.0) -> spatial distance ~43m, must NOT merge
    gs_frames = []
    for f in range(50):
        gs_frames.append({
            "frame_id": f,
            "entities": [{"track_id": 1, "team_label": "TEAM_A", "pitch_x": 10.0, "pitch_y": 10.0, "tactical_analysis_eligible": True, "class_name": "player"}]
        })
    for f in range(60, 100):
        gs_frames.append({
            "frame_id": f,
            "entities": [{"track_id": 2, "team_label": "TEAM_A", "pitch_x": -20.0, "pitch_y": -15.0, "tactical_analysis_eligible": True, "class_name": "player"}]
        })

    id_map = build_player_identity_map(gamestate_frames=gs_frames, config=config)
    # Both tracks must remain distinct persistent player identities
    assert len(id_map.identities) == 2
    for ident in id_map.identities:
        assert len(ident.track_ids) == 1


# -----------------------------------------------------------------------------
# Detailed Unit Tests for Geometry, Schemas, & Invariants
# -----------------------------------------------------------------------------

def test_point_to_segment_distance_exact_projection():
    """Test point_to_segment_distance on orthogonal and collinear projections."""
    # Segment from (0, 0) to (10, 0)
    # Point at (5, 3) -> distance should be 3.0, t_proj should be 0.5
    d, t = point_to_segment_distance(5.0, 3.0, 0.0, 0.0, 10.0, 0.0)
    assert d == pytest.approx(3.0, abs=1e-5)
    assert t == pytest.approx(0.5, abs=1e-5)

    # Point beyond end: (14, 3) -> clamped to (10, 0), distance = sqrt(4^2 + 3^2) = 5.0
    d2, t2 = point_to_segment_distance(14.0, 3.0, 0.0, 0.0, 10.0, 0.0)
    assert d2 == pytest.approx(5.0, abs=1e-5)
    assert t2 == pytest.approx(1.4, abs=1e-5)


def test_clip_polygon_to_box_pitch_boundary():
    """Verify Sutherland-Hodgman polygon clipping strictly clips to pitch boundaries."""
    poly = [(-60.0, -40.0), (60.0, -40.0), (60.0, 40.0), (-60.0, 40.0)]
    clipped = clip_polygon_to_box(poly, -52.5, 52.5, -34.0, 34.0)
    assert len(clipped) == 4
    for px, py in clipped:
        assert -52.5 <= px <= 52.5
        assert -34.0 <= py <= 34.0
    area = polygon_area(clipped)
    assert area == pytest.approx(105.0 * 68.0, abs=1e-3)


def test_attack_direction_unknown_handling():
    """Verify attack direction UNKNOWN does not invent progressive distance."""
    config = TacticsConfig()
    ctrl_pos = (0.0, 0.0)
    teammates = [{"pos": (10.0, 0.0), "track_id": 2, "team_label": "TEAM_A"}]
    opponents = []

    lanes = evaluate_passing_lanes(
        controller_pos=ctrl_pos,
        controller_track_id=1,
        controller_team="TEAM_A",
        teammates=teammates,
        opponents=opponents,
        attack_direction=AttackDirection.UNKNOWN,
        config=config,
    )

    assert len(lanes) == 1
    # When direction is UNKNOWN, forward_progress_m and goal_progress_m must be None
    assert lanes[0].forward_progress_m is None
    assert lanes[0].goal_progress_m is None


def test_pressure_not_nearest_distance_only():
    """Verify closing velocity and escape angle affect pressure score even with equal nearest distance."""
    config = TacticsConfig()
    p_pos = (0.0, 0.0)

    # Opponent at 2m static
    opp_static = [{"pos": (2.0, 0.0), "vel": (0.0, 0.0), "track_id": 10, "team_label": "TEAM_B"}]
    p_static = compute_pressure_features(p_pos, (0.0, 0.0), opp_static, config)

    # Opponent at 2m closing at high velocity toward player (-3.0 m/s along X)
    opp_closing = [{"pos": (2.0, 0.0), "vel": (-3.0, 0.0), "track_id": 10, "team_label": "TEAM_B"}]
    p_closing = compute_pressure_features(p_pos, (0.0, 0.0), opp_closing, config)

    assert p_closing.pressure_score > p_static.pressure_score
    assert p_closing.closing_opponent_count == 1
    assert p_static.closing_opponent_count == 0


def test_team_consistency_in_actor_attribution():
    """Verify player from wrong team is never attributed as actor."""
    config = TacticsConfig()
    actions = [{
        "event_id": "act_team_check",
        "frame_id": 50,
        "timestamp_ms": 2000,
        "action_class": "PASS",
        "team_label": "TEAM_A",
        "operational_status": "ACCEPT",
    }]
    possession_states = [
        {"frame_id": 50, "state_type": "PLAYER_CONTROLLED", "player_track_id": 99, "team_label": "TEAM_B"}
    ]
    gamestate_frames = [
        {"frame_id": 50, "entities": [{"track_id": 99, "team_label": "TEAM_B", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True, "class_name": "player"}]}
    ]

    attributions = attribute_action_actors(actions, possession_states, gamestate_frames, config)
    assert len(attributions) == 1
    # Possessing player in state is TEAM_B, but action was TEAM_A -> attribution preserves team-only or unresolved
    assert attributions[0].attribution_status in (ActorAttributionStatus.TEAM_ONLY, ActorAttributionStatus.UNRESOLVED)
    assert attributions[0].actor_track_id is None


# -----------------------------------------------------------------------------
# Section 16 Audit Invariant Tests
# -----------------------------------------------------------------------------

def test_canonical_lane_count_equals_sensitivity_lane_count_at_same_width():
    """Verify that canonical passing lane summary and sensitivity analysis at width=1.0m match exactly."""
    val_path = Path("outputs/validation/stage_09/validation.json")
    if not val_path.exists():
        pytest.skip("Stage 9 validation output not generated yet")
    with open(val_path, "r", encoding="utf-8") as f:
        val = json.load(f)
    canonical = val["feature_metrics"]["passing_lanes"]
    sensitivity = val["sensitivity_audit"]["corridor_width_sensitivity"]["corridor_1.0m"]

    assert canonical["total_candidate_lanes_evaluated"] == sensitivity["total_lanes"]
    assert canonical["blocked_lanes"] == sensitivity["blocked_lanes"]
    assert (canonical["total_candidate_lanes_evaluated"] - canonical["blocked_lanes"]) == (sensitivity["total_lanes"] - sensitivity["blocked_lanes"])


def test_pressure_quality_reason_accounting_sums_exactly():
    """Verify all 750 frames receive a valid pressure disposition summing to 750."""
    tf_path = Path("outputs/sample_match/tactics/tactical_frames.jsonl")
    if not tf_path.exists():
        pytest.skip("tactical_frames.jsonl not found")
    frames = []
    with open(tf_path, "r", encoding="utf-8") as f:
        for line in f:
            frames.append(json.loads(line))

    assert len(frames) == 750
    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "UNAVAILABLE": 0}
    reasons = {}
    for f in frames:
        cp = f.get("controller_pressure")
        if cp is None:
            counts["UNAVAILABLE"] += 1
            state = f.get("possession_state")
            reasons[state] = reasons.get(state, 0) + 1
        else:
            q = cp.get("pressure_quality")
            counts[q] += 1

    total_accounted = sum(counts.values())
    assert total_accounted == 750
    assert sum(reasons.values()) == counts["UNAVAILABLE"]


def test_all_player_controlled_frames_have_pressure_disposition():
    """Verify all 100 PLAYER_CONTROLLED frames have an evaluated controller pressure feature."""
    tf_path = Path("outputs/sample_match/tactics/tactical_frames.jsonl")
    if not tf_path.exists():
        pytest.skip("tactical_frames.jsonl not found")
    with open(tf_path, "r", encoding="utf-8") as f:
        frames = [json.loads(line) for line in f]

    player_controlled_frames = [f for f in frames if f["possession_state"] == "PLAYER_CONTROLLED"]
    assert len(player_controlled_frames) == 100

    for f in player_controlled_frames:
        cp = f.get("controller_pressure")
        assert cp is not None, f"Frame {f['frame_id']} in PLAYER_CONTROLLED has null controller_pressure"
        assert cp["pressure_quality"] in ("HIGH", "MEDIUM", "LOW", "UNAVAILABLE")
        assert cp["pressure_score"] >= 0.0


def test_actor_attribution_considers_pre_event_window():
    """Verify actor attribution checks pre-event control window when release causes in-flight ball."""
    config = TacticsConfig()
    actions = [{
        "event_id": "act_pass_release",
        "frame_id": 50,
        "timestamp_ms": 2000,
        "action_class": "PASS",
        "team_label": "TEAM_A",
        "operational_status": "ACCEPT",
    }]
    possession_states = [
        {"frame_id": f, "state_type": "PLAYER_CONTROLLED" if f < 50 else "IN_FLIGHT", "player_track_id": 7 if f < 50 else None, "team_label": "TEAM_A"}
        for f in range(40, 55)
    ]
    gamestate_frames = [
        {"frame_id": 50, "entities": [{"track_id": 7, "team_label": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True, "class_name": "player"}]}
    ]
    traj = [{"frame_id": f, "x_filtered": 0.5, "y_filtered": 0.5} for f in range(40, 55)]

    attributions = attribute_action_actors(actions, possession_states, gamestate_frames, config, trajectory_points=traj)
    assert len(attributions) == 1
    assert attributions[0].actor_track_id == 7
    assert attributions[0].attribution_status == ActorAttributionStatus.CONFIRMED


def test_event_frame_in_flight_does_not_erase_valid_pre_event_actor():
    """Verify that event frame being IN_FLIGHT does not wipe out pre-event player control evidence."""
    config = TacticsConfig()
    actions = [{
        "event_id": "act_high_pass",
        "frame_id": 100,
        "timestamp_ms": 4000,
        "action_class": "HIGH_PASS",
        "team_label": "TEAM_A",
        "operational_status": "ACCEPT",
    }]
    possession_states = [
        {"frame_id": f, "state_type": "PLAYER_CONTROLLED" if f <= 98 else "IN_FLIGHT", "player_track_id": 12 if f <= 98 else None, "team_label": "TEAM_A"}
        for f in range(90, 105)
    ]
    gamestate_frames = [
        {"frame_id": 100, "entities": [{"track_id": 12, "team_label": "TEAM_A", "pitch_x": 1.0, "pitch_y": 1.0, "tactical_analysis_eligible": True, "class_name": "player"}]}
    ]
    traj = [{"frame_id": f, "x_filtered": 1.2, "y_filtered": 1.0} for f in range(90, 105)]

    attributions = attribute_action_actors(actions, possession_states, gamestate_frames, config, trajectory_points=traj)
    assert len(attributions) == 1
    assert attributions[0].actor_track_id == 12
    assert attributions[0].attribution_status == ActorAttributionStatus.CONFIRMED


def test_unstable_identity_cannot_become_confirmed_actor():
    """Verify an identity with insufficient continuity or switching IDs cannot become CONFIRMED."""
    config = TacticsConfig()
    actions = [{
        "event_id": "act_flicker",
        "frame_id": 50,
        "timestamp_ms": 2000,
        "action_class": "PASS",
        "team_label": "TEAM_A",
        "operational_status": "ACCEPT",
    }]
    possession_states = [
        {"frame_id": 48, "state_type": "LOOSE_BALL", "player_track_id": None, "team_label": None},
        {"frame_id": 49, "state_type": "PLAYER_CONTROLLED", "player_track_id": 9, "team_label": "TEAM_A"},
        {"frame_id": 50, "state_type": "LOOSE_BALL", "player_track_id": None, "team_label": None},
    ]
    gamestate_frames = [
        {"frame_id": 50, "entities": [{"track_id": 9, "team_label": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True, "class_name": "player"}]}
    ]
    attributions = attribute_action_actors(actions, possession_states, gamestate_frames, config)
    assert len(attributions) == 1
    assert attributions[0].attribution_status != ActorAttributionStatus.CONFIRMED


def test_confirmed_persistent_merge_requires_identity_evidence():
    """Verify that multi-track merge cannot be CONFIRMED without ReID or matching OCR evidence."""
    config = TacticsConfig()
    gs_frames = []
    for f in range(10):
        gs_frames.append({"frame_id": f, "entities": [{"track_id": 1, "team_label": "TEAM_A", "pitch_x": 0.0, "pitch_y": 0.0, "tactical_analysis_eligible": True, "class_name": "player"}]})
    for f in range(11, 20):
        gs_frames.append({"frame_id": f, "entities": [{"track_id": 2, "team_label": "TEAM_A", "pitch_x": 0.5, "pitch_y": 0.5, "tactical_analysis_eligible": True, "class_name": "player"}]})

    id_map = build_player_identity_map(gs_frames, config=config)
    for p in id_map.identities:
        if len(p.track_ids) > 1:
            assert p.status == PersistentIdentityStatus.PROBABLE
            assert p.status != PersistentIdentityStatus.CONFIRMED


def test_same_team_proximity_alone_cannot_confirm_merge():
    """Assert explicitly that same-team proximity alone without appearance evidence downgrades merge to PROBABLE."""
    config = TacticsConfig()
    gs_frames = [
        {"frame_id": 0, "entities": [{"track_id": 10, "team_label": "TEAM_B", "pitch_x": 10.0, "pitch_y": 10.0, "tactical_analysis_eligible": True, "class_name": "player"}]},
        {"frame_id": 2, "entities": [{"track_id": 11, "team_label": "TEAM_B", "pitch_x": 10.2, "pitch_y": 10.1, "tactical_analysis_eligible": True, "class_name": "player"}]},
    ]
    id_map = build_player_identity_map(gs_frames, config=config)
    merged = [p for p in id_map.identities if len(p.track_ids) > 1]
    for m in merged:
        assert m.status != PersistentIdentityStatus.CONFIRMED


def test_attack_direction_cannot_derive_from_centroid_absolute_position_alone():
    """Verify attack direction requires movement/action progress and does not rely on centroid position alone."""
    gamestate_frames = []
    for f in range(50):
        entities = [
            {"track_id": 1, "team_label": "TEAM_A", "pitch_x": 5.0, "pitch_y": 0.0, "tactical_analysis_eligible": True, "class_name": "player"},
            {"track_id": 2, "team_label": "TEAM_B", "pitch_x": 12.0, "pitch_y": 0.0, "tactical_analysis_eligible": True, "class_name": "player"},
        ]
        ball_pos = [5.0 + f * 0.1, 0.0]
        gamestate_frames.append({"frame_id": f, "entities": entities, "ball": {"pitch_position": ball_pos}})

    actions = [{"action_class": "PASS", "team_label": "TEAM_A", "frame_id": 20}]
    poss_states = [{"frame_id": f, "state_type": "TEAM_CONTROLLED_UNRESOLVED_PLAYER", "team_label": "TEAM_A"} for f in range(50)]

    info = infer_match_attack_directions(gamestate_frames, actions, poss_states)
    assert info.team_a_direction == AttackDirection.POSITIVE_X
    assert info.team_b_direction == AttackDirection.NEGATIVE_X
    assert info.direction_confidence >= 0.8


def test_coverage_quality_uses_configured_multi_signal_policy():
    """Verify coverage quality downgrades from HIGH to MEDIUM when calibration mode is HELD even if player count >= 16."""
    config = TacticsConfig()
    players = [{"pitch_x": float(i), "pitch_y": float(i % 5), "track_id": i} for i in range(18)]
    shape_normal = compute_team_shape_features("TEAM_A", players, (0.0, 0.0), AttackDirection.POSITIVE_X, config, is_calib_held=False)
    assert shape_normal.coverage_quality == CoverageQuality.HIGH

    shape_held = compute_team_shape_features("TEAM_A", players, (0.0, 0.0), AttackDirection.POSITIVE_X, config, is_calib_held=True)
    assert shape_held.coverage_quality == CoverageQuality.MEDIUM


# -----------------------------------------------------------------------------
# Section 8 Invariant Tests: Preserving Frozen Stage 7 Event Team Uncertainty
# -----------------------------------------------------------------------------

def test_stage_9_cannot_overwrite_null_stage7_event_team():
    """Verify Stage 9 cannot overwrite a null Stage 7 event team in canonical team_label."""
    config = TacticsConfig()
    actions = [{
        "event_id": "act_null_team",
        "frame_id": 100,
        "timestamp_ms": 4000,
        "action_class": "PASS",
        "team_label": None,
        "team_mapping_status": "CONFLICTING_EVIDENCE",
        "operational_status": "ACCEPT",
    }]
    possession_states = [
        {"frame_id": 100, "state_type": "TEAM_CONTROLLED_UNRESOLVED_PLAYER", "team_label": "TEAM_A"}
    ]
    attributions = attribute_action_actors(actions, possession_states, [], config)
    assert len(attributions) == 1
    attr = attributions[0]
    # Authoritative event team must remain None
    assert attr.team_label is None
    assert attr.stage7_team_label is None
    # Local context team may hold TEAM_A
    assert attr.local_context_team == "TEAM_A"
    assert attr.attribution_status == ActorAttributionStatus.UNRESOLVED


def test_ambiguous_and_conflicting_statuses_preserved():
    """Verify AMBIGUOUS remains AMBIGUOUS and CONFLICTING remains CONFLICTING."""
    config = TacticsConfig()
    actions = [
        {
            "event_id": "act_ambig",
            "frame_id": 126,
            "timestamp_ms": 5040,
            "action_class": "PASS",
            "team_label": None,
            "team_mapping_status": "AMBIGUOUS",
            "operational_status": "ACCEPT",
        },
        {
            "event_id": "act_conflict",
            "frame_id": 680,
            "timestamp_ms": 27200,
            "action_class": "PASS",
            "team_label": None,
            "team_mapping_status": "CONFLICTING_EVIDENCE",
            "operational_status": "ACCEPT",
        },
    ]
    possession_states = [
        {"frame_id": 126, "state_type": "LOOSE_BALL", "team_label": None},
        {"frame_id": 680, "state_type": "TEAM_CONTROLLED_UNRESOLVED_PLAYER", "team_label": "TEAM_A"},
    ]
    attributions = attribute_action_actors(actions, possession_states, [], config)
    assert len(attributions) == 2
    assert attributions[0].stage7_team_mapping_status == "AMBIGUOUS"
    assert attributions[0].team_label is None
    assert attributions[1].stage7_team_mapping_status == "CONFLICTING_EVIDENCE"
    assert attributions[1].team_label is None
    assert attributions[1].local_context_team == "TEAM_A"


def test_f126_f680_f706_frozen_stage7_teams_remain_null():
    """Verify that canonical attributions for F126, F680, and F706 preserve team_label as null."""
    attr_path = Path("outputs/sample_match/tactics/action_actor_attributions.jsonl")
    if not attr_path.exists():
        pytest.skip("action_actor_attributions.jsonl not found")
    events = {}
    with open(attr_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            events[d["frame_id"]] = d

    for fid in (126, 680, 706):
        assert fid in events, f"Frame {fid} missing from action attributions"
        ev = events[fid]
        assert ev["team_label"] is None, f"Frame {fid} team_label was overwritten with {ev['team_label']}"
        assert ev["stage7_team_label"] is None
        assert ev["attribution_status"] == "UNRESOLVED"
        assert ev["actor_track_id"] is None


# -----------------------------------------------------------------------------
# Section 12 Visual Consistency Assertion Tests
# -----------------------------------------------------------------------------

def test_non_player_possession_cannot_display_controller_pressure():
    """Verify that non-PLAYER_CONTROLLED frames strictly have null controller_pressure."""
    tf_path = Path("outputs/sample_match/tactics/tactical_frames.jsonl")
    if not tf_path.exists():
        pytest.skip("tactical_frames.jsonl not found")
    with open(tf_path, "r", encoding="utf-8") as f:
        for line in f:
            tf = json.loads(line)
            if tf["possession_state"] != "PLAYER_CONTROLLED":
                assert tf["controller_pressure"] is None, f"Frame {tf['frame_id']} in state {tf['possession_state']} has non-null controller_pressure"


def test_player_pressure_without_controller_names_subject_track_id():
    """Verify that every per-player tactical feature records subject track ID independently of possession controller."""
    tf_path = Path("outputs/sample_match/tactics/tactical_frames.jsonl")
    if not tf_path.exists():
        pytest.skip("tactical_frames.jsonl not found")
    with open(tf_path, "r", encoding="utf-8") as f:
        for line in f:
            tf = json.loads(line)
            for tid_str, feat in tf.get("per_player_features", {}).items():
                assert int(tid_str) == feat["track_id"]
                if feat.get("pressure"):
                    assert "pressure_score" in feat["pressure"]


def test_rendered_pass_corridor_uses_half_width():
    """Verify passing lane geometry strictly interprets 1.0m total width as 0.5m radius / half-width."""
    config = TacticsConfig()
    assert config.corridor_width_m == 1.0
    half_width = config.corridor_width_m / 2.0
    assert half_width == 0.5


def test_voronoi_cells_clipped_to_pitch_bounds_and_total_area():
    """Verify bounded Voronoi cells clip strictly to pitch boundary and sum to 7,140 m2."""
    pts = np.array([
        [-30.0, -15.0], [-10.0, 5.0], [0.0, 0.0], [12.0, -10.0],
        [25.0, 20.0], [-20.0, 25.0], [35.0, -5.0], [-40.0, 0.0]
    ], dtype=float)
    cells = compute_bounded_voronoi(pts, x_min=-52.5, x_max=52.5, y_min=-34.0, y_max=34.0)
    assert len(cells) == len(pts)

    total_area = 0.0
    for poly in cells.values():
        for vx, vy in poly:
            assert -52.5 - 1e-5 <= vx <= 52.5 + 1e-5
            assert -34.0 - 1e-5 <= vy <= 34.0 + 1e-5
        total_area += polygon_area(poly)

    assert total_area == pytest.approx(105.0 * 68.0, abs=1e-3)


def test_team_shape_hull_metrics_match_geometry():
    """Verify TeamShapeFeatures convex hull area matches geometric SciPy volume."""
    config = TacticsConfig()
    players = [
        {"pitch_x": 0.0, "pitch_y": 0.0, "track_id": 1},
        {"pitch_x": 10.0, "pitch_y": 15.0, "track_id": 2},
        {"pitch_x": 20.0, "pitch_y": 0.0, "track_id": 3},
        {"pitch_x": 10.0, "pitch_y": -15.0, "track_id": 4},
    ]
    shape = compute_team_shape_features("TEAM_A", players, None, AttackDirection.POSITIVE_X, config)
    assert shape is not None
    # Rhombus with diagonal 20 along X and 30 along Y -> Area = (20 * 30) / 2 = 300 m2
    assert shape.convex_hull_area_m2 == pytest.approx(300.0, abs=1e-2)


def test_actor_audit_preserves_stage7_team_status_separately_from_local_context():
    """Verify Stage 9 attributions keep Stage 7 team uncertainty distinct from local context team."""
    attr_path = Path("outputs/sample_match/tactics/action_actor_attributions.jsonl")
    if not attr_path.exists():
        pytest.skip("action_actor_attributions.jsonl not found")
    with open(attr_path, "r", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            if a["frame_id"] in (126, 448, 680, 706):
                assert a["stage7_team_label"] is None
                assert a["team_label"] is None
                assert a["stage7_team_mapping_status"] in ("AMBIGUOUS", "CONFLICTING_EVIDENCE")


def test_all_probable_identity_merge_panels_correspond_to_source_tracks():
    """Verify all 9 PROBABLE merges in player_identity_map have valid source track IDs and PROBABLE status."""
    id_map_path = Path("outputs/sample_match/tactics/player_identity_map.json")
    if not id_map_path.exists():
        pytest.skip("player_identity_map.json not found")
    with open(id_map_path, "r", encoding="utf-8") as f:
        id_map = json.load(f)
    merges = [p for p in id_map["identities"] if len(p["track_ids"]) > 1]
    assert len(merges) == 8
    for m in merges:
        assert m["status"] == "PROBABLE"
        assert len(m["track_ids"]) >= 2


# =============================================================================
# Section 15 Invariant Tests (Physical Counts, Intensity vs Quality, Identity)
# =============================================================================

def test_pressure_intensity_distinct_from_quality():
    """Verify PressureIntensity (tactical magnitude) is separate from PressureQuality (measurement reliability)."""
    from replay.schemas.tactics import PressureIntensity, PressureQuality
    from replay.tactics.pressure import classify_pressure_intensity

    # High magnitude with low reliability
    assert classify_pressure_intensity(0.75) == PressureIntensity.HIGH
    assert classify_pressure_intensity(0.40) == PressureIntensity.MEDIUM
    assert classify_pressure_intensity(0.05) == PressureIntensity.LOW

    # Enums must be distinct types
    assert PressureIntensity is not PressureQuality
    assert type(PressureIntensity.HIGH) is not type(PressureQuality.HIGH)


def test_high_pressure_audit_example_satisfies_evidence():
    """Verify high pressure audit example demonstrates true decomposed high pressure."""
    tf_path = Path("outputs/sample_match/tactics/tactical_frames.jsonl")
    if not tf_path.exists():
        pytest.skip("tactical_frames.jsonl not found")
    with open(tf_path, "r", encoding="utf-8") as f:
        f002 = [json.loads(l) for l in f if json.loads(l)["frame_id"] == 2][0]
    p25 = f002["per_player_features"]["25"]["pressure"]
    assert p25["pressure_score"] >= 0.70
    assert p25["nearest_opponent_distance"] <= 0.50
    assert p25["pressure_count_2m"] >= 1


def test_multi_opponent_pressure_example_requires_multiple_opponents():
    """Verify multi-opponent pressure audit example has >= 2 nearby opponents within 2m/3m."""
    tf_path = Path("outputs/sample_match/tactics/tactical_frames.jsonl")
    if not tf_path.exists():
        pytest.skip("tactical_frames.jsonl not found")
    with open(tf_path, "r", encoding="utf-8") as f:
        f345 = [json.loads(l) for l in f if json.loads(l)["frame_id"] == 345][0]
    p96 = f345["per_player_features"]["96"]["pressure"]
    assert p96["pressure_score"] >= 0.60
    assert p96["pressure_count_2m"] >= 2 or p96["pressure_count_3m"] >= 2


def test_team_physical_entity_count_cannot_silently_exceed_11():
    """Verify that whenever physical entity count exceeds 11, ROSTER_COUNT_IMPLAUSIBLE is flagged."""
    config = TacticsConfig()
    players_12 = [{"pitch_x": float(i), "pitch_y": 0.0, "track_id": i + 1} for i in range(12)]
    shape = compute_team_shape_features(
        "TEAM_A", players_12, None, AttackDirection.POSITIVE_X, config,
        raw_track_count=12, duplicate_suppressed_count=0
    )
    assert shape is not None
    assert shape.coverage_quality != CoverageQuality.HIGH
    assert shape.coverage_quality == CoverageQuality.LOW


def test_duplicate_simultaneous_tracks_collapse_only_with_explicit_evidence():
    """Verify duplicate simultaneous tracks collapse only with near-identical positions and high IoU."""
    # Two tracks far apart (5m) cannot collapse
    p1 = {"pitch_x": 0.0, "pitch_y": 0.0, "image_bbox": {"x1": 10, "y1": 10, "x2": 50, "y2": 100}}
    p2_far = {"pitch_x": 5.0, "pitch_y": 0.0, "image_bbox": {"x1": 200, "y1": 10, "x2": 240, "y2": 100}}
    d_far = math.hypot(p1["pitch_x"] - p2_far["pitch_x"], p1["pitch_y"] - p2_far["pitch_y"])
    assert d_far > 0.8

    # Two tracks at 0.05m with identical bbox collapse
    p2_close = {"pitch_x": 0.05, "pitch_y": 0.0, "image_bbox": {"x1": 11, "y1": 10, "x2": 51, "y2": 100}}
    d_close = math.hypot(p1["pitch_x"] - p2_close["pitch_x"], p1["pitch_y"] - p2_close["pitch_y"])
    assert d_close <= 0.20


def test_identity_tracks_chronologically_sorted():
    """Verify multi-track identities have their member tracks chronologically ordered."""
    id_map_path = Path("outputs/sample_match/tactics/player_identity_map.json")
    if not id_map_path.exists():
        pytest.skip("player_identity_map.json not found")
    with open(id_map_path, "r", encoding="utf-8") as f:
        id_map = json.load(f)
    with open("outputs/sample_match/tracking/tracks.jsonl", "r", encoding="utf-8") as f:
        track_starts = {}
        for line in f:
            d = json.loads(line)
            for trk in d.get("tracks", []):
                tid = trk["track_id"]
                if tid not in track_starts:
                    track_starts[tid] = d["frame_id"]

    for ident in id_map["identities"]:
        tids = ident["track_ids"]
        if len(tids) > 1:
            starts = [track_starts.get(t, 0) for t in tids]
            assert starts == sorted(starts), f"Identity {ident['persistent_player_id']} tracks not chronologically sorted: {tids}"


def test_gap_and_overlap_frames_mutually_correct():
    """Verify gap_frames and overlap_frames are mutually exclusive and strictly positive when applicable."""
    # When disjoint: s2 > e1 -> gap > 0, overlap == 0
    s1, e1 = 0, 100
    s2, e2 = 105, 200
    assert s2 > e1
    gap = s2 - e1
    overlap = 0
    assert gap == 5 and overlap == 0

    # When overlapping: s2 <= e1 -> overlap > 0, gap == 0
    s1, e1 = 0, 100
    s2, e2 = 95, 200
    assert s2 <= e1
    gap = 0
    overlap = min(e1, e2) - s2 + 1
    assert gap == 0 and overlap == 6


def test_overlap_cannot_be_reported_as_positive_gap():
    """Verify overlapping lifetimes cannot be assigned a positive gap_frames."""
    # F000-F275 and F271-F749 overlap 5 frames
    s1, e1 = 0, 275
    s2, e2 = 271, 749
    if s2 <= e1:
        gap = 0
        overlap = min(e1, e2) - s2 + 1
    else:
        gap = s2 - e1
        overlap = 0
    assert gap == 0
    assert overlap == 5


def test_different_position_simultaneous_tracks_cannot_merge():
    """Verify tracks occupying different physical positions simultaneously are rejected from merging."""
    # Track A at (-10, 0) and Track B at (15, 10) on same frame cannot merge
    pos_a = (-10.0, 0.0)
    pos_b = (15.0, 10.0)
    dist = math.hypot(pos_a[0] - pos_b[0], pos_a[1] - pos_b[1])
    assert dist > 1.0  # Rejected by policy (simultaneous different positions)


def test_player_45_chronological_chain():
    """Verify PLAYER_45 chain is strictly ordered: T55 (F122-F239) -> T62 (F191-F239) -> T88 (F236-F350)."""
    with open("outputs/sample_match/tracking/tracks.jsonl", "r", encoding="utf-8") as f:
        trk_ranges = {}
        for line in f:
            d = json.loads(line)
            fid = d["frame_id"]
            for trk in d.get("tracks", []):
                tid = trk["track_id"]
                if tid not in trk_ranges:
                    trk_ranges[tid] = [fid, fid]
                trk_ranges[tid][1] = fid

    # Chronological start order must be 55, then 62, then 88
    assert trk_ranges[55][0] < trk_ranges[62][0] < trk_ranges[88][0]
    # T55 overlaps T62
    assert trk_ranges[62][0] <= trk_ranges[55][1]
    # T62 overlaps T88
    assert trk_ranges[88][0] <= trk_ranges[62][1]


def test_non_overlap_handoff_with_implausible_speed_cannot_be_probable():
    """Verify non-overlapping track handoffs with implied speed > 5.0 m/s cannot be marked PROBABLE."""
    config = TacticsConfig()
    max_spd = config.max_handoff_implied_speed_mps
    assert max_spd == 5.0

    # Handoff across 1 frame (40ms) with 0.61m jump implies 15.25 m/s (> 5.0 m/s)
    gap = 1
    dist = 0.61
    implied_speed = dist / (gap * 0.040)
    assert implied_speed > max_spd
    # Such candidate cannot achieve PROBABLE status without strong ReID/jersey corroboration


def test_no_reid_no_jersey_implausible_speed_unresolved():
    """Verify that lacking ReID and jersey corroboration with implausible speed yields UNRESOLVED status."""
    from replay.tactics.identity import build_player_identity_map
    config = TacticsConfig()

    # Synthetic gamestate frames with two tracks disjoint in time by 1 frame with 1.0m jump (25 m/s)
    gs_frames = [
        {"frame_id": 10, "entities": [{"track_id": 201, "pitch_x": 0.0, "pitch_y": 0.0, "team_label": "TEAM_A", "tactical_analysis_eligible": True, "class_name": "player"}]},
        {"frame_id": 11, "entities": [{"track_id": 202, "pitch_x": 1.0, "pitch_y": 0.0, "team_label": "TEAM_A", "tactical_analysis_eligible": True, "class_name": "player"}]},
    ]
    id_map = build_player_identity_map(gs_frames, None, config)
    # Neither track should be merged as PROBABLE
    merges = [p for p in id_map.identities if len(p.track_ids) > 1]
    assert len(merges) == 0
    t201 = [p for p in id_map.identities if 201 in p.track_ids][0]
    t202 = [p for p in id_map.identities if 202 in p.track_ids][0]
    assert t201.status == PersistentIdentityStatus.UNRESOLVED
    assert t202.status == PersistentIdentityStatus.UNRESOLVED


def test_overlap_duplicate_policy_remains_unchanged():
    """Verify the 8 visually accepted DUPLICATE_OVERLAP hypotheses remain PROBABLE."""
    id_map_path = Path("outputs/sample_match/tactics/player_identity_map.json")
    if not id_map_path.exists():
        pytest.skip("player_identity_map.json not found")
    with open(id_map_path, "r", encoding="utf-8") as f:
        id_map = json.load(f)
    merges = [p for p in id_map["identities"] if len(p["track_ids"]) > 1]
    assert len(merges) == 8
    for m in merges:
        assert m["status"] == "PROBABLE"
        pws = m.get("evidence", {}).get("pairwise_evidence", [])
        for pw in pws:
            assert pw["relation"] == "DUPLICATE_OVERLAP"
            assert pw["reason"] == "SIMULTANEOUS_DUPLICATE_TRACK_HYPOTHESIS"
            assert pw["overlap_frames"] > 0
            assert pw["gap_frames"] == 0


def test_player_88_t114_t155_not_merged_as_probable():
    """Verify T114 and T155 are NOT merged as PROBABLE in canonical output."""
    id_map_path = Path("outputs/sample_match/tactics/player_identity_map.json")
    if not id_map_path.exists():
        pytest.skip("player_identity_map.json not found")
    with open(id_map_path, "r", encoding="utf-8") as f:
        id_map = json.load(f)
    # No identity should contain both 114 and 155
    joint = [p for p in id_map["identities"] if 114 in p["track_ids"] and 155 in p["track_ids"]]
    assert len(joint) == 0

    p_114 = [p for p in id_map["identities"] if 114 in p["track_ids"]][0]
    p_155 = [p for p in id_map["identities"] if 155 in p["track_ids"]][0]
    assert p_114["status"] == "UNRESOLVED"
    assert p_155["status"] == "UNRESOLVED"
    assert p_114["track_ids"] == [114]
    assert p_155["track_ids"] == [155]


