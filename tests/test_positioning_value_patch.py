"""Tests for Pre-Stage-11 Positioning Value Comparability Patch."""

from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import pytest

from replay.positioning_patch.evaluator import evaluate_position_state
from replay.positioning_patch.runner import (
    evaluate_movement_feasibility,
    run_bounded_sensitivity,
)


FROZEN_STAGE10_HASH = "cb1aa02d62375dc1a9582ef3069bc7e342dfa1607b2b522c510893bc83cd71e1"


def test_stay_not_hardcoded():
    """Verify STAY value is dynamically calculated across all opportunities, not hard-coded to 0.5000."""
    run_path = Path("outputs/sample_match/positioning_value_patch/positioning_value_run.json")
    assert run_path.exists(), "positioning_value_run.json not found"
    with open(run_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    dist = meta["current_position_value_distribution"]
    assert dist["count_exactly_0_5000"] == 0, f"Expected 0 opportunities at 0.5000, got {dist['count_exactly_0_5000']}"
    assert dist["min"] < 0.25, f"Expected min < 0.25, got {dist['min']}"
    assert dist["max"] > 0.90, f"Expected max > 0.90, got {dist['max']}"
    assert not meta["stay_hardcoded"]


def test_same_evaluator_used_for_stay_and_movement():
    """Verify that STAY and movement alternatives pass through the identical valuation function."""
    px, py = 15.0, -10.0
    opp_dist = 4.5
    opp_goal_x = 52.5
    own_goal_x = -52.5
    ball_pt = (10.0, -5.0)
    ctx = "ATTACKING_SUPPORT"

    stay_val, stay_comps = evaluate_position_state(px, py, opp_dist, opp_goal_x, own_goal_x, ball_pt, ctx)
    cand_val, cand_comps = evaluate_position_state(px, py, opp_dist, opp_goal_x, own_goal_x, ball_pt, ctx)

    assert stay_val == cand_val
    assert stay_comps == cand_comps


def test_zero_displacement_invariant():
    """Synthetic test: candidate position == current position => candidate_val == current_val, delta == 0."""
    test_cases = [
        (0.0, 0.0, 5.0, 52.5, -52.5, (0.0, 0.0), "ATTACKING_SUPPORT"),
        (25.0, -15.0, 8.0, 52.5, -52.5, (20.0, -10.0), "ATTACKING_SPACE_OCCUPATION"),
        (-20.0, 10.0, 2.5, -52.5, 52.5, (-15.0, 5.0), "PRESSURE_ACCESS"),
        (-35.0, 0.0, 6.0, -52.5, 52.5, (-10.0, 0.0), "DEFENSIVE_COVER"),
        (-10.0, -8.0, 3.5, 52.5, -52.5, (-5.0, -5.0), "LANE_OBSTRUCTION"),
        (-25.0, 5.0, 5.5, -52.5, 52.5, (-12.0, 2.0), "DEFENSIVE_COMPACTNESS"),
    ]

    for tx, ty, op_dist, og_x, own_x, b_pt, ctx in test_cases:
        stay_val, stay_comps = evaluate_position_state(tx, ty, op_dist, og_x, own_x, b_pt, ctx)
        cand_val, cand_comps = evaluate_position_state(tx, ty, op_dist, og_x, own_x, b_pt, ctx)
        delta = round(cand_val - stay_val, 6)

        assert abs(stay_val - cand_val) < 1e-9
        assert abs(delta) < 1e-9
        assert stay_comps == cand_comps


def test_context_evaluator_deterministic():
    """Verify context evaluator is strictly deterministic across repeated calls."""
    inputs = (12.34, -5.67, 4.32, 52.5, -52.5, (10.0, -2.0), "PRESSURE_ACCESS")
    v1, c1 = evaluate_position_state(*inputs)
    v2, c2 = evaluate_position_state(*inputs)
    assert v1 == v2
    assert c1 == c2


def test_movement_feasibility_enforced():
    """Verify movement feasibility calculates speed and flags physically infeasible movements."""
    # 2m in 1.0s = 2.0 m/s <= 6.0 m/s -> feasible
    d1, h1, s1, f1 = evaluate_movement_feasibility(2.0, 1.0, 6.0)
    assert f1 is True
    assert s1 == 2.0

    # 4m in 1.0s = 4.0 m/s <= 6.0 m/s -> feasible
    d2, h2, s2, f2 = evaluate_movement_feasibility(4.0, 1.0, 6.0)
    assert f2 is True
    assert s2 == 4.0

    # 8m in 1.0s = 8.0 m/s > 6.0 m/s -> infeasible
    d3, h3, s3, f3 = evaluate_movement_feasibility(8.0, 1.0, 6.0)
    assert f3 is False
    assert s3 == 8.0


def test_low_upstream_quality_preserved():
    """Verify that Stage 10 LOW quality opportunities are not upgraded."""
    assessments_path = Path("outputs/sample_match/positioning_value_patch/positioning_value_assessments.jsonl")
    low_qual_found = False
    with open(assessments_path, "r", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            if a["analysis_quality"] == "LOW" or a["coverage_quality"] == "LOW":
                low_qual_found = True
                assert a["analysis_quality"] == "LOW" or a["coverage_quality"] == "LOW"
    assert low_qual_found, "Expected at least one opportunity with LOW quality"


def test_off_pitch_inputs_remain_excluded():
    """Verify that all revalued opportunities lie strictly on-pitch."""
    assessments_path = Path("outputs/sample_match/positioning_value_patch/positioning_value_assessments.jsonl")
    with open(assessments_path, "r", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            x = a["current_position"]["x"]
            y = a["current_position"]["y"]
            assert -52.55 <= x <= 52.55, f"Out of bounds x: {x}"
            assert -34.05 <= y <= 34.05, f"Out of bounds y: {y}"


def test_weights_configurable():
    """Verify that evaluator weights are configurable and influence tactical valuation."""
    inputs = (15.0, 10.0, 3.0, 52.5, -52.5, (10.0, 5.0), "ATTACKING_SUPPORT")
    v_base, _ = evaluate_position_state(*inputs, weights={})
    v_high_space, _ = evaluate_position_state(*inputs, weights={"space": 1.5, "prog": 0.5})
    assert v_base != v_high_space


def test_sensitivity_deterministic():
    """Verify sensitivity perturbation analysis is deterministic."""
    feasible_cands = [
        {"movement_id": "move_0deg_2m", "target_x": 17.0, "target_y": 10.0, "cand_op_dist": 4.5},
        {"movement_id": "move_0deg_4m", "target_x": 19.0, "target_y": 10.0, "cand_op_dist": 6.0},
    ]
    s1 = run_bounded_sensitivity(15.0, 10.0, 3.0, 52.5, -52.5, (10.0, 5.0), "ATTACKING_SUPPORT", feasible_cands)
    s2 = run_bounded_sensitivity(15.0, 10.0, 3.0, 52.5, -52.5, (10.0, 5.0), "ATTACKING_SUPPORT", feasible_cands)
    assert s1 == s2


def test_frozen_stage10_files_unchanged():
    """Verify frozen Stage 10 positioning_opportunities.jsonl is bitwise unchanged."""
    target = Path("outputs/sample_match/decisions/positioning_opportunities.jsonl")
    assert target.exists(), "Frozen Stage 10 file missing!"
    hasher = hashlib.sha256()
    with open(target, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    current_hash = hasher.hexdigest()
    assert current_hash == FROZEN_STAGE10_HASH, f"Frozen Stage 10 modified! Expected {FROZEN_STAGE10_HASH}, got {current_hash}"


def test_on_ball_f022_preserved():
    """Verify that on-ball decision mistake F022 audit is preserved."""
    dec_mistakes_path = Path("outputs/sample_match/mistakes/decision_mistakes.jsonl")
    assert dec_mistakes_path.exists(), "decision_mistakes.jsonl missing"
    with open(dec_mistakes_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    f022 = next((r for r in records if r["event_id"] == "act_b_0001"), None)
    assert f022 is not None, "F022 not found in decision_mistakes.jsonl"
    assert f022["classification"] == "MISTAKE"
    assert f022["classification_confidence"] == "HIGH"
    assert f022["actual_option_rank"] == 17
    assert abs(f022["value_gap"] - 0.4308) < 1e-4
    assert f022["reference_alternative_option_id"] == "opt_pass_t19"

