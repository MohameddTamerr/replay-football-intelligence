"""Tests for Stage 11: Tactical Mistake Detection."""

import copy
import json
from pathlib import Path
import pytest

from replay.mistakes.config import MistakeConfig
from replay.mistakes.decision_classifier import (
    audit_family_scales,
    classify_decision_opportunity,
    evaluate_weight_sensitivity,
)
from replay.mistakes.positioning_classifier import (
    classify_positioning_opportunity,
    cluster_positioning_episodes,
    determine_positioning_context,
)
from replay.mistakes.runner import run_stage11_mistake_pipeline
from replay.mistakes.schemas import (
    DecisionMistakeRecord,
    MistakeAssessment,
    MistakeClassification,
    MistakeConfidence,
    MistakeRunSummary,
    MistakeSeverity,
    PositioningContextType,
    PositioningMistakeEpisode,
    PositioningMistakeRecord,
)


# ==============================================================================
# 1. SCHEMA VALIDATION TESTS
# ==============================================================================

def test_decision_mistake_record_schema():
    """Verify DecisionMistakeRecord schema and serialization."""
    rec = DecisionMistakeRecord(
        mistake_id="d_mistake_001",
        event_id="act_001",
        decision_id="dec_001",
        frame_id=10,
        timestamp_ms=400,
        actor_track_id=30,
        action_class="DRIVE",
        actual_option_id="opt_carry_sector_4",
        actual_option_value=-0.0725,
        actual_option_rank=17,
        reference_alternative_option_id="opt_pass_t19",
        reference_alternative_value=0.3583,
        value_gap=0.4308,
        classification=MistakeClassification.MISTAKE,
        classification_confidence=MistakeConfidence.HIGH,
        severity=MistakeSeverity.MAJOR,
        analysis_quality="HIGH",
        ball_reliability="TRUSTED_OBSERVED",
        coverage_quality="HIGH",
    )
    data = json.loads(rec.model_dump_json())
    assert data["mistake_id"] == "d_mistake_001"
    assert data["classification"] == "MISTAKE"
    assert data["classification_confidence"] == "HIGH"
    assert data["severity"] == "MAJOR"


def test_positioning_mistake_record_schema():
    """Verify PositioningMistakeRecord schema and serialization."""
    rec = PositioningMistakeRecord(
        mistake_id="pos_mistake_001",
        opportunity_id="pos_opp_001",
        frame_id=20,
        timestamp_ms=800,
        track_id=4,
        context_type=PositioningContextType.ATTACKING_SUPPORT,
        current_position={"x": 10.0, "y": 5.0},
        current_position_value=0.50,
        reference_alternative_position={"x": 12.0, "y": 5.0},
        reference_alternative_value=0.68,
        value_gap=0.18,
        classification=MistakeClassification.POSSIBLE_MISTAKE,
        classification_confidence=MistakeConfidence.MEDIUM,
        analysis_quality="HIGH",
        coverage_quality="HIGH",
        ball_reliability="TRUSTED",
    )
    data = json.loads(rec.model_dump_json())
    assert data["mistake_id"] == "pos_mistake_001"
    assert data["context_type"] == "ATTACKING_SUPPORT"
    assert data["classification"] == "POSSIBLE_MISTAKE"


def test_positioning_mistake_episode_schema():
    """Verify PositioningMistakeEpisode schema and serialization."""
    ep = PositioningMistakeEpisode(
        episode_id="pos_ep_0001",
        track_id=4,
        start_frame=10,
        end_frame=30,
        duration_s=0.80,
        num_samples=5,
        peak_gap=0.22,
        median_gap=0.19,
        context_type=PositioningContextType.ATTACKING_SPACE_OCCUPATION,
        representative_frame=20,
        current_position={"x": 10.0, "y": 5.0},
        current_position_value=0.50,
        reference_alternative_position={"x": 14.0, "y": 5.0},
        reference_alternative_value=0.72,
        classification=MistakeClassification.MISTAKE,
        confidence=MistakeConfidence.HIGH,
        coverage_quality="HIGH",
    )
    data = json.loads(ep.model_dump_json())
    assert data["episode_id"] == "pos_ep_0001"
    assert data["duration_s"] == 0.80
    assert data["classification"] == "MISTAKE"


# ==============================================================================
# 2. SYNTHETIC TESTS (SECTION 48-58)
# ==============================================================================

def test_outcome_independence_synthetic():
    """Test 48: Outcome independence - identical classification whether outcome succeeds or fails."""
    config = MistakeConfig()
    base_opp = {
        "event_id": "test_ev_01",
        "decision_id": "test_dec_01",
        "event_peak_frame": 100,
        "decision_frame": 95,
        "actor_track_id": 10,
        "stage7_action_class": "PASS",
        "decision_scope": "PLAYER_LEVEL",
        "actual_option_id": "opt_bad",
        "actual_option_value": -0.10,
        "actual_option_rank": 5,
        "highest_available_option_value": 0.60,
        "value_gap": 0.70,
        "actual_assessment_status": "CONFIRMED",
        "decision_analysis_quality": "HIGH",
        "ball_reliability_status": "TRUSTED_OBSERVED",
        "coverage_quality": "HIGH",
        "candidate_options": [
            {"option_id": "opt_bad", "option_family": "CARRY", "option_value_score": -0.10, "progression_value": -0.05, "boundary_penalty": -0.15},
            {"option_id": "opt_good", "option_family": "PASS", "option_value_score": 0.60, "progression_value": 0.40, "goal_access_value": 0.20},
            {"option_id": "opt_mid", "option_family": "PASS", "option_value_score": 0.40, "progression_value": 0.30, "goal_access_value": 0.10},
        ],
    }
    
    # Case A: outcome succeeds (retention)
    opp_a = copy.deepcopy(base_opp)
    opp_a["realized_outcome"] = {"possession_retained": True, "turnover": False}
    rec_a, _ = classify_decision_opportunity(opp_a, config)
    
    # Case B: outcome fails (turnover)
    opp_b = copy.deepcopy(base_opp)
    opp_b["realized_outcome"] = {"possession_retained": False, "turnover": True}
    rec_b, _ = classify_decision_opportunity(opp_b, config)
    
    # Case C: outcome hidden entirely
    rec_c, _ = classify_decision_opportunity(copy.deepcopy(base_opp), config, hide_realized_outcome=True)
    
    assert rec_a.classification == rec_b.classification == rec_c.classification == MistakeClassification.MISTAKE
    assert rec_a.classification_confidence == rec_b.classification_confidence == rec_c.classification_confidence
    assert rec_a.value_gap == rec_b.value_gap == rec_c.value_gap


def test_small_value_gap_synthetic():
    """Test 49: Small value gap (0.50 vs 0.52) yields NO_CLEAR_MISTAKE, not MISTAKE."""
    config = MistakeConfig()
    opp = {
        "event_id": "test_ev_02",
        "decision_id": "test_dec_02",
        "event_peak_frame": 50,
        "decision_frame": 50,
        "actor_track_id": 10,
        "stage7_action_class": "PASS",
        "decision_scope": "PLAYER_LEVEL",
        "actual_option_id": "opt_1",
        "actual_option_value": 0.50,
        "actual_option_rank": 2,
        "highest_available_option_value": 0.52,
        "value_gap": 0.02,
        "actual_assessment_status": "CONFIRMED",
        "decision_analysis_quality": "HIGH",
        "ball_reliability_status": "TRUSTED_OBSERVED",
        "coverage_quality": "HIGH",
        "candidate_options": [
            {"option_id": "opt_1", "option_family": "PASS", "option_value_score": 0.50},
            {"option_id": "opt_2", "option_family": "PASS", "option_value_score": 0.52},
        ],
    }
    rec, assess = classify_decision_opportunity(opp, config)
    assert rec.classification == MistakeClassification.NO_CLEAR_MISTAKE
    assert assess.classification == MistakeClassification.NO_CLEAR_MISTAKE


def test_large_robust_gap_synthetic():
    """Test 50: Large robust gap with high-quality inputs yields MISTAKE."""
    config = MistakeConfig()
    opp = {
        "event_id": "test_ev_03",
        "decision_id": "test_dec_03",
        "event_peak_frame": 50,
        "decision_frame": 50,
        "actor_track_id": 10,
        "stage7_action_class": "DRIVE",
        "decision_scope": "PLAYER_LEVEL",
        "actual_option_id": "opt_actual",
        "actual_option_value": -0.05,
        "actual_option_rank": 8,
        "highest_available_option_value": 0.40,
        "value_gap": 0.45,
        "actual_assessment_status": "CONFIRMED",
        "decision_analysis_quality": "HIGH",
        "ball_reliability_status": "TRUSTED_OBSERVED",
        "coverage_quality": "HIGH",
        "candidate_options": [
            {"option_id": "opt_actual", "option_family": "CARRY", "option_value_score": -0.05, "progression_value": -0.05, "boundary_penalty": -0.10},
            {"option_id": "opt_top", "option_family": "PASS", "option_value_score": 0.40, "progression_value": 0.08, "goal_access_value": 0.06},
            {"option_id": "opt_alt2", "option_family": "PASS", "option_value_score": 0.35, "progression_value": 0.06, "goal_access_value": 0.05},
        ],
    }
    rec, assess = classify_decision_opportunity(opp, config)
    assert rec.classification == MistakeClassification.MISTAKE
    assert rec.classification_confidence == MistakeConfidence.HIGH


def test_large_gap_low_quality_synthetic():
    """Test 51: Large gap but LOW coverage or unreliable ball yields INSUFFICIENT_EVIDENCE."""
    config = MistakeConfig()
    opp = {
        "event_id": "test_ev_04",
        "decision_id": "test_dec_04",
        "event_peak_frame": 50,
        "decision_frame": 50,
        "actor_track_id": 10,
        "stage7_action_class": "DRIVE",
        "decision_scope": "PLAYER_LEVEL",
        "actual_option_id": "opt_actual",
        "actual_option_value": -0.05,
        "actual_option_rank": 8,
        "highest_available_option_value": 0.40,
        "value_gap": 0.45,
        "actual_assessment_status": "CONFIRMED",
        "decision_analysis_quality": "LOW",
        "ball_reliability_status": "UNRELIABLE",
        "coverage_quality": "LOW",
        "candidate_options": [],
    }
    rec, assess = classify_decision_opportunity(opp, config)
    assert rec is None
    assert assess.classification == MistakeClassification.INSUFFICIENT_EVIDENCE


def test_unresolved_actual_pass_synthetic():
    """Test 52: Unresolved actual pass target yields INSUFFICIENT_EVIDENCE (no fabricated gap)."""
    config = MistakeConfig()
    opp = {
        "event_id": "test_ev_05",
        "decision_id": "test_dec_05",
        "event_peak_frame": 52,
        "decision_frame": 49,
        "actor_track_id": 30,
        "stage7_action_class": "PASS",
        "decision_scope": "PLAYER_LEVEL",
        "actual_option_id": None,
        "actual_option_value": None,
        "actual_option_rank": None,
        "highest_available_option_value": 0.35,
        "value_gap": None,
        "actual_assessment_status": "UNRESOLVED",
        "decision_analysis_quality": "HIGH",
        "ball_reliability_status": "TRUSTED_OBSERVED",
        "coverage_quality": "HIGH",
        "actual_action_resolution": {
            "target_hypothesis_track_id": 43,
            "target_hypothesis_confidence": 0.35,
        },
        "candidate_options": [],
    }
    rec, assess = classify_decision_opportunity(opp, config)
    assert rec is None
    assert assess.classification == MistakeClassification.INSUFFICIENT_EVIDENCE
    assert assess.reason == "ACTUAL_TARGET_UNRESOLVED_PASS_OPTION_CANNOT_BE_MAPPED"


def test_family_scale_audit_synthetic():
    """Test 53: Family scale audit detects pathological cross-family divergence."""
    # Balanced scale
    opps_balanced = [{
        "candidate_options": [
            {"option_family": "PASS", "option_value_score": 0.25},
            {"option_family": "CARRY", "option_value_score": 0.15},
        ]
    }]
    res = audit_family_scales(opps_balanced)
    assert res["status"] == "PASS"

    # Extreme pathological scale
    opps_broken = [{
        "candidate_options": [
            {"option_family": "PASS", "option_value_score": 0.90},
            {"option_family": "CARRY", "option_value_score": 0.10},
        ]
    }]
    res_broken = audit_family_scales(opps_broken)
    assert res_broken["status"] == "WARNING"


def test_positioning_small_improvement_synthetic():
    """Test 54: Positioning small improvement (gap < 0.12) yields NO_CLEAR_MISTAKE."""
    config = MistakeConfig()
    opp = {
        "opportunity_id": "pos_001",
        "frame_id": 10,
        "track_id": 5,
        "pitch_position_valid": True,
        "positioning_analysis_quality": "HIGH",
        "coverage_quality": "HIGH",
        "candidate_movement_options": [
            {"movement_id": "move_stay", "is_stay": True, "positioning_option_value": 0.50},
            {"movement_id": "move_1", "is_stay": False, "positioning_option_value": 0.54, "displacement_m": 2.0},
        ],
    }
    rec = classify_positioning_opportunity(opp, config)
    assert rec.classification == MistakeClassification.NO_CLEAR_MISTAKE
    assert rec.value_gap == pytest.approx(0.04)


def test_positioning_robust_gap_synthetic():
    """Test 55: Feasible positioning movement with gap >= 0.20 yields MISTAKE in HIGH quality."""
    config = MistakeConfig()
    opp = {
        "opportunity_id": "pos_002",
        "frame_id": 10,
        "track_id": 5,
        "pitch_position_valid": True,
        "positioning_analysis_quality": "HIGH",
        "coverage_quality": "HIGH",
        "candidate_movement_options": [
            {"movement_id": "move_stay", "is_stay": True, "positioning_option_value": 0.40},
            {"movement_id": "move_1", "is_stay": False, "positioning_option_value": 0.65, "displacement_m": 4.0},
        ],
    }
    rec = classify_positioning_opportunity(opp, config)
    assert rec.classification == MistakeClassification.MISTAKE
    assert rec.value_gap == pytest.approx(0.25)


def test_positioning_low_coverage_synthetic():
    """Test 56: Positioning in LOW coverage yields INSUFFICIENT_EVIDENCE."""
    config = MistakeConfig()
    opp = {
        "opportunity_id": "pos_003",
        "frame_id": 10,
        "track_id": 5,
        "pitch_position_valid": True,
        "positioning_analysis_quality": "LOW",
        "coverage_quality": "LOW",
        "candidate_movement_options": [
            {"movement_id": "move_stay", "is_stay": True, "positioning_option_value": 0.40},
            {"movement_id": "move_1", "is_stay": False, "positioning_option_value": 0.70, "displacement_m": 4.0},
        ],
    }
    rec = classify_positioning_opportunity(opp, config)
    assert rec.classification == MistakeClassification.INSUFFICIENT_EVIDENCE


def test_single_frame_noise_suppression_synthetic():
    """Test 57: Single isolated frame with high gap does NOT form an episode."""
    config = MistakeConfig()
    # 1 sample alone
    rec1 = PositioningMistakeRecord(
        mistake_id="pos_01", opportunity_id="opp_01", frame_id=10, timestamp_ms=400,
        track_id=12, context_type=PositioningContextType.ATTACKING_SUPPORT,
        current_position={"x": 0.0, "y": 0.0}, current_position_value=0.40,
        reference_alternative_position={"x": 2.0, "y": 0.0}, reference_alternative_value=0.65,
        value_gap=0.25, classification=MistakeClassification.MISTAKE,
        classification_confidence=MistakeConfidence.HIGH, analysis_quality="HIGH",
        coverage_quality="HIGH", ball_reliability="TRUSTED",
    )
    # Next sample has no mistake
    rec2 = PositioningMistakeRecord(
        mistake_id="pos_02", opportunity_id="opp_02", frame_id=15, timestamp_ms=600,
        track_id=12, context_type=PositioningContextType.ATTACKING_SUPPORT,
        current_position={"x": 0.0, "y": 0.0}, current_position_value=0.50,
        reference_alternative_position={"x": 2.0, "y": 0.0}, reference_alternative_value=0.52,
        value_gap=0.02, classification=MistakeClassification.NO_CLEAR_MISTAKE,
        classification_confidence=MistakeConfidence.HIGH, analysis_quality="HIGH",
        coverage_quality="HIGH", ball_reliability="TRUSTED",
    )
    episodes = cluster_positioning_episodes([rec1, rec2], config)
    assert len(episodes) == 0  # Requires min 2 samples


def test_persistent_positioning_clustering_synthetic():
    """Test 58: Persistent consecutive mistake samples cluster into a single episode."""
    config = MistakeConfig()
    recs = [
        PositioningMistakeRecord(
            mistake_id=f"pos_{i}", opportunity_id=f"opp_{i}", frame_id=10 + i * 5,
            timestamp_ms=400 + i * 200, track_id=12,
            context_type=PositioningContextType.ATTACKING_SUPPORT,
            current_position={"x": 0.0, "y": 0.0}, current_position_value=0.40,
            reference_alternative_position={"x": 2.0, "y": 0.0}, reference_alternative_value=0.62,
            value_gap=0.22, classification=MistakeClassification.MISTAKE,
            classification_confidence=MistakeConfidence.HIGH, analysis_quality="HIGH",
            coverage_quality="HIGH", ball_reliability="TRUSTED",
        )
        for i in range(4)
    ]
    episodes = cluster_positioning_episodes(recs, config)
    assert len(episodes) == 1
    ep = episodes[0]
    assert ep.track_id == 12
    assert ep.start_frame == 10
    assert ep.end_frame == 25
    assert ep.num_samples == 4
    assert ep.classification == MistakeClassification.MISTAKE


# ==============================================================================
# 3. PIPELINE INTEGRATION & INVARIANT TESTS
# ==============================================================================

def test_stage11_canonical_files_exist():
    """Verify all canonical Stage 11 files exist and are non-empty."""
    paths = [
        "outputs/sample_match/mistakes/decision_mistakes.jsonl",
        "outputs/sample_match/mistakes/mistake_assessments.jsonl",
        "outputs/sample_match/mistakes/positioning_mistakes.jsonl",
        "outputs/sample_match/mistakes/positioning_mistake_episodes.jsonl",
        "outputs/sample_match/mistakes/mistake_run.json",
        "outputs/validation/stage_11/validation.json",
        "outputs/validation/stage_11/manual_decision_mistake_validation_template.json",
        "outputs/validation/stage_11/manual_positioning_mistake_validation_template.json",
    ]
    for p in paths:
        f = Path(p)
        assert f.exists(), f"Missing file: {p}"
        assert f.stat().st_size > 0, f"Empty file: {p}"


def test_stage11_visual_artifacts_exist():
    """Verify all 6 audit JPGs and 2 MP4s exist."""
    jpgs = [
        "outputs/validation/stage_11/decision_mistake_audit.jpg",
        "outputs/validation/stage_11/f022_decision_mistake_deep_audit.jpg",
        "outputs/validation/stage_11/option_value_robustness_audit.jpg",
        "outputs/validation/stage_11/positioning_mistake_audit.jpg",
        "outputs/validation/stage_11/positioning_episode_audit.jpg",
        "outputs/validation/stage_11/mistake_timeline.jpg",
    ]
    for j in jpgs:
        f = Path(j)
        assert f.exists(), f"Missing JPG: {j}"
        assert f.stat().st_size > 10000, f"JPG too small: {j}"

    vids = [
        "outputs/validation/stage_11/mistake_context_overlay.mp4",
        "outputs/validation/stage_11/topdown_mistake_context.mp4",
    ]
    for v in vids:
        f = Path(v)
        assert f.exists(), f"Missing MP4: {v}"
        assert f.stat().st_size > 100000, f"MP4 too small: {v}"


def test_all_stage7_accept_events_assessed():
    """Verify exactly 7 Stage 7 ACCEPT events are present in mistake_assessments.jsonl."""
    f = Path("outputs/sample_match/mistakes/mistake_assessments.jsonl")
    lines = [json.loads(line) for line in f.read_text(encoding="utf-8").strip().split("\n") if line]
    assert len(lines) == 7
    event_ids = [l["event_id"] for l in lines]
    assert "act_b_0001" in event_ids  # F022
    assert "act_b_0002" in event_ids  # F052
    assert "act_b_0005" in event_ids  # F300


def test_f022_canonical_decision_mistake():
    """Verify F022 DRIVE is evaluated as MISTAKE with rank 17 and robust sensitivity."""
    f = Path("outputs/sample_match/mistakes/decision_mistakes.jsonl")
    records = [json.loads(line) for line in f.read_text(encoding="utf-8").strip().split("\n") if line]
    assert len(records) == 1
    f022 = records[0]
    assert f022["event_id"] == "act_b_0001"
    assert f022["actor_track_id"] == 30
    assert f022["actual_option_id"] == "opt_carry_sector_4"
    assert f022["actual_option_rank"] == 17
    assert f022["reference_alternative_option_id"] == "opt_pass_t19"
    assert f022["classification"] == "MISTAKE"
    assert f022["classification_confidence"] == "HIGH"
    assert f022["value_gap"] == pytest.approx(0.4308, abs=1e-3)
    sens = f022["weight_sensitivity_summary"]
    assert sens["gap_min"] >= 0.25
    assert sens["rank_min"] >= 16


def test_f052_and_f300_unresolved_safety():
    """Verify F052 and F300 remain INSUFFICIENT_EVIDENCE with no guessed target truth."""
    f = Path("outputs/sample_match/mistakes/mistake_assessments.jsonl")
    assessments = {l["event_id"]: l for l in [json.loads(line) for line in f.read_text(encoding="utf-8").strip().split("\n") if line]}
    
    # F052
    f052 = assessments["act_b_0002"]
    assert f052["classification"] == "INSUFFICIENT_EVIDENCE"
    assert f052["confidence"] == "UNAVAILABLE"
    assert f052["reason"] == "ACTUAL_TARGET_UNRESOLVED_PASS_OPTION_CANNOT_BE_MAPPED"
    
    # F300
    f300 = assessments["act_b_0005"]
    assert f300["classification"] == "INSUFFICIENT_EVIDENCE"
    assert f300["confidence"] == "UNAVAILABLE"
    assert f300["reason"] == "ACTUAL_TARGET_UNRESOLVED_PASS_OPTION_CANNOT_BE_MAPPED"


def test_validation_manifest_state():
    """Verify validation.json has status USER_VALIDATION_PENDING and user_approved=false."""
    val_path = Path("outputs/validation/stage_11/validation.json")
    assert val_path.exists()
    val = json.loads(val_path.read_text(encoding="utf-8"))
    assert val["status"] == "USER_VALIDATION_PENDING"
    assert val["user_approved"] is False
    assert val["automated_status"] == "PASS"


def test_determinism_invariant():
    """Verify running Stage 11 pipeline twice yields 100% deterministic outputs."""
    config = MistakeConfig()
    res1 = run_stage11_mistake_pipeline(config)
    res2 = run_stage11_mistake_pipeline(config)
    
    dec1 = res1["decision_mistakes"]
    dec2 = res2["decision_mistakes"]
    assert len(dec1) == len(dec2)
    assert dec1[0].classification == dec2[0].classification
    assert abs(dec1[0].value_gap - dec2[0].value_gap) < 1e-6
    
    pos1 = res1["positioning_records"]
    pos2 = res2["positioning_records"]
    assert len(pos1) == len(pos2)
    for p1, p2 in zip(pos1, pos2):
        assert p1.classification == p2.classification
        assert abs(p1.value_gap - p2.value_gap) < 1e-6
        
    ep1 = res1["episodes"]
    ep2 = res2["episodes"]
    assert len(ep1) == len(ep2)
    for e1, e2 in zip(ep1, ep2):
        assert e1.episode_id == e2.episode_id
        assert abs(e1.peak_gap - e2.peak_gap) < 1e-6


# ==============================================================================
# 4. SECTION 13 AUDIT TESTS: STAY SEMANTICS & POSITIONING SENSITIVITY
# ==============================================================================

def test_stay_value_audit_distribution():
    """Verify audited finding: all 3402 Stage 10 opportunities have STAY value = 0.5000."""
    pos_file = Path("outputs/sample_match/decisions/positioning_opportunities.jsonl")
    assert pos_file.exists()
    lines = [json.loads(l) for l in pos_file.read_text(encoding="utf-8").strip().split("\n") if l]
    assert len(lines) == 3402
    stay_vals = [
        next(c["positioning_option_value"] for c in l["candidate_movement_options"] if c["is_stay"])
        for l in lines
    ]
    assert len(stay_vals) == 3402
    assert all(abs(v - 0.50) < 1e-6 for v in stay_vals)
    assert stay_vals.count(0.50) == 3402


def test_stay_evaluator_semantics_divergence_audit():
    """Audit test: verify that STAY hard-coded 0.50 diverges from defending movement formula."""
    # In defending phase, formula is: 0.50 - 0.02 * fwd_prog + 0.03 * (5.0 - target_op_dist)
    # At (dx=0, dy=0): fwd_prog = 0.0, target_op_dist = nearest_op_dist
    nearest_op_dist = 2.0
    evaluated_val = round(0.50 - 0.02 * 0.0 + 0.03 * (5.0 - nearest_op_dist), 4)
    # Evaluated value is 0.59, but STAY is hard-coded to 0.50
    assert evaluated_val == 0.5900
    hardcoded_stay_val = 0.5000
    assert evaluated_val != hardcoded_stay_val


def test_positioning_mistake_robustness_sensitivity_audit():
    """Verify that the 47 positioning MISTAKE episodes partition into ROBUST vs UNSTABLE."""
    ep_file = Path("outputs/sample_match/mistakes/positioning_mistake_episodes.jsonl")
    opp_file = Path("outputs/sample_match/decisions/positioning_opportunities.jsonl")
    eps = [json.loads(l) for l in ep_file.read_text(encoding="utf-8").strip().split("\n") if l]
    opps = {o["opportunity_id"]: o for o in [json.loads(l) for l in opp_file.read_text(encoding="utf-8").strip().split("\n") if l]}

    mistake_eps = [e for e in eps if e["classification"] == "MISTAKE"]
    assert len(mistake_eps) == 47

    profiles = [
        ("baseline", 1.0, 1.0),
        ("+20% both", 1.2, 1.2),
        ("-20% both", 0.8, 0.8),
        ("+20% prog, -20% space", 1.2, 0.8),
        ("-20% prog, +20% space", 0.8, 1.2),
        ("+10% both", 1.1, 1.1),
        ("-10% both", 0.9, 0.9),
    ]

    robust_count = 0
    unstable_count = 0
    for ep in mistake_eps:
        o = opps[f"pos_f{ep['representative_frame']:04d}_t{ep['track_id']:03d}"]
        gaps = []
        for _, m_prog, m_space in profiles:
            best_val = max(
                (0.50 + 0.03 * m_prog * c["decomposed_features"].get("forward_progress_m", 0.0)
                 + 0.04 * m_space * c["decomposed_features"].get("space_gain_m", 0.0))
                for c in o["candidate_movement_options"] if not c["is_stay"]
            )
            gaps.append(best_val - 0.50)
        if all(g >= 0.20 for g in gaps):
            robust_count += 1
        else:
            unstable_count += 1

    assert robust_count == 8
    assert unstable_count == 39
    assert robust_count + unstable_count == 47


def test_outcome_excluded_from_positioning_sensitivity():
    """Verify that positioning sensitivity audit does not consume or depend on realized outcome."""
    opp_file = Path("outputs/sample_match/decisions/positioning_opportunities.jsonl")
    opp = json.loads(opp_file.read_text(encoding="utf-8").split("\n")[0])
    assert "realized_outcome" not in opp or opp.get("realized_outcome") is None or opp.get("realized_outcome") == {}


def test_context_scale_metrics_determinism():
    """Verify that context scale distributions are strictly deterministic across runs."""
    rec_file = Path("outputs/sample_match/mistakes/positioning_mistakes.jsonl")
    recs = [json.loads(l) for l in rec_file.read_text(encoding="utf-8").strip().split("\n") if l]
    assert len(recs) == 3402
    ctx_counts = {}
    for r in recs:
        ctx_counts[r["context_type"]] = ctx_counts.get(r["context_type"], 0) + 1

    assert ctx_counts["ATTACKING_SPACE_OCCUPATION"] == 2042
    assert ctx_counts["ATTACKING_SUPPORT"] == 790
    assert ctx_counts["LANE_OBSTRUCTION"] == 219
    assert ctx_counts["DEFENSIVE_COVER"] == 149
    assert ctx_counts["PRESSURE_ACCESS"] == 138
    assert ctx_counts["DEFENSIVE_COMPACTNESS"] == 64

