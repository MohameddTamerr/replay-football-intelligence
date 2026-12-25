"""Unit and integration tests for Stage 11 Positioning Recompute (Correctness Patch).

Validates all required tests from Section 10:
1. No single universal raw MISTAKE threshold exists across all contexts.
2. No single universal raw POSSIBLE threshold exists across all contexts.
3. Context calibration differs where validated context distributions differ.
4. All four statuses can produce temporal episode accounting.
5. NO_CLEAR and INSUFFICIENT episodes are not omitted by construction.
6. Bounded normalization saturation does not erase audit ranking information.
7. Deterministic recompute across repeated runs.
8. LOW quality strictly yields INSUFFICIENT_EVIDENCE.
9. MEDIUM quality cannot become HIGH-confidence definitive mistake.
10. Infeasible alternative movement cannot support MISTAKE.
11. Single-frame spike cannot create persistent definitive mistake episode.
12. Episode clustering is FPS-aware (duration in seconds).
13. Stage 10 frozen artifacts unchanged.
14. Positioning Value Patch frozen artifacts unchanged.
15. Broadcast Segment Filter frozen hashes unchanged.
16. ON_BALL Stage 11 outputs unchanged (F022 actor T30 preserved).
17. F052 / F300 unresolved target semantics preserved.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pytest

from replay.mistakes.positioning_recompute import (
    CONTEXT_CALIBRATION,
    derive_context_calibration,
    classify_positioning_sample,
    cluster_recomputed_episodes_all_statuses,
    run_positioning_recompute_pipeline,
)


def compute_file_sha256(path_str: str) -> str:
    p = Path(path_str)
    assert p.exists(), f"File missing: {path_str}"
    return hashlib.sha256(p.read_bytes()).hexdigest()


# -----------------------------------------------------------------------------
# 1. NO SINGLE UNIVERSAL RAW MISTAKE THRESHOLD ACROSS ALL CONTEXTS
# -----------------------------------------------------------------------------
def test_no_single_universal_raw_mistake_threshold():
    """Verify that mistake_raw_floor is context-specific and differs across tactical contexts."""
    floors = {ctx: meta["mistake_raw_floor"] for ctx, meta in CONTEXT_CALIBRATION.items()}
    unique_floors = set(floors.values())
    # There are at least 5 different mistake floors across the 6 contexts!
    assert len(unique_floors) >= 5
    # Floors are derived from player tracks only: officials (the referee tracks in
    # this clip) are excluded from Stage 10 candidates and from this distribution.
    assert floors["ATTACKING_SUPPORT"] == 0.1930
    assert floors["ATTACKING_SPACE_OCCUPATION"] == 0.1246
    assert floors["PRESSURE_ACCESS"] == 0.1369
    assert floors["LANE_OBSTRUCTION"] == 0.0724
    assert floors["DEFENSIVE_COVER"] == 0.0300
    assert floors["DEFENSIVE_COMPACTNESS"] == 0.0300


# -----------------------------------------------------------------------------
# 2. NO SINGLE UNIVERSAL RAW POSSIBLE THRESHOLD ACROSS ALL CONTEXTS
# -----------------------------------------------------------------------------
def test_no_single_universal_raw_possible_threshold():
    """Verify that possible_raw_floor is context-specific and differs across tactical contexts."""
    floors = {ctx: meta["possible_raw_floor"] for ctx, meta in CONTEXT_CALIBRATION.items()}
    unique_floors = set(floors.values())
    assert len(unique_floors) >= 5
    assert floors["ATTACKING_SUPPORT"] == 0.1125
    assert floors["ATTACKING_SPACE_OCCUPATION"] == 0.0617
    assert floors["PRESSURE_ACCESS"] == 0.0970
    assert floors["LANE_OBSTRUCTION"] == 0.0447
    assert floors["DEFENSIVE_COVER"] == 0.0100
    assert floors["DEFENSIVE_COMPACTNESS"] == 0.0100


# -----------------------------------------------------------------------------
# 3. CONTEXT CALIBRATION DIFFERS WHERE DISTRIBUTIONS DIFFER
# -----------------------------------------------------------------------------
def test_context_calibration_differs_by_distribution():
    """Verify that calibration scales, floors, and noise guards match empirical context distributions."""
    scales = {ctx: meta["score_scale"] for ctx, meta in CONTEXT_CALIBRATION.items()}
    # Each context has its distinct scale (P95)
    assert len(set(scales.values())) == 6

    # DEFENSIVE_COMPACTNESS mistake floor (0.0300) exceeds its empirical max (0.0103)
    compact = CONTEXT_CALIBRATION["DEFENSIVE_COMPACTNESS"]
    assert compact["mistake_raw_floor"] > compact["max_delta"]
    assert "noise" in compact["notes"].lower() or "noise" in compact.get("derivation", "").lower()


# -----------------------------------------------------------------------------
# 4 & 5. ALL FOUR STATUSES PRODUCE EPISODES & NONE OMITTED BY CONSTRUCTION
# -----------------------------------------------------------------------------
def test_all_four_statuses_produce_episodes():
    """Verify that episode accounting produces valid temporal episodes for all 4 states."""
    p_ep = Path("outputs/sample_match/mistakes/stage11_positioning_recomputed/positioning_mistake_episodes.jsonl")
    episodes = [json.loads(l) for l in p_ep.read_text(encoding="utf-8").strip().split("\n") if l]

    counts = {}
    for e in episodes:
        st = e["status"]
        counts[st] = counts.get(st, 0) + 1

    # All 4 statuses must have non-zero episode counts!
    assert "MISTAKE" in counts and counts["MISTAKE"] > 0
    assert "POSSIBLE_MISTAKE" in counts and counts["POSSIBLE_MISTAKE"] > 0
    assert "NO_CLEAR_MISTAKE" in counts and counts["NO_CLEAR_MISTAKE"] > 0
    assert "INSUFFICIENT_EVIDENCE" in counts and counts["INSUFFICIENT_EVIDENCE"] > 0

    # Players only. Before referees were excluded the same file held
    # 33 / 150 / 496 / 18; the referee track (P013) contributed one MISTAKE and
    # its opportunities moved the derived per-context floors.
    assert counts["MISTAKE"] == 30
    assert counts["POSSIBLE_MISTAKE"] == 133
    assert counts["NO_CLEAR_MISTAKE"] == 457
    assert counts["INSUFFICIENT_EVIDENCE"] == 18
    # an official is not a player: no referee track may appear in the episode list
    # (track 24 is a goalkeeper whose team the tracker could not assign, so it stays)
    assert not [e for e in episodes if str(e["team"]).upper() in ("REFEREE", "REF", "OFFICIAL")]


# -----------------------------------------------------------------------------
# 6. BOUNDED NORMALIZATION SATURATION DOES NOT ERASE RANKING ORDERS
# -----------------------------------------------------------------------------
def test_bounded_normalization_saturation_preserves_ranking():
    """Verify that unbounded context-relative delta distinguishes saturated samples."""
    p_samples = Path("outputs/sample_match/mistakes/stage11_positioning_recomputed/positioning_mistakes.jsonl")
    samples = [json.loads(l) for l in p_samples.read_text(encoding="utf-8").strip().split("\n") if l]

    saturated = [s for s in samples if s["context_normalized_delta_bounded"] == 1.0]
    assert len(saturated) == 166

    # Check that saturated samples have differing unbounded values
    unbounded_vals = [s["context_relative_delta_unbounded"] for s in saturated]
    assert len(set(unbounded_vals)) > 20
    assert max(unbounded_vals) > 1.10
    # Both bounded and unbounded fields must be present in every record
    for s in samples[:50]:
        assert "context_normalized_delta_bounded" in s
        assert "context_relative_delta_unbounded" in s


# -----------------------------------------------------------------------------
# 7. DETERMINISTIC RECOMPUTE
# -----------------------------------------------------------------------------
def test_deterministic_recompute():
    """Verify that identical input records yield identical classifications across repeated runs."""
    p_in = Path("outputs/sample_match/positioning_value_patch/positioning_value_assessments.jsonl")
    sample_lines = [json.loads(l) for l in p_in.read_text(encoding="utf-8").strip().split("\n")[:10] if l]

    for opp in sample_lines:
        rec1 = classify_positioning_sample(opp)
        rec2 = classify_positioning_sample(opp)
        assert rec1["classification"] == rec2["classification"]
        assert rec1["classification_confidence"] == rec2["classification_confidence"]
        assert rec1["context_normalized_delta_bounded"] == rec2["context_normalized_delta_bounded"]
        assert rec1["context_relative_delta_unbounded"] == rec2["context_relative_delta_unbounded"]


# -----------------------------------------------------------------------------
# 8. LOW QUALITY -> INSUFFICIENT_EVIDENCE
# -----------------------------------------------------------------------------
def test_low_quality_yields_insufficient_evidence():
    """Verify that LOW tracking or coverage quality yields INSUFFICIENT_EVIDENCE."""
    opp = {
        "opportunity_id": "pos_low_qual_test",
        "frame_id": 10,
        "track_id": 3,
        "context_type": "ATTACKING_SUPPORT",
        "analysis_quality": "LOW",
        "coverage_quality": "HIGH",
        "current_position": {"x": 0.0, "y": 0.0},
        "current_position_value": 0.20,
        "alternative_delta": 0.25,
        "reference_alternative_movement": {
            "movement_id": "move_test",
            "movement_distance_m": 2.0,
            "feasible": True,
            "positioning_option_value": 0.45,
        },
    }
    rec = classify_positioning_sample(opp)
    assert rec["classification"] == "INSUFFICIENT_EVIDENCE"
    assert rec["classification_confidence"] == "LOW"


# -----------------------------------------------------------------------------
# 9. MEDIUM CANNOT BECOME HIGH-CONFIDENCE MISTAKE
# -----------------------------------------------------------------------------
def test_medium_quality_cannot_become_high_confidence_mistake():
    """Verify that MEDIUM quality opportunities never yield HIGH-confidence definitive MISTAKE."""
    opp = {
        "opportunity_id": "pos_med_qual_test",
        "frame_id": 10,
        "track_id": 3,
        "context_type": "ATTACKING_SUPPORT",
        "analysis_quality": "MEDIUM",
        "coverage_quality": "HIGH",
        "current_position": {"x": 0.0, "y": 0.0},
        "current_position_value": 0.20,
        "alternative_delta": 0.25,
        "reference_alternative_movement": {
            "movement_id": "move_test",
            "movement_distance_m": 2.0,
            "assumed_horizon_s": 1.0,
            "required_speed_mps": 2.0,
            "feasible": True,
            "positioning_option_value": 0.45,
        },
        "sensitivity_summary": {"reference_alternative_stability": 1.0, "delta_range": [0.20, 0.28]},
    }
    rec = classify_positioning_sample(opp)
    assert rec["classification"] != "MISTAKE"
    assert rec["classification"] == "POSSIBLE_MISTAKE"
    assert rec["classification_confidence"] != "HIGH"


# -----------------------------------------------------------------------------
# 10. INFEASIBLE ALTERNATIVE CANNOT SUPPORT MISTAKE
# -----------------------------------------------------------------------------
def test_infeasible_alternative_cannot_support_mistake():
    """Verify that physically infeasible alternatives cannot support a MISTAKE."""
    opp = {
        "opportunity_id": "pos_infeasible_test",
        "frame_id": 10,
        "track_id": 3,
        "context_type": "ATTACKING_SUPPORT",
        "analysis_quality": "HIGH",
        "coverage_quality": "HIGH",
        "current_position": {"x": 0.0, "y": 0.0},
        "current_position_value": 0.20,
        "alternative_delta": 0.25,
        "reference_alternative_movement": {
            "movement_id": "move_teleport",
            "movement_distance_m": 8.0,
            "assumed_horizon_s": 1.0,
            "required_speed_mps": 8.0,
            "feasible": False,
            "positioning_option_value": 0.45,
        },
        "sensitivity_summary": {"reference_alternative_stability": 1.0, "delta_range": [0.20, 0.28]},
    }
    rec = classify_positioning_sample(opp)
    assert rec["classification"] != "MISTAKE"
    assert rec["feasibility"]["feasible"] is False


# -----------------------------------------------------------------------------
# 11. SINGLE-FRAME SPIKE CANNOT CREATE PERSISTENT DEFINITIVE EPISODE
# -----------------------------------------------------------------------------
def test_single_frame_spike_cannot_create_persistent_mistake_episode():
    """Verify that single-frame spikes cannot become definitive MISTAKE episodes."""
    spike_sample = {
        "mistake_id": "pos_spike_1",
        "opportunity_id": "opp_spike_1",
        "frame_id": 100,
        "track_id": 42,
        "team": "TEAM_A",
        "context_type": "ATTACKING_SUPPORT",
        "current_position": {"x": 0.0, "y": 0.0},
        "current_position_value": 0.20,
        "evidence_alternative_position": {"x": 2.0, "y": 0.0},
        "evidence_alternative_value": 0.48,
        "raw_delta": 0.28,
        "context_score_scale": 0.2428,
        "context_normalized_delta_bounded": 1.0,
        "context_relative_delta_unbounded": 1.15,
        "feasibility": {"movement_distance_m": 2.0, "horizon_seconds": 1.0, "required_speed_mps": 2.0, "feasible": True},
        "sensitivity_summary": {"delta_range": [0.25, 0.30], "reference_alternative_stability": 1.0, "perturbation_stable": True},
        "analysis_quality": "HIGH",
        "coverage_quality": "HIGH",
        "classification": "MISTAKE",
        "classification_confidence": "HIGH",
        "evidence_alternative": {"movement_id": "move_spike", "direction_deg": 0.0},
    }
    # An isolated single sample cluster does not meet MIN_EPISODE_SAMPLES (2)
    episodes = cluster_recomputed_episodes_all_statuses([spike_sample], fps=25.0)
    assert len(episodes) == 0

    # 2-sample cluster with duration 0.20s (< 0.40s) cannot become a MISTAKE episode
    spike_sample_2 = dict(spike_sample)
    spike_sample_2["frame_id"] = 105
    episodes_2 = cluster_recomputed_episodes_all_statuses([spike_sample, spike_sample_2], fps=25.0)
    assert len(episodes_2) == 1
    assert episodes_2[0]["status"] != "MISTAKE"
    assert episodes_2[0]["status"] == "POSSIBLE_MISTAKE"


# -----------------------------------------------------------------------------
# 12. EPISODE CLUSTERING FPS-AWARE
# -----------------------------------------------------------------------------
def test_episode_clustering_fps_aware():
    """Verify episode clustering duration is FPS-aware."""
    samples = [
        {
            "mistake_id": f"pos_{i}",
            "opportunity_id": f"opp_{i}",
            "frame_id": 100 + i * 5,
            "track_id": 7,
            "team": "TEAM_B",
            "context_type": "ATTACKING_SUPPORT",
            "current_position": {"x": 0.0, "y": 0.0},
            "current_position_value": 0.20,
            "evidence_alternative_position": {"x": 2.0, "y": 0.0},
            "evidence_alternative_value": 0.48,
            "raw_delta": 0.28,
            "context_score_scale": 0.2428,
            "context_normalized_delta_bounded": 1.0,
            "context_relative_delta_unbounded": 1.15,
            "feasibility": {"movement_distance_m": 2.0, "horizon_seconds": 1.0, "required_speed_mps": 2.0, "feasible": True},
            "sensitivity_summary": {"delta_range": [0.25, 0.30], "reference_alternative_stability": 1.0, "perturbation_stable": True},
            "analysis_quality": "HIGH",
            "coverage_quality": "HIGH",
            "classification": "MISTAKE",
            "classification_confidence": "HIGH",
            "evidence_alternative": {"movement_id": "move_test", "direction_deg": 0.0},
        }
        for i in range(3)  # span = 10 frames
    ]
    # At 25 fps: 10 frames = 0.40s -> MISTAKE
    eps_25 = cluster_recomputed_episodes_all_statuses(samples, fps=25.0)
    assert len(eps_25) == 1
    assert eps_25[0]["duration_seconds"] == 0.40
    assert eps_25[0]["status"] == "MISTAKE"

    # At 50 fps: 10 frames = 0.20s -> POSSIBLE_MISTAKE
    eps_50 = cluster_recomputed_episodes_all_statuses(samples, fps=50.0)
    assert len(eps_50) == 1
    assert eps_50[0]["duration_seconds"] == 0.20
    assert eps_50[0]["status"] == "POSSIBLE_MISTAKE"


# -----------------------------------------------------------------------------
# 13. STAGE 10 FROZEN ARTIFACTS UNCHANGED
# -----------------------------------------------------------------------------
def test_stage10_frozen_artifacts_unchanged():
    """Verify SHA256 hashes of Stage 10 canonical artifacts match frozen baseline."""
    expected = {
        "outputs/sample_match/decisions/decision_opportunities.jsonl": "3211de1db5d85e5cfe99957027ec65d09386b9049250aee43878c66dfd8bcd48",
        "outputs/sample_match/decisions/positioning_opportunities.jsonl": "cb1aa02d62375dc1a9582ef3069bc7e342dfa1607b2b522c510893bc83cd71e1",
        "outputs/sample_match/decisions/decision_run.json": "833cf9e503af9262e29057c08f6c6a0809c3126bcf465a30fc72fa1f15182167",
    }
    for path, exp_hash in expected.items():
        assert compute_file_sha256(path) == exp_hash, f"Hash mismatch on {path}"


# -----------------------------------------------------------------------------
# 14. POSITIONING VALUE PATCH FROZEN ARTIFACTS UNCHANGED
# -----------------------------------------------------------------------------
def test_positioning_value_patch_frozen_artifacts_unchanged():
    """Verify SHA256 hashes of Positioning Value Patch match frozen baseline."""
    expected = {
        "outputs/sample_match/positioning_value_patch/positioning_value_assessments.jsonl": "8729eacaf7339a3b508ada61a0ec622e4f77016c4772cd9f5e81fc07d47e3f25",
        "outputs/sample_match/positioning_value_patch/positioning_value_episodes_input.jsonl": "424df3597ee8f66eb5124c554dffb2e48c0beff807c5d1590acba90644cec2b5",
        "outputs/sample_match/positioning_value_patch/positioning_value_run.json": "f02f46f5b0173552031f0fe8b8e2817498f921062335c3a690b742fb9b818135",
    }
    for path, exp_hash in expected.items():
        assert compute_file_sha256(path) == exp_hash, f"Hash mismatch on {path}"


# -----------------------------------------------------------------------------
# 15. BROADCAST SEGMENT FILTER FROZEN HASHES UNCHANGED
# -----------------------------------------------------------------------------
def test_broadcast_segment_filter_frozen_hashes_unchanged():
    """Verify Broadcast Segment Filter implementation hashes remain identical to frozen baseline."""
    expected = {
        "replay/broadcast/shot_detector.py": "e4c39fb5cfd4bd94307bdb7fdf7cf18a1f4e65e1fbfaab58b5bc39b0bfe7a4b9",
        "replay/broadcast/config.py": "19494ae2230f6004fc7a3ae686f284aecd7d8875dd1c95a194d6565e4a2f2389",
        "replay/broadcast/schemas.py": "97faf8f2f927911d8755a9d5e6827c771b44b977b8c28fce6975018b9f67a381",
        "replay/broadcast/cross_view_verifier.py": "6550c1891f8161be134bc11d5a6523fa68d73668a0b9c179459a759748b12fc8",
        "replay/broadcast/replay_matcher.py": "ff7a6c95f0337db9e6b903bfbba9be6f95d9af9101374da19a405eeee52f2456",
    }
    for path, exp_hash in expected.items():
        assert compute_file_sha256(path) == exp_hash, f"Hash mismatch on {path}"


# -----------------------------------------------------------------------------
# 16. ON_BALL STAGE 11 OUTPUTS UNCHANGED
# -----------------------------------------------------------------------------
def test_on_ball_stage11_outputs_unchanged():
    """Verify F022 decision mistake result is preserved exactly."""
    p_dec = Path("outputs/sample_match/mistakes/decision_mistakes.jsonl")
    dec_mistakes = [json.loads(l) for l in p_dec.read_text(encoding="utf-8").strip().split("\n") if l]
    assert len(dec_mistakes) == 1

    d0 = dec_mistakes[0]
    assert d0["event_id"] == "act_b_0001"
    assert d0["actor_track_id"] == 30
    assert d0["classification"] == "MISTAKE"
    assert d0["classification_confidence"] == "HIGH"
    assert d0["actual_option_id"] == "opt_carry_sector_4"
    assert d0["actual_option_value"] == pytest.approx(-0.0725, abs=0.001)
    assert d0["actual_option_rank"] == 17
    assert d0["reference_alternative_option_id"] == "opt_pass_t19"
    assert d0["reference_alternative_value"] == pytest.approx(0.3583, abs=0.001)
    assert d0["value_gap"] == pytest.approx(0.4308, abs=0.001)


# -----------------------------------------------------------------------------
# 17. F052 / F300 UNRESOLVED TARGET SEMANTICS PRESERVED
# -----------------------------------------------------------------------------
def test_f052_f300_unresolved_target_semantics_preserved():
    """Verify that unresolved pass target events F052 and F300 remain INSUFFICIENT_EVIDENCE."""
    p_assess = Path("outputs/sample_match/mistakes/mistake_assessments.jsonl")
    assessments = {a["event_id"]: a for a in [json.loads(l) for l in p_assess.read_text(encoding="utf-8").strip().split("\n") if l]}

    f052 = assessments["act_b_0002"]
    assert f052["classification"] == "INSUFFICIENT_EVIDENCE"
    assert f052["reason"] == "ACTUAL_TARGET_UNRESOLVED_PASS_OPTION_CANNOT_BE_MAPPED"

    f300 = assessments["act_b_0005"]
    assert f300["classification"] == "INSUFFICIENT_EVIDENCE"
    assert f300["reason"] == "ACTUAL_TARGET_UNRESOLVED_PASS_OPTION_CANNOT_BE_MAPPED"


# -----------------------------------------------------------------------------
# 18. THRESHOLDS PRODUCED BY CALIBRATION CODE, NOT HANDWRITTEN TABLE
# -----------------------------------------------------------------------------
def test_thresholds_produced_by_calibration_code_not_handwritten_table():
    """Verify that thresholds are produced by calibration code, not a handwritten table."""
    calib_json = Path("outputs/sample_match/mistakes/stage11_positioning_recomputed/positioning_context_calibration.json")
    calib = json.loads(calib_json.read_text(encoding="utf-8"))
    assert calib["calibration_methodology"] == "HEURISTIC_DISTRIBUTION_CALIBRATION"
    assert calib["calibration_scope"] == "SAMPLE_MATCH_ONLY_PENDING_MULTI_MATCH_VALIDATION"
    assert calib["handwritten_per_context_thresholds_present"] is False
    assert calib["universal_raw_threshold_forbidden"] is True
    assert calib["single_universal_raw_threshold_present"] is False

    for ctx, cdata in calib["context_contracts"].items():
        assert cdata["calibration_method"] == "HEURISTIC_DISTRIBUTION_CALIBRATION"
        assert "distribution" in cdata
        assert "min" in cdata["distribution"]
        assert "p90" in cdata["distribution"]
        assert "p95" in cdata["distribution"]
        assert "max" in cdata["distribution"]
        # Ensure mistake_raw_floor is derived from distribution
        if cdata["distribution"]["p90"] >= 0.0300:
            assert cdata["mistake_raw_floor"] == round(cdata["distribution"]["p90"], 4)
        else:
            assert cdata["mistake_raw_floor"] == 0.0300


# -----------------------------------------------------------------------------
# 19. DETERMINISTIC INPUT GIVES DETERMINISTIC CALIBRATION
# -----------------------------------------------------------------------------
def test_deterministic_input_gives_deterministic_calibration():
    """Verify deterministic input gives bitwise identical calibration output across runs."""
    p_in = Path("outputs/sample_match/positioning_value_patch/positioning_value_assessments.jsonl")
    records = [json.loads(l) for l in p_in.read_text(encoding="utf-8").strip().split("\n") if l]
    calib1 = derive_context_calibration(records)
    calib2 = derive_context_calibration(records)
    assert calib1 == calib2


# -----------------------------------------------------------------------------
# 20. DIFFERENT CONTEXT DISTRIBUTIONS PRODUCE DIFFERENT THRESHOLDS
# -----------------------------------------------------------------------------
def test_different_context_distributions_produce_different_thresholds():
    """Verify different context distributions produce different thresholds under same methodology."""
    mock_assessments = [
        # Context HIGH_VAR: deltas spread up to 0.40
        *[{"context_type": "CTX_HIGH", "alternative_delta": 0.02 * i, "analysis_quality": "HIGH", "coverage_quality": "HIGH"} for i in range(21)],
        # Context LOW_VAR: deltas compressed under 0.08
        *[{"context_type": "CTX_LOW", "alternative_delta": 0.003 * i, "analysis_quality": "HIGH", "coverage_quality": "HIGH"} for i in range(21)],
    ]
    calib = derive_context_calibration(mock_assessments, small_sample_threshold=10)
    assert calib["CTX_HIGH"]["mistake_raw_floor"] > calib["CTX_LOW"]["mistake_raw_floor"]
    assert calib["CTX_HIGH"]["score_scale"] > calib["CTX_LOW"]["score_scale"]


# -----------------------------------------------------------------------------
# 21. CALIBRATION DOES NOT USE DESIRED MISTAKE COUNTS
# -----------------------------------------------------------------------------
def test_calibration_does_not_use_desired_mistake_counts():
    """Verify calibration code derives thresholds purely from distributions without target count parameters."""
    import inspect
    sig = inspect.signature(derive_context_calibration)
    params = list(sig.parameters.keys())
    assert "target_mistake_count" not in params
    assert "desired_count" not in params
    assert "target_episodes" not in params


# -----------------------------------------------------------------------------
# 22. SMALL-SAMPLE SUPPORT IS RECORDED
# -----------------------------------------------------------------------------
def test_small_sample_support_is_recorded():
    """Verify small-sample support guard tags sparse contexts (<150) as CALIBRATION_LOW_SUPPORT."""
    calib_json = Path("outputs/sample_match/mistakes/stage11_positioning_recomputed/positioning_context_calibration.json")
    calib = json.loads(calib_json.read_text(encoding="utf-8"))
    contracts = calib["context_contracts"]

    # Sparse contexts < 150 eligible samples
    assert contracts["DEFENSIVE_COMPACTNESS"]["calibration_support"] == "CALIBRATION_LOW_SUPPORT"
    assert contracts["DEFENSIVE_COMPACTNESS"]["eligible_sample_count"] == 55
    assert contracts["DEFENSIVE_COVER"]["calibration_support"] == "CALIBRATION_LOW_SUPPORT"
    assert contracts["DEFENSIVE_COVER"]["eligible_sample_count"] == 95
    assert contracts["PRESSURE_ACCESS"]["calibration_support"] == "CALIBRATION_LOW_SUPPORT"
    assert contracts["PRESSURE_ACCESS"]["eligible_sample_count"] == 126

    # Adequate support contexts >= 150 eligible samples
    assert contracts["ATTACKING_SPACE_OCCUPATION"]["calibration_support"] == "CALIBRATION_ADEQUATE_SUPPORT"
    assert contracts["ATTACKING_SPACE_OCCUPATION"]["eligible_sample_count"] == 1827
    assert contracts["ATTACKING_SUPPORT"]["calibration_support"] == "CALIBRATION_ADEQUATE_SUPPORT"
    assert contracts["ATTACKING_SUPPORT"]["eligible_sample_count"] == 732
    assert contracts["LANE_OBSTRUCTION"]["calibration_support"] == "CALIBRATION_ADEQUATE_SUPPORT"
    assert contracts["LANE_OBSTRUCTION"]["eligible_sample_count"] == 177


# -----------------------------------------------------------------------------
# 23. UNREACHABLE CLASSIFICATION STATE EXPLICITLY EXPOSED
# -----------------------------------------------------------------------------
def test_unreachable_classification_state_explicitly_exposed():
    """Verify DEFENSIVE_COMPACTNESS unreachable mistake state is explicitly audited and exposed."""
    calib_json = Path("outputs/sample_match/mistakes/stage11_positioning_recomputed/positioning_context_calibration.json")
    calib = json.loads(calib_json.read_text(encoding="utf-8"))
    c_compact = calib["context_contracts"]["DEFENSIVE_COMPACTNESS"]

    assert c_compact["mistake_reachable_in_observed_distribution"] is False
    assert c_compact["distribution"]["max"] == 0.0103
    assert c_compact["mistake_raw_floor"] == 0.0300
    assert c_compact["mistake_raw_floor"] > c_compact["distribution"]["max"]
    assert "MISTAKE_CURRENTLY_UNREACHABLE_FOR_THIS_CONTEXT" in c_compact["notes"]

    # Also audit the top-level explicit audit section
    audit = calib.get("defensive_compactness_audit", {})
    assert audit["status"] == "MISTAKE_CURRENTLY_UNREACHABLE_FOR_THIS_CONTEXT"
    assert audit["mistake_reachable"] is False


# -----------------------------------------------------------------------------
# 24. THRESHOLD PROVENANCE AUDIT ARTIFACT GENERATED
# -----------------------------------------------------------------------------
def test_threshold_provenance_audit_artifact_generated():
    """Verify positioning_threshold_provenance_audit.jpg is created and populated."""
    p_img = Path("outputs/validation/stage_11_positioning_recomputed/positioning_threshold_provenance_audit.jpg")
    assert p_img.exists()
    assert p_img.stat().st_size > 50000

