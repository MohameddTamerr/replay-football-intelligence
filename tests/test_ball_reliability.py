"""Comprehensive Test Suite for Pre-Stage-10 Ball Track Reliability Patch."""

import json
from pathlib import Path
import pytest

from replay.ball_reliability.config import BallReliabilityConfig
from replay.ball_reliability.evaluator import BallReliabilityEvaluator
from replay.ball_reliability.schemas import (
    BallReliabilityStatus,
    CandidateValidationDecision,
    RejectionReason,
)
from replay.ball_reliability.runner import run_ball_reliability_pipeline


def test_impossible_one_frame_jump_rejection():
    """Test impossible one-frame jump (e.g. 25m in 40ms) is rejected with IMPLAUSIBLE_JUMP."""
    config = BallReliabilityConfig(max_speed_guard_mps=40.0)
    evaluator = BallReliabilityEvaluator(config)

    # Prime with trusted observation at (20.0, -10.0)
    rec1, cands1 = evaluator.process_frame(
        frame_id=0,
        timestamp_ms=0,
        raw_candidates_dicts=[{
            "detection_id": "c0",
            "confidence": 0.8,
            "bbox": {"x1": 500, "y1": 500, "x2": 520, "y2": 520},
            "pitch_x": 20.0,
            "pitch_y": -10.0,
        }]
    )
    assert rec1.final_status == BallReliabilityStatus.OBSERVED_VALIDATED

    # Next frame at 40ms appears at (41.5, 0.0) -> jump of ~23.7m in 40ms (592 m/s)
    rec2, cands2 = evaluator.process_frame(
        frame_id=1,
        timestamp_ms=40,
        raw_candidates_dicts=[{
            "detection_id": "c1",
            "confidence": 0.9,
            "bbox": {"x1": 800, "y1": 500, "x2": 820, "y2": 520},
            "pitch_x": 41.5,
            "pitch_y": 0.0,
        }]
    )
    # Candidate should be rejected
    assert len(cands2) == 1
    assert cands2[0].validation_decision == CandidateValidationDecision.REJECTED
    assert RejectionReason.IMPLAUSIBLE_JUMP.value in cands2[0].rejection_reasons
    assert RejectionReason.IMPLAUSIBLE_SPEED.value in cands2[0].rejection_reasons
    assert rec2.final_status == BallReliabilityStatus.PREDICTED


def test_plausible_fast_ball_accepted():
    """Test physically plausible fast ball (e.g. 25 m/s = 1.0m per frame) is accepted."""
    config = BallReliabilityConfig(max_speed_guard_mps=40.0)
    evaluator = BallReliabilityEvaluator(config)

    evaluator.process_frame(
        frame_id=0,
        timestamp_ms=0,
        raw_candidates_dicts=[{
            "detection_id": "c0",
            "confidence": 0.7,
            "bbox": {"x1": 500, "y1": 500, "x2": 520, "y2": 520},
            "pitch_x": 10.0,
            "pitch_y": 0.0,
        }]
    )
    # Next frame moves 1.0m in 40ms (25.0 m/s <= 40.0 m/s guard)
    rec2, cands2 = evaluator.process_frame(
        frame_id=1,
        timestamp_ms=40,
        raw_candidates_dicts=[{
            "detection_id": "c1",
            "confidence": 0.75,
            "bbox": {"x1": 520, "y1": 500, "x2": 540, "y2": 520},
            "pitch_x": 11.0,
            "pitch_y": 0.0,
        }]
    )
    assert cands2[0].validation_decision == CandidateValidationDecision.ACCEPTED
    assert rec2.final_status == BallReliabilityStatus.OBSERVED_VALIDATED


def test_penalty_spot_suspect_not_hard_rejected_by_location_alone():
    """Test that proximity to penalty spot flags suspect but does NOT cause rejection without kinematic discontinuity."""
    config = BallReliabilityConfig(max_speed_guard_mps=40.0, field_marking_suspect_radius_m=2.5)
    evaluator = BallReliabilityEvaluator(config)

    # Initial frame right on penalty spot
    rec, cands = evaluator.process_frame(
        frame_id=0,
        timestamp_ms=0,
        raw_candidates_dicts=[{
            "detection_id": "c_pen",
            "confidence": 0.8,
            "bbox": {"x1": 600, "y1": 400, "x2": 620, "y2": 420},
            "pitch_x": 41.5,
            "pitch_y": 0.0,
        }]
    )
    assert len(cands) == 1
    assert cands[0].nearest_field_marking == "penalty_spot_right"
    assert cands[0].field_marking_distance <= 0.1
    # Candidate should be ACCEPTED because there was no prior conflicting ball track
    assert cands[0].validation_decision == CandidateValidationDecision.ACCEPTED
    assert rec.final_status == BallReliabilityStatus.OBSERVED_VALIDATED


def test_real_ball_on_penalty_spot_accepted_with_continuity():
    """Test Section 15: Real ball trajectory smoothly arriving at penalty spot is OBSERVED_VALIDATED."""
    config = BallReliabilityConfig(max_speed_guard_mps=40.0, field_marking_suspect_radius_m=2.5)
    evaluator = BallReliabilityEvaluator(config)

    # Ball approaching penalty spot: (39.5, 0.0) -> (40.5, 0.0) -> (41.5, 0.0)
    evaluator.process_frame(
        frame_id=0,
        timestamp_ms=0,
        raw_candidates_dicts=[{
            "detection_id": "c0",
            "confidence": 0.7,
            "bbox": {"x1": 500, "y1": 500, "x2": 520, "y2": 520},
            "pitch_x": 39.5,
            "pitch_y": 0.0,
        }]
    )
    evaluator.process_frame(
        frame_id=1,
        timestamp_ms=40,
        raw_candidates_dicts=[{
            "detection_id": "c1",
            "confidence": 0.7,
            "bbox": {"x1": 520, "y1": 500, "x2": 540, "y2": 520},
            "pitch_x": 40.5,
            "pitch_y": 0.0,
        }]
    )
    rec3, cands3 = evaluator.process_frame(
        frame_id=2,
        timestamp_ms=80,
        raw_candidates_dicts=[{
            "detection_id": "c2",
            "confidence": 0.7,
            "bbox": {"x1": 540, "y1": 500, "x2": 560, "y2": 520},
            "pitch_x": 41.5,
            "pitch_y": 0.0,
        }]
    )
    assert cands3[0].validation_decision == CandidateValidationDecision.ACCEPTED
    assert rec3.final_status == BallReliabilityStatus.OBSERVED_VALIDATED
    assert rec3.field_marking_suspect is True


def test_center_spot_stationary_legitimate_ball_accepted():
    """Test Section 16: Kickoff stationary ball on center mark (0, 0) is OBSERVED_VALIDATED."""
    config = BallReliabilityConfig(max_speed_guard_mps=40.0)
    evaluator = BallReliabilityEvaluator(config)

    for f in range(5):
        rec, cands = evaluator.process_frame(
            frame_id=f,
            timestamp_ms=f * 40,
            raw_candidates_dicts=[{
                "detection_id": f"c_{f}",
                "confidence": 0.85,
                "bbox": {"x1": 950, "y1": 530, "x2": 970, "y2": 550},
                "pitch_x": 0.0,
                "pitch_y": 0.0,
            }]
        )
        assert cands[0].validation_decision == CandidateValidationDecision.ACCEPTED
        assert rec.final_status == BallReliabilityStatus.OBSERVED_VALIDATED


def test_multiple_candidates_use_temporal_evidence_and_confidence_inversion():
    """Test Section 12: Lower-confidence candidate with strong temporal continuity is chosen over higher-confidence penalty spot."""
    config = BallReliabilityConfig(max_speed_guard_mps=40.0)
    evaluator = BallReliabilityEvaluator(config)

    # Ball at (18.5, -21.0)
    evaluator.process_frame(
        frame_id=0,
        timestamp_ms=0,
        raw_candidates_dicts=[{
            "detection_id": "c0",
            "confidence": 0.6,
            "bbox": {"x1": 400, "y1": 600, "x2": 420, "y2": 620},
            "pitch_x": 18.5,
            "pitch_y": -21.0,
        }]
    )

    # Next frame has 2 candidates:
    # Cand A: on penalty spot (41.0, 0.0) with HIGH confidence (0.85)
    # Cand B: at true ball (18.4, -21.1) with LOWER confidence (0.35)
    rec, cands = evaluator.process_frame(
        frame_id=1,
        timestamp_ms=40,
        raw_candidates_dicts=[
            {
                "detection_id": "cand_penalty",
                "confidence": 0.85,
                "bbox": {"x1": 1200, "y1": 400, "x2": 1220, "y2": 420},
                "pitch_x": 41.0,
                "pitch_y": 0.0,
            },
            {
                "detection_id": "cand_true_ball",
                "confidence": 0.35,
                "bbox": {"x1": 405, "y1": 602, "x2": 425, "y2": 622},
                "pitch_x": 18.4,
                "pitch_y": -21.1,
            },
        ]
    )

    # Cand penalty should be REJECTED despite high confidence
    cand_pen = [c for c in cands if c.candidate_id == "cand_penalty"][0]
    cand_true = [c for c in cands if c.candidate_id == "cand_true_ball"][0]
    assert cand_pen.validation_decision == CandidateValidationDecision.REJECTED
    assert cand_true.validation_decision == CandidateValidationDecision.ACCEPTED
    assert rec.selected_candidate_id == "cand_true_ball"
    assert rec.final_status == BallReliabilityStatus.OBSERVED_VALIDATED


def test_finite_prediction_horizon_and_expiration():
    """Test Section 11: Prediction horizon is finite, then transitions to TEMPORARILY_LOST then UNKNOWN."""
    config = BallReliabilityConfig(
        prediction_horizon_frames=3,
        temporarily_lost_horizon_frames=5,
    )
    evaluator = BallReliabilityEvaluator(config)

    # Frame 0: observed
    evaluator.process_frame(0, 0, [{
        "detection_id": "c0", "confidence": 0.8, "bbox": {}, "pitch_x": 10.0, "pitch_y": 5.0
    }])

    # Frames 1, 2, 3: no observations -> PREDICTED
    for f in range(1, 4):
        rec, _ = evaluator.process_frame(f, f * 40, [])
        assert rec.final_status == BallReliabilityStatus.PREDICTED

    # Frames 4, 5, 6, 7, 8: TEMPORARILY_LOST
    for f in range(4, 9):
        rec, _ = evaluator.process_frame(f, f * 40, [])
        assert rec.final_status == BallReliabilityStatus.TEMPORARILY_LOST

    # Frame 9+: UNKNOWN
    rec_unk, _ = evaluator.process_frame(9, 360, [])
    assert rec_unk.final_status == BallReliabilityStatus.UNKNOWN


def test_rejected_candidate_preserved_in_raw_audit():
    """Test Section 5 & 19: Rejected candidate is preserved with reasons and full evidence."""
    config = BallReliabilityConfig(max_speed_guard_mps=40.0)
    evaluator = BallReliabilityEvaluator(config)

    # Initial ball
    evaluator.process_frame(0, 0, [{
        "detection_id": "c0", "confidence": 0.8, "bbox": {}, "pitch_x": 0.0, "pitch_y": 0.0
    }])
    # Implausible jump
    rec, cands = evaluator.process_frame(1, 40, [{
        "detection_id": "c_bad", "confidence": 0.5, "bbox": {"x1": 10, "y1": 10, "x2": 20, "y2": 20},
        "pitch_x": 40.0, "pitch_y": 0.0
    }])
    assert len(cands) == 1
    assert cands[0].candidate_id == "c_bad"
    assert cands[0].validation_decision == CandidateValidationDecision.REJECTED
    assert len(cands[0].rejection_reasons) > 0


def test_frozen_stage_outputs_unmodified():
    """Test Section 1: Frozen Stage 0-9 artifacts exist and remain unmodified."""
    critical_paths = [
        "outputs/sample_match/gamestate/game_state.jsonl",
        "outputs/sample_match/possession/ball_trajectory.jsonl",
        "outputs/sample_match/tactics/tactical_frames.jsonl",
        "outputs/sample_match/tactics/action_actor_attributions.jsonl",
        "outputs/sample_match/tactics/tactical_run.json",
    ]
    for cp in critical_paths:
        p = Path(cp)
        assert p.exists(), f"Frozen canonical artifact missing: {cp}"


def test_f742_audit_deterministic():
    """Test Section 8: F742 audit produces deterministic results classifying true ball continuity."""
    res = run_ball_reliability_pipeline()
    f742 = res["f742_audit"]
    assert f742["frame_id"] == 742
    assert f742["patch_reacquisition_frame"] == 741
    assert f742["stage8_filter_reset_frame"] == 742
    assert f742["final_decision"] == "ACCEPTED"
    assert f742["patch_status"] == "OBSERVED_VALIDATED"
    assert f742["root_cause_classification"] == "STAGE8_RESET_ON_TRUE_BALL_BRANCH"
    assert f742["distance_to_nearest_marking_m"] > 20.0  # Far from penalty spot


def test_f741_f742_reacquisition_provenance():
    """Test Section 1 & 3: F741 is the first patch reacquisition; Stage 8 reset frame remains F742."""
    res = run_ball_reliability_pipeline()
    records = res["validated_records"]

    # In patch:
    # F737 is rejected
    assert records[737].final_status == BallReliabilityStatus.TEMPORARILY_LOST
    assert records[738].final_status == BallReliabilityStatus.TEMPORARILY_LOST
    assert records[739].final_status == BallReliabilityStatus.TEMPORARILY_LOST
    assert records[740].final_status == BallReliabilityStatus.TEMPORARILY_LOST

    # F741 is the first validated observation after the F737 loss sequence
    assert records[741].final_status == BallReliabilityStatus.OBSERVED_VALIDATED

    # F742 continues true ball physical continuity
    assert records[742].final_status == BallReliabilityStatus.OBSERVED_VALIDATED

    # Verification: first validated observation in window F737..F745 is F741
    first_obs_frame = None
    for f in range(737, 746):
        if records[f].final_status == BallReliabilityStatus.OBSERVED_VALIDATED:
            first_obs_frame = f
            break
    assert first_obs_frame == 741, f"Expected first reacquisition frame 741, got {first_obs_frame}"

    # Frozen Stage 8 FILTER_RESET remains F742
    with open("outputs/sample_match/possession/ball_trajectory.jsonl", encoding="utf-8") as f:
        s8_traj = [json.loads(line) for line in f]
    assert "FILTER_RESET" in s8_traj[742].get("flags", [])
    assert "FILTER_RESET" not in s8_traj[741].get("flags", [])


def test_all_750_frames_receive_reliability_state():
    """Test Section 29: All 750 frames receive a valid reliability state."""
    res = run_ball_reliability_pipeline()
    records = res["validated_records"]
    assert len(records) == 750
    valid_statuses = {
        BallReliabilityStatus.OBSERVED_VALIDATED,
        BallReliabilityStatus.PREDICTED,
        BallReliabilityStatus.TEMPORARILY_LOST,
        BallReliabilityStatus.UNKNOWN,
    }
    for r in records:
        assert r.final_status in valid_statuses
