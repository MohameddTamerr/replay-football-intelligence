from __future__ import annotations

import json
from pathlib import Path

from replay.cv_reliability import (
    BallCandidate,
    BallReliabilityState,
    ExperimentalBallTracker,
    evaluate_scenario_quality,
)
from replay.scenario.reconciliation import duplicate_link_is_safe, reconcile_confirmed_duplicate
from replay.scenario.schema import TacticalScenario


ROOT = Path(__file__).resolve().parents[1]


def candidate(
    frame: int,
    x: float,
    y: float,
    *,
    confidence: float = .8,
    player_distance: float | None = None,
    image_x: float | None = None,
) -> BallCandidate:
    image_x = x if image_x is None else image_x
    return BallCandidate(
        candidate_id=f"c{frame}-{x}", frame_id=frame, timestamp_ms=frame * 40,
        confidence=confidence,
        image_bbox={"x1": image_x - 2, "y1": 100, "x2": image_x + 2, "y2": 104},
        image_center=(image_x, 102), pitch_x=x, pitch_y=y,
        calibration_supported=True, nearest_player_distance_m=player_distance,
        provenance={"detector": "fixture"},
    )


def test_penalty_spot_false_positive_needs_multiple_negative_signals():
    tracker = ExperimentalBallTracker()
    assert tracker.update(0, 0, [candidate(0, 10, -10)]).state == BallReliabilityState.OBSERVED
    result = tracker.update(1, 40, [candidate(1, 41.5, 0)])
    assert result.state == BallReliabilityState.INFERRED
    assert any("MARKING_INCONSISTENT_WITH_TRACK" in d.reasons for d in result.rejected)


def test_legitimate_stationary_ball_is_observed():
    tracker = ExperimentalBallTracker()
    assert tracker.update(0, 0, [candidate(0, 8, 3)]).state == BallReliabilityState.OBSERVED
    result = tracker.update(1, 40, [candidate(1, 8, 3)])
    assert result.state == BallReliabilityState.OBSERVED
    assert result.velocity_x_mps == 0


def test_legitimate_ball_on_penalty_spot_with_player_support_is_observed():
    tracker = ExperimentalBallTracker()
    result = tracker.update(0, 0, [candidate(0, 41.5, 0, player_distance=.5)])
    assert result.state == BallReliabilityState.OBSERVED


def test_penalty_spot_candidate_can_gain_temporal_support():
    tracker = ExperimentalBallTracker()
    first = tracker.update(0, 0, [candidate(0, -41.5, 0)])
    second = tracker.update(1, 40, [candidate(1, -41.5, 0)])
    assert first.state == BallReliabilityState.UNKNOWN
    assert second.state == BallReliabilityState.OBSERVED


def test_occlusion_is_bounded_then_unknown_without_fake_observation():
    tracker = ExperimentalBallTracker(max_inferred_frames=2)
    tracker.update(0, 0, [candidate(0, 0, 5)])
    assert tracker.update(1, 40, []).state == BallReliabilityState.INFERRED
    assert tracker.update(2, 80, []).state == BallReliabilityState.INFERRED
    result = tracker.update(3, 120, [])
    assert result.state == BallReliabilityState.UNKNOWN
    assert result.x_m is None and result.y_m is None
    assert result.provenance["unknown_reason"] == "INFERENCE_HORIZON_EXCEEDED"


def test_unknown_before_any_supported_observation_has_no_invented_location():
    result = ExperimentalBallTracker().update(0, 0, [])
    assert result.state == BallReliabilityState.UNKNOWN
    assert result.x_m is None and result.y_m is None
    assert result.provenance["unknown_reason"] == "NO_TRUSTED_OBSERVATION"


def test_camera_motion_in_image_space_does_not_break_pitch_association():
    tracker = ExperimentalBallTracker()
    tracker.update(0, 0, [candidate(0, 3, 4, image_x=200)])
    result = tracker.update(1, 40, [candidate(1, 3.1, 4, image_x=480)])
    assert result.state == BallReliabilityState.OBSERVED
    assert result.provenance["camera_motion_compensation"] == "per_frame_image_to_pitch_homography"


def test_duplicate_player_link_requires_overlap_evidence_not_proximity_only():
    strong = {"overlap_frames": 20, "median_bbox_iou": .95, "median_pitch_distance_m": .05,
              "appearance_similarity": .95, "same_source_pixels_ratio": .8}
    assert duplicate_link_is_safe(strong)
    assert not duplicate_link_is_safe({**strong, "median_bbox_iou": .05})


def test_reconciliation_preserves_original_ids_and_does_not_mutate_source():
    source = json.loads((ROOT / "viewer/tactical-3d/public/data/sample_match_10s.json").read_text())
    corrected = reconcile_confirmed_duplicate(
        source, "track:31", "track:32", proposed_id="proposal:test",
        confidence=.97, provenance="unit_test_confirmed_overlap",
    )
    assert len(source["entities"]) == 28
    proposed = next(entity for entity in corrected["entities"] if entity["entity_id"].startswith("proposal:"))
    assert proposed["original_tracker_ids"] == [31, 32]
    assert proposed["team_id"] == "UNKNOWN"


def test_scenario_export_compatibility_with_reliability_fields():
    path = ROOT / "outputs/validation/cv_reliability/experimental_scenario.json"
    if not path.exists():
        return
    scenario = TacticalScenario.model_validate_json(path.read_text())
    assert len(scenario.frames) == 250
    assert all(frame.ball is None or frame.ball.reliability_state in {"OBSERVED", "INFERRED"} for frame in scenario.frames)


def test_reality_check_unknown_is_not_rendered_as_a_ball():
    path = ROOT / "outputs/validation/ball_reality_check/run_001/experimental_pipeline/experimental_scenario.json"
    if not path.exists():
        return
    scenario = TacticalScenario.model_validate_json(path.read_text())
    unknown = [frame for frame in scenario.frames if frame.ball_reliability_state == "UNKNOWN"]
    assert [frame.frame_id for frame in unknown] == [124, 241, 242]
    assert all(frame.ball is None for frame in unknown)


def test_reality_review_predictions_and_human_decisions_are_separate():
    root = ROOT / "outputs/validation/ball_reality_check/run_001"
    if not root.exists():
        return
    manifest = json.loads((root / "review_manifest.json").read_text())
    decisions = json.loads((root / "human_review_decisions.json").read_text())
    assert manifest["case_count"] == 15
    assert not manifest["human_labels_prepopulated"]
    assert decisions["decisions"] == []
    assert all(case["allowed_actions"] == [
        "CORRECT_BALL", "INCORRECT_BALL", "UNCERTAIN_NOT_VISIBLE"
    ] for case in manifest["cases"])


def test_training_quality_is_separate_from_playback():
    result = evaluate_scenario_quality(
        focal_identity_resolved=False,
        ball_state_at_decision="MISSING",
        ball_required=True,
        ball_demonstrably_incorrect=False,
        critical_players_reliable=False,
        calibration_independently_supported=False,
    )
    assert result.playback_available
    assert not result.tactical_assessment_suitable
    assert "ESSENTIAL_BALL_LOCATION_UNAVAILABLE" in result.blocking_reasons
