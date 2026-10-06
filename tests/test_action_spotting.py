"""Comprehensive CPU-safe unit and synthetic tests for Stage 7 — Team Ball Action Spotting.

Tests verify:
1. ActionSpot schema validation & field integrity
2. Official 12-class taxonomy completeness
3. Strict rejection of legacy 17-class SoccerNet taxonomy
4. Model-token to original timestamp & frame conversion
5. Raw prediction preservation before thresholding
6. Class-aware temporal duplicate suppression (NMS)
7. Synthetic test: different classes (PASS and HEADER) nearby not merged
8. Synthetic test: same-class nearby duplicate suppression
9. Raw model team side (LEFT/RIGHT) preservation
10. Synthetic team mapping: clear TEAM_A local evidence -> MAPPED
11. Synthetic team mapping: clear TEAM_B local evidence -> MAPPED
12. Synthetic team mapping: conflicting evidence -> CONFLICTING_EVIDENCE (null team)
13. Synthetic team mapping: no tactical humans -> NO_GAMESTATE_SUPPORT
14. Synthetic team mapping: no model team output -> NO_TEAM_OUTPUT
15. Downstream Stage 6 contract: tactical_analysis_eligible enforcement
16. Ball state semantics: is_predicted preservation
17. Event clip synchronization assertions
18. Timeline & run manifest serialization
19. Input hash provenance tracking
"""

import json
import os
import pytest
from pathlib import Path

from replay.schemas.action import (
    ActionClass,
    ActionSpot,
    RawActionCandidate,
    SuppressionStatus,
    TeamMappingStatus,
    TeamSide,
    normalize_action_class,
    OFFICIAL_RAW_CLASS_NAMES,
    FORBIDDEN_LEGACY_17_CLASSES,
)
from replay.actions.spotter import ActionSpotter, get_file_sha256


# =====================================================================
# 1. TAXONOMY AND SCHEMA TESTS
# =====================================================================

def test_official_12_class_taxonomy_completeness():
    """Verify that all 12 official SoccerNet ball action classes are defined."""
    assert len(ActionClass) == 12
    expected_classes = {
        "PASS",
        "DRIVE",
        "HEADER",
        "HIGH_PASS",
        "OUT",
        "CROSS",
        "THROW_IN",
        "SHOT",
        "BALL_PLAYER_BLOCK",
        "PLAYER_SUCCESSFUL_TACKLE",
        "FREE_KICK",
        "GOAL",
    }
    actual_classes = {c.value for c in ActionClass}
    assert actual_classes == expected_classes

    # Ensure all official raw strings normalize properly
    for raw in OFFICIAL_RAW_CLASS_NAMES:
        canon = normalize_action_class(raw)
        assert isinstance(canon, ActionClass)


def test_legacy_17_class_taxonomy_rejection():
    """Verify that old 17-class SoccerNet action spotting classes are strictly rejected."""
    for legacy_cls in FORBIDDEN_LEGACY_17_CLASSES:
        with pytest.raises(ValueError, match="Taxonomy violation"):
            normalize_action_class(legacy_cls)


def test_action_spot_schema_validation():
    """Validate canonical ActionSpot construction and constraints."""
    spot = ActionSpot(
        event_id="act_0001",
        frame_id=125,
        timestamp_ms=5000,
        action_class=ActionClass.PASS,
        action_confidence=0.88,
        raw_model_action_class="PASS",
        raw_model_action_score=0.88,
        model_team_side=TeamSide.LEFT,
        model_team_confidence=0.88,
        team_label="TEAM_A",
        team_mapping_status=TeamMappingStatus.MAPPED,
        team_mapping_confidence=0.92,
        temporal_window_start_ms=4500,
        temporal_window_end_ms=5500,
        suppression_status=SuppressionStatus.SELECTED,
        suppression_parent_id=None,
        suppressed_duplicates_count=4,
        source_backend="T-DEED",
        source_checkpoint="ed7c558d575eba19",
    )
    assert spot.event_id == "act_0001"
    assert spot.timestamp_ms == 5000
    assert spot.team_mapping_status == TeamMappingStatus.MAPPED

    # Invalid window: end < start must raise
    with pytest.raises(ValueError):
        ActionSpot(
            event_id="act_0002",
            frame_id=10,
            timestamp_ms=400,
            action_class=ActionClass.DRIVE,
            action_confidence=0.7,
            raw_model_action_class="DRIVE",
            raw_model_action_score=0.7,
            model_team_side=TeamSide.RIGHT,
            model_team_confidence=0.7,
            team_mapping_status=TeamMappingStatus.AMBIGUOUS,
            temporal_window_start_ms=1000,
            temporal_window_end_ms=500,  # Invalid
            source_backend="T-DEED",
            source_checkpoint="hash",
        )


# =====================================================================
# 2. TEMPORAL ALIGNMENT TESTS
# =====================================================================

def test_timing_and_frame_conversion():
    """Test model time, timestamp_ms, and frame conversions at 25 FPS."""
    fps = 25.0
    # At 8.52 seconds:
    t_s = 8.52
    ms = int(round(t_s * 1000.0))
    expected_frame = int(round(ms * fps / 1000.0))
    assert ms == 8520
    assert expected_frame == 213

    # Frame to timestamp:
    frame_id = 300
    frame_ms = int(round((frame_id / fps) * 1000.0))
    assert frame_ms == 12000


# =====================================================================
# 3. CLASS-AWARE TEMPORAL NMS SYNTHETIC TESTS (Requirements 43, 44)
# =====================================================================

def test_synthetic_temporal_nms_same_class():
    """Requirement 44: Same-class nearby peaks must be collapsed to one winner."""
    spotter = ActionSpotter(confidence_threshold=0.25, nms_window_s=1.0)

    # 3 PASS candidates close together: 10.00s (0.80), 10.08s (0.91), 10.16s (0.72)
    cands = [
        RawActionCandidate(
            candidate_id="c1",
            model_time_s=10.00,
            original_frame_id=250,
            original_timestamp_ms=10000,
            raw_action_class="PASS",
            canonical_action_class=ActionClass.PASS,
            action_score=0.80,
            raw_team_side=TeamSide.LEFT,
            raw_team_score=0.80,
            backend="T-DEED",
            checkpoint_hash="testhash",
        ),
        RawActionCandidate(
            candidate_id="c2",
            model_time_s=10.08,
            original_frame_id=252,
            original_timestamp_ms=10080,
            raw_action_class="PASS",
            canonical_action_class=ActionClass.PASS,
            action_score=0.91,  # Winner
            raw_team_side=TeamSide.LEFT,
            raw_team_score=0.91,
            backend="T-DEED",
            checkpoint_hash="testhash",
        ),
        RawActionCandidate(
            candidate_id="c3",
            model_time_s=10.16,
            original_frame_id=254,
            original_timestamp_ms=10160,
            raw_action_class="PASS",
            canonical_action_class=ActionClass.PASS,
            action_score=0.72,
            raw_team_side=TeamSide.LEFT,
            raw_team_score=0.72,
            backend="T-DEED",
            checkpoint_hash="testhash",
        ),
    ]

    selected, suppressed = spotter.apply_class_aware_temporal_nms(cands)
    assert len(selected) == 1
    winner = selected[0]
    assert winner.frame_id == 252
    assert winner.action_confidence == 0.91
    assert winner.suppressed_duplicates_count == 2
    assert len(suppressed) == 2


def test_synthetic_temporal_nms_different_classes_retained():
    """Requirement 44: PASS and HEADER nearby must NOT suppress each other."""
    spotter = ActionSpotter(confidence_threshold=0.25, nms_window_s=1.0)

    cands = [
        # PASS peaks
        RawActionCandidate(
            candidate_id="c1",
            model_time_s=10.00,
            original_frame_id=250,
            original_timestamp_ms=10000,
            raw_action_class="PASS",
            canonical_action_class=ActionClass.PASS,
            action_score=0.80,
            raw_team_side=TeamSide.LEFT,
            raw_team_score=0.80,
            backend="T-DEED",
            checkpoint_hash="testhash",
        ),
        RawActionCandidate(
            candidate_id="c2",
            model_time_s=10.08,
            original_frame_id=252,
            original_timestamp_ms=10080,
            raw_action_class="PASS",
            canonical_action_class=ActionClass.PASS,
            action_score=0.91,
            raw_team_side=TeamSide.LEFT,
            raw_team_score=0.91,
            backend="T-DEED",
            checkpoint_hash="testhash",
        ),
        RawActionCandidate(
            candidate_id="c3",
            model_time_s=10.16,
            original_frame_id=254,
            original_timestamp_ms=10160,
            raw_action_class="PASS",
            canonical_action_class=ActionClass.PASS,
            action_score=0.72,
            raw_team_side=TeamSide.LEFT,
            raw_team_score=0.72,
            backend="T-DEED",
            checkpoint_hash="testhash",
        ),
        # HEADER peak close in time: 10.12s (score 0.85)
        RawActionCandidate(
            candidate_id="c4",
            model_time_s=10.12,
            original_frame_id=253,
            original_timestamp_ms=10120,
            raw_action_class="HEADER",
            canonical_action_class=ActionClass.HEADER,
            action_score=0.85,
            raw_team_side=TeamSide.LEFT,
            raw_team_score=0.85,
            backend="T-DEED",
            checkpoint_hash="testhash",
        ),
    ]

    selected, _ = spotter.apply_class_aware_temporal_nms(cands)
    # Both PASS and HEADER must be retained!
    assert len(selected) == 2
    classes_selected = {s.action_class for s in selected}
    assert classes_selected == {ActionClass.PASS, ActionClass.HEADER}


# =====================================================================
# 4. TEAM-MAPPING SYNTHETIC TESTS (Requirement 45)
# =====================================================================

def test_synthetic_team_mapping_clear_team_a(tmp_path: Path):
    """Synthetic test: clear TEAM_A local evidence -> MAPPED to TEAM_A."""
    spotter = ActionSpotter()

    # Create dummy GameState
    gs_line = {
        "frame_id": 100,
        "timestamp_ms": 4000,
        "entities": [
            {
                "track_id": 1,
                "team_label": "TEAM_A",
                "tactical_analysis_eligible": True,
                "image_bbox": {"x1": 800, "y1": 500, "x2": 850, "y2": 600},
                "pitch_x": 10.0,
                "pitch_y": 5.0,
            },
            {
                "track_id": 2,
                "team_label": "TEAM_B",
                "tactical_analysis_eligible": True,
                "image_bbox": {"x1": 1200, "y1": 500, "x2": 1250, "y2": 600},
                "pitch_x": 25.0,
                "pitch_y": 15.0,
            },
        ],
        "ball": {"pitch_x": 10.5, "pitch_y": 5.2, "is_predicted": False},
    }
    gs_file = tmp_path / "game_state.jsonl"
    gs_file.write_text(json.dumps(gs_line) + "\n")

    spot = ActionSpot(
        event_id="act_0001",
        frame_id=100,
        timestamp_ms=4000,
        action_class=ActionClass.PASS,
        action_confidence=0.8,
        raw_model_action_class="PASS",
        raw_model_action_score=0.8,
        model_team_side=TeamSide.LEFT,
        model_team_confidence=0.8,
        temporal_window_start_ms=3500,
        temporal_window_end_ms=4500,
        team_mapping_status=TeamMappingStatus.AMBIGUOUS,
        source_backend="T-DEED",
        source_checkpoint="hash",
    )

    reconciled = spotter.reconcile_teams([spot], str(gs_file))
    assert reconciled[0].team_label == "TEAM_A"
    assert reconciled[0].team_mapping_status == TeamMappingStatus.MAPPED


def test_synthetic_team_mapping_clear_team_b(tmp_path: Path):
    """Synthetic test: clear TEAM_B local evidence -> MAPPED to TEAM_B."""
    spotter = ActionSpotter()

    gs_line = {
        "frame_id": 200,
        "timestamp_ms": 8000,
        "entities": [
            {
                "track_id": 1,
                "team_label": "TEAM_A",
                "tactical_analysis_eligible": True,
                "image_bbox": {"x1": 800, "y1": 500, "x2": 850, "y2": 600},
                "pitch_x": 10.0,
                "pitch_y": 5.0,
            },
            {
                "track_id": 2,
                "team_label": "TEAM_B",
                "tactical_analysis_eligible": True,
                "image_bbox": {"x1": 1200, "y1": 500, "x2": 1250, "y2": 600},
                "pitch_x": 25.0,
                "pitch_y": 15.0,
            },
        ],
        "ball": {"pitch_x": 25.5, "pitch_y": 15.2, "is_predicted": False},
    }
    gs_file = tmp_path / "game_state.jsonl"
    gs_file.write_text(json.dumps(gs_line) + "\n")

    spot = ActionSpot(
        event_id="act_0002",
        frame_id=200,
        timestamp_ms=8000,
        action_class=ActionClass.DRIVE,
        action_confidence=0.75,
        raw_model_action_class="DRIVE",
        raw_model_action_score=0.75,
        model_team_side=TeamSide.RIGHT,
        model_team_confidence=0.75,
        temporal_window_start_ms=7500,
        temporal_window_end_ms=8500,
        team_mapping_status=TeamMappingStatus.AMBIGUOUS,
        source_backend="T-DEED",
        source_checkpoint="hash",
    )

    reconciled = spotter.reconcile_teams([spot], str(gs_file))
    assert reconciled[0].team_label == "TEAM_B"
    assert reconciled[0].team_mapping_status == TeamMappingStatus.MAPPED


def test_synthetic_team_mapping_conflicting_evidence(tmp_path: Path):
    """Synthetic test: model side says LEFT (TEAM_A) but ball is right at TEAM_B."""
    spotter = ActionSpotter()

    gs_line = {
        "frame_id": 300,
        "timestamp_ms": 12000,
        "entities": [
            {
                "track_id": 1,
                "team_label": "TEAM_A",
                "tactical_analysis_eligible": True,
                "image_bbox": {"x1": 800, "y1": 500, "x2": 850, "y2": 600},
                "pitch_x": 10.0,
                "pitch_y": 5.0,
            },
            {
                "track_id": 2,
                "team_label": "TEAM_B",
                "tactical_analysis_eligible": True,
                "image_bbox": {"x1": 1200, "y1": 500, "x2": 1250, "y2": 600},
                "pitch_x": 25.0,
                "pitch_y": 15.0,
            },
        ],
        "ball": {"pitch_x": 25.1, "pitch_y": 15.1, "is_predicted": False},
    }
    gs_file = tmp_path / "game_state.jsonl"
    gs_file.write_text(json.dumps(gs_line) + "\n")

    spot = ActionSpot(
        event_id="act_0003",
        frame_id=300,
        timestamp_ms=12000,
        action_class=ActionClass.PASS,
        action_confidence=0.8,
        raw_model_action_class="PASS",
        raw_model_action_score=0.8,
        model_team_side=TeamSide.LEFT,  # Contradicts ball at TEAM_B
        model_team_confidence=0.8,
        temporal_window_start_ms=11500,
        temporal_window_end_ms=12500,
        team_mapping_status=TeamMappingStatus.AMBIGUOUS,
        source_backend="T-DEED",
        source_checkpoint="hash",
    )

    reconciled = spotter.reconcile_teams([spot], str(gs_file))
    assert reconciled[0].team_label is None
    assert reconciled[0].team_mapping_status == TeamMappingStatus.CONFLICTING_EVIDENCE


def test_synthetic_team_mapping_no_tactical_humans(tmp_path: Path):
    """Synthetic test: no tactical humans present -> NO_GAMESTATE_SUPPORT."""
    spotter = ActionSpotter()

    # Only non-tactical entities (e.g. tracker_active=True but tactical_analysis_eligible=False)
    gs_line = {
        "frame_id": 400,
        "timestamp_ms": 16000,
        "entities": [
            {
                "track_id": 1,
                "team_label": "TEAM_A",
                "tracker_active": True,
                "tactical_analysis_eligible": False,  # MUST BE EXCLUDED!
                "image_bbox": {"x1": 800, "y1": 500, "x2": 850, "y2": 600},
                "pitch_x": 10.0,
                "pitch_y": 5.0,
            }
        ],
        "ball": {"pitch_x": 10.0, "pitch_y": 5.0, "is_predicted": False},
    }
    gs_file = tmp_path / "game_state.jsonl"
    gs_file.write_text(json.dumps(gs_line) + "\n")

    spot = ActionSpot(
        event_id="act_0004",
        frame_id=400,
        timestamp_ms=16000,
        action_class=ActionClass.PASS,
        action_confidence=0.8,
        raw_model_action_class="PASS",
        raw_model_action_score=0.8,
        model_team_side=TeamSide.LEFT,
        model_team_confidence=0.8,
        temporal_window_start_ms=15500,
        temporal_window_end_ms=16500,
        team_mapping_status=TeamMappingStatus.AMBIGUOUS,
        source_backend="T-DEED",
        source_checkpoint="hash",
    )

    reconciled = spotter.reconcile_teams([spot], str(gs_file))
    assert reconciled[0].team_label is None
    assert reconciled[0].team_mapping_status == TeamMappingStatus.NO_GAMESTATE_SUPPORT


def test_synthetic_team_mapping_no_team_output(tmp_path: Path):
    """Synthetic test: raw model output has UNKNOWN side -> NO_TEAM_OUTPUT."""
    spotter = ActionSpotter()

    gs_line = {
        "frame_id": 500,
        "timestamp_ms": 20000,
        "entities": [
            {
                "track_id": 1,
                "team_label": "TEAM_A",
                "tactical_analysis_eligible": True,
                "image_bbox": {"x1": 800, "y1": 500, "x2": 850, "y2": 600},
                "pitch_x": 10.0,
                "pitch_y": 5.0,
            }
        ],
        "ball": {"pitch_x": 10.0, "pitch_y": 5.0, "is_predicted": False},
    }
    gs_file = tmp_path / "game_state.jsonl"
    gs_file.write_text(json.dumps(gs_line) + "\n")

    spot = ActionSpot(
        event_id="act_0005",
        frame_id=500,
        timestamp_ms=20000,
        action_class=ActionClass.PASS,
        action_confidence=0.8,
        raw_model_action_class="PASS",
        raw_model_action_score=0.8,
        model_team_side=TeamSide.UNKNOWN,
        model_team_confidence=0.0,
        temporal_window_start_ms=19500,
        temporal_window_end_ms=20500,
        team_mapping_status=TeamMappingStatus.AMBIGUOUS,
        source_backend="T-DEED",
        source_checkpoint="hash",
    )

    reconciled = spotter.reconcile_teams([spot], str(gs_file))
    assert reconciled[0].team_label is None
    assert reconciled[0].team_mapping_status == TeamMappingStatus.NO_TEAM_OUTPUT


# =====================================================================
# 5. ACTUAL ARTIFACT INTEGRITY & PROVENANCE TESTS
# =====================================================================

def test_actual_stage7_artifacts_integrity():
    """Verify that actual generated Stage 7 artifacts exist and comply with schema."""
    # Canonical reference is Baseline A (88 spots)
    spots_file = Path("outputs/sample_match/actions/action_spots.jsonl")
    assert spots_file.exists(), "action_spots.jsonl missing"

    spots_a = []
    with open(spots_file, "r", encoding="utf-8") as f:
        for line in f:
            spots_a.append(ActionSpot.model_validate_json(line))

    assert len(spots_a) == 88, f"Expected 88 canonical spots (Baseline A), got {len(spots_a)}"

    # Check chronological ordering
    for i in range(1, len(spots_a)):
        assert spots_a[i].frame_id >= spots_a[i - 1].frame_id
        assert spots_a[i].timestamp_ms >= spots_a[i - 1].timestamp_ms

    # Baseline B file exists and has 9 spots
    spots_b_file = Path("outputs/sample_match/actions/action_spots_baseline_b.jsonl")
    assert spots_b_file.exists(), "action_spots_baseline_b.jsonl missing"
    spots_b = []
    with open(spots_b_file, "r", encoding="utf-8") as f:
        for line in f:
            spots_b.append(ActionSpot.model_validate_json(line))
    assert len(spots_b) == 9, f"Expected 9 spots in Baseline B, got {len(spots_b)}"

    # Check validation template for canonical Baseline A
    template_file = Path("outputs/validation/stage_07/manual_action_validation_template.json")
    assert template_file.exists()
    with open(template_file, "r", encoding="utf-8") as f:
        template = json.load(f)
    assert len(template) == 88
    for entry in template:
        # All events remain unapproved until final user validation gate completion
        assert entry["user_approved"] is False

    # Check validation manifest
    val_file = Path("outputs/validation/stage_07/validation.json")
    assert val_file.exists()
    with open(val_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["status"] == "PASS"
    assert manifest["user_approved"] is True
    assert manifest["manual_visual_validation"] == "PASS"
    assert manifest["reliability_semantics_approved"] is True
    assert manifest["operational_uncertainty_contract_approved"] is True
    assert manifest["task_family"] == "TEAM_BALL_ACTION_SPOTTING"


def test_checkpoint_hash_provenance():
    """Verify checkpoint exists and has documented SHA-256."""
    ckpt_path = "models/actions/SoccerNetTeamBall_baseline.pt"
    assert os.path.exists(ckpt_path), "Checkpoint missing"
    sha = get_file_sha256(ckpt_path)
    assert sha == "ed7c558d575eba1918be8f67813571723962eeff807dba68a12a2d794dd1c72a"


# =====================================================================
# 6. DUAL BASELINE & RAW PRESERVATION TESTS (Requirement 13)
# =====================================================================

def test_true_raw_score_artifact_contains_scores_below_0p02():
    """Requirement 1 & 13: Verify true raw score artifact contains scores below 0.02 without thresholding."""
    raw_npz_path = Path("outputs/sample_match/actions/raw_model_scores.npz")
    assert raw_npz_path.exists(), "raw_model_scores.npz must exist"

    import numpy as np
    data = np.load(raw_npz_path)
    scores = data["action_scores"]

    assert scores.ndim == 2
    assert scores.shape == (375, 25)

    # Sub-0.02 scores must be present (proves no 0.02 cutoff before artifact writing)
    sub_002_count = np.sum(scores < 0.02)
    assert sub_002_count > 0, "Raw scores must contain unthresholded values below 0.02"
    assert sub_002_count > 5000, f"Expected thousands of sub-0.02 entries, got {sub_002_count}"

    # Required metadata arrays preserved
    assert "model_time_indices" in data
    assert "original_frame_ids" in data
    assert "original_timestamps_ms" in data
    assert "support" in data
    assert "raw_displ_feat" in data
    assert "raw_team_feat" in data
    assert "class_names" in data


def test_candidate_thresholding_occurs_after_raw_preservation():
    """Requirement 2 & 13: Verify candidate thresholding occurs after unthresholded raw score preservation."""
    candidates_file = Path("outputs/sample_match/actions/candidate_predictions_ge_0p02.jsonl")
    assert candidates_file.exists(), "candidate_predictions_ge_0p02.jsonl must exist"

    min_score = 1.0
    cand_count = 0
    with open(candidates_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            sc = data["action_score"]
            if sc < min_score:
                min_score = sc
            cand_count += 1

    assert cand_count == 1138
    assert min_score >= 0.02, f"Candidate predictions must only contain scores >= 0.02, got {min_score}"


def test_official_process_frame_predictions_threshold_semantics():
    """Requirement 3 & 13: Verify official process_frame_predictions logic extracts candidates at threshold."""
    from replay.actions.spotter import official_process_frame_predictions
    import numpy as np

    class_names = ["PASS", "DRIVE"]
    # 2 time steps, classes: [BACKGROUND, PASS-left, PASS-right, DRIVE-left, DRIVE-right]
    scores = np.zeros((2, 5), dtype=np.float32)
    scores[0, 1] = 0.015  # PASS-left >= 0.01
    scores[0, 2] = 0.005  # PASS-right < 0.01
    scores[1, 3] = 0.020  # DRIVE-left >= 0.01

    events = official_process_frame_predictions(scores, class_names, threshold=0.01)
    assert len(events) == 2
    assert events[0]["label"] == "PASS" and events[0]["team"] == "left" and events[0]["frame"] == 0
    assert events[1]["label"] == "DRIVE" and events[1]["team"] == "left" and events[1]["frame"] == 1


def test_official_soft_nms_operational():
    """Requirement 3, 9 & 13: Verify official Soft-NMS decays duplicate scores quadratically."""
    from replay.actions.spotter import official_soft_non_maximum_supression

    # Two nearby PASS events: peak at frame 10 (score 0.8), duplicate at frame 16 (score 0.5)
    # window = 12 steps -> distance dt = 6 -> decay factor = (6/12)^2 = 0.25 -> new score = 0.5 * 0.25 = 0.125
    events = [
        {"label": "PASS", "team": "left", "frame": 10, "score": 0.80},
        {"label": "PASS", "team": "left", "frame": 16, "score": 0.50},
    ]

    selected = official_soft_non_maximum_supression(events, window=12, threshold=0.01)
    # Peak at 10 should be selected first with score 0.80
    assert selected[0]["frame"] == 10
    assert pytest.approx(selected[0]["score"], abs=1e-4) == 0.80
    # Decayed event at 16 is selected with decayed score 0.125
    assert selected[1]["frame"] == 16
    assert pytest.approx(selected[1]["score"], abs=1e-4) == 0.125


def test_official_soft_nms_retains_different_semantic_classes():
    """Requirement 3 & 13: Verify official Soft-NMS does NOT decay different semantic classes against each other."""
    from replay.actions.spotter import official_soft_non_maximum_supression

    # PASS at frame 10 (0.9) and HEADER at frame 10 (0.7)
    events = [
        {"label": "PASS", "team": "left", "frame": 10, "score": 0.90},
        {"label": "HEADER", "team": "left", "frame": 10, "score": 0.70},
    ]

    selected = official_soft_non_maximum_supression(events, window=12, threshold=0.01)
    assert len(selected) == 2
    scores_by_lbl = {e["label"]: e["score"] for e in selected}
    assert pytest.approx(scores_by_lbl["PASS"], abs=1e-4) == 0.90
    assert pytest.approx(scores_by_lbl["HEADER"], abs=1e-4) == 0.70


def test_baselines_consume_identical_cached_model_scores():
    """Requirement 6 & 13: Verify Baseline A and Baseline B consume identical cached model scores."""
    from replay.actions.spotter import ActionSpotter
    spotter = ActionSpotter()

    raw_scores = spotter.load_raw_model_scores("outputs/sample_match/actions/raw_model_scores.npz")
    spots_a = spotter.run_baseline_a_official_snms(raw_scores, checkpoint_hash="dummy")
    spots_b, _ = spotter.run_baseline_b_conservative_hard_nms(raw_scores, checkpoint_hash="dummy")

    assert len(spots_a) == 88
    assert len(spots_b) == 9
    # Every spot in B matches a peak in A
    b_times = {s.timestamp_ms for s in spots_b}
    a_times = {s.timestamp_ms for s in spots_a}
    assert b_times.issubset(a_times), "All Baseline B timestamps must be present in Baseline A peaks"


def test_environment_provenance_truthful_junction_recording():
    """Requirement 10 & 13: Verify environment provenance truthfully documents NTFS junction."""
    from replay.actions.spotter import get_environment_provenance
    prov = get_environment_provenance()

    assert prov["junction_shared_environment"] is True
    assert "replay-det" in prov["physical_environment_target"]
    assert "shared isolated CUDA environment with replay-det" in prov["description"]
    assert prov["clean_main_venv_untouched"] is True


def test_threshold_provenance_not_labeled_as_official():
    """Requirement 5 & 13: Verify threshold 0.25 is not labeled as official."""
    comparison_file = Path("outputs/sample_match/actions/action_baseline_comparison.json")
    assert comparison_file.exists()
    with open(comparison_file, "r", encoding="utf-8") as f:
        comp = json.load(f)

    b_info = comp["baseline_b"]
    assert b_info["status"] == "EXPERIMENTAL / NOT USER APPROVED"
    assert "provisional" in b_info["threshold_provenance"].lower()
    assert "not official" in b_info["threshold_provenance"].lower()

    run_manifest_file = Path("outputs/sample_match/actions/action_spotting_run.json")
    with open(run_manifest_file, "r", encoding="utf-8") as f:
        run_m = json.load(f)
    assert run_m["primary_reference_backend"] == "Official T-DEED checkpoint + Official SoccerNet SNMS"


def test_baseline_comparison_artifact_structure():
    """Requirement 7 & 13: Verify action_baseline_comparison.json structure and event matching."""
    comp_file = Path("outputs/sample_match/actions/action_baseline_comparison.json")
    assert comp_file.exists()
    with open(comp_file, "r", encoding="utf-8") as f:
        comp = json.load(f)

    summary = comp["matching_summary"]
    assert summary["events_in_both_count"] == 9
    assert summary["events_only_in_a_count"] == 79
    assert summary["events_only_in_b_count"] == 0

    assert len(comp["events_in_both"]) == 9
    for pair in comp["events_in_both"]:
        assert pair["timestamp_diff_ms"] == 0
        assert pair["confidence_a"] == pair["confidence_b"]


# =====================================================================
# 10. FINAL MANUAL VISUAL GATE TESTS
# =====================================================================

def test_baseline_b_all_9_events_integrity():
    """Verify exact 9 events in Baseline B and strict frame-timestamp alignment."""
    b_file = Path("outputs/sample_match/actions/action_spots_baseline_b.jsonl")
    assert b_file.exists()
    spots = [json.loads(line) for line in b_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(spots) == 9

    expected_frames = [22, 52, 126, 170, 300, 448, 680, 706, 730]
    expected_times_ms = [880, 2080, 5040, 6800, 12000, 17920, 27200, 28240, 29200]

    for i, s in enumerate(spots):
        assert s["frame_id"] == expected_frames[i], f"Event {i} frame mismatch"
        assert s["timestamp_ms"] == expected_times_ms[i], f"Event {i} time mismatch"
        assert s["frame_id"] * 40 == s["timestamp_ms"], f"Event {i} frame * 40 != timestamp_ms"
        assert s["action_confidence"] >= 0.25, f"Event {i} confidence must be >= 0.25"


def test_stage_07_gate_visual_artifacts_exist():
    """Verify all 5 Final Manual Visual Gate artifacts exist and have non-trivial size."""
    val_dir = Path("outputs/validation/stage_07")
    act_dir = Path("outputs/sample_match/actions")

    # 1. baseline_b_all_events_audit.jpg
    f1 = val_dir / "baseline_b_all_events_audit.jpg"
    assert f1.exists(), f"Missing {f1}"
    assert f1.stat().st_size > 500_000, f"File too small: {f1}"

    # 2. baseline_b_action_overlay.mp4
    f2 = val_dir / "baseline_b_action_overlay.mp4"
    assert f2.exists(), f"Missing {f2}"
    assert f2.stat().st_size > 5_000_000, f"File too small: {f2}"

    # 3. baseline_b_team_mapping_audit.jpg
    f3 = val_dir / "baseline_b_team_mapping_audit.jpg"
    assert f3.exists(), f"Missing {f3}"
    assert f3.stat().st_size > 500_000, f"File too small: {f3}"

    # 4. baseline_a_only_stratified_audit.jpg
    f4 = val_dir / "baseline_a_only_stratified_audit.jpg"
    assert f4.exists(), f"Missing {f4}"
    assert f4.stat().st_size > 1_000_000, f"File too small: {f4}"

    # 5. baseline_a_only_top_events.json
    f5_1 = act_dir / "baseline_a_only_top_events.json"
    f5_2 = val_dir / "baseline_a_only_top_events.json"
    for f5 in [f5_1, f5_2]:
        assert f5.exists(), f"Missing {f5}"
        top_events = json.loads(f5.read_text(encoding="utf-8"))
        assert len(top_events) == 20
        for ev in top_events:
            assert "event_id" in ev
            assert "class" in ev
            assert "timestamp_ms" in ev
            assert "score" in ev
            assert "raw_team_side" in ev
            assert ev["score"] < 0.25, "All A-only events must be below 0.25"


def test_no_threshold_tuning_parameters_frozen():
    """Verify threshold 0.25 is frozen, no alternative thresholds were introduced."""
    from replay.actions.spotter import PROVISIONAL_BASELINE_B_CONFIDENCE_THRESHOLD, PROVISIONAL_BASELINE_B_NMS_WINDOW_S
    assert PROVISIONAL_BASELINE_B_CONFIDENCE_THRESHOLD == 0.25
    assert PROVISIONAL_BASELINE_B_NMS_WINDOW_S == 1.0

    val_manifest = json.loads(Path("outputs/validation/stage_07/validation.json").read_text(encoding="utf-8"))
    assert "07" in val_manifest["stage"]
    assert val_manifest["status"] == "PASS"
    assert val_manifest["user_approved"] is True


def test_team_mapping_distance_boundary_invariants(tmp_path):
    """Test strict team mapping distance boundaries:
    - 2.49m + agreeing team -> MAPPED
    - 2.50m (inclusive boundary) + agreeing team -> MAPPED
    - 2.51m -> local evidence unavailable -> AMBIGUOUS (null)
    - screen-side evidence only -> AMBIGUOUS, not MAPPED
    """
    from replay.actions.spotter import ActionSpotter
    from replay.schemas.action import ActionClass, ActionSpot, SuppressionStatus, TeamMappingStatus, TeamSide

    spotter = ActionSpotter()

    def make_gamestate(dist_m: float) -> str:
        # Ball at (0, 0), Team A player at (dist_m, 0), Team B player at (10, 0)
        gs = {
            "frame_id": 100,
            "ball": {
                "pitch_x": 0.0,
                "pitch_y": 0.0,
                "image_center": [500.0, 500.0],
                "is_predicted": False,
            },
            "entities": [
                {
                    "track_id": 1,
                    "team_label": "TEAM_A",
                    "tactical_analysis_eligible": True,
                    "pitch_x": dist_m,
                    "pitch_y": 0.0,
                    "image_bbox": {"x1": 100, "y1": 200, "x2": 150, "y2": 300},
                },
                {
                    "track_id": 2,
                    "team_label": "TEAM_B",
                    "tactical_analysis_eligible": True,
                    "pitch_x": 10.0,
                    "pitch_y": 0.0,
                    "image_bbox": {"x1": 800, "y1": 200, "x2": 850, "y2": 300},
                },
            ],
        }
        p = tmp_path / f"gs_{dist_m}.jsonl"
        p.write_text(json.dumps(gs) + "\n", encoding="utf-8")
        return str(p)

    def make_spot() -> ActionSpot:
        return ActionSpot(
            event_id="act_test_01",
            frame_id=100,
            timestamp_ms=4000,
            action_class=ActionClass.PASS,
            action_confidence=0.5,
            raw_model_action_class="PASS",
            raw_model_action_score=0.5,
            model_team_side=TeamSide.LEFT,
            model_team_confidence=0.5,
            team_label=None,
            team_mapping_status=TeamMappingStatus.AMBIGUOUS,
            team_mapping_confidence=None,
            temporal_window_start_ms=3500,
            temporal_window_end_ms=4500,
            suppression_status=SuppressionStatus.SELECTED,
            suppression_parent_id=None,
            suppressed_duplicates_count=0,
            source_backend="test",
            source_checkpoint="test",
            metadata={},
        )

    # 1. Distance = 2.49m (within boundary) -> MAPPED
    gs_249 = make_gamestate(2.49)
    res_249 = spotter.reconcile_teams([make_spot()], gs_249)[0]
    assert res_249.team_label == "TEAM_A"
    assert res_249.team_mapping_status == TeamMappingStatus.MAPPED

    # 2. Distance = 2.50m (inclusive boundary) -> MAPPED
    gs_250 = make_gamestate(2.50)
    res_250 = spotter.reconcile_teams([make_spot()], gs_250)[0]
    assert res_250.team_label == "TEAM_A"
    assert res_250.team_mapping_status == TeamMappingStatus.MAPPED

    # 3. Distance = 2.51m (outside boundary) -> AMBIGUOUS (null)
    gs_251 = make_gamestate(2.51)
    res_251 = spotter.reconcile_teams([make_spot()], gs_251)[0]
    assert res_251.team_label is None
    assert res_251.team_mapping_status == TeamMappingStatus.AMBIGUOUS
    assert res_251.metadata["reconciliation_evidence"]["nearest_ball_player_team"] == "N/A"

    # 4. Screen-side evidence only (no player within 2.50m) -> AMBIGUOUS, not MAPPED
    gs_screenside_only = make_gamestate(5.50)
    res_screen = spotter.reconcile_teams([make_spot()], gs_screenside_only)[0]
    assert res_screen.team_label is None
    assert res_screen.team_mapping_status == TeamMappingStatus.AMBIGUOUS
    assert res_screen.model_team_side == TeamSide.LEFT, "Model side LEFT must be preserved"


def test_f126_team_mapping_invariant_resolved():
    """Verify F126 (5.04s PASS, nearest distance 2.52m > 2.50m) is strictly AMBIGUOUS with team_label null."""
    b_file = Path("outputs/sample_match/actions/action_spots_baseline_b.jsonl")
    assert b_file.exists()
    spots = [json.loads(line) for line in b_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    f126 = next(s for s in spots if s["frame_id"] == 126)

    assert f126["model_team_side"] == "LEFT", "model_team_side must remain LEFT"
    assert f126["team_label"] is None, "F126 team_label must be null"
    assert f126["team_mapping_status"] == "AMBIGUOUS", "F126 status must be AMBIGUOUS"

    ev = f126["metadata"]["reconciliation_evidence"]
    assert ev["nearest_ball_player_team"] == "N/A"
    assert ev["nearest_ball_dist_m"] == 2.52
    assert "2.52m > 2.50m threshold" in ev["ambiguity_reason"]


def test_audit_text_never_agrees_on_na():
    """Audit text must never say 'nearest player agrees' when nearest player team is N/A or status is AMBIGUOUS."""
    import inspect
    from replay.actions.visualizer import ActionVisualizer

    source = inspect.getsource(ActionVisualizer.generate_baseline_b_team_mapping_audit)
    # The code must guard 'agree' with checking status_str == 'MAPPED' and nearest player not N/A
    assert 'elif status_str == "MAPPED" and rec_ev.get("nearest_ball_player_team") not in ("N/A", None):' in source
    assert 'AMBIGUOUS AUDIT' in source


def test_ball_centric_zoom_artifacts_exist_and_integrity():
    """Verify existence and size of all new Stage 7 zoom audit artifacts."""
    val_dir = Path("outputs/validation/stage_07")

    # 1. baseline_b_ball_action_zoom_audit.jpg
    f1 = val_dir / "baseline_b_ball_action_zoom_audit.jpg"
    assert f1.exists(), f"Missing {f1}"
    assert f1.stat().st_size > 1_000_000, f"File too small: {f1}"

    # 2. baseline_b_ball_action_zoom_slowmo.mp4
    f2 = val_dir / "baseline_b_ball_action_zoom_slowmo.mp4"
    assert f2.exists(), f"Missing {f2}"
    assert f2.stat().st_size > 3_000_000, f"File too small: {f2}"

    # 3. baseline_a_near_threshold_ball_zoom_audit.jpg
    f3 = val_dir / "baseline_a_near_threshold_ball_zoom_audit.jpg"
    assert f3.exists(), f"Missing {f3}"
    assert f3.stat().st_size > 1_000_000, f"File too small: {f3}"

    # 4. gate_artifact_provenance.json
    f4 = val_dir / "gate_artifact_provenance.json"
    assert f4.exists(), f"Missing {f4}"
    prov = json.loads(f4.read_text(encoding="utf-8"))
    assert prov["gate_status"] == "USER_VALIDATION_PENDING"
    assert prov["user_approved"] is False
    assert prov["team_mapping_policy"]["max_local_ball_distance_m"] == 2.50
    assert "baseline_b_ball_action_zoom_audit.jpg" in prov["artifacts"]
    assert "baseline_b_ball_action_zoom_slowmo.mp4" in prov["artifacts"]
    assert "baseline_a_near_threshold_ball_zoom_audit.jpg" in prov["artifacts"]


def test_ball_observed_predicted_status_for_9_events():
    """Verify ball observed/predicted status across all 9 Baseline B events."""
    gs_map = {}
    with open("outputs/sample_match/gamestate/game_state.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                gs = json.loads(line)
                gs_map[gs["frame_id"]] = gs

    b_file = Path("outputs/sample_match/actions/action_spots_baseline_b.jsonl")
    spots = [json.loads(line) for line in b_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(spots) == 9

    expected_pred_status = [
        (22, False),   # F022: OBSERVED
        (52, False),   # F052: OBSERVED
        (126, False),  # F126: OBSERVED
        (170, False),  # F170: OBSERVED
        (300, False),  # F300: OBSERVED
        (448, False),  # F448: OBSERVED
        (680, False),  # F680: OBSERVED
        (706, False),  # F706: OBSERVED
        (730, True),   # F730: PREDICTED
    ]

    for (fid, expected_pred), s in zip(expected_pred_status, spots):
        assert s["frame_id"] == fid
        gs = gs_map[fid]
        ball = gs.get("ball", {})
        is_pred = bool(ball.get("is_predicted", False))
        assert is_pred == expected_pred, f"Event at F{fid} expected is_predicted={expected_pred}, got {is_pred}"


# =====================================================================
# 11. ACTION RELIABILITY SEMANTICS & OPERATIONAL STREAM TESTS
# =====================================================================

def test_confidence_tier_boundaries_and_raw_preservation():
    """Verify triage tier boundaries and preservation of raw confidence."""
    from replay.actions.spotter import ActionSpotter
    from replay.schemas.action import ActionClass, ActionSpot, ConfidenceTier, SuppressionStatus, TeamMappingStatus, TeamSide

    spotter = ActionSpotter()

    def make_spot(conf: float) -> ActionSpot:
        return ActionSpot(
            event_id="test",
            frame_id=22,
            timestamp_ms=880,
            action_class=ActionClass.DRIVE,
            action_confidence=conf,
            raw_model_action_class="DRIVE",
            raw_model_action_score=conf,
            model_team_side=TeamSide.LEFT,
            model_team_confidence=conf,
            team_label=None,
            team_mapping_status=TeamMappingStatus.AMBIGUOUS,
            team_mapping_confidence=None,
            temporal_window_start_ms=380,
            temporal_window_end_ms=1380,
            suppression_status=SuppressionStatus.SELECTED,
            suppression_parent_id=None,
            suppressed_duplicates_count=0,
            source_backend="test",
            source_checkpoint="test",
            metadata={},
        )

    gamestate_path = "outputs/sample_match/gamestate/game_state.jsonl"

    # Score >= 0.25 -> HIGH
    s_high = spotter.evaluate_action_reliability([make_spot(0.25)], gamestate_path)[0]
    assert s_high.confidence_tier == ConfidenceTier.HIGH
    assert s_high.action_confidence == 0.25, "Raw confidence must not be altered"

    # 0.15 <= score < 0.25 -> REVIEW
    s_rev = spotter.evaluate_action_reliability([make_spot(0.24)], gamestate_path)[0]
    assert s_rev.confidence_tier == ConfidenceTier.REVIEW
    assert s_rev.action_confidence == 0.24

    # score < 0.15 -> LOW
    s_low = spotter.evaluate_action_reliability([make_spot(0.149)], gamestate_path)[0]
    assert s_low.confidence_tier == ConfidenceTier.LOW
    assert s_low.action_confidence == 0.149


def test_review_candidates_below_025_retained_in_operational():
    """Verify review candidates below 0.25 are retained in operational_action_spots.jsonl."""
    op_path = Path("outputs/sample_match/actions/operational_action_spots.jsonl")
    assert op_path.exists()
    spots = [json.loads(line) for line in op_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # At least the 4 near-threshold events (14.56s PASS, 16.32s PASS, 24.24s DRIVE, 22.48s HIGH_PASS)
    near_thr_frames = [364, 408, 606, 562]
    found_frames = [s["frame_id"] for s in spots]

    for f in near_thr_frames:
        assert f in found_frames, f"Frame {f} must be retained in operational stream"
        spot = next(s for s in spots if s["frame_id"] == f)
        assert spot["confidence_tier"] == "REVIEW"
        assert spot["operational_status"] == "REVIEW"
        assert spot["action_confidence"] < 0.25, "Must be below 0.25"
        assert spot["action_confidence"] >= 0.15, "Must be >= 0.15"


def test_kinematic_conflict_does_not_rewrite_model_class_f448():
    """Verify F448 (17.92s DRIVE) preserves model class DRIVE but is flagged with CONFLICT and REVIEW."""
    op_path = Path("outputs/sample_match/actions/operational_action_spots.jsonl")
    spots = [json.loads(line) for line in op_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    f448 = next(s for s in spots if s["frame_id"] == 448)

    assert f448["action_class"] == "DRIVE", "Must NOT be rewritten to PASS"
    assert f448["raw_model_action_class"] == "DRIVE"
    assert f448["confidence_tier"] == "HIGH"
    assert f448["ball_evidence_status"] == "OBSERVED"
    assert f448["kinematic_support_status"] == "CONFLICT"
    assert f448["operational_status"] == "REVIEW"


def test_predicted_peak_ball_cannot_become_fully_verified_f730():
    """Verify F730 (29.20s DRIVE) with predicted peak ball cannot be verified -> UNAVAILABLE and REVIEW."""
    op_path = Path("outputs/sample_match/actions/operational_action_spots.jsonl")
    spots = [json.loads(line) for line in op_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    f730 = next(s for s in spots if s["frame_id"] == 730)

    assert f730["action_class"] == "DRIVE"
    assert f730["confidence_tier"] == "HIGH"
    assert f730["ball_evidence_status"] == "PREDICTED_AT_PEAK"
    assert f730["kinematic_support_status"] == "UNAVAILABLE"
    assert f730["operational_status"] == "REVIEW"
    assert f730["team_mapping_evidence_quality"] == "PREDICTED_BALL_SUPPORT"


def test_f300_pass_consistent_and_accepted():
    """Verify F300 (12.00s PASS) is CONSISTENT, OBSERVED, HIGH and ACCEPT."""
    op_path = Path("outputs/sample_match/actions/operational_action_spots.jsonl")
    spots = [json.loads(line) for line in op_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    f300 = next(s for s in spots if s["frame_id"] == 300)

    assert f300["action_class"] == "PASS"
    assert f300["confidence_tier"] == "HIGH"
    assert f300["ball_evidence_status"] == "OBSERVED"
    assert f300["kinematic_support_status"] == "CONSISTENT"
    assert f300["operational_status"] == "ACCEPT"
    assert f300["team_mapping_evidence_quality"] == "OBSERVED_BALL_SUPPORT"


def test_official_low_confidence_stream_preserved():
    """Verify official reference events below 0.15 are preserved in action_reliability.jsonl and baseline_a."""
    a_path = Path("outputs/sample_match/actions/action_spots_baseline_a.jsonl")
    spots_a = [json.loads(line) for line in a_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(spots_a) == 88

    rel_path = Path("outputs/sample_match/actions/action_reliability.jsonl")
    spots_rel = [json.loads(line) for line in rel_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    low_spots = [s for s in spots_rel if s["confidence_tier"] == "LOW"]
    assert len(low_spots) >= 70
    for s in low_spots:
        assert s["operational_status"] == "REJECTED_BY_POLICY"
        assert s["action_confidence"] < 0.15


def test_manual_validation_labels_remain_separate_from_automated_fields():
    """Verify manual verification labels in template are strictly decoupled from model predictions."""
    tmpl_path = Path("outputs/validation/stage_07/manual_action_validation_template.json")
    assert tmpl_path.exists()
    entries = json.loads(tmpl_path.read_text(encoding="utf-8"))

    # F448 has conflict note but automated_action_class remains DRIVE
    f448_entry = next(e for e in entries if e["frame_id"] == 448)
    assert f448_entry["automated_action_class"] == "DRIVE"
    assert "ACTION_CLASS_CONFLICT" in f448_entry["user_notes"]

    # F730 has insufficient evidence note
    f730_entry = next(e for e in entries if e["frame_id"] == 730)
    assert f730_entry["automated_action_class"] == "DRIVE"
    assert "INSUFFICIENT_BALL_EVIDENCE" in f730_entry["user_notes"]

    # user_approved must remain False (Stage 7 is USER_VALIDATION_PENDING)
    for e in entries:
        assert e["user_approved"] is False




