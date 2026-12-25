from replay.identity.evaluation import (
    IdentityGroundTruthRecord, annotation_template, evaluate_identity_labels,
    validate_annotation_records,
)


def test_metrics_are_unavailable_without_human_labels():
    result = evaluate_identity_labels([], {}, {})
    assert result["jersey_recognition_accuracy"] is None
    assert result["identity_confirmed_precision"] is None


def test_labeled_jersey_and_identity_metrics_are_separate():
    labels = [IdentityGroundTruthRecord(video_id="v", frame_id=1, track_id=4, visible_jersey_number=8,
                                        jersey_visibility="readable", verified_player_id="p8", identity_certainty="verified")]
    result = evaluate_identity_labels(labels, {4: {"jersey": {"number": 8}}}, {4: {"identity_state": "CONFIRMED", "player_id": "p8"}})
    assert result["jersey_recognition_accuracy"] == 1.0
    assert result["identity_confirmed_precision"] == 1.0


def test_verified_identity_requires_player_id():
    try:
        IdentityGroundTruthRecord(video_id="v", frame_id=1, track_id=4, identity_certainty="verified")
    except ValueError:
        return
    raise AssertionError("verified identity without a player ID must fail")


def test_template_is_parseable_but_model_context_is_not_a_label():
    record = annotation_template("v", [{"frame_id": 1, "track_id": 4, "normalized_number": 8, "ocr_confidence": 0.9}])["records"][0]
    parsed = IdentityGroundTruthRecord.model_validate(record)
    assert parsed.visible_jersey_number is None
    assert parsed.model_candidate_number == 8


def test_annotation_validation_rejects_unknown_reference_and_duplicates():
    row = IdentityGroundTruthRecord(video_id="v", frame_id=1, track_id=4).model_dump()
    result = validate_annotation_records([row, row], {"v": {(1, 4)}})
    assert not result["valid"]
    assert result["errors"][0]["kind"] == "duplicate_annotation"
    unknown = validate_annotation_records([row], {"v": {(2, 4)}})
    assert unknown["errors"][0]["kind"] == "frame_track_reference"


def test_human_fields_are_explicitly_unknown_by_default():
    row = IdentityGroundTruthRecord(video_id="v", frame_id=1, track_id=4)
    assert row.verified_team is None
    assert row.occlusion_status == "unknown"
