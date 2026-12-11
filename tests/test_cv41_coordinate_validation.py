from replay.cv41.coordinate_validation import run_coordinate_checks


def test_cv41_synthetic_coordinate_contract_suite_passes():
    result = run_coordinate_checks()
    assert result["synthetic_only"] is True
    assert result["real_match_accuracy_claim"] is False
    assert result["passed"] is True
    assert len(result["cases"]) == 11

