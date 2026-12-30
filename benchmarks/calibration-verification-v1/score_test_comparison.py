"""Regression cases for the Phase 2B comparison denominators."""
import pytest

from score import summarize


def test_abstentions_stay_in_full_cohort_and_out_of_shared_errors():
    rows = [
        (True, (70, True), (4, False), (None, False)),
        (True, (19, False), (2, False), (3, False)),
        (False, (2, False), (None, False), (1, False)),
    ]
    result = summarize(rows)
    assert result["eligible"] == 3
    assert result["shared"] == 1
    assert result["end_zone_shared"] == 1
    assert result["phase2b"]["coverage"] == pytest.approx(2 / 3)
    assert result["phase2b"]["within_5m_eligible_fraction"] == pytest.approx(2 / 3)
    assert result["phase2b"]["wrong_half"] == 0
    assert result["phase2b"]["common"]["median_m"] == 3
    assert result["baseline"]["median_m"] == 19
    assert result["baseline"]["common"]["median_m"] == 19
    assert result["baseline"]["common"]["wrong_half"] == 0


def test_no_available_candidate_has_null_errors_but_zero_full_cohort_success():
    report = summarize([(True, (70, True), (8, False), (None, False))])
    result = report["phase2b"]
    assert result["coverage"] == 0
    assert result["within_5m_eligible_fraction"] == 0
    assert result["median_m"] is None
    assert result["common"]["p90_m"] is None
