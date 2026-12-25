"""Training-suitability gates kept separate from playback availability."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ScenarioQualityGateResult:
    playback_available: bool
    tactical_assessment_suitable: bool
    blocking_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def evaluate_scenario_quality(
    *,
    focal_identity_resolved: Optional[bool],
    ball_state_at_decision: str,
    ball_required: bool,
    ball_demonstrably_incorrect: bool,
    critical_players_reliable: Optional[bool],
    calibration_independently_supported: bool,
) -> ScenarioQualityGateResult:
    blockers: list[str] = []
    warnings: list[str] = []
    if focal_identity_resolved is not True:
        blockers.append("FOCAL_PLAYER_IDENTITY_UNRESOLVED")
    if ball_demonstrably_incorrect:
        blockers.append("BALL_LOCALIZATION_DEMONSTRABLY_INCORRECT")
    if ball_required and ball_state_at_decision in {"MISSING", "REJECTED_FALSE_POSITIVE"}:
        blockers.append("ESSENTIAL_BALL_LOCATION_UNAVAILABLE")
    if critical_players_reliable is not True:
        blockers.append("CRITICAL_PLAYER_OBSERVATIONS_UNVERIFIED")
    if not calibration_independently_supported:
        blockers.append("CALIBRATION_NOT_INDEPENDENTLY_SUPPORTED")
    if ball_state_at_decision == "INFERRED":
        warnings.append("BALL_STATE_INFERRED_NOT_OBSERVED")
    return ScenarioQualityGateResult(True, not blockers, blockers, warnings)
