"""Weak-spot → improvement / role-change recommendations for Talent ID."""

from __future__ import annotations

from typing import Dict, List, Optional

from replay.talent_id.config import TalentIDConfig
from replay.talent_id.features import feature_label
from replay.talent_id.schemas import (
    DimensionScore,
    PlayerFeatureVector,
    PlayingPosition,
    TalentDimension,
    TalentRecommendation,
)


# Weak feature → coaching recommendation templates.
IMPROVEMENT_TEMPLATES: Dict[str, TalentRecommendation] = {
    "decision_quality": TalentRecommendation(
        kind="improvement",
        title="Improve decisions under pressure",
        detail="Use constrained possession games (4v4+2) and freeze-frame coaching on PASS vs CARRY choices.",
        related_weak_spots=["decision_quality"],
        priority=1,
    ),
    "pressure_success": TalentRecommendation(
        kind="improvement",
        title="First action under pressure",
        detail="Rondos with directional escape; train body shape before reception and one-touch outlets.",
        related_weak_spots=["pressure_success"],
        priority=1,
    ),
    "defensive_positioning": TalentRecommendation(
        kind="improvement",
        title="Defensive positioning & cover",
        detail="Shadow-defending and compact-shape SSGs; focus on recovery runs and covering the ball-side channel.",
        related_weak_spots=["defensive_positioning"],
        priority=1,
    ),
    "support_positioning": TalentRecommendation(
        kind="improvement",
        title="Support angles after the pass",
        detail="Third-man combination drills; demand open body and immediate support within 2 seconds of release.",
        related_weak_spots=["support_positioning"],
        priority=2,
    ),
    "off_ball_movement": TalentRecommendation(
        kind="improvement",
        title="Off-ball movement timing",
        detail="Attacking-pattern rehearsals (blind-side runs, check-to-go); film examples of late/early runs.",
        related_weak_spots=["off_ball_movement"],
        priority=2,
    ),
    "first_touch_error": TalentRecommendation(
        kind="drill",
        title="Tighten first touch",
        detail="Varying-service receiving circuit (ground, bounce, air) with tight cones; measure touch distance.",
        related_weak_spots=["first_touch_error"],
        priority=2,
    ),
    "ball_control_score": TalentRecommendation(
        kind="drill",
        title="Ball control under traffic",
        detail="Tight-area possession with touch limits; reward orientation away from pressure.",
        related_weak_spots=["ball_control_score"],
        priority=2,
    ),
    "dribble_success": TalentRecommendation(
        kind="drill",
        title="1v1 / dribble success",
        detail="Channel 1v1s and gated take-ons; emphasize first-step acceleration and exit pass.",
        related_weak_spots=["dribble_success"],
        priority=2,
    ),
    "weak_foot_usage": TalentRecommendation(
        kind="drill",
        title="Weak-foot passing",
        detail="Forced weak-foot passing stations and SSGs where strong-foot passes are restricted.",
        related_weak_spots=["weak_foot_usage"],
        priority=3,
    ),
    "shot_accuracy": TalentRecommendation(
        kind="drill",
        title="Finishing quality",
        detail="Finishing after combination play; track on-target % and shot selection under time pressure.",
        related_weak_spots=["shot_accuracy"],
        priority=2,
    ),
    "max_speed": TalentRecommendation(
        kind="improvement",
        title="Speed development",
        detail="Linear sprint mechanics + flying 20s; pair with large-area ApP drills for HSR stimulus.",
        related_weak_spots=["max_speed"],
        priority=3,
    ),
    "acceleration": TalentRecommendation(
        kind="improvement",
        title="First-step acceleration",
        detail="Resisted starts, 5–15 m repeats, and COD-to-sprint exits from receiving positions.",
        related_weak_spots=["acceleration"],
        priority=2,
    ),
    "change_of_direction": TalentRecommendation(
        kind="drill",
        title="Change-of-direction mechanics",
        detail="COD technique (plant angle, hip orientation) then apply in 2v2 transition games.",
        related_weak_spots=["change_of_direction"],
        priority=3,
    ),
    "balance_score": TalentRecommendation(
        kind="drill",
        title="Balance & contact stability",
        detail="Single-leg strength and contact-shielding 1v1s; RTMPose balance trend as progress marker.",
        related_weak_spots=["balance_score"],
        priority=3,
    ),
    "body_orientation": TalentRecommendation(
        kind="improvement",
        title="Open body orientation",
        detail="Receive-on-the-half-turn drills; coach hip/shoulder alignment before the ball arrives.",
        related_weak_spots=["body_orientation"],
        priority=2,
    ),
    "passing_lane_usage": TalentRecommendation(
        kind="improvement",
        title="Passing lane selection",
        detail="Pattern play with forbidden lanes; review RE:PLAY lane-openness clips after sessions.",
        related_weak_spots=["passing_lane_usage"],
        priority=2,
    ),
    "space_creation": TalentRecommendation(
        kind="improvement",
        title="Create & occupy space",
        detail="Positional rondo with free man; reward pulls that open inner corridors.",
        related_weak_spots=["space_creation"],
        priority=3,
    ),
    "reaction_time": TalentRecommendation(
        kind="drill",
        title="Reaction & transition speed",
        detail="Visual-stimulus transition games (color/coach cue) from attack to recover.",
        related_weak_spots=["reaction_time"],
        priority=3,
    ),
    "movement_efficiency": TalentRecommendation(
        kind="improvement",
        title="Movement efficiency",
        detail="Reduce ball-watching jogs; coach curved runs and energy-saving positioning.",
        related_weak_spots=["movement_efficiency"],
        priority=3,
    ),
}


# Style spikes that suggest an alternate role trial.
ROLE_FIT_HINTS: Dict[PlayingPosition, Dict[str, float]] = {
    PlayingPosition.CM: {
        "decision_quality": 0.65,
        "passing_lane_usage": 0.60,
        "support_positioning": 0.60,
        "max_speed": 0.35,  # not required to be elite sprinter
    },
    PlayingPosition.RW: {
        "max_speed": 0.65,
        "acceleration": 0.65,
        "dribble_success": 0.55,
        "off_ball_movement": 0.55,
    },
    PlayingPosition.LW: {
        "max_speed": 0.65,
        "acceleration": 0.65,
        "dribble_success": 0.55,
        "off_ball_movement": 0.55,
    },
    PlayingPosition.FB: {
        "max_speed": 0.60,
        "acceleration": 0.55,
        "defensive_positioning": 0.55,
        "change_of_direction": 0.50,
    },
    PlayingPosition.CB: {
        "defensive_positioning": 0.65,
        "pressure_success": 0.50,
        "decision_quality": 0.55,
    },
    PlayingPosition.ST: {
        "shot_accuracy": 0.50,
        "off_ball_movement": 0.60,
        "acceleration": 0.55,
    },
    PlayingPosition.DM: {
        "defensive_positioning": 0.60,
        "decision_quality": 0.60,
        "pressure_success": 0.55,
    },
}


def build_recommendations(
    vector: PlayerFeatureVector,
    feature_norm: Dict[str, float],
    weak_spots: List[str],
    dim_scores: List[DimensionScore],
    config: TalentIDConfig,
) -> List[TalentRecommendation]:
    """Build prioritized coach recommendations from weak spots + role fit."""
    recs: List[TalentRecommendation] = []
    seen = set()

    for key in weak_spots:
        template = IMPROVEMENT_TEMPLATES.get(key)
        if template is None or key in seen:
            continue
        seen.add(key)
        recs.append(template.model_copy(deep=True))

    role_change = _maybe_role_change(vector, feature_norm, dim_scores, config)
    if role_change is not None:
        recs.insert(0, role_change)

    recs.sort(key=lambda r: r.priority)
    return recs[:6]


def _maybe_role_change(
    vector: PlayerFeatureVector,
    feature_norm: Dict[str, float],
    dim_scores: List[DimensionScore],
    config: TalentIDConfig,
) -> Optional[TalentRecommendation]:
    """Suggest a position trial only with enough sample and clear style mismatch."""
    if vector.sample_seconds < config.min_seconds_for_role_change:
        return None
    if vector.position == PlayingPosition.UNKNOWN:
        return None
    if len(feature_norm) < 4:
        return None

    current = vector.position
    current_fit = _role_fit(current, feature_norm)
    best_alt: Optional[PlayingPosition] = None
    best_fit = current_fit

    for alt, _ in ROLE_FIT_HINTS.items():
        if alt == current:
            continue
        fit = _role_fit(alt, feature_norm)
        if fit > best_fit + 0.12:
            best_fit = fit
            best_alt = alt

    # Also require that current role has a notable deficit on a high-weight area
    defensive = next(
        (d for d in dim_scores if d.dimension == TalentDimension.DEFENSIVE_AWARENESS),
        None,
    )
    physical = next((d for d in dim_scores if d.dimension == TalentDimension.PHYSICAL), None)

    if best_alt is None:
        return None

    # Guardrails for common switches
    if current in {PlayingPosition.CB, PlayingPosition.FB} and best_alt in {
        PlayingPosition.CM,
        PlayingPosition.DM,
    }:
        if physical and physical.score >= 75 and (defensive is None or defensive.score >= 60):
            # Athletic defender still fine — need clearer CM technical/decision profile
            if feature_norm.get("decision_quality", 0) < 0.55:
                return None

    return TalentRecommendation(
        kind="role_change",
        title=f"Trial as {best_alt.value}",
        detail=(
            f"Style fit for {best_alt.value} ({best_fit:.2f}) exceeds current "
            f"{current.value} fit ({current_fit:.2f}) over {vector.sample_seconds:.0f}s of practice. "
            "Treat as a supervised trial, not an automatic move."
        ),
        related_weak_spots=[feature_label(k) for k, v in sorted(feature_norm.items(), key=lambda kv: kv[1])[:3]],
        suggested_position=best_alt,
        priority=1,
    )


def _role_fit(position: PlayingPosition, feature_norm: Dict[str, float]) -> float:
    hints = ROLE_FIT_HINTS.get(position)
    if not hints:
        return 0.0
    scores = []
    for feat, threshold in hints.items():
        val = feature_norm.get(feat)
        if val is None:
            continue
        # Reward meeting/exceeding the role's characteristic spike
        scores.append(min(1.0, val / max(threshold, 1e-6)))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)
