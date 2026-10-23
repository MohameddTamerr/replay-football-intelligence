"""Unit tests for RE:PLAY Talent ID live practice module."""

from __future__ import annotations

from replay.talent_id.config import TalentIDConfig
from replay.talent_id.features import LiveFeatureAggregator
from replay.talent_id.recommendations import build_recommendations
from replay.talent_id.schemas import (
    DimensionScore,
    PlayingPosition,
    PlayerFeatureVector,
    TalentDimension,
)
from replay.talent_id.scorer import RuleWeightedTalentScorer, normalize_feature


def test_normalize_feature_speed():
    assert normalize_feature("max_speed", None) is None
    low = normalize_feature("max_speed", 4.0)
    high = normalize_feature("max_speed", 9.0)
    assert low is not None and high is not None
    assert high > low


def test_live_aggregator_builds_physical_features():
    agg = LiveFeatureAggregator(TalentIDConfig(min_frames_for_score=1))
    # Simulate a player accelerating along x
    for i in range(40):
        x = 0.1 * i * i / 40.0  # speeding up
        agg.update_frame(
            frame_id=i,
            timestamp_ms=i * 40,
            entities=[
                {
                    "track_id": 7,
                    "class_name": "player",
                    "team_label": "TEAM_A",
                    "jersey_number": 11,
                    "pitch_x": x,
                    "pitch_y": 0.0,
                    "tactical_analysis_eligible": True,
                }
            ],
            ball={"pitch_x": x + 0.5, "pitch_y": 0.0},
        )
    vectors = agg.build_vectors(updated_at_ms=40 * 39)
    assert len(vectors) == 1
    v = vectors[0]
    assert v.track_id == 7
    assert v.features["max_speed"] is not None
    assert v.sample_frames == 40


def test_rule_scorer_position_weights_produce_card():
    vector = PlayerFeatureVector(
        player_id="ahmed",
        track_id=12,
        display_name="Ahmed Hassan",
        position=PlayingPosition.RW,
        features={
            "max_speed": 8.5,
            "acceleration": 3.5,
            "decision_quality": 0.4,
            "defensive_positioning": 0.3,
            "off_ball_movement": 0.8,
            "dribble_success": 0.75,
            "pressure_success": 0.35,
        },
        feature_confidence={
            "max_speed": 0.9,
            "acceleration": 0.8,
            "decision_quality": 0.7,
            "defensive_positioning": 0.6,
            "off_ball_movement": 0.8,
            "dribble_success": 0.5,
            "pressure_success": 0.6,
        },
        sample_frames=200,
        sample_seconds=90.0,
        updated_at_ms=90000,
    )
    card = RuleWeightedTalentScorer().score_player(vector, TalentIDConfig())
    assert 0 <= card.overall_score <= 100
    assert card.position == PlayingPosition.RW
    assert len(card.dimensions) >= 6
    assert card.weak_spots  # decision / defensive should surface
    assert any(r.kind in {"improvement", "drill", "role_change"} for r in card.recommendations)


def test_role_change_requires_sample_time():
    vector = PlayerFeatureVector(
        player_id="x",
        position=PlayingPosition.CB,
        features={"max_speed": 9.0, "acceleration": 4.0, "decision_quality": 0.8},
        feature_confidence={"max_speed": 1.0, "acceleration": 1.0, "decision_quality": 1.0},
        sample_frames=10,
        sample_seconds=5.0,
        updated_at_ms=5000,
    )
    dims = [
        DimensionScore(dimension=TalentDimension.PHYSICAL, score=90, confidence=0.8),
        DimensionScore(dimension=TalentDimension.DEFENSIVE_AWARENESS, score=40, confidence=0.5),
    ]
    recs = build_recommendations(
        vector=vector,
        feature_norm={"max_speed": 0.9, "acceleration": 0.9, "decision_quality": 0.8},
        weak_spots=["defensive_positioning"],
        dim_scores=dims,
        config=TalentIDConfig(min_seconds_for_role_change=60.0),
    )
    assert not any(r.kind == "role_change" for r in recs)
