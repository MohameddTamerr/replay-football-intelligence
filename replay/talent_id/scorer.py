"""Talent ID scoring — rule-weighted now, XGBoost-ready later."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from replay.talent_id.config import (
    DIMENSION_FEATURE_MAP,
    POSITION_DIMENSION_WEIGHTS,
    TalentIDConfig,
)
from replay.talent_id.features import feature_label
from replay.talent_id.recommendations import build_recommendations
from replay.talent_id.schemas import (
    DimensionScore,
    LivePlayerCard,
    PlayerFeatureVector,
    PlayingPosition,
    TalentDimension,
)

logger = logging.getLogger("talent_id.scorer")


# Feature scales for mapping raw values → 0–100-ish contribution.
# Values are typical "good" anchors for practice; refined later with cohort data.
FEATURE_GOOD_ANCHORS: Dict[str, Tuple[float, float, bool]] = {
    # key: (low_bad, high_good, higher_is_better)
    "max_speed": (4.0, 9.0, True),
    "acceleration": (1.5, 4.5, True),
    "deceleration": (1.5, 4.5, True),
    "sprint_count": (0.5, 8.0, True),
    "change_of_direction": (1.0, 12.0, True),
    "pass_accuracy": (0.5, 0.95, True),
    "pass_speed": (8.0, 22.0, True),
    "first_touch_error": (1.2, 0.2, False),  # meters error — lower better
    "ball_control_score": (0.2, 0.9, True),
    "dribble_success": (0.3, 0.85, True),
    "weak_foot_usage": (0.05, 0.35, True),
    "shot_accuracy": (0.2, 0.7, True),
    "pressure_success": (0.3, 0.9, True),
    "decision_quality": (0.3, 0.9, True),
    "passing_lane_usage": (0.3, 0.9, True),
    "support_positioning": (0.3, 0.9, True),
    "off_ball_movement": (0.3, 0.9, True),
    "space_creation": (0.2, 0.85, True),
    "defensive_positioning": (0.3, 0.9, True),
    "reaction_time": (0.3, 0.9, True),
    "body_orientation": (0.3, 0.9, True),
    "balance_score": (0.3, 0.9, True),
    "movement_efficiency": (0.3, 0.9, True),
}


def normalize_feature(key: str, value: Optional[float]) -> Optional[float]:
    """Map a raw feature to 0–1 using anchors. None if unavailable."""
    if value is None:
        return None
    anchors = FEATURE_GOOD_ANCHORS.get(key)
    if anchors is None:
        return max(0.0, min(1.0, float(value)))
    low, high, higher_is_better = anchors
    if higher_is_better:
        if high == low:
            return 0.5
        score = (value - low) / (high - low)
    else:
        if high == low:
            return 0.5
        # low_bad is worse (higher), high_good is better (lower)
        score = (low - value) / (low - high)
    return max(0.0, min(1.0, score))


class BaseTalentScorer(ABC):
    """Pluggable final assessment model."""

    name: str = "base"

    @abstractmethod
    def score_player(self, vector: PlayerFeatureVector, config: TalentIDConfig) -> LivePlayerCard:
        ...


class RuleWeightedTalentScorer(BaseTalentScorer):
    """Explainable position-weighted scorer (XGBoost stand-in until trained)."""

    name = "rule_weighted"

    def score_player(self, vector: PlayerFeatureVector, config: TalentIDConfig) -> LivePlayerCard:
        dim_scores: List[DimensionScore] = []
        feature_norm: Dict[str, float] = {}
        feature_conf = vector.feature_confidence

        for key, raw in vector.features.items():
            norm = normalize_feature(key, raw)
            if norm is not None and feature_conf.get(key, 0.0) > 0.0:
                feature_norm[key] = norm

        for dim_name, feat_keys in DIMENSION_FEATURE_MAP.items():
            vals: List[float] = []
            confs: List[float] = []
            used: List[str] = []
            for fk in feat_keys:
                if fk in feature_norm:
                    w = max(feature_conf.get(fk, 0.0), 0.05)
                    vals.append(feature_norm[fk] * w)
                    confs.append(w)
                    used.append(fk)
            if not vals:
                score = 50.0
                conf = 0.0
            else:
                score = 100.0 * (sum(vals) / sum(confs))
                conf = min(1.0, sum(confs) / max(len(feat_keys), 1))
            dim_scores.append(
                DimensionScore(
                    dimension=TalentDimension(dim_name),
                    score=round(score, 1),
                    confidence=round(conf, 3),
                    contributing_features=used,
                )
            )

        weights = POSITION_DIMENSION_WEIGHTS.get(
            vector.position, POSITION_DIMENSION_WEIGHTS[PlayingPosition.UNKNOWN]
        )
        overall_num = 0.0
        overall_den = 0.0
        for ds in dim_scores:
            w = float(weights.get(ds.dimension.value, 0.0))
            # Down-weight low-confidence dimensions
            cw = w * max(ds.confidence, 0.15)
            overall_num += ds.score * cw
            overall_den += cw
        overall = overall_num / overall_den if overall_den > 0 else 50.0

        # Potential: blend overall with physical + decision upside and sample size
        phys = next((d.score for d in dim_scores if d.dimension == TalentDimension.PHYSICAL), overall)
        decision = next(
            (d.score for d in dim_scores if d.dimension == TalentDimension.DECISION_MAKING),
            overall,
        )
        sample_boost = min(1.0, vector.sample_seconds / 120.0) * 5.0
        potential = min(100.0, 0.5 * overall + 0.25 * phys + 0.25 * decision + sample_boost)
        dim_scores.append(
            DimensionScore(
                dimension=TalentDimension.POTENTIAL,
                score=round(potential, 1),
                confidence=min(1.0, vector.sample_frames / max(config.min_frames_for_score, 1)),
                contributing_features=["max_speed", "acceleration", "decision_quality"],
            )
        )

        strengths, weak_spots = _rank_strengths_weaknesses(feature_norm, top_n=4)
        recommendations = build_recommendations(
            vector=vector,
            feature_norm=feature_norm,
            weak_spots=weak_spots,
            dim_scores=dim_scores,
            config=config,
        )

        return LivePlayerCard(
            player_id=vector.player_id,
            track_id=vector.track_id,
            jersey_number=vector.jersey_number,
            display_name=vector.display_name,
            position=vector.position,
            team_label=vector.team_label,
            overall_score=round(overall, 1),
            dimensions=dim_scores,
            strengths=[feature_label(s) for s in strengths],
            weak_spots=[feature_label(w) for w in weak_spots],
            recommendations=recommendations,
            features=vector.features,
            sample_frames=vector.sample_frames,
            sample_seconds=round(vector.sample_seconds, 2),
            updated_at_ms=vector.updated_at_ms,
            scoring_mode=self.name,
            model_version="talent_id_v0",
        )


class XGBoostTalentScorer(BaseTalentScorer):
    """XGBoost final model — loads a trained booster when path is provided."""

    name = "xgboost"

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self._model = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.model_path:
            raise FileNotFoundError("xgboost_model_path not configured")
        try:
            import xgboost as xgb  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "xgboost is not installed in the core environment. "
                "Use scorer_backend=rule_weighted or add xgboost to an external env."
            ) from exc
        booster = xgb.Booster()
        booster.load_model(self.model_path)
        self._model = booster
        return self._model

    def score_player(self, vector: PlayerFeatureVector, config: TalentIDConfig) -> LivePlayerCard:
        # Until a trained model ships, fall back to rule weights but keep the hook.
        try:
            self._ensure_model()
        except Exception as exc:
            logger.warning("XGBoost unavailable (%s); falling back to rule_weighted", exc)
            return RuleWeightedTalentScorer().score_player(vector, config)
        raise NotImplementedError(
            "Trained Talent ID XGBoost model inference mapping not shipped yet"
        )


def build_scorer(config: TalentIDConfig) -> BaseTalentScorer:
    backend = (config.scorer_backend or "rule_weighted").lower()
    if backend in {"xgboost", "xgb"}:
        return XGBoostTalentScorer(model_path=config.xgboost_model_path)
    return RuleWeightedTalentScorer()


def _rank_strengths_weaknesses(
    feature_norm: Dict[str, float],
    top_n: int = 4,
) -> Tuple[List[str], List[str]]:
    if not feature_norm:
        return [], []
    ranked = sorted(feature_norm.items(), key=lambda kv: kv[1], reverse=True)
    strengths = [k for k, v in ranked[:top_n] if v >= 0.6]
    weak = [k for k, v in ranked[-top_n:] if v <= 0.45]
    # Ensure weak list is worst-first
    weak = list(reversed(weak))
    return strengths, weak
