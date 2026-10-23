"""Feature-vector Talent ID scoring with optional XGBoost and SHAP."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import xgboost as xgb
    import shap

    _XGB = True
except ImportError:
    xgb = None
    shap = None
    _XGB = False

from replay.talent_id.extractor import FEATURE_NAMES, FeatureVector
from replay.talent_id.role_profiles import ROLE_PROFILES, get_profile

log = logging.getLogger("replay_talent_id.scorer")

MODEL_PATH = Path("models/talent_scorer.json")


@dataclass
class TalentScore:
    """Scored feature vector with role alternatives and explanations."""

    player_id: int
    role: str
    overall: float
    dimensions: Dict[str, float]
    feature_importance: Dict[str, float]
    alternative_roles: List[Tuple[str, float]]
    confidence: float


class TalentScorer:
    """Score player feature vectors using XGBoost or a role-weighted fallback."""

    def __init__(self, model_path: str | Path = MODEL_PATH):
        self.model_path = Path(model_path)
        self._model: Optional["xgb.XGBRegressor"] = None
        self._explainer = None
        self._try_load_model()

    def score(self, fv: FeatureVector) -> TalentScore:
        role = (fv.role or "CM").upper()
        profile = get_profile(role) or ROLE_PROFILES["CM"]
        role = profile.role

        raw = fv.to_model_input()
        normalized = profile.normalize(raw)
        dimensions = profile.dimension_scores(normalized)

        if self._model is not None and _XGB:
            input_array = normalized.reshape(1, -1)
            overall = float(
                np.clip(self._model.predict(input_array)[0], 0.0, 100.0)
            )
            importance = self._explain(input_array)
        else:
            overall = float(np.mean(list(dimensions.values())))
            weights = np.array(
                [profile.weights.get(name, 0.5) for name in FEATURE_NAMES],
                dtype=float,
            )
            importance = {
                name: float(weight * value)
                for name, weight, value in zip(FEATURE_NAMES, weights, normalized)
            }

        return TalentScore(
            player_id=fv.player_id,
            role=role,
            overall=overall,
            dimensions=dimensions,
            feature_importance=importance,
            alternative_roles=self._rank_alternative_roles(raw, role),
            confidence=float(np.clip(fv.window_confidence, 0.0, 1.0)),
        )

    def score_batch(self, fvs: List[FeatureVector]) -> Dict[int, TalentScore]:
        """Score vectors keyed by player ID."""
        return {fv.player_id: self.score(fv) for fv in fvs}

    def train_on_synthetic(self, n: int = 3000, save: bool = True) -> "TalentScorer":
        """Bootstrap an XGBoost model from role-profile baselines."""
        self._require_xgboost()
        if n < 1:
            raise ValueError("n must be at least 1")
        X, y = self._synthetic_data(n)
        self._fit(X, y, save=save)
        log.info("Synthetic training complete (n=%d).", n)
        return self

    def train(
        self, X: np.ndarray, y: np.ndarray, save: bool = True
    ) -> "TalentScorer":
        """Train on normalized 23-feature rows and 0-100 target scores."""
        self._require_xgboost()
        features = np.asarray(X, dtype=np.float32)
        targets = np.asarray(y, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"X must have shape (n, {len(FEATURE_NAMES)})")
        if targets.ndim != 1 or len(targets) != len(features):
            raise ValueError("y must be a one-dimensional array matching X")
        self._fit(features, targets, save=save)
        log.info("Training complete on %d real samples.", len(targets))
        return self

    def _try_load_model(self) -> None:
        if not _XGB or not self.model_path.exists():
            return
        try:
            self._model = xgb.XGBRegressor()
            self._model.load_model(str(self.model_path))
            self._explainer = shap.Explainer(self._model)
            log.info("Loaded pre-trained model from %s", self.model_path)
        except Exception as exc:
            log.warning("Could not load model: %s", exc)
            self._model = None
            self._explainer = None

    def _fit(self, X: np.ndarray, y: np.ndarray, save: bool) -> None:
        self._model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            eval_metric="rmse",
            random_state=42,
        )
        self._model.fit(X, y, verbose=False)
        self._explainer = shap.Explainer(self._model)
        if save:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self._model.save_model(str(self.model_path))
            log.info("Model saved to %s", self.model_path)

    def _explain(self, values: np.ndarray) -> Dict[str, float]:
        if self._explainer is None:
            return {name: 0.0 for name in FEATURE_NAMES}
        shap_values = self._explainer(values)
        raw_values = getattr(shap_values, "values", shap_values)
        row = np.asarray(raw_values)[0]
        return {
            name: float(value) for name, value in zip(FEATURE_NAMES, row)
        }

    def _rank_alternative_roles(
        self, raw: np.ndarray, current_role: str
    ) -> List[Tuple[str, float]]:
        scored = []
        for role, profile in ROLE_PROFILES.items():
            normalized = profile.normalize(raw)
            dimensions = profile.dimension_scores(normalized)
            scored.append((role, float(np.mean(list(dimensions.values())))))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [(role, score) for role, score in scored if role != current_role][:4]

    @staticmethod
    def _require_xgboost() -> None:
        if not _XGB:
            raise ImportError("pip install xgboost shap")

    @staticmethod
    def _synthetic_data(n: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(0)
        profiles = list(ROLE_PROFILES.values())
        feature_rows: List[np.ndarray] = []
        labels: List[float] = []

        for _ in range(n):
            profile = profiles[rng.integers(len(profiles))]
            raw = np.array(
                [
                    profile.baselines.get(name, 0.5)
                    * (1.0 + rng.standard_normal() * 0.15)
                    for name in FEATURE_NAMES
                ],
                dtype=np.float32,
            )
            raw = np.clip(raw, 0.0, None)
            normalized = profile.normalize(raw)
            dimensions = profile.dimension_scores(normalized)
            feature_rows.append(normalized)
            labels.append(float(np.mean(list(dimensions.values()))))

        return np.asarray(feature_rows), np.asarray(labels, dtype=np.float32)
