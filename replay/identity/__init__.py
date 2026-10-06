"""Stage 5 Identity module: Team Affiliation & Jersey Number Recognition."""

from replay.identity.team_classifier import TeamClassifier, TorsoKitFeatureExtractor
from replay.identity.jersey_recognizer import (
    JerseyCropQualityEvaluator,
    JerseyDigitNormalizer,
    JerseyTrackletAggregator,
)
from replay.identity.pipeline import IdentityPipeline
from replay.identity.visualizer import IdentityVisualizer

__all__ = [
    "IdentityPipeline",
    "IdentityVisualizer",
    "JerseyCropQualityEvaluator",
    "JerseyDigitNormalizer",
    "JerseyTrackletAggregator",
    "TeamClassifier",
    "TorsoKitFeatureExtractor",
]
