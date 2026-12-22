"""Stage 5 Identity module: Team Affiliation & Jersey Number Recognition."""

from replay.identity.team_classifier import TeamClassifier, TorsoKitFeatureExtractor
from replay.identity.jersey_recognizer import (
    JerseyCropQualityEvaluator,
    JerseyDigitNormalizer,
    JerseyTrackletAggregator,
)
from replay.identity.pipeline import IdentityPipeline
from replay.identity.visualizer import IdentityVisualizer
from replay.identity.manager import PlayerIdentityManager
from replay.identity.stage5b import IdentityFusionConfig, RosterPlayer, Stage5BIdentityEngine
from replay.identity.evaluation import (
    IdentityGroundTruthRecord, annotation_template, evaluate_identity_labels,
    validate_annotation_records,
)

__all__ = [
    "IdentityPipeline",
    "IdentityVisualizer",
    "JerseyCropQualityEvaluator",
    "JerseyDigitNormalizer",
    "JerseyTrackletAggregator",
    "PlayerIdentityManager",
    "IdentityFusionConfig",
    "RosterPlayer",
    "Stage5BIdentityEngine",
    "IdentityGroundTruthRecord",
    "annotation_template",
    "evaluate_identity_labels",
    "validate_annotation_records",
    "TeamClassifier",
    "TorsoKitFeatureExtractor",
]
