"""Engine-neutral tactical scenario export for browser and future Unity clients."""

from replay.scenario.adapter import GameStateScenarioAdapter
from replay.scenario.schema import TacticalScenario
from replay.scenario.reconciliation import (
    bbox_iou, classify_movement_evidence, disjoint_tracklet_link_is_safe,
    duplicate_link_is_safe, movement_is_suspicious, reconcile_confirmed_duplicate,
)

__all__ = ["GameStateScenarioAdapter", "TacticalScenario"]
