"""
replay_talent_id/analysis/weak_spot_detector.py
Detects consistent underperformance and strength patterns across
multiple PlayerWindow feature vectors for one player.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List

from .role_profiles import FEATURE_NAMES, ROLE_PROFILES, get_profile
from ..features.extractor import FeatureVector

# ── dimension → feature mapping ──────────────────────────────────────────
DIMENSION_FEATURES: Dict[str, List[str]] = {
    "Technical":  ["pass_accuracy", "first_touch_error", "ball_control_score",
                   "dribble_success", "shot_accuracy"],
    "Tactical":   ["passing_lane_usage", "support_positioning",
                   "off_ball_movement", "space_creation"],
    "Physical":   ["max_speed", "acceleration", "sprint_count",
                   "change_of_direction"],
    "Decision":   ["decision_quality", "pressure_success", "reaction_time"],
    "Movement":   ["body_orientation", "balance_score", "movement_efficiency"],
    "Defensive":  ["defensive_positioning", "pressure_success"],
}

_FEAT_TO_DIM: Dict[str, str] = {
    feat: dim
    for dim, feats in DIMENSION_FEATURES.items()
    for feat in feats
}

# Human-readable descriptions for each feature's weak state
WEAK_DESCRIPTIONS: Dict[str, str] = {
    "pass_accuracy":           "Pass completion below role expectation",
    "first_touch_error":       "First touch inconsistent under pressure",
    "ball_control_score":      "Losing the ball in tight spaces",
    "dribble_success":         "1v1 dribbling success rate is low",
    "shot_accuracy":           "Shot placement and conversion needs work",
    "decision_quality":        "Decision-making under pressure is below standard",
    "pressure_success":        "Gives ball away when pressed",
    "reaction_time":           "Slow to react to changes in play",
    "passing_lane_usage":      "Rarely exploits available passing lanes",
    "support_positioning":     "Poor support positioning — too far from play",
    "off_ball_movement":       "Limited movement without the ball",
    "space_creation":          "Not creating space through intelligent runs",
    "max_speed":               "Top speed below role expectation",
    "acceleration":            "Explosive first step is limited",
    "sprint_count":            "Sprint volume and work rate are low",
    "change_of_direction":     "Agility and multi-directional speed are limited",
    "defensive_positioning":   "Out of defensive shape too frequently",
    "body_orientation":        "Body posture inconsistent — limits options on receive",
    "balance_score":           "Balance under challenge and during turns needs work",
    "movement_efficiency":     "Running mechanics are inefficient",
    "weak_foot_usage":         "Weak foot involvement is very low",
    "deceleration":            "Braking mechanics are abrupt — risk of contact loss",
    "sprint_distance":         "Sprint distance per window is low",
}

STRONG_DESCRIPTIONS: Dict[str, str] = {
    "pass_accuracy":           "Exceptional passing accuracy and weight of pass",
    "first_touch_error":       "Excellent first touch — controls cleanly under pressure",
    "ball_control_score":      "Strong ball retention in tight spaces",
    "dribble_success":         "Dangerous in 1v1 — high dribbling success rate",
    "shot_accuracy":           "Clinical finisher — shot placement is a real strength",
    "decision_quality":        "Quick, confident decision-making under pressure",
    "pressure_success":        "Composed under press — rarely gives ball away",
    "reaction_time":           "Excellent reaction speed — first to respond to changes",
    "passing_lane_usage":      "Reads and exploits passing lanes consistently",
    "support_positioning":     "Always available — excellent support positioning",
    "off_ball_movement":       "Smart movement without the ball — creates constant options",
    "space_creation":          "Creates space through intelligent runs and timing",
    "max_speed":               "Elite top speed — a real physical threat",
    "acceleration":            "Explosive acceleration — difficult to contain",
    "sprint_count":            "High work rate — covers ground relentlessly",
    "change_of_direction":     "Excellent agility and multi-directional speed",
    "defensive_positioning":   "Excellent defensive shape and positional discipline",
    "body_orientation":        "Consistently good body shape — opens up options naturally",
    "balance_score":           "Very balanced during movement and challenges",
    "movement_efficiency":     "Efficient running mechanics — wastes no energy",
    "weak_foot_usage":         "Comfortable on both feet — genuinely two-footed",
    "deceleration":            "Controlled deceleration — excellent braking and balance",
    "sprint_distance":         "High sprint distance — dominant physical presence",
}


@dataclass
class PatternResult:
    """Single-feature assessment across windows."""
    dimension: str
    feature: str
    severity: float      # 0–1 (1 = very severe for weak; 1 = very prominent for strength)
    consistency: float   # fraction of windows showing this pattern
    evidence_count: int  # raw window count
    mean_value: float    # mean normalised value
    description: str


@dataclass
class WeakSpotReport:
    player_id: int
    role: str
    windows_analysed: int
    windows_valid: int
    weak_spots: List[PatternResult] = field(default_factory=list)
    strengths:  List[PatternResult] = field(default_factory=list)

    def top_weak_spots(self, n: int = 4) -> List[PatternResult]:
        return sorted(
            self.weak_spots,
            key=lambda w: w.severity * w.consistency,
            reverse=True,
        )[:n]

    def top_strengths(self, n: int = 3) -> List[PatternResult]:
        return sorted(
            self.strengths,
            key=lambda s: s.severity * s.consistency,
            reverse=True,
        )[:n]


class WeakSpotDetector:
    """
    Analyses a list of FeatureVectors (one per window) to surface
    consistent underperformance and strength patterns.
    """

    WEAK_GLOBAL   = 0.62   # normalised score below this → weak candidate
    STRONG_GLOBAL = 0.84   # normalised score above this → strength candidate
    MIN_CONSIST   = 0.40   # must appear in ≥ 40 % of valid windows
    MIN_CONF      = 0.30   # discard windows with confidence below this

    def detect(
        self,
        player_id: int,
        role: str,
        feature_vecs: List[FeatureVector],
    ) -> WeakSpotReport:

        profile = get_profile(role) or ROLE_PROFILES["CM"]

        valid = [fv for fv in feature_vecs if fv.window_confidence >= self.MIN_CONF]
        report = WeakSpotReport(
            player_id=player_id,
            role=role,
            windows_analysed=len(feature_vecs),
            windows_valid=len(valid),
        )
        if not valid:
            return report

        # normalised matrix: shape (n_windows, 23)
        norm_matrix = np.array(
            [profile.normalize(fv.to_model_input()) for fv in valid]
        )
        mean_norm = norm_matrix.mean(axis=0)

        for feat_idx, feat_name in enumerate(FEATURE_NAMES):
            values    = norm_matrix[:, feat_idx]
            mean_val  = float(mean_norm[feat_idx])
            dimension = _FEAT_TO_DIM.get(feat_name, "Technical")

            # Use role-specific threshold if defined
            role_th   = profile.thresholds.get(feat_name, {})
            w_thresh  = role_th.get("weak",   self.WEAK_GLOBAL)
            s_thresh  = role_th.get("strong", self.STRONG_GLOBAL)

            n_below = int((values < w_thresh).sum())
            n_above = int((values > s_thresh).sum())
            n_total = len(values)

            c_weak   = n_below / n_total
            c_strong = n_above / n_total

            # ── weak spot ─────────────────────────────────────────────
            if c_weak >= self.MIN_CONSIST:
                severity = float(np.clip(
                    (w_thresh - mean_val) / max(w_thresh, 0.01), 0.0, 1.0
                ))
                report.weak_spots.append(PatternResult(
                    dimension=dimension,
                    feature=feat_name,
                    severity=severity,
                    consistency=float(c_weak),
                    evidence_count=n_below,
                    mean_value=float(mean_val),
                    description=WEAK_DESCRIPTIONS.get(feat_name, feat_name),
                ))

            # ── strength ──────────────────────────────────────────────
            if c_strong >= self.MIN_CONSIST:
                magnitude = float(np.clip(
                    (mean_val - s_thresh) / max(1.0 - s_thresh, 0.01), 0.0, 1.0
                ))
                report.strengths.append(PatternResult(
                    dimension=dimension,
                    feature=feat_name,
                    severity=magnitude,
                    consistency=float(c_strong),
                    evidence_count=n_above,
                    mean_value=float(mean_val),
                    description=STRONG_DESCRIPTIONS.get(feat_name, feat_name),
                ))

        return report