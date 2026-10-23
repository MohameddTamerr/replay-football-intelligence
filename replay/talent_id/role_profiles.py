"""Role-aware baselines, scoring weights, and Talent ID dimensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from replay.talent_id.extractor import FEATURE_NAMES


@dataclass
class RoleProfile:
    """Baseline and scoring configuration for one playing role."""

    role: str
    display_name: str
    baselines: Dict[str, float]
    weights: Dict[str, float]
    thresholds: Dict[str, Dict[str, float]]

    def normalize(self, raw: np.ndarray) -> np.ndarray:
        """Normalize raw features against role baselines into the 0-1 range."""
        raw_values = raw.copy().astype(float)
        first_touch_index = FEATURE_NAMES.index("first_touch_error")
        raw_values[first_touch_index] = max(
            0.0, 1.0 - raw_values[first_touch_index] / 2.0
        )

        baselines = np.array(
            [self.baselines.get(feature, 1.0) for feature in FEATURE_NAMES],
            dtype=float,
        )
        baselines[first_touch_index] = max(
            0.0, 1.0 - baselines[first_touch_index] / 2.0
        )

        ratios = np.divide(
            raw_values,
            baselines,
            out=np.zeros_like(raw_values),
            where=baselines > 0.01,
        )
        normalized = np.clip(ratios, 0.0, 2.0) / 2.0
        return normalized.astype(np.float32)

    def dimension_scores(self, normalized: np.ndarray) -> Dict[str, float]:
        """Aggregate normalized features into seven Talent ID dimensions."""
        features = {
            name: float(normalized[index])
            for index, name in enumerate(FEATURE_NAMES)
        }

        def dimension(*names: str) -> float:
            values = [
                features[name] * self.weights.get(name, 0.5)
                for name in names
                if name in features
            ]
            return float(np.mean(values)) if values else 0.0

        values = {
            "Technical": dimension(
                "pass_accuracy",
                "ball_control_score",
                "dribble_success",
                "first_touch_error",
                "shot_accuracy",
            ),
            "Tactical": dimension(
                "passing_lane_usage",
                "support_positioning",
                "off_ball_movement",
                "space_creation",
            ),
            "Physical": dimension(
                "max_speed",
                "acceleration",
                "sprint_count",
                "change_of_direction",
            ),
            "Decision": dimension(
                "decision_quality",
                "pressure_success",
                "reaction_time",
            ),
            "Movement": dimension(
                "balance_score",
                "body_orientation",
                "movement_efficiency",
            ),
            "Defensive": dimension("defensive_positioning", "pressure_success"),
            "Potential": float(
                np.mean(
                    [
                        features["max_speed"],
                        features["acceleration"],
                        features["movement_efficiency"],
                        features["dribble_success"],
                    ]
                )
            ),
        }
        return {
            name: float(np.clip(score * 100.0, 0.0, 100.0))
            for name, score in values.items()
        }


def _profile(
    role: str,
    display_name: str,
    baselines: Dict[str, float],
    weights: Dict[str, float],
    thresholds: Dict[str, Dict[str, float]],
) -> RoleProfile:
    return RoleProfile(role, display_name, baselines, weights, thresholds)


def _build_profiles() -> Dict[str, RoleProfile]:
    profiles: Dict[str, RoleProfile] = {}

    profiles["GK"] = _profile(
        "GK",
        "Goalkeeper",
        dict(
            max_speed=6.5, acceleration=4.0, deceleration=3.5, sprint_count=5,
            change_of_direction=8, pass_accuracy=0.70, pass_speed=18.0,
            first_touch_error=0.20, ball_control_score=0.75, dribble_success=0.50,
            weak_foot_usage=0.30, shot_accuracy=0.0, pressure_success=0.70,
            decision_quality=0.72, passing_lane_usage=0.50, support_positioning=0.60,
            off_ball_movement=0.30, space_creation=0.20,
            defensive_positioning=0.85, reaction_time=0.70,
            body_orientation=0.70, balance_score=0.72, movement_efficiency=0.65,
        ),
        dict(
            decision_quality=0.9, defensive_positioning=0.9, reaction_time=0.9,
            balance_score=0.8, pass_accuracy=0.7, pressure_success=0.8,
            body_orientation=0.7, max_speed=0.4, acceleration=0.5,
        ),
        dict(
            decision_quality=dict(weak=0.60, strong=0.80),
            defensive_positioning=dict(weak=0.70, strong=0.90),
            reaction_time=dict(weak=0.55, strong=0.80),
        ),
    )
    profiles["CB"] = _profile(
        "CB",
        "Centre Back",
        dict(
            max_speed=7.5, acceleration=5.0, deceleration=4.5, sprint_count=10,
            change_of_direction=15, pass_accuracy=0.78, pass_speed=20.0,
            first_touch_error=0.25, ball_control_score=0.72, dribble_success=0.55,
            weak_foot_usage=0.30, shot_accuracy=0.20, pressure_success=0.72,
            decision_quality=0.74, passing_lane_usage=0.55, support_positioning=0.70,
            off_ball_movement=0.45, space_creation=0.35,
            defensive_positioning=0.82, reaction_time=0.68,
            body_orientation=0.72, balance_score=0.74, movement_efficiency=0.70,
        ),
        dict(
            defensive_positioning=0.95, decision_quality=0.85, pressure_success=0.85,
            pass_accuracy=0.75, reaction_time=0.75, max_speed=0.60,
            acceleration=0.65, balance_score=0.70, body_orientation=0.70,
        ),
        dict(
            defensive_positioning=dict(weak=0.65, strong=0.85),
            decision_quality=dict(weak=0.62, strong=0.80),
            pass_accuracy=dict(weak=0.65, strong=0.85),
        ),
    )

    fullback_baselines = dict(
        max_speed=8.2, acceleration=5.5, deceleration=5.0, sprint_count=18,
        change_of_direction=22, pass_accuracy=0.76, pass_speed=19.0,
        first_touch_error=0.28, ball_control_score=0.70, dribble_success=0.60,
        weak_foot_usage=0.35, shot_accuracy=0.25, pressure_success=0.70,
        decision_quality=0.72, passing_lane_usage=0.60, support_positioning=0.72,
        off_ball_movement=0.60, space_creation=0.55,
        defensive_positioning=0.78, reaction_time=0.70,
        body_orientation=0.72, balance_score=0.73, movement_efficiency=0.72,
    )
    fullback_weights = dict(
        max_speed=0.80, acceleration=0.75, sprint_count=0.70,
        off_ball_movement=0.80, dribble_success=0.70,
        defensive_positioning=0.80, decision_quality=0.70, pass_accuracy=0.65,
    )
    fullback_thresholds = dict(
        max_speed=dict(weak=7.0, strong=9.0),
        off_ball_movement=dict(weak=0.45, strong=0.70),
        defensive_positioning=dict(weak=0.62, strong=0.82),
    )
    for role, name in (("LB", "Left Back"), ("RB", "Right Back")):
        profiles[role] = _profile(
            role, name, fullback_baselines.copy(), fullback_weights, fullback_thresholds
        )

    profiles["CDM"] = _profile(
        "CDM",
        "Defensive Midfielder",
        dict(
            max_speed=7.8, acceleration=5.2, deceleration=5.0, sprint_count=15,
            change_of_direction=20, pass_accuracy=0.82, pass_speed=21.0,
            first_touch_error=0.22, ball_control_score=0.76, dribble_success=0.62,
            weak_foot_usage=0.40, shot_accuracy=0.28, pressure_success=0.74,
            decision_quality=0.78, passing_lane_usage=0.68, support_positioning=0.75,
            off_ball_movement=0.60, space_creation=0.55,
            defensive_positioning=0.80, reaction_time=0.72,
            body_orientation=0.74, balance_score=0.75, movement_efficiency=0.73,
        ),
        dict(
            defensive_positioning=0.90, decision_quality=0.90, pass_accuracy=0.85,
            pressure_success=0.85, passing_lane_usage=0.80,
            support_positioning=0.75, ball_control_score=0.70,
        ),
        dict(
            decision_quality=dict(weak=0.65, strong=0.85),
            pass_accuracy=dict(weak=0.70, strong=0.88),
            defensive_positioning=dict(weak=0.68, strong=0.86),
        ),
    )

    profiles["CM"] = _profile(
        "CM",
        "Central Midfielder",
        dict(
            max_speed=8.0, acceleration=5.5, deceleration=5.0, sprint_count=20,
            change_of_direction=25, pass_accuracy=0.80, pass_speed=22.0,
            first_touch_error=0.22, ball_control_score=0.78, dribble_success=0.65,
            weak_foot_usage=0.42, shot_accuracy=0.32, pressure_success=0.72,
            decision_quality=0.78, passing_lane_usage=0.70, support_positioning=0.75,
            off_ball_movement=0.65, space_creation=0.60,
            defensive_positioning=0.72, reaction_time=0.72,
            body_orientation=0.74, balance_score=0.75, movement_efficiency=0.74,
        ),
        dict(
            pass_accuracy=0.85, decision_quality=0.85, ball_control_score=0.80,
            passing_lane_usage=0.80, support_positioning=0.75,
            off_ball_movement=0.70, dribble_success=0.65,
        ),
        dict(
            pass_accuracy=dict(weak=0.68, strong=0.87),
            decision_quality=dict(weak=0.65, strong=0.84),
            passing_lane_usage=dict(weak=0.55, strong=0.80),
        ),
    )

    profiles["CAM"] = _profile(
        "CAM",
        "Attacking Midfielder",
        dict(
            max_speed=8.2, acceleration=5.8, deceleration=5.0, sprint_count=18,
            change_of_direction=28, pass_accuracy=0.78, pass_speed=22.0,
            first_touch_error=0.20, ball_control_score=0.80, dribble_success=0.70,
            weak_foot_usage=0.42, shot_accuracy=0.40, pressure_success=0.72,
            decision_quality=0.78, passing_lane_usage=0.68, support_positioning=0.72,
            off_ball_movement=0.70, space_creation=0.68,
            defensive_positioning=0.60, reaction_time=0.75,
            body_orientation=0.76, balance_score=0.77, movement_efficiency=0.76,
        ),
        dict(
            dribble_success=0.85, decision_quality=0.85, ball_control_score=0.85,
            shot_accuracy=0.75, space_creation=0.75, off_ball_movement=0.75,
            pass_accuracy=0.70,
        ),
        dict(
            dribble_success=dict(weak=0.55, strong=0.80),
            decision_quality=dict(weak=0.65, strong=0.85),
            shot_accuracy=dict(weak=0.28, strong=0.52),
        ),
    )

    winger_baselines = dict(
        max_speed=9.0, acceleration=6.5, deceleration=5.5, sprint_count=25,
        change_of_direction=30, pass_accuracy=0.75, pass_speed=22.0,
        first_touch_error=0.22, ball_control_score=0.78, dribble_success=0.72,
        weak_foot_usage=0.35, shot_accuracy=0.38, pressure_success=0.68,
        decision_quality=0.74, passing_lane_usage=0.65, support_positioning=0.68,
        off_ball_movement=0.75, space_creation=0.72,
        defensive_positioning=0.55, reaction_time=0.76,
        body_orientation=0.78, balance_score=0.78, movement_efficiency=0.78,
    )
    winger_weights = dict(
        max_speed=0.90, acceleration=0.90, dribble_success=0.90,
        off_ball_movement=0.85, change_of_direction=0.80,
        decision_quality=0.75, shot_accuracy=0.70, balance_score=0.70,
        sprint_count=0.75,
    )
    winger_thresholds = dict(
        max_speed=dict(weak=7.5, strong=9.5),
        dribble_success=dict(weak=0.55, strong=0.82),
        off_ball_movement=dict(weak=0.58, strong=0.82),
    )
    for role, name in (("LW", "Left Winger"), ("RW", "Right Winger")):
        profiles[role] = _profile(
            role, name, winger_baselines.copy(), winger_weights, winger_thresholds
        )

    profiles["ST"] = _profile(
        "ST",
        "Striker",
        dict(
            max_speed=8.8, acceleration=6.2, deceleration=5.2, sprint_count=22,
            change_of_direction=26, pass_accuracy=0.72, pass_speed=20.0,
            first_touch_error=0.22, ball_control_score=0.78, dribble_success=0.68,
            weak_foot_usage=0.40, shot_accuracy=0.45, pressure_success=0.68,
            decision_quality=0.76, passing_lane_usage=0.62, support_positioning=0.65,
            off_ball_movement=0.72, space_creation=0.70,
            defensive_positioning=0.50, reaction_time=0.78,
            body_orientation=0.78, balance_score=0.78, movement_efficiency=0.77,
        ),
        dict(
            shot_accuracy=0.95, dribble_success=0.85, max_speed=0.85,
            acceleration=0.85, off_ball_movement=0.80, decision_quality=0.80,
            balance_score=0.75, change_of_direction=0.70,
        ),
        dict(
            shot_accuracy=dict(weak=0.30, strong=0.58),
            dribble_success=dict(weak=0.52, strong=0.80),
            max_speed=dict(weak=7.5, strong=9.5),
        ),
    )

    return profiles


ROLE_PROFILES: Dict[str, RoleProfile] = _build_profiles()


def get_profile(role: str) -> Optional[RoleProfile]:
    """Return a role profile, or ``None`` for an unknown role."""
    return ROLE_PROFILES.get(role.upper() if role else "")


def best_fitting_role(raw: np.ndarray) -> Tuple[str, List[Tuple[str, float]]]:
    """Return the best role and all role scores sorted descending."""
    scores = {
        role: float(np.mean(list(profile.dimension_scores(profile.normalize(raw)).values())))
        for role, profile in ROLE_PROFILES.items()
    }
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return ranked[0][0], ranked
