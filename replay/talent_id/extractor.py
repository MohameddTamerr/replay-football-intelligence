"""Combine physical, technical, tactical, and pose metrics into one vector."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np

from replay.talent_id.physical import compute_physical
from replay.talent_id.player_window import PlayerWindow
from replay.talent_id.pose_features import compute_pose_features
from replay.talent_id.technical import compute_technical


# The order is part of the model input contract.
FEATURE_NAMES = [
    "max_speed",
    "acceleration",
    "deceleration",
    "sprint_count",
    "change_of_direction",
    "pass_accuracy",
    "pass_speed",
    "first_touch_error",
    "ball_control_score",
    "dribble_success",
    "weak_foot_usage",
    "shot_accuracy",
    "pressure_success",
    "decision_quality",
    "passing_lane_usage",
    "support_positioning",
    "off_ball_movement",
    "space_creation",
    "defensive_positioning",
    "reaction_time",
    "body_orientation",
    "balance_score",
    "movement_efficiency",
]


@dataclass
class FeatureVector:
    """Raw 23-feature player representation consumed by TalentScorer."""

    max_speed: float
    acceleration: float
    deceleration: float
    sprint_count: int
    change_of_direction: int
    pass_accuracy: float
    pass_speed: float
    first_touch_error: float
    ball_control_score: float
    dribble_success: float
    weak_foot_usage: float
    shot_accuracy: float
    pressure_success: float
    decision_quality: float
    passing_lane_usage: float
    support_positioning: float
    off_ball_movement: float
    space_creation: float
    defensive_positioning: float
    reaction_time: float
    body_orientation: float
    balance_score: float
    movement_efficiency: float
    window_confidence: float
    player_id: int
    role: Optional[str]

    def to_model_input(self) -> np.ndarray:
        """Return the 23 numeric features in ``FEATURE_NAMES`` order."""
        return np.array(
            [
                getattr(self, name)
                for name in FEATURE_NAMES
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return the complete vector, including metadata."""
        return asdict(self)


def extract_features(window: PlayerWindow) -> Optional[FeatureVector]:
    """Build a feature vector, or return ``None`` for low-visibility windows."""
    if window.visible_ratio < 0.25:
        return None

    physical = compute_physical(window)
    technical = compute_technical(window)
    pose = compute_pose_features(window)
    tactical = window.tactical_frames

    if tactical:
        passing_lane_usage = float(
            np.mean([frame.in_passing_lane for frame in tactical])
        )
        support_distance = float(
            np.mean([frame.support_distance_m for frame in tactical])
        )
        support_positioning = float(1.0 / (1.0 + support_distance))
        off_ball_movement = float(
            np.clip(
                np.mean([frame.space_created_m2 for frame in tactical]) / 50.0,
                0.0,
                1.0,
            )
        )
        defensive_positioning = float(
            np.mean(
                [
                    min(1.0, 5.0 / (frame.defensive_line_dist_m + 1.0))
                    for frame in tactical
                ]
            )
        )
    else:
        passing_lane_usage = 0.0
        support_positioning = 0.0
        off_ball_movement = 0.0
        defensive_positioning = 0.0

    decision_quality = _estimate_decision(window)
    confidence_values = [physical.confidence, technical.confidence, pose.confidence]
    if tactical:
        confidence_values.append(min(1.0, len(tactical) / 30.0))

    return FeatureVector(
        max_speed=physical.max_speed,
        acceleration=physical.peak_acceleration,
        deceleration=physical.peak_deceleration,
        sprint_count=physical.sprint_count,
        change_of_direction=physical.change_of_direction_count,
        pass_accuracy=technical.pass_accuracy,
        pass_speed=technical.pass_avg_speed_ms,
        first_touch_error=technical.first_touch_error_m,
        ball_control_score=technical.ball_control_score,
        dribble_success=technical.dribble_success_rate,
        weak_foot_usage=technical.weak_foot_ratio,
        shot_accuracy=technical.shot_accuracy,
        pressure_success=technical.under_pressure_success,
        decision_quality=decision_quality,
        passing_lane_usage=passing_lane_usage,
        support_positioning=support_positioning,
        off_ball_movement=off_ball_movement,
        space_creation=off_ball_movement,
        defensive_positioning=defensive_positioning,
        reaction_time=pose.reaction_movement_score,
        body_orientation=pose.body_orientation_consistency,
        balance_score=pose.balance_score,
        movement_efficiency=pose.movement_efficiency,
        window_confidence=float(np.mean(confidence_values)),
        player_id=window.player_id,
        role=window.role,
    )


def _estimate_decision(window: PlayerWindow) -> float:
    """Estimate decision quality from pressure success and pass accuracy."""
    events = window.ball_events
    if not events:
        return 0.0

    pressured = [event for event in events if event.under_pressure]
    pressure_success = (
        sum(event.outcome == "success" for event in pressured) / len(pressured)
        if pressured
        else 0.0
    )
    passes = [event for event in events if event.event_type == "pass"]
    pass_accuracy = (
        sum(event.outcome == "success" for event in passes) / len(passes)
        if passes
        else 0.0
    )
    return float(0.5 * pressure_success + 0.5 * pass_accuracy)
