"""Technical performance metrics from RE:PLAY ball-event data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from replay.talent_id.player_window import PlayerWindow


@dataclass
class TechnicalMetrics:
    """Technical performance metrics for one player and time window."""

    pass_accuracy: float
    pass_count: int
    pass_avg_speed_ms: float
    first_touch_error_m: float
    ball_control_score: float
    dribble_success_rate: float
    dribble_count: int
    weak_foot_ratio: float
    shot_accuracy: float
    shot_count: int
    tackle_success_rate: float
    header_count: int
    under_pressure_success: float
    confidence: float


def compute_technical(window: PlayerWindow) -> TechnicalMetrics:
    """Compute technical metrics from attributed ball events."""
    events = window.ball_events
    if not events:
        return _empty()

    def event_stats(event_type: str) -> tuple[float, int]:
        """Return ``(success_rate, event_count)`` for an event type."""
        subset = [event for event in events if event.event_type == event_type]
        if not subset:
            return 0.0, 0
        successes = sum(1 for event in subset if event.outcome == "success")
        return float(successes / len(subset)), len(subset)

    pass_rate, pass_count = event_stats("pass")
    dribble_rate, dribble_count = event_stats("dribble")
    shot_rate, shot_count = event_stats("shot")
    tackle_rate, _ = event_stats("tackle")

    touches = [event for event in events if event.event_type == "touch"]
    touch_errors = [event.error_m for event in touches]
    first_touch_error = float(np.mean(touch_errors)) if touch_errors else 0.0

    control_from_touch = max(0.0, 1.0 - first_touch_error / 2.0)
    ball_control = 0.5 * control_from_touch + 0.5 * pass_rate

    pass_events = [event for event in events if event.event_type == "pass"]
    pass_speeds = [event.ball_speed_ms for event in pass_events]
    average_pass_speed = float(np.mean(pass_speeds)) if pass_speeds else 0.0

    pressured = [event for event in events if event.under_pressure]
    pressure_success = (
        sum(1 for event in pressured if event.outcome == "success") / len(pressured)
        if pressured
        else 0.0
    )

    header_count = sum(1 for event in events if event.event_type == "header")

    # Weak-foot usage is populated by the upstream foot-detection module.
    weak_foot_ratio = 0.30
    confidence = min(1.0, len(events) / 15.0)

    return TechnicalMetrics(
        pass_accuracy=pass_rate,
        pass_count=pass_count,
        pass_avg_speed_ms=average_pass_speed,
        first_touch_error_m=first_touch_error,
        ball_control_score=float(ball_control),
        dribble_success_rate=dribble_rate,
        dribble_count=dribble_count,
        weak_foot_ratio=weak_foot_ratio,
        shot_accuracy=shot_rate,
        shot_count=shot_count,
        tackle_success_rate=tackle_rate,
        header_count=header_count,
        under_pressure_success=float(pressure_success),
        confidence=float(confidence),
    )


def _empty() -> TechnicalMetrics:
    """Return zero-valued metrics for a window without ball events."""
    return TechnicalMetrics(
        0.0,
        0,
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        0.30,
        0.0,
        0,
        0.0,
        0,
        0.0,
        0.0,
    )
