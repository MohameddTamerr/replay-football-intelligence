"""Conservative experimental ball association with explicit uncertainty.

This module is deliberately separate from the production trackers.  It does
not smooth observations, does not convert predictions into observations, and
uses pitch-marking proximity only as one piece of negative evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Iterable, Optional


class BallReliabilityState(str, Enum):
    OBSERVED = "OBSERVED"
    INFERRED = "INFERRED"
    UNKNOWN = "UNKNOWN"
    MISSING = "MISSING"
    REJECTED_FALSE_POSITIVE = "REJECTED_FALSE_POSITIVE"


@dataclass(frozen=True)
class BallCandidate:
    candidate_id: str
    frame_id: int
    timestamp_ms: int
    confidence: float
    image_bbox: dict[str, float]
    image_center: tuple[float, float]
    pitch_x: Optional[float]
    pitch_y: Optional[float]
    calibration_supported: bool
    nearest_player_distance_m: Optional[float] = None
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateDecision:
    candidate: BallCandidate
    accepted: bool
    score: float
    reasons: list[str]
    distance_to_prediction_m: Optional[float]
    nearest_marking: Optional[str]
    marking_distance_m: Optional[float]


@dataclass
class BallFrameResult:
    frame_id: int
    timestamp_ms: int
    state: BallReliabilityState
    x_m: Optional[float] = None
    y_m: Optional[float] = None
    velocity_x_mps: Optional[float] = None
    velocity_y_mps: Optional[float] = None
    confidence: float = 0.0
    selected: Optional[BallCandidate] = None
    rejected: list[CandidateDecision] = field(default_factory=list)
    inference_age_frames: int = 0
    provenance: dict[str, Any] = field(default_factory=dict)


class ExperimentalBallTracker:
    """Multi-frame candidate association with geometry and provenance gates."""

    MARKINGS = {
        "penalty_spot_left": (-41.5, 0.0),
        "penalty_spot_right": (41.5, 0.0),
        "centre_spot": (0.0, 0.0),
    }

    def __init__(
        self,
        *,
        max_speed_mps: float = 45.0,
        marking_radius_m: float = 2.0,
        max_inferred_frames: int = 5,
        min_confidence: float = 0.10,
        player_support_radius_m: float = 2.0,
    ) -> None:
        self.max_speed_mps = max_speed_mps
        self.marking_radius_m = marking_radius_m
        self.max_inferred_frames = max_inferred_frames
        self.min_confidence = min_confidence
        self.player_support_radius_m = player_support_radius_m
        self.reset()

    def reset(self) -> None:
        self.last_observed: Optional[BallCandidate] = None
        self.last_velocity = (0.0, 0.0)
        self.missing_age = 0
        self._marking_support: dict[str, tuple[int, tuple[float, float]]] = {}

    def _nearest_marking(self, c: BallCandidate) -> tuple[Optional[str], Optional[float]]:
        if not c.calibration_supported or c.pitch_x is None or c.pitch_y is None:
            return None, None
        name, point = min(
            self.MARKINGS.items(),
            key=lambda item: math.hypot(c.pitch_x - item[1][0], c.pitch_y - item[1][1]),
        )
        return name, math.hypot(c.pitch_x - point[0], c.pitch_y - point[1])

    def _prediction(self, timestamp_ms: int) -> tuple[Optional[float], Optional[float], float]:
        if self.last_observed is None or self.last_observed.pitch_x is None or self.last_observed.pitch_y is None:
            return None, None, 0.0
        dt = max(0.0, (timestamp_ms - self.last_observed.timestamp_ms) / 1000.0)
        return (
            self.last_observed.pitch_x + self.last_velocity[0] * dt,
            self.last_observed.pitch_y + self.last_velocity[1] * dt,
            dt,
        )

    def _evaluate(self, c: BallCandidate) -> CandidateDecision:
        reasons: list[str] = []
        marking, marking_distance = self._nearest_marking(c)
        pred_x, pred_y, dt = self._prediction(c.timestamp_ms)
        distance = None
        speed = None
        if pred_x is not None and pred_y is not None and c.pitch_x is not None and c.pitch_y is not None:
            distance = math.hypot(c.pitch_x - pred_x, c.pitch_y - pred_y)
            if dt > 0:
                speed = math.hypot(
                    c.pitch_x - self.last_observed.pitch_x,
                    c.pitch_y - self.last_observed.pitch_y,
                ) / dt
        if c.confidence < self.min_confidence:
            reasons.append("LOW_DETECTOR_CONFIDENCE")
        if c.pitch_x is None or c.pitch_y is None:
            reasons.append("NO_SUPPORTED_PITCH_PROJECTION")
        if speed is not None and speed > self.max_speed_mps:
            reasons.append("IMPLAUSIBLE_SPEED")

        near_marking = marking_distance is not None and marking_distance <= self.marking_radius_m
        player_supported = (
            c.nearest_player_distance_m is not None
            and c.nearest_player_distance_m <= self.player_support_radius_m
        )
        temporal_marking_support = False
        if near_marking and marking is not None and c.pitch_x is not None and c.pitch_y is not None:
            prior = self._marking_support.get(marking)
            if prior is not None:
                prior_frame, prior_xy = prior
                temporal_marking_support = (
                    0 < c.frame_id - prior_frame <= 3
                    and math.hypot(c.pitch_x - prior_xy[0], c.pitch_y - prior_xy[1]) <= 0.75
                )
            self._marking_support[marking] = (c.frame_id, (c.pitch_x, c.pitch_y))
            reasons.append("PITCH_MARKING_PROXIMITY")

        # Marking proximity alone never rejects.  It becomes a rejection signal
        # only with an implausible jump or without continuity at initialization.
        if near_marking and self.last_observed is None and not (player_supported or temporal_marking_support):
            reasons.append("MARKING_WITHOUT_TEMPORAL_OR_PLAYER_SUPPORT")
        if near_marking and distance is not None and distance > 3.5 and not player_supported:
            reasons.append("MARKING_INCONSISTENT_WITH_TRACK")

        hard = {
            "LOW_DETECTOR_CONFIDENCE",
            "NO_SUPPORTED_PITCH_PROJECTION",
            "IMPLAUSIBLE_SPEED",
            "MARKING_WITHOUT_TEMPORAL_OR_PLAYER_SUPPORT",
            "MARKING_INCONSISTENT_WITH_TRACK",
        }
        accepted = not any(reason in hard for reason in reasons)
        score = 3.0 * c.confidence
        if distance is not None:
            score -= min(distance, 20.0)
        if near_marking:
            score -= 1.5
        if player_supported:
            score += 0.75
        if temporal_marking_support:
            score += 2.0
        return CandidateDecision(c, accepted, score, reasons, distance, marking, marking_distance)

    def update(self, frame_id: int, timestamp_ms: int, candidates: Iterable[BallCandidate]) -> BallFrameResult:
        decisions = [self._evaluate(candidate) for candidate in candidates]
        accepted = sorted((d for d in decisions if d.accepted), key=lambda d: d.score, reverse=True)
        selected_decision = accepted[0] if accepted else None
        rejected = [d for d in decisions if not d.accepted]
        if selected_decision is not None:
            for alternative in accepted[1:]:
                alternative.accepted = False
                alternative.reasons.append("LOWER_ASSOCIATION_SCORE")
                rejected.append(alternative)
            selected = selected_decision.candidate
            vx = vy = 0.0
            if self.last_observed is not None and selected.pitch_x is not None and selected.pitch_y is not None:
                dt = max(0.001, (selected.timestamp_ms - self.last_observed.timestamp_ms) / 1000.0)
                vx = (selected.pitch_x - self.last_observed.pitch_x) / dt
                vy = (selected.pitch_y - self.last_observed.pitch_y) / dt
            self.last_velocity = (vx, vy)
            self.last_observed = selected
            self.missing_age = 0
            return BallFrameResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                state=BallReliabilityState.OBSERVED,
                x_m=selected.pitch_x,
                y_m=selected.pitch_y,
                velocity_x_mps=vx,
                velocity_y_mps=vy,
                confidence=selected.confidence,
                selected=selected,
                rejected=rejected,
                provenance={
                    "method": "experimental_geometry_temporal_association_v1",
                    "camera_motion_compensation": "per_frame_image_to_pitch_homography",
                    "observation_is_detector_backed": True,
                },
            )

        self.missing_age += 1
        if self.last_observed is not None and self.missing_age <= self.max_inferred_frames:
            pred_x, pred_y, _ = self._prediction(timestamp_ms)
            return BallFrameResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                state=BallReliabilityState.INFERRED,
                x_m=pred_x,
                y_m=pred_y,
                velocity_x_mps=self.last_velocity[0],
                velocity_y_mps=self.last_velocity[1],
                confidence=max(0.0, 0.5 - 0.08 * self.missing_age),
                rejected=rejected,
                inference_age_frames=self.missing_age,
                provenance={
                    "method": "bounded_constant_velocity_occlusion_bridge",
                    "observation_is_detector_backed": False,
                    "maximum_inference_horizon_frames": self.max_inferred_frames,
                },
            )
        return BallFrameResult(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            state=BallReliabilityState.UNKNOWN,
            rejected=rejected,
            inference_age_frames=self.missing_age,
            provenance={
                "method": "insufficient_evidence_for_reliable_ball_location",
                "observation_is_detector_backed": False,
                "unknown_reason": (
                    "NO_TRUSTED_OBSERVATION"
                    if self.last_observed is None
                    else "INFERENCE_HORIZON_EXCEEDED"
                ),
                "maximum_inference_horizon_frames": self.max_inferred_frames,
            },
        )
