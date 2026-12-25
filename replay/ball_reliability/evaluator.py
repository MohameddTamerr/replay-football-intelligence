"""Ball Candidate Validation and Kinematic Tracking Evaluator."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

from replay.ball_reliability.config import BallReliabilityConfig
from replay.ball_reliability.schemas import (
    BallReliabilityStatus,
    CandidateValidationDecision,
    RejectionReason,
    RawBallCandidate,
    ValidatedBallRecord,
)


class BallReliabilityEvaluator:
    """Interpretable multi-signal ball candidate validator and kinematic predictor.
    
    Evaluates raw detector candidates against physical plausibility, temporal continuity,
    kinematic prediction, and static field-marking priors (especially penalty spots).
    Distinguishes raw candidates from trusted, validated observations.
    """

    def __init__(self, config: Optional[BallReliabilityConfig] = None):
        self.config = config or BallReliabilityConfig()
        self.reset_state()

    def reset_state(self) -> None:
        """Reset internal filter tracking state."""
        self.last_trusted_frame_id: Optional[int] = None
        self.last_trusted_ts: Optional[int] = None
        self.last_trusted_x: Optional[float] = None
        self.last_trusted_y: Optional[float] = None
        self.velocity_x: float = 0.0
        self.velocity_y: float = 0.0
        self.last_speed: Optional[float] = None
        self.consecutive_predicted_count: int = 0
        self.recent_observations_history: List[Tuple[int, float, float]] = []

    def get_predicted_position(self, target_frame_id: int, target_ts: int) -> Tuple[Optional[float], Optional[float]]:
        """Compute short-horizon kinematic predicted position from recent trusted state."""
        if self.last_trusted_x is None or self.last_trusted_y is None or self.last_trusted_ts is None:
            return None, None
        
        frames_elapsed = target_frame_id - (self.last_trusted_frame_id or target_frame_id)
        if frames_elapsed <= 0:
            return self.last_trusted_x, self.last_trusted_y

        dt_s = (target_ts - self.last_trusted_ts) / 1000.0
        if dt_s <= 0.0:
            dt_s = frames_elapsed * 0.040

        # Apply kinematic damping across elapsed frames
        damping = self.config.prediction_damping ** frames_elapsed
        pred_x = self.last_trusted_x + self.velocity_x * dt_s * damping
        pred_y = self.last_trusted_y + self.velocity_y * dt_s * damping
        return round(float(pred_x), 3), round(float(pred_y), 3)

    def evaluate_field_marking_proximity(
        self, pitch_x: float, pitch_y: float
    ) -> Tuple[Optional[str], Optional[float], bool]:
        """Compute proximity to canonical static field markings."""
        nearest_marking: Optional[str] = None
        min_dist = float("inf")

        for marking_name, (mx, my) in self.config.field_markings.items():
            dist = math.hypot(pitch_x - mx, pitch_y - my)
            if dist < min_dist:
                min_dist = dist
                nearest_marking = marking_name

        is_suspect = min_dist <= self.config.field_marking_suspect_radius_m
        return nearest_marking, round(float(min_dist), 3), is_suspect

    def evaluate_candidate(
        self,
        candidate_dict: Dict[str, Any],
        frame_id: int,
        timestamp_ms: int,
        player_entities: Optional[List[Dict[str, Any]]] = None,
    ) -> RawBallCandidate:
        """Evaluate a single raw detector ball candidate with interpretable evidence."""
        det_id = str(candidate_dict.get("detection_id", f"f{frame_id:05d}_cand"))
        conf = float(candidate_dict.get("confidence", 0.0))
        bbox = candidate_dict.get("bbox", {})
        if not isinstance(bbox, dict):
            bbox = {"x1": 0.0, "y1": 0.0, "x2": 0.0, "y2": 0.0}
        
        img_center = [
            round((bbox.get("x1", 0.0) + bbox.get("x2", 0.0)) / 2.0, 2),
            round((bbox.get("y1", 0.0) + bbox.get("y2", 0.0)) / 2.0, 2),
        ]

        pitch_x = candidate_dict.get("pitch_x")
        pitch_y = candidate_dict.get("pitch_y")
        proj_status = str(candidate_dict.get("projection_status", "VALID_ON_PITCH"))

        if pitch_x is None or pitch_y is None:
            return RawBallCandidate(
                candidate_id=det_id,
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                detector_confidence=round(conf, 4),
                image_bbox=bbox,
                image_center=img_center,
                pitch_x=None,
                pitch_y=None,
                projection_status=proj_status,
                validation_decision=CandidateValidationDecision.REJECTED,
                rejection_reasons=[RejectionReason.PROJECTION_DISCONTINUITY.value],
            )

        pitch_x = float(pitch_x)
        pitch_y = float(pitch_y)

        # 1. Proximity to static field markings
        nearest_marking, marking_dist, is_marking_suspect = self.evaluate_field_marking_proximity(pitch_x, pitch_y)

        # 2. Kinematic comparison to previous trusted state and prediction
        pred_x, pred_y = self.get_predicted_position(frame_id, timestamp_ms)
        dist_to_pred: Optional[float] = None
        if pred_x is not None and pred_y is not None:
            dist_to_pred = round(float(math.hypot(pitch_x - pred_x, pitch_y - pred_y)), 3)

        dist_to_prev: Optional[float] = None
        implied_disp: Optional[float] = None
        implied_speed: Optional[float] = None
        implied_accel: Optional[float] = None

        if self.last_trusted_x is not None and self.last_trusted_y is not None and self.last_trusted_ts is not None:
            frames_gap = frame_id - (self.last_trusted_frame_id or frame_id)
            dt_s = (timestamp_ms - self.last_trusted_ts) / 1000.0
            if dt_s <= 0.0:
                dt_s = max(1, frames_gap) * 0.040

            implied_disp = round(float(math.hypot(pitch_x - self.last_trusted_x, pitch_y - self.last_trusted_y)), 3)
            dist_to_prev = implied_disp
            implied_speed = round(float(implied_disp / dt_s), 3)

            if self.last_speed is not None:
                implied_accel = round(float(abs(implied_speed - self.last_speed) / dt_s), 3)

        # 3. Player interaction context
        player_context: Dict[str, Any] = {"nearest_player_dist_m": None, "has_player_support": False}
        if player_entities:
            min_p_dist = float("inf")
            for p in player_entities:
                px = p.get("pitch_x")
                py = p.get("pitch_y")
                if px is not None and py is not None:
                    p_dist = math.hypot(pitch_x - float(px), pitch_y - float(py))
                    if p_dist < min_p_dist:
                        min_p_dist = p_dist
            if min_p_dist < float("inf"):
                player_context["nearest_player_dist_m"] = round(float(min_p_dist), 2)
                player_context["has_player_support"] = min_p_dist <= self.config.player_proximity_radius_m

        # 4. Multi-signal rule evaluation
        rejection_reasons: List[str] = []

        # A. Hard physical sanity guard
        if implied_speed is not None:
            # Conservative physical guard: maximum plausible ball speed
            # Accounts for temporal gaps by checking implied speed over dt
            if implied_speed > self.config.max_speed_guard_mps:
                rejection_reasons.append(RejectionReason.IMPLAUSIBLE_SPEED.value)
                rejection_reasons.append(RejectionReason.IMPLAUSIBLE_JUMP.value)

        if implied_accel is not None and implied_accel > self.config.max_acceleration_guard_mps2:
            rejection_reasons.append(RejectionReason.IMPLAUSIBLE_ACCELERATION.value)

        # B. Field-marking suspect evaluation
        if is_marking_suspect and nearest_marking is not None:
            if "penalty_spot" in nearest_marking:
                rejection_reasons.append(RejectionReason.PENALTY_SPOT_SUSPECT.value)
            elif "center_spot" in nearest_marking:
                rejection_reasons.append(RejectionReason.CENTER_SPOT_SUSPECT.value)
            rejection_reasons.append(RejectionReason.FIELD_MARKING_SUSPECT.value)

            # Check if this suspect candidate lacks kinematic arrival / continuity support
            # Real ball is permitted if continuity or player supports it
            if self.last_trusted_x is not None:
                # If there's an implausible jump or significant prediction divergence without player support
                if (
                    dist_to_pred is not None and dist_to_pred > 3.5
                    and not player_context.get("has_player_support", False)
                ):
                    rejection_reasons.append(RejectionReason.NO_TEMPORAL_SUPPORT.value)
                    rejection_reasons.append(RejectionReason.TEMPORAL_INCONSISTENCY.value)

        # C. Minimum confidence threshold
        if conf < self.config.min_detector_confidence:
            rejection_reasons.append("LOW_CONFIDENCE")

        # Decision synthesis
        # Hard rejections: IMPLAUSIBLE_JUMP / IMPLAUSIBLE_SPEED / NO_TEMPORAL_SUPPORT on field marking
        is_hard_rejected = any(
            r in rejection_reasons
            for r in [
                RejectionReason.IMPLAUSIBLE_JUMP.value,
                RejectionReason.IMPLAUSIBLE_SPEED.value,
                RejectionReason.NO_TEMPORAL_SUPPORT.value,
            ]
        )

        if is_hard_rejected:
            decision = CandidateValidationDecision.REJECTED
        elif is_marking_suspect:
            # Plausible kinematics even though near marking
            decision = CandidateValidationDecision.ACCEPTED
        else:
            decision = CandidateValidationDecision.ACCEPTED

        return RawBallCandidate(
            candidate_id=det_id,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            detector_confidence=round(conf, 4),
            image_bbox=bbox,
            image_center=img_center,
            pitch_x=round(pitch_x, 3),
            pitch_y=round(pitch_y, 3),
            projection_status=proj_status,
            distance_to_predicted=dist_to_pred,
            distance_to_previous_trusted=dist_to_prev,
            implied_displacement=implied_disp,
            implied_speed=implied_speed,
            nearest_field_marking=nearest_marking,
            field_marking_distance=marking_dist,
            player_context_evidence=player_context,
            validation_decision=decision,
            rejection_reasons=rejection_reasons,
        )

    def score_candidate(self, cand: RawBallCandidate) -> float:
        """Compute interpretable plausibility score for candidate selection (higher is better)."""
        score = 0.0
        # Confidence term
        score += self.config.weight_confidence * cand.detector_confidence

        # Kinematic continuity term
        if cand.distance_to_predicted is not None:
            # Penalize distance from kinematic prediction
            score -= self.config.weight_prediction_distance * min(cand.distance_to_predicted, 15.0)
        elif cand.distance_to_previous_trusted is not None:
            score -= self.config.weight_prediction_distance * min(cand.distance_to_previous_trusted, 15.0)

        # Player support bonus
        if cand.player_context_evidence.get("has_player_support", False):
            score += self.config.weight_player_proximity_bonus

        # Field marking penalty if suspect
        if RejectionReason.FIELD_MARKING_SUSPECT.value in cand.rejection_reasons:
            score -= self.config.weight_field_marking_penalty

        return float(score)

    def process_frame(
        self,
        frame_id: int,
        timestamp_ms: int,
        raw_candidates_dicts: List[Dict[str, Any]],
        player_entities: Optional[List[Dict[str, Any]]] = None,
        source_calib_info: Optional[Dict[str, Any]] = None,
    ) -> Tuple[ValidatedBallRecord, List[RawBallCandidate]]:
        """Process all raw candidates in a frame and determine the validated ball record."""
        evaluated_candidates: List[RawBallCandidate] = []
        for cand_dict in raw_candidates_dicts:
            cand = self.evaluate_candidate(cand_dict, frame_id, timestamp_ms, player_entities)
            evaluated_candidates.append(cand)

        raw_count = len(evaluated_candidates)
        if raw_count > 1:
            for c in evaluated_candidates:
                if c.validation_decision == CandidateValidationDecision.REJECTED:
                    if RejectionReason.MULTIPLE_CANDIDATES.value not in c.rejection_reasons:
                        c.rejection_reasons.append(RejectionReason.MULTIPLE_CANDIDATES.value)

        # Filter acceptable candidates
        accepted_candidates = [
            c for c in evaluated_candidates if c.validation_decision == CandidateValidationDecision.ACCEPTED
        ]

        pred_x, pred_y = self.get_predicted_position(frame_id, timestamp_ms)

        selected_cand: Optional[RawBallCandidate] = None
        if accepted_candidates:
            if len(accepted_candidates) == 1:
                selected_cand = accepted_candidates[0]
            else:
                # Rank multiple candidates by kinematic plausibility and continuity
                ranked = sorted(accepted_candidates, key=lambda c: self.score_candidate(c), reverse=True)
                selected_cand = ranked[0]
                # Mark unselected candidates with reason
                for unselected in ranked[1:]:
                    unselected.rejection_reasons.append("SUBOPTIMAL_AMBIGUITY_SCORE")

        if selected_cand is not None:
            # Candidate accepted and validated!
            final_status = BallReliabilityStatus.OBSERVED_VALIDATED
            x = selected_cand.pitch_x
            y = selected_cand.pitch_y

            # Update kinematic velocity state
            if self.last_trusted_x is not None and self.last_trusted_y is not None and self.last_trusted_ts is not None:
                dt_s = (timestamp_ms - self.last_trusted_ts) / 1000.0
                if dt_s <= 0.0:
                    dt_s = 0.040
                raw_vx = (x - self.last_trusted_x) / dt_s
                raw_vy = (y - self.last_trusted_y) / dt_s
                # Smooth velocity update (EMA alpha = 0.6)
                self.velocity_x = 0.6 * raw_vx + 0.4 * self.velocity_x
                self.velocity_y = 0.6 * raw_vy + 0.4 * self.velocity_y
                self.last_speed = math.hypot(self.velocity_x, self.velocity_y)
            else:
                self.velocity_x = 0.0
                self.velocity_y = 0.0
                self.last_speed = 0.0

            self.last_trusted_frame_id = frame_id
            self.last_trusted_ts = timestamp_ms
            self.last_trusted_x = x
            self.last_trusted_y = y
            self.consecutive_predicted_count = 0
            self.recent_observations_history.append((frame_id, x, y))
            if len(self.recent_observations_history) > 30:
                self.recent_observations_history.pop(0)

            dist_from_pred = selected_cand.distance_to_predicted
            implied_speed = selected_cand.implied_speed
            nearest_marking = selected_cand.nearest_field_marking
            marking_dist = selected_cand.field_marking_distance
            is_suspect = RejectionReason.FIELD_MARKING_SUSPECT.value in selected_cand.rejection_reasons

            record = ValidatedBallRecord(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                final_status=final_status,
                x=x,
                y=y,
                observed=True,
                predicted=False,
                selected_candidate_id=selected_cand.candidate_id,
                raw_candidate_count=raw_count,
                confidence=selected_cand.detector_confidence,
                prediction_age_frames=0,
                distance_from_prediction_m=dist_from_pred,
                implied_speed_mps=implied_speed,
                nearest_field_marking=nearest_marking,
                distance_to_field_marking_m=marking_dist,
                field_marking_suspect=is_suspect,
                rejection_reasons=[],
                source_provenance={
                    "selected_candidate_id": selected_cand.candidate_id,
                    "confidence": selected_cand.detector_confidence,
                    "calibration_mode": source_calib_info.get("mode") if source_calib_info else "DIRECT",
                },
            )
            return record, evaluated_candidates

        # No candidate accepted: apply finite horizon kinematic prediction
        self.consecutive_predicted_count += 1
        age = self.consecutive_predicted_count

        all_rejections: List[str] = []
        for c in evaluated_candidates:
            all_rejections.extend(c.rejection_reasons)
        all_rejections = sorted(list(set(all_rejections)))

        if self.last_trusted_x is not None and age <= self.config.prediction_horizon_frames:
            final_status = BallReliabilityStatus.PREDICTED
            final_x = pred_x
            final_y = pred_y
            # Decay velocity under prediction
            self.velocity_x *= self.config.prediction_damping
            self.velocity_y *= self.config.prediction_damping
            self.last_speed = math.hypot(self.velocity_x, self.velocity_y)
        elif (
            self.last_trusted_x is not None
            and age <= (self.config.prediction_horizon_frames + self.config.temporarily_lost_horizon_frames)
        ):
            final_status = BallReliabilityStatus.TEMPORARILY_LOST
            final_x = None
            final_y = None
        else:
            final_status = BallReliabilityStatus.UNKNOWN
            final_x = None
            final_y = None

        record = ValidatedBallRecord(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            final_status=final_status,
            x=final_x,
            y=final_y,
            observed=False,
            predicted=(final_status == BallReliabilityStatus.PREDICTED),
            selected_candidate_id=None,
            raw_candidate_count=raw_count,
            confidence=0.0,
            prediction_age_frames=age if self.last_trusted_x is not None else 0,
            distance_from_prediction_m=None,
            implied_speed_mps=round(self.last_speed, 3) if self.last_speed is not None else None,
            nearest_field_marking=None,
            distance_to_field_marking_m=None,
            field_marking_suspect=False,
            rejection_reasons=all_rejections,
            source_provenance={
                "reason": "NO_VALID_OBSERVATION",
                "prediction_age": age,
                "consecutive_predicted_count": self.consecutive_predicted_count,
            },
        )
        return record, evaluated_candidates
