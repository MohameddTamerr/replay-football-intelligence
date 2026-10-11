"""Decision Timing Estimation for Stage 10 Player Actions."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

from replay.decision.schemas import DecisionTimingStatus


def estimate_decision_timing(
    event_id: str,
    event_peak_frame: int,
    action_class: str,
    actor_track_id: Optional[int],
    gamestate_frames: Dict[int, Dict[str, Any]],
    possession_states: Dict[int, Dict[str, Any]],
    validated_ball_track: Dict[int, Dict[str, Any]],
    pre_window_s: float = 0.50,
    post_window_s: float = 0.20,
    fps: float = 25.0,
    frame_count: Optional[int] = None,
    pre_window_frames: Optional[int] = None,
    post_window_frames: Optional[int] = None,
) -> Tuple[int, int, DecisionTimingStatus, float, Dict[str, Any]]:
    """Estimate decision_frame and execution_frame around a Stage 7 action event peak.
    
    Returns:
        (decision_frame, execution_frame, timing_status, timing_confidence, evidence)
    """
    if actor_track_id is None:
        return (
            event_peak_frame,
            event_peak_frame,
            DecisionTimingStatus.UNRESOLVED,
            0.0,
            {"reason": "NO_STABLE_ACTOR"},
        )

    # Window is semantic time, not a clip-specific frame count.
    # Deprecated frame arguments remain only for legacy unit fixtures; runtime
    # callers use semantic seconds and metadata-derived FPS.
    pre_window_frames = pre_window_frames if pre_window_frames is not None else max(1, int(round(pre_window_s * fps)))
    post_window_frames = post_window_frames if post_window_frames is not None else max(1, int(round(post_window_s * fps)))
    last_frame = max(gamestate_frames.keys(), default=event_peak_frame) if frame_count is None else max(0, frame_count - 1)
    start_f = max(0, event_peak_frame - pre_window_frames)
    end_f = min(last_frame, event_peak_frame + post_window_frames)

    # Track actor-ball distances and possession states across the window
    actor_ball_dists: Dict[int, float] = {}
    actor_positions: Dict[int, Tuple[float, float]] = {}
    ball_positions: Dict[int, Tuple[float, float]] = {}

    for f in range(start_f, end_f + 1):
        gs = gamestate_frames.get(f, {})
        ents = gs.get("entities", [])
        actor_ent = [e for e in ents if e.get("track_id") == actor_track_id]
        ball_pt = validated_ball_track.get(f, {})
        bx, by = ball_pt.get("x"), ball_pt.get("y")

        if actor_ent and actor_ent[0].get("pitch_x") is not None:
            ax = float(actor_ent[0]["pitch_x"])
            ay = float(actor_ent[0]["pitch_y"])
            actor_positions[f] = (ax, ay)
            if bx is not None and by is not None:
                ball_positions[f] = (float(bx), float(by))
                actor_ball_dists[f] = math.hypot(ax - float(bx), ay - float(by))

    if not actor_positions:
        return (
            event_peak_frame,
            event_peak_frame,
            DecisionTimingStatus.UNRESOLVED,
            0.0,
            {"reason": "ACTOR_TRACK_MISSING_IN_WINDOW"},
        )

    # Action-specific timing heuristics
    is_pass = action_class in ("PASS", "HIGH_PASS", "CROSS")
    is_drive = action_class in ("DRIVE", "DRIBBLE")

    if is_pass:
        # For a pass, find the point of minimum actor-ball distance before separation
        # Execution frame is where distance begins sharply increasing (ball leaves foot)
        # Decision frame is 1-2 frames before release when player shapes up
        min_dist_frame = event_peak_frame
        min_dist = float("inf")
        # Search frames leading up to or including peak
        for f in range(start_f, min(end_f, event_peak_frame + 2) + 1):
            d = actor_ball_dists.get(f)
            if d is not None and d < min_dist:
                min_dist = d
                min_dist_frame = f

        # Separation frame: where distance exceeds control threshold or increases monotonically
        sep_frame = min_dist_frame
        for f in range(min_dist_frame, end_f):
            d1 = actor_ball_dists.get(f)
            d2 = actor_ball_dists.get(f + 1)
            if d1 is not None and d2 is not None and (d2 - d1 > 0.40 or d2 > 1.8):
                sep_frame = f
                break

        execution_frame = sep_frame
        # Decision frame is typically 1-2 frames (40-80ms) prior to physical execution/release
        decision_frame = max(start_f, execution_frame - 2)

        # Check if actor was in stable control
        has_stable_control = min_dist <= 1.5
        status = DecisionTimingStatus.CONFIRMED if has_stable_control else DecisionTimingStatus.PROBABLE
        conf = 0.90 if has_stable_control else 0.70

        evidence = {
            "min_dist_frame": min_dist_frame,
            "min_dist_m": round(min_dist, 2) if min_dist < float("inf") else None,
            "separation_frame": sep_frame,
            "timing_delta_to_peak_frames": decision_frame - event_peak_frame,
            "has_stable_control": has_stable_control,
        }
        return decision_frame, execution_frame, status, conf, evidence

    elif is_drive:
        # For a drive, find the initiation of sustained movement with the ball
        # Decision frame is the onset of acceleration/committed vector
        velocities: Dict[int, float] = {}
        sorted_f = sorted(actor_positions.keys())
        for i in range(len(sorted_f) - 1):
            f1, f2 = sorted_f[i], sorted_f[i + 1]
            p1, p2 = actor_positions[f1], actor_positions[f2]
            dt = (f2 - f1) / fps
            velocities[f1] = math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / dt

        # Onset frame: first frame with velocity above walking (e.g. > 1.5 m/s)
        onset_frame = event_peak_frame
        for f in sorted_f:
            if f <= event_peak_frame and velocities.get(f, 0.0) >= 1.5:
                onset_frame = f
                break

        decision_frame = max(start_f, onset_frame - 1)
        execution_frame = onset_frame
        status = DecisionTimingStatus.CONFIRMED
        conf = 0.85
        evidence = {
            "onset_frame": onset_frame,
            "initiation_speed_mps": round(velocities.get(onset_frame, 0.0), 2),
            "timing_delta_to_peak_frames": decision_frame - event_peak_frame,
        }
        return decision_frame, execution_frame, status, conf, evidence

    else:
        # Generic action fallback
        decision_frame = max(start_f, event_peak_frame - 1)
        execution_frame = event_peak_frame
        return (
            decision_frame,
            execution_frame,
            DecisionTimingStatus.APPROXIMATE,
            0.60,
            {"reason": "DEFAULT_HEURISTIC"},
        )
