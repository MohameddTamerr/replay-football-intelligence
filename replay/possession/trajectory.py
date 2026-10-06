"""Ball trajectory temporal filtering, velocity estimation, and quality diagnostics."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from replay.schemas.possession import BallTrajectoryPoint, TrajectoryQuality
from replay.possession.config import PossessionConfig


def reconstruct_ball_trajectory(
    gamestate_frames: List[Dict[str, Any]],
    config: Optional[PossessionConfig] = None,
) -> Tuple[List[BallTrajectoryPoint], Dict[str, Any]]:
    """Reconstruct pitch-plane ball trajectory with temporal smoothing and motion diagnostics.
    
    Preserves raw Stage 6 ground-plane projection coordinates while generating
    a smoothed filtered trajectory suitable for velocity estimation and possession analysis.
    """
    if config is None:
        config = PossessionConfig()

    trajectory_points: List[BallTrajectoryPoint] = []
    
    # State tracking across frames
    last_filtered_x: Optional[float] = None
    last_filtered_y: Optional[float] = None
    last_filtered_ts: Optional[int] = None
    last_valid_frame_id: Optional[int] = None
    last_speed: Optional[float] = None
    consecutive_predicted_count = 0
    consecutive_observed_count = 0
    
    prev_calib_mode: Optional[str] = None
    calib_transition_displacements: List[Dict[str, Any]] = []

    for frame_data in gamestate_frames:
        frame_id = frame_data["frame_id"]
        timestamp_ms = frame_data["timestamp_ms"]
        calib_mode = frame_data.get("calibration_mode", "DIRECT")
        calib_status = frame_data.get("calibration_status", "VALID")
        
        ball_data = frame_data.get("ball")
        flags: List[str] = []
        
        # Check calibration mode transition
        if prev_calib_mode is not None and prev_calib_mode != calib_mode:
            trans_key = f"{prev_calib_mode}_TO_{calib_mode}"
            flags.append(f"CALIB_TRANSITION_{trans_key}")
        prev_calib_mode = calib_mode

        if ball_data is None or ball_data.get("pitch_x") is None or ball_data.get("pitch_y") is None:
            # Ball unavailable
            consecutive_observed_count = 0
            consecutive_predicted_count = 0
            last_filtered_x = None
            last_filtered_y = None
            last_filtered_ts = None
            last_speed = None
            
            point = BallTrajectoryPoint(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                x_raw=None,
                y_raw=None,
                x_filtered=None,
                y_filtered=None,
                is_observed=False,
                is_predicted=False,
                velocity_x=None,
                velocity_y=None,
                speed_mps=None,
                acceleration_mps2=None,
                trajectory_quality=TrajectoryQuality.UNAVAILABLE,
                calibration_mode=str(calib_mode),
                flags=["BALL_MISSING"],
            )
            trajectory_points.append(point)
            continue

        raw_x = float(ball_data["pitch_x"])
        raw_y = float(ball_data["pitch_y"])
        is_pred = bool(ball_data.get("is_predicted", False))
        is_obs = not is_pred
        proj_status = str(ball_data.get("projection_status", "VALID_ON_PITCH"))

        if is_obs:
            consecutive_observed_count += 1
            consecutive_predicted_count = 0
        else:
            consecutive_predicted_count += 1
            consecutive_observed_count = 0

        # Check for filter reset conditions
        filter_reset = False
        reset_reason = None

        if last_filtered_x is not None and last_valid_frame_id is not None:
            gap_frames = frame_id - last_valid_frame_id
            if gap_frames > config.long_observation_gap_frames:
                filter_reset = True
                reset_reason = "LONG_GAP"
            else:
                spatial_jump = math.hypot(raw_x - last_filtered_x, raw_y - last_filtered_y)
                if spatial_jump > config.reacquisition_jump_threshold_m:
                    filter_reset = True
                    reset_reason = f"SPATIAL_JUMP_{spatial_jump:.1f}m"
        else:
            filter_reset = True
            reset_reason = "INITIAL_STATE"

        if calib_status != "VALID":
            filter_reset = True
            reset_reason = "CALIB_INVALID"

        # Apply filtering
        if filter_reset or last_filtered_x is None or last_filtered_y is None:
            filtered_x = raw_x
            filtered_y = raw_y
            flags.append("FILTER_RESET")
            if reset_reason:
                flags.append(f"RESET_REASON_{reset_reason}")
            vel_x: Optional[float] = None
            vel_y: Optional[float] = None
            speed: Optional[float] = None
            accel: Optional[float] = None
        else:
            dt_s = (timestamp_ms - (last_filtered_ts or timestamp_ms - 40)) / 1000.0
            if dt_s <= 0.0:
                dt_s = 0.040  # fallback 25fps interval

            # Exponential Moving Average smoothing
            # Observed detections get higher weight than predicted
            alpha = config.ema_alpha if is_obs else (config.ema_alpha * 0.5)
            filtered_x = alpha * raw_x + (1.0 - alpha) * last_filtered_x
            filtered_y = alpha * raw_y + (1.0 - alpha) * last_filtered_y

            # Compute velocities from filtered trajectory
            vel_x = (filtered_x - last_filtered_x) / dt_s
            vel_y = (filtered_y - last_filtered_y) / dt_s
            speed = math.hypot(vel_x, vel_y)

            # Acceleration
            if last_speed is not None:
                accel = (speed - last_speed) / dt_s
            else:
                accel = None

            # Check calibration mode transition displacement
            if "CALIB_TRANSITION" in "".join(flags):
                disp = math.hypot(filtered_x - last_filtered_x, filtered_y - last_filtered_y)
                calib_transition_displacements.append({
                    "frame_id": frame_id,
                    "timestamp_ms": timestamp_ms,
                    "displacement_m": disp,
                    "calib_mode": calib_mode,
                })

            # Check implausible speed spike
            if speed > config.max_implausible_speed_mps:
                flags.append("SPEED_SPIKE_IMPLAUSIBLE")

        # Determine trajectory quality tier
        if calib_status != "VALID" or proj_status not in ("VALID_ON_PITCH", "VALID_OFF_PITCH"):
            quality = TrajectoryQuality.UNAVAILABLE
        elif is_pred:
            if consecutive_predicted_count <= config.max_prediction_gap_bridge:
                quality = TrajectoryQuality.MEDIUM
            else:
                quality = TrajectoryQuality.LOW
                flags.append("LONG_PREDICTED_STREAK")
        else:  # is_obs
            if consecutive_observed_count >= 3 and (speed is None or speed <= config.max_implausible_speed_mps):
                quality = TrajectoryQuality.HIGH
            else:
                quality = TrajectoryQuality.MEDIUM

        point = BallTrajectoryPoint(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            x_raw=raw_x,
            y_raw=raw_y,
            x_filtered=round(filtered_x, 3),
            y_filtered=round(filtered_y, 3),
            is_observed=is_obs,
            is_predicted=is_pred,
            velocity_x=round(vel_x, 3) if vel_x is not None else None,
            velocity_y=round(vel_y, 3) if vel_y is not None else None,
            speed_mps=round(speed, 3) if speed is not None else None,
            acceleration_mps2=round(accel, 3) if accel is not None else None,
            trajectory_quality=quality,
            calibration_mode=str(calib_mode),
            flags=flags,
            metadata={
                "consecutive_observed": consecutive_observed_count,
                "consecutive_predicted": consecutive_predicted_count,
            },
        )
        trajectory_points.append(point)

        # Update last state
        if quality == TrajectoryQuality.UNAVAILABLE:
            last_filtered_x = None
            last_filtered_y = None
            last_valid_frame_id = None
            last_speed = None
        else:
            last_filtered_x = filtered_x
            last_filtered_y = filtered_y
            last_filtered_ts = timestamp_ms
            last_valid_frame_id = frame_id
            last_speed = speed

    # Compile descriptive metrics
    metrics = compute_trajectory_metrics(trajectory_points, calib_transition_displacements)
    return trajectory_points, metrics


def compute_trajectory_metrics(
    points: List[BallTrajectoryPoint],
    calib_transition_displacements: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute auditable descriptive statistics on the reconstructed trajectory."""
    total_frames = len(points)
    observed_points = [p for p in points if p.is_observed and p.x_raw is not None]
    predicted_points = [p for p in points if p.is_predicted and p.x_raw is not None]
    
    # Streaks of predicted frames
    longest_predicted_run = 0
    current_pred_run = 0
    for p in points:
        if p.is_predicted:
            current_pred_run += 1
            if current_pred_run > longest_predicted_run:
                longest_predicted_run = current_pred_run
        else:
            current_pred_run = 0

    # Speeds
    obs_speeds = [p.speed_mps for p in observed_points if p.speed_mps is not None]
    filt_speeds = [p.speed_mps for p in points if p.speed_mps is not None]
    pred_speeds = [p.speed_mps for p in predicted_points if p.speed_mps is not None]

    def _stats(arr: List[float]) -> Dict[str, Optional[float]]:
        if not arr:
            return {"median": None, "p90": None, "p95": None, "p99": None, "max": None}
        np_arr = np.array(arr)
        return {
            "median": round(float(np.median(np_arr)), 3),
            "p90": round(float(np.percentile(np_arr, 90)), 3),
            "p95": round(float(np.percentile(np_arr, 95)), 3),
            "p99": round(float(np.percentile(np_arr, 99)), 3),
            "max": round(float(np.max(np_arr)), 3),
        }

    # Quality distribution
    quality_counts = {
        "HIGH": sum(1 for p in points if p.trajectory_quality == TrajectoryQuality.HIGH),
        "MEDIUM": sum(1 for p in points if p.trajectory_quality == TrajectoryQuality.MEDIUM),
        "LOW": sum(1 for p in points if p.trajectory_quality == TrajectoryQuality.LOW),
        "UNAVAILABLE": sum(1 for p in points if p.trajectory_quality == TrajectoryQuality.UNAVAILABLE),
    }

    spike_count = sum(1 for p in points if "SPEED_SPIKE_IMPLAUSIBLE" in p.flags)

    # Calibration transition displacement stats
    calib_disps = [d["displacement_m"] for d in calib_transition_displacements]
    calib_stats = _stats(calib_disps)

    return {
        "total_frames": total_frames,
        "ball_observed_frames": len(observed_points),
        "ball_predicted_frames": len(predicted_points),
        "longest_predicted_run": longest_predicted_run,
        "quality_distribution": quality_counts,
        "observed_speed_stats_mps": _stats(obs_speeds),
        "filtered_speed_stats_mps": _stats(filt_speeds),
        "predicted_speed_stats_mps": _stats(pred_speeds),
        "speed_spike_count": spike_count,
        "calibration_transition_displacements": calib_stats,
    }
