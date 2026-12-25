"""Stage 8 — Ball Possession & Trajectory Execution Runner."""

from __future__ import annotations
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from replay.schemas.possession import (
    BallTrajectoryPoint,
    PossessionSegment,
    PossessionState,
    PossessionStateType,
    TrajectoryQuality,
    TransitionType,
)
from replay.possession.config import PossessionConfig
from replay.possession.trajectory import reconstruct_ball_trajectory
from replay.possession.detector import infer_possession_states, extract_possession_segments
from replay.possession.visualizer import PossessionVisualizer

logger = logging.getLogger("possession_runner")


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_stage_8(
    video_path: str = "data/test/sample_match.mp4",
    gamestate_path: str = "outputs/sample_match/gamestate/game_state.jsonl",
    operational_actions_path: str = "outputs/sample_match/actions/operational_action_spots.jsonl",
    action_reliability_path: str = "outputs/sample_match/actions/action_reliability.jsonl",
    output_dir: str = "outputs/sample_match/possession",
    validation_dir: str = "outputs/validation/stage_08",
    config: Optional[PossessionConfig] = None,
) -> Dict[str, Any]:
    """Execute complete Stage 8 ball trajectory reconstruction, possession inference, and validation."""
    start_time = time.time()
    if config is None:
        config = PossessionConfig()

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    val_p = Path(validation_dir)
    val_p.mkdir(parents=True, exist_ok=True)

    # 1. Compute input hashes for strict provenance
    input_hashes = {
        "video": compute_sha256(Path(video_path)),
        "gamestate": compute_sha256(Path(gamestate_path)),
        "operational_action_spots": compute_sha256(Path(operational_actions_path)),
        "action_reliability": compute_sha256(Path(action_reliability_path)),
    }

    # 2. Load inputs
    logger.info(f"Loading GameState frames from {gamestate_path}...")
    gamestate_frames: List[Dict[str, Any]] = []
    with open(gamestate_path, "r", encoding="utf-8") as f:
        for line in f:
            gamestate_frames.append(json.loads(line))

    logger.info(f"Loading operational actions from {operational_actions_path}...")
    operational_actions: List[Dict[str, Any]] = []
    with open(operational_actions_path, "r", encoding="utf-8") as f:
        for line in f:
            operational_actions.append(json.loads(line))

    # 3. Ball Trajectory Reconstruction
    logger.info("Reconstructing pitch-plane ball trajectory...")
    trajectory_points, traj_metrics = reconstruct_ball_trajectory(gamestate_frames, config)

    # 4. Possession Inference & Segments
    logger.info("Inferring multi-signal possession states...")
    possession_states = infer_possession_states(gamestate_frames, trajectory_points, operational_actions, config)

    logger.info("Extracting contiguous possession segments...")
    possession_segments = extract_possession_segments(possession_states, operational_actions, config)

    # 5. Export Canonical Output Artifacts
    ball_traj_path = out_p / "ball_trajectory.jsonl"
    logger.info(f"Writing ball trajectory to {ball_traj_path}...")
    with open(ball_traj_path, "w", encoding="utf-8") as f:
        for pt in trajectory_points:
            f.write(pt.model_dump_json() + "\n")

    pos_states_path = out_p / "possession_states.jsonl"
    logger.info(f"Writing possession states to {pos_states_path}...")
    with open(pos_states_path, "w", encoding="utf-8") as f:
        for st in possession_states:
            f.write(st.model_dump_json() + "\n")

    pos_segs_path = out_p / "possession_segments.json"
    logger.info(f"Writing possession segments to {pos_segs_path}...")
    with open(pos_segs_path, "w", encoding="utf-8") as f:
        json.dump([seg.model_dump() for seg in possession_segments], f, indent=2)

    # 6. Generate Sensitivity Analysis
    logger.info("Running sensitivity analysis...")
    sensitivity_results = run_sensitivity_analysis(gamestate_frames, trajectory_points, operational_actions, config)

    # 7. Generate Visual Validation Artifacts
    logger.info("Generating visual validation artifacts...")
    viz = PossessionVisualizer(
        video_path=video_path,
        gamestate_frames=gamestate_frames,
        trajectory_points=trajectory_points,
        possession_states=possession_states,
        possession_segments=possession_segments,
        operational_actions=operational_actions,
        output_dir=validation_dir,
        config=config,
    )
    viz_paths = viz.generate_all_artifacts()

    # 8. Create Manual Possession Validation Template
    template_path = val_p / "manual_possession_validation_template.json"
    logger.info(f"Writing manual validation template to {template_path}...")
    create_manual_validation_template(possession_states, possession_segments, template_path)

    # 9. Compute Comprehensive Descriptive Metrics
    resolved_fps = 25.0
    try:
        from replay.data.video_timing import resolve_video_timing
        v_meta_p = Path(video_path).resolve().parent.parent / "outputs" / "sample_match" / "ingestion" / "video_metadata.json"
        timing = resolve_video_timing(v_meta_p if v_meta_p.exists() else None, [video_path])
        resolved_fps = timing.fps
    except Exception:
        if len(gamestate_frames) >= 2 and gamestate_frames[-1].get("timestamp_ms", 0) > gamestate_frames[0].get("timestamp_ms", 0):
            dt = (gamestate_frames[-1]["timestamp_ms"] - gamestate_frames[0]["timestamp_ms"]) / max(1, len(gamestate_frames) - 1)
            resolved_fps = round(1000.0 / dt, 2) if dt > 0 else 25.0

    possession_metrics = compute_possession_descriptive_metrics(possession_states, possession_segments, fps=resolved_fps)
    action_alignment_metrics = compute_action_alignment_metrics(possession_states, operational_actions)

    elapsed_time = round(time.time() - start_time, 2)

    # 10. Run Metadata Summary
    possession_run = {
        "stage": "08_ball_possession_and_trajectory",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": elapsed_time,
        "input_provenance": input_hashes,
        "configuration": config.to_dict(),
        "trajectory_metrics": traj_metrics,
        "possession_metrics": possession_metrics,
        "action_alignment_metrics": action_alignment_metrics,
        "sensitivity_analysis": sensitivity_results,
        "canonical_artifacts": {
            "ball_trajectory": str(ball_traj_path).replace("\\", "/"),
            "possession_states": str(pos_states_path).replace("\\", "/"),
            "possession_segments": str(pos_segs_path).replace("\\", "/"),
        },
        "validation_artifacts": {k: v.replace("\\", "/") for k, v in viz_paths.items()},
    }
    with open(out_p / "possession_run.json", "w", encoding="utf-8") as f:
        json.dump(possession_run, f, indent=2)

    # 11. Write Stage 8 Validation Manifest (USER_VALIDATION_PENDING)
    validation_manifest = {
        "stage": "08_ball_possession_and_trajectory",
        "status": "USER_VALIDATION_PENDING",
        "user_approved": False,
        "task_family": "BALL_POSSESSION_AND_TRAJECTORY",
        "input_provenance": input_hashes,
        "configuration": config.to_dict(),
        "descriptive_metrics": {
            "trajectory": traj_metrics,
            "possession": possession_metrics,
            "action_alignment": action_alignment_metrics,
        },
        "sensitivity_analysis": sensitivity_results,
        "canonical_artifacts": {
            "ball_trajectory": str(ball_traj_path).replace("\\", "/"),
            "possession_states": str(pos_states_path).replace("\\", "/"),
            "possession_segments": str(pos_segs_path).replace("\\", "/"),
            "possession_run": str(out_p / "possession_run.json").replace("\\", "/"),
        },
        "validation_artifacts": {
            **{k: v.replace("\\", "/") for k, v in viz_paths.items()},
            "manual_validation_template": str(template_path).replace("\\", "/"),
        },
        "downstream_contract_compliance": {
            "tactical_human_filter": "tactical_analysis_eligible == True (strictly enforced)",
            "tracker_active_forbidden": True,
            "ball_is_predicted_preserved": True,
            "pitch_ground_plane_approximation_preserved": True,
            "no_tactical_feature_extraction": True,
            "no_pressure_models": True,
            "no_passing_lane_analysis": True,
            "no_decision_evaluation": True,
            "no_mistake_detection": True,
            "stage_9_started": False,
        },
        "known_limitations": [
            "Validation clip is 30.0 seconds; long airborne passes project as 2D ground-plane approximations (not 3D height).",
            "Ball speed calculated from 2D planar projection; rapid height changes may appear as elevated ground speed.",
            "Possession control share is an uncalibrated computer-vision estimate, NOT official match possession statistics.",
            "Player-level attribution is assigned only when clear evidence exists; unresolved-player state is preserved otherwise.",
            "Manual validation template is provided with null values; final acceptance requires human review.",
        ],
    }
    with open(val_p / "validation.json", "w", encoding="utf-8") as f:
        json.dump(validation_manifest, f, indent=2)

    logger.info(f"Stage 8 execution completed in {elapsed_time}s.")
    return possession_run


def compute_possession_descriptive_metrics(
    states: List[PossessionState],
    segments: List[PossessionSegment],
    fps: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute complete descriptive metrics across states and segments."""
    total_frames = len(states)
    if fps is None or fps <= 0:
        if len(states) >= 2 and states[-1].timestamp_ms > states[0].timestamp_ms:
            dt = (states[-1].timestamp_ms - states[0].timestamp_ms) / max(1, len(states) - 1)
            fps = round(1000.0 / dt, 2) if dt > 0 else 25.0
        else:
            fps = 25.0

    state_counts: Dict[str, int] = {}
    for st in states:
        k = st.state_type.value
        state_counts[k] = state_counts.get(k, 0) + 1

    team_counts = {
        "TEAM_A": sum(1 for s in states if s.team_label == "TEAM_A"),
        "TEAM_B": sum(1 for s in states if s.team_label == "TEAM_B"),
        "NONE": sum(1 for s in states if s.team_label is None),
    }

    # Time by state
    time_by_state = {k: round(v / fps, 2) for k, v in state_counts.items()}
    time_by_team = {k: round(v / fps, 2) for k, v in team_counts.items()}

    # Estimated team control share (among team-controlled frames)
    total_team_ctrl_frames = team_counts["TEAM_A"] + team_counts["TEAM_B"]
    if total_team_ctrl_frames > 0:
        team_control_share = {
            "TEAM_A_percent": round(100.0 * team_counts["TEAM_A"] / total_team_ctrl_frames, 1),
            "TEAM_B_percent": round(100.0 * team_counts["TEAM_B"] / total_team_ctrl_frames, 1),
            "note": "RE:PLAY estimated possession from current computer-vision pipeline, NOT official match possession statistics.",
        }
    else:
        team_control_share = {"TEAM_A_percent": 0.0, "TEAM_B_percent": 0.0}

    # Player-level vs Unresolved
    player_controlled_frames = sum(1 for s in states if s.state_type == PossessionStateType.PLAYER_CONTROLLED)
    unresolved_frames = sum(1 for s in states if s.state_type == PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER)

    # Control time by player track ID (only for player-level control)
    player_time_by_track: Dict[str, float] = {}
    for s in states:
        if s.state_type == PossessionStateType.PLAYER_CONTROLLED and s.player_track_id is not None:
            t_key = f"T{s.player_track_id:02d}"
            player_time_by_track[t_key] = round(player_time_by_track.get(t_key, 0.0) + (1.0 / fps), 2)

    # Turnovers & Controller Changes
    turnovers = sum(1 for s in states if s.transition_type == TransitionType.TEAM_TURNOVER)
    same_team_changes = sum(1 for s in states if s.transition_type == TransitionType.SAME_TEAM_NEW_PLAYER)

    return {
        "total_frames": total_frames,
        "total_duration_s": round(total_frames / fps, 2),
        "frames_by_state": state_counts,
        "time_by_state_seconds": time_by_state,
        "frames_by_team": team_counts,
        "time_by_team_seconds": time_by_team,
        "estimated_team_control_share": team_control_share,
        "player_controlled_frames": player_controlled_frames,
        "team_only_unresolved_player_frames": unresolved_frames,
        "player_controlled_time_seconds": round(player_controlled_frames / fps, 2),
        "team_only_unresolved_time_seconds": round(unresolved_frames / fps, 2),
        "total_segments_count": len(segments),
        "number_of_turnovers": turnovers,
        "same_team_controller_changes": same_team_changes,
        "player_possession_distribution_seconds": player_time_by_track,
    }


def compute_action_alignment_metrics(
    states: List[PossessionState],
    actions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate kinematic compatibility of inferred possession with Stage 7 ACCEPT actions."""
    accept_actions = [a for a in actions if a.get("operational_status") == "ACCEPT"]
    consistent = 0
    conflicting = 0
    unresolved = 0
    alignment_details = []

    for act in accept_actions:
        f = act["frame_id"]
        st = states[f]
        status = "CONSISTENT"
        notes = "Kinematically aligned"

        if act["action_class"] == "DRIVE":
            if st.state_type not in (PossessionStateType.PLAYER_CONTROLLED, PossessionStateType.TEAM_CONTROLLED_UNRESOLVED_PLAYER):
                status = "UNRESOLVED"
                notes = "Event DRIVE spotted but ball was evaluated as loose/flight at peak"
            elif act.get("team_label") and st.team_label and act["team_label"] != st.team_label:
                status = "CONFLICT"
                notes = f"Spotted team {act.get('team_label')} conflicts with inferred possession {st.team_label}"
        elif act["action_class"] == "PASS":
            if act.get("team_label") and st.team_label and act["team_label"] != st.team_label:
                status = "CONFLICT"
                notes = f"Spotted team {act.get('team_label')} conflicts with inferred possession {st.team_label}"

        if status == "CONSISTENT":
            consistent += 1
        elif status == "CONFLICT":
            conflicting += 1
        else:
            unresolved += 1

        alignment_details.append({
            "event_id": act["event_id"],
            "frame_id": f,
            "timestamp_ms": act["timestamp_ms"],
            "action_class": act["action_class"],
            "action_team": act.get("team_label"),
            "possession_state": st.state_type.value,
            "possession_team": st.team_label,
            "compatibility": status,
            "notes": notes,
        })

    return {
        "total_accept_events": len(accept_actions),
        "consistent_count": consistent,
        "conflicting_count": conflicting,
        "unresolved_count": unresolved,
        "event_alignments": alignment_details,
    }


def run_sensitivity_analysis(
    gamestate_frames: List[Dict[str, Any]],
    trajectory_points: List[BallTrajectoryPoint],
    operational_actions: List[Dict[str, Any]],
    default_config: PossessionConfig,
) -> Dict[str, Any]:
    """Test robustness of possession heuristics across variations of key thresholds."""
    variants = [
        ("candidate_dist_3.0m", PossessionConfig(max_candidate_dist_m=3.0)),
        ("candidate_dist_4.0m", PossessionConfig(max_candidate_dist_m=4.0)),
        ("hysteresis_window_2", PossessionConfig(hysteresis_window_frames=2)),
        ("hysteresis_window_6", PossessionConfig(hysteresis_window_frames=6)),
        ("player_thresh_0.52", PossessionConfig(player_control_threshold=0.52)),
        ("player_thresh_0.64", PossessionConfig(player_control_threshold=0.64)),
    ]

    results = {}
    for name, cfg in variants:
        states = infer_possession_states(gamestate_frames, trajectory_points, operational_actions, cfg)
        segs = extract_possession_segments(states, operational_actions, cfg)
        team_a_f = sum(1 for s in states if s.team_label == "TEAM_A")
        team_b_f = sum(1 for s in states if s.team_label == "TEAM_B")
        turnovers = sum(1 for s in states if s.transition_type == TransitionType.TEAM_TURNOVER)
        player_ctrl = sum(1 for s in states if s.state_type == PossessionStateType.PLAYER_CONTROLLED)

        results[name] = {
            "team_a_frames": team_a_f,
            "team_b_frames": team_b_f,
            "player_controlled_frames": player_ctrl,
            "segments_count": len(segs),
            "turnovers_count": turnovers,
        }

    return results


def create_manual_validation_template(
    states: List[PossessionState],
    segments: List[PossessionSegment],
    output_path: Path,
) -> None:
    """Create manual validation template for human visual review with null ground truth."""
    # Sample every segment plus key transition frames
    sampled_frames = []
    seen_frames = set()

    for seg in segments:
        mid_f = (seg.start_frame + seg.end_frame) // 2
        if mid_f not in seen_frames:
            sampled_frames.append(mid_f)
            seen_frames.add(mid_f)

    sampled_frames.sort()

    template_entries = []
    for f_idx in sampled_frames:
        st = states[f_idx]
        template_entries.append({
            "frame_id": st.frame_id,
            "timestamp_ms": st.timestamp_ms,
            "timestamp_s": round(st.timestamp_ms / 1000.0, 2),
            "automated_state": st.state_type.value,
            "automated_team": st.team_label,
            "automated_player_track_id": st.player_track_id,
            "user_state_correct": None,
            "user_team_correct": None,
            "user_player_correct": None,
            "user_corrected_state": None,
            "user_corrected_team": None,
            "user_corrected_player": None,
            "user_notes": None,
            "user_approved": False,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(template_entries, f, indent=2)
