"""Stage 9 execution pipeline runner."""

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional

from replay.tactics.config import TacticsConfig
from replay.tactics.extractor import TacticalFeatureExtractor
from replay.tactics.identity import build_player_identity_map
from replay.tactics.visualizer import TacticalVisualizer
from replay.tactics.audit import (
    run_sensitivity_audit,
    create_manual_actor_validation_template,
    create_manual_tactical_validation_template,
)

logger = logging.getLogger(__name__)


def compute_file_sha256(filepath: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    if not filepath.exists():
        return "FILE_NOT_FOUND"
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_stage_9(
    video_path: Path,
    gamestate_path: Path,
    actions_path: Path,
    possession_path: Path,
    output_dir: Path,
    validation_dir: Path,
    config: Optional[TacticsConfig] = None,
    generate_videos: bool = True,
) -> Dict[str, Any]:
    """Execute Stage 9 Tactical Feature Extraction pipeline."""
    start_time = time.time()
    if config is None:
        config = TacticsConfig()

    output_dir.mkdir(parents=True, exist_ok=True)
    validation_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit and hash input files
    input_hashes = {
        "game_state_jsonl": compute_file_sha256(gamestate_path / "game_state.jsonl"),
        "operational_action_spots_jsonl": compute_file_sha256(actions_path / "operational_action_spots.jsonl"),
        "action_reliability_jsonl": compute_file_sha256(actions_path / "action_reliability.jsonl"),
        "ball_trajectory_jsonl": compute_file_sha256(possession_path / "ball_trajectory.jsonl"),
        "possession_states_jsonl": compute_file_sha256(possession_path / "possession_states.jsonl"),
        "possession_segments_json": compute_file_sha256(possession_path / "possession_segments.json"),
        "possession_run_json": compute_file_sha256(possession_path / "possession_run.json"),
    }
    logger.info("Stage 9 frozen input verification completed.")

    # 2. Extract tactical features
    extractor = TacticalFeatureExtractor(config=config)
    tactical_frames, snapshots, attributions = extractor.extract(
        gamestate_path=gamestate_path,
        actions_path=actions_path,
        possession_path=possession_path,
    )

    # 3. Build persistent player identity map
    identity_map = build_player_identity_map(
        gamestate_path=gamestate_path,
        config=config,
    )

    # 4. Write Canonical Outputs
    # A) tactical_frames.jsonl
    tactical_frames_path = output_dir / "tactical_frames.jsonl"
    with open(tactical_frames_path, "w", encoding="utf-8") as f:
        for tf in tactical_frames:
            f.write(tf.model_dump_json() + "\n")

    # B) event_tactical_snapshots.jsonl
    snapshots_path = output_dir / "event_tactical_snapshots.jsonl"
    with open(snapshots_path, "w", encoding="utf-8") as f:
        for snap in snapshots:
            f.write(snap.model_dump_json() + "\n")

    # C) action_actor_attributions.jsonl
    attributions_path = output_dir / "action_actor_attributions.jsonl"
    with open(attributions_path, "w", encoding="utf-8") as f:
        for attr in attributions:
            f.write(attr.model_dump_json() + "\n")

    # D) player_identity_map.json
    identity_map_path = output_dir / "player_identity_map.json"
    with open(identity_map_path, "w", encoding="utf-8") as f:
        f.write(identity_map.model_dump_json(indent=2))

    # Compile descriptive metrics
    total_frames = len(tactical_frames)
    frames_with_features = sum(1 for f in tactical_frames if f.per_player_features)

    pressure_qualities: Dict[str, int] = {}
    for f in tactical_frames:
        if f.controller_pressure:
            q = f.controller_pressure.pressure_quality.value if hasattr(f.controller_pressure.pressure_quality, "value") else str(f.controller_pressure.pressure_quality)
            pressure_qualities[q] = pressure_qualities.get(q, 0) + 1

    coverage_qualities: Dict[str, int] = {}
    for f in tactical_frames:
        q = f.global_features.coverage_quality.value if hasattr(f.global_features.coverage_quality, "value") else str(f.global_features.coverage_quality)
        coverage_qualities[q] = coverage_qualities.get(q, 0) + 1

    attack_directions: Dict[str, int] = {}
    for f in tactical_frames:
        da = f.attack_directions.team_a_direction.value if hasattr(f.attack_directions.team_a_direction, "value") else str(f.attack_directions.team_a_direction)
        db = f.attack_directions.team_b_direction.value if hasattr(f.attack_directions.team_b_direction, "value") else str(f.attack_directions.team_b_direction)
        attack_directions[f"TEAM_A_{da}"] = attack_directions.get(f"TEAM_A_{da}", 0) + 1
        attack_directions[f"TEAM_B_{db}"] = attack_directions.get(f"TEAM_B_{db}", 0) + 1

    lane_candidate_counts: List[int] = []
    blocked_lanes_count = 0
    unblocked_lanes_count = 0
    for f in tactical_frames:
        if f.candidate_passing_lanes:
            lane_candidate_counts.append(len(f.candidate_passing_lanes))
            for lane in f.candidate_passing_lanes:
                if lane.line_blocked:
                    blocked_lanes_count += 1
                else:
                    unblocked_lanes_count += 1

    possession_states_counts: Dict[str, int] = {}
    for f in tactical_frames:
        possession_states_counts[f.possession_state] = possession_states_counts.get(f.possession_state, 0) + 1

    attribution_counts: Dict[str, int] = {}
    for attr in attributions:
        s = attr.attribution_status.value if hasattr(attr.attribution_status, "value") else str(attr.attribution_status)
        attribution_counts[s] = attribution_counts.get(s, 0) + 1

    identity_counts: Dict[str, int] = {}
    for p in identity_map.persistent_players:
        s = p.status.value if hasattr(p.status, "value") else str(p.status)
        identity_counts[s] = identity_counts.get(s, 0) + 1

    # E) tactical_run.json
    run_metadata = {
        "stage": "STAGE_9_TACTICAL_FEATURE_EXTRACTION",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "total_frames": total_frames,
        "frames_with_tactical_features": frames_with_features,
        "total_event_snapshots": len(snapshots),
        "total_action_attributions": len(attributions),
        "total_persistent_players": len(identity_map.persistent_players),
        "input_hashes": input_hashes,
        "config": config.model_dump(),
        "runtime_seconds": round(time.time() - start_time, 2),
    }
    with open(output_dir / "tactical_run.json", "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)

    # 5. Sensitivity Audit
    sensitivity_results = run_sensitivity_audit(tactical_frames, config=config)

    # 6. Generate Manual Validation Templates
    actor_template_path = validation_dir / "manual_actor_validation_template.json"
    create_manual_actor_validation_template(attributions, actor_template_path)

    tactical_template_path = validation_dir / "manual_tactical_validation_template.json"
    create_manual_tactical_validation_template(tactical_frames, tactical_template_path)

    # 7. Generate Visual Validation Artifacts
    visualizer = TacticalVisualizer(
        output_dir=validation_dir,
        tactical_frames=tactical_frames,
        video_path=str(video_path),
    )
    visualizer.generate_pressure_audit()
    visualizer.generate_passing_lane_audit()
    visualizer.generate_team_shape_audit()
    visualizer.generate_space_control_audit()
    visualizer.generate_actor_attribution_audit(attributions)
    visualizer.generate_player_identity_audit(identity_map)
    visualizer.generate_event_snapshot_audit(snapshots)
    if generate_videos:
        visualizer.generate_tactical_overlay()
        visualizer.generate_topdown_tactical()

    # 8. Create Validation Manifest
    validation_manifest = {
        "stage": "STAGE_9_TACTICAL_FEATURE_EXTRACTION",
        "status": "USER_VALIDATION_PENDING",
        "user_approved": False,
        "input_hashes": input_hashes,
        "configuration": config.model_dump(),
        "feature_metrics": {
            "total_frames": total_frames,
            "frames_with_tactical_features": frames_with_features,
            "pressure_quality_distribution": pressure_qualities,
            "coverage_quality_distribution": coverage_qualities,
            "attack_direction_distribution": attack_directions,
            "possession_states_distribution": possession_states_counts,
            "passing_lanes": {
                "mean_candidate_options_when_controlling": round(float(sum(lane_candidate_counts) / max(len(lane_candidate_counts), 1)), 2),
                "total_candidate_lanes_evaluated": sum(lane_candidate_counts),
                "blocked_lanes": blocked_lanes_count,
                "unblocked_lanes": unblocked_lanes_count,
            },
        },
        "actor_attribution_metrics": {
            "total_operational_actions": len(attributions),
            "distribution": attribution_counts,
        },
        "identity_metrics": {
            "total_persistent_players": len(identity_map.persistent_players),
            "multi_track_merges": sum(1 for p in identity_map.persistent_players if len(p.track_ids) > 1),
            "distribution": identity_counts,
        },
        "sensitivity_audit": sensitivity_results,
        "artifacts": {
            "canonical": {
                "tactical_frames": str(tactical_frames_path),
                "event_tactical_snapshots": str(snapshots_path),
                "action_actor_attributions": str(attributions_path),
                "player_identity_map": str(identity_map_path),
                "tactical_run": str(output_dir / "tactical_run.json"),
            },
            "validation": {
                "pressure_audit": str(validation_dir / "pressure_audit.jpg"),
                "passing_lane_audit": str(validation_dir / "passing_lane_audit.jpg"),
                "team_shape_audit": str(validation_dir / "team_shape_audit.jpg"),
                "space_control_audit": str(validation_dir / "space_control_audit.jpg"),
                "action_actor_attribution_audit": str(validation_dir / "action_actor_attribution_audit.jpg"),
                "player_identity_audit": str(validation_dir / "player_identity_audit.jpg"),
                "event_tactical_snapshot_audit": str(validation_dir / "event_tactical_snapshot_audit.jpg"),
                "tactical_overlay_video": str(validation_dir / "tactical_overlay.mp4") if generate_videos else None,
                "topdown_tactical_video": str(validation_dir / "topdown_tactical.mp4") if generate_videos else None,
                "manual_actor_template": str(actor_template_path),
                "manual_tactical_template": str(tactical_template_path),
            },
        },
        "known_limitations": [
            "Broadcast video perspective: only players within the camera field of view are observed.",
            "Full 22-player tactical formation is not directly observable; shape features apply to visible subsets.",
            "Pressure model is an interpretable geometric proxy, not a calibrated decision probability.",
            "Passing lane analysis models 2D ground interception corridor clearance without 3D ball height dynamics.",
            "Player persistent identity bridge enforces strict safety to prevent false merges; duplicate persistent IDs preferred over false merge.",
        ],
        "runtime_seconds": round(time.time() - start_time, 2),
    }

    validation_json_path = validation_dir / "validation.json"
    with open(validation_json_path, "w", encoding="utf-8") as f:
        json.dump(validation_manifest, f, indent=2)

    logger.info("Stage 9 completed successfully.")
    return validation_manifest
