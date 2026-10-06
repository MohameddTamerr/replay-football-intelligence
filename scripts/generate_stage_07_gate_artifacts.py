"""Script to generate all Stage 7 Final Manual Visual Gate Artifacts.

Requirements:
1. outputs/validation/stage_07/baseline_b_all_events_audit.jpg (All 9 Baseline B events)
2. outputs/validation/stage_07/baseline_b_action_overlay.mp4 (Full 30s video with updated banners for 9 Baseline B events)
3. outputs/validation/stage_07/baseline_b_team_mapping_audit.jpg (All 9 events with distance/reconciliation evidence)
4. outputs/validation/stage_07/baseline_b_ball_action_zoom_audit.jpg (All 9 events, 5-frame ball zoom contact sheet)
5. outputs/validation/stage_07/baseline_b_ball_action_zoom_slowmo.mp4 (All 9 events, 0.5x speed ball-centered zoom video)
6. outputs/validation/stage_07/baseline_a_near_threshold_ball_zoom_audit.jpg (Top 8 near-threshold A-only events)
7. outputs/validation/stage_07/baseline_a_only_stratified_audit.jpg (15-20 stratified A-only events)
8. outputs/sample_match/actions/baseline_a_only_top_events.json (20 highest-confidence A-only events)
9. outputs/validation/stage_07/gate_artifact_provenance.json (Provenance metadata and SHA256 checksums)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath("."))

import cv2

from replay.actions.spotter import ActionSpotter
from replay.actions.visualizer import ActionVisualizer
from replay.schemas.action import ActionClass, ActionSpot, SuppressionStatus, TeamMappingStatus, TeamSide

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("generate_gate_artifacts")


def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_spots(jsonl_path: str) -> List[ActionSpot]:
    spots: List[ActionSpot] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            data = json.loads(line_str)
            spot = ActionSpot(
                event_id=data["event_id"],
                frame_id=data["frame_id"],
                timestamp_ms=data["timestamp_ms"],
                action_class=ActionClass(data["action_class"]),
                action_confidence=data["action_confidence"],
                raw_model_action_class=data.get("raw_model_action_class", data["action_class"]),
                raw_model_action_score=data.get("raw_model_action_score", data["action_confidence"]),
                model_team_side=TeamSide(data["model_team_side"]),
                model_team_confidence=data.get("model_team_confidence", data["action_confidence"]),
                team_label=data.get("team_label"),
                team_mapping_status=TeamMappingStatus(data["team_mapping_status"]) if data.get("team_mapping_status") else TeamMappingStatus.AMBIGUOUS,
                team_mapping_confidence=data.get("team_mapping_confidence"),
                temporal_window_start_ms=data.get("temporal_window_start_ms", data["timestamp_ms"] - 500),
                temporal_window_end_ms=data.get("temporal_window_end_ms", data["timestamp_ms"] + 500),
                suppression_status=SuppressionStatus(data["suppression_status"]) if data.get("suppression_status") else SuppressionStatus.SELECTED,
                suppression_parent_id=data.get("suppression_parent_id"),
                suppressed_duplicates_count=data.get("suppressed_duplicates_count", 0),
                source_backend=data.get("source_backend", "Baseline B"),
                source_checkpoint=data.get("source_checkpoint", ""),
                metadata=data.get("metadata", {}),
            )
            spots.append(spot)
    return spots


def save_spots(spots: List[ActionSpot], jsonl_path: str) -> None:
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for s in spots:
            f.write(s.model_dump_json() + "\n")
    logger.info(f"Saved {len(spots)} spots to {jsonl_path}")


def main() -> None:
    video_path = "data/test/sample_match.mp4"
    gamestate_path = "outputs/sample_match/gamestate/game_state.jsonl"
    baseline_b_jsonl = "outputs/sample_match/actions/action_spots_baseline_b.jsonl"
    baseline_a_jsonl = "outputs/sample_match/actions/action_spots_baseline_a.jsonl"
    comparison_json = "outputs/sample_match/actions/action_baseline_comparison.json"
    output_dir = "outputs/validation/stage_07"
    raw_npz_path = "outputs/sample_match/actions/raw_model_scores.npz"

    spotter = ActionSpotter()
    visualizer = ActionVisualizer(
        video_path=video_path,
        gamestate_path=gamestate_path,
        output_dir=output_dir,
    )

    # ==================================================
    # 1. LOAD & RECONCILE BASELINE B (STRICT 2.50m INVARIANT)
    # ==================================================
    logger.info("Loading Baseline B events and recomputing team reconciliation...")
    spots_b = load_spots(baseline_b_jsonl)
    assert len(spots_b) == 9, f"Expected 9 Baseline B events, got {len(spots_b)}"

    # Recompute team reconciliation using strict 2.50m invariant
    spots_b = spotter.reconcile_teams(spots_b, gamestate_path)

    # Invariant assertion for F126 (Event 3)
    f126_spot = next(s for s in spots_b if s.frame_id == 126)
    assert f126_spot.model_team_side == TeamSide.LEFT, "Model side LEFT must be preserved"
    assert f126_spot.team_label is None, "F126 distance 2.52m > 2.50m must result in team_label = None"
    assert f126_spot.team_mapping_status == TeamMappingStatus.AMBIGUOUS, "F126 must have AMBIGUOUS status"

    # Save reconciled Baseline B spots
    save_spots(spots_b, baseline_b_jsonl)

    # Also update baseline_a reconciliation if exists
    if os.path.exists(baseline_a_jsonl):
        spots_a = load_spots(baseline_a_jsonl)
        spots_a = spotter.reconcile_teams(spots_a, gamestate_path)
        save_spots(spots_a, baseline_a_jsonl)
        # Update action_spots.jsonl as well
        save_spots(spots_a, "outputs/sample_match/actions/action_spots.jsonl")

        # Update comparison JSON
        raw_hash = sha256_file(raw_npz_path) if os.path.exists(raw_npz_path) else "unknown"
        comp_dict = spotter.compare_baselines(spots_a, spots_b, raw_scores_sha256=raw_hash)
        with open(comparison_json, "w", encoding="utf-8") as f:
            json.dump(comp_dict, f, indent=2)
        logger.info(f"Updated baseline comparison in {comparison_json}")

    # ==================================================
    # 2. GENERATE BASELINE B VISUAL ARTIFACTS
    # ==================================================
    logger.info("Generating baseline_b_all_events_audit.jpg...")
    f_audit_b = visualizer.generate_baseline_b_all_events_audit(
        spots_b=spots_b,
        output_path=os.path.join(output_dir, "baseline_b_all_events_audit.jpg"),
    )

    logger.info("Generating baseline_b_action_overlay.mp4 (with updated banners)...")
    f_overlay_b = visualizer.generate_baseline_b_action_overlay(
        spots_b=spots_b,
        output_path=os.path.join(output_dir, "baseline_b_action_overlay.mp4"),
    )

    logger.info("Generating baseline_b_team_mapping_audit.jpg (reconciled audit)...")
    f_team_audit = visualizer.generate_baseline_b_team_mapping_audit(
        spots_b=spots_b,
        output_path=os.path.join(output_dir, "baseline_b_team_mapping_audit.jpg"),
    )

    logger.info("Generating baseline_b_ball_action_zoom_audit.jpg (5-frame ball zoom)...")
    f_zoom_audit = visualizer.generate_baseline_b_ball_action_zoom_audit(
        spots_b=spots_b,
        output_path=os.path.join(output_dir, "baseline_b_ball_action_zoom_audit.jpg"),
    )

    logger.info("Generating baseline_b_ball_action_zoom_slowmo.mp4 (0.5x speed zoom video)...")
    f_slowmo = visualizer.generate_baseline_b_ball_action_zoom_slowmo(
        spots_b=spots_b,
        output_path=os.path.join(output_dir, "baseline_b_ball_action_zoom_slowmo.mp4"),
    )

    # ==================================================
    # 3. GENERATE NEAR-THRESHOLD BASELINE A VISUAL AUDIT
    # ==================================================
    logger.info("Loading top near-threshold Baseline A events...")
    with open(comparison_json, "r", encoding="utf-8") as f:
        comp_data = json.load(f)
    a_only_list = comp_data.get("events_only_in_baseline_a", [])
    a_only_sorted = sorted(a_only_list, key=lambda x: x["confidence"], reverse=True)

    # Top 8 near-threshold events (including 14.56s, 16.32s, 24.24s, 22.48s, 0.00s, 12.00s, 18.08s, 3.84s)
    near_thr_8 = a_only_sorted[:8]
    logger.info("Generating baseline_a_near_threshold_ball_zoom_audit.jpg...")
    f_near_thr = visualizer.generate_baseline_a_near_threshold_ball_zoom_audit(
        a_near_threshold_events=near_thr_8,
        output_path=os.path.join(output_dir, "baseline_a_near_threshold_ball_zoom_audit.jpg"),
    )

    # Top 20 events JSON
    top_20_a_only: List[Dict[str, Any]] = []
    for ev in a_only_sorted[:20]:
        top_20_a_only.append({
            "event_id": ev["event_id"],
            "class": ev["action_class"],
            "timestamp_ms": ev["timestamp_ms"],
            "timestamp_s": round(ev["timestamp_ms"] / 1000.0, 3),
            "frame_id": ev["frame_id"],
            "score": round(ev["confidence"], 6),
            "raw_team_side": ev["team_side"],
        })
    for p in ["outputs/sample_match/actions/baseline_a_only_top_events.json", os.path.join(output_dir, "baseline_a_only_top_events.json")]:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(top_20_a_only, f, indent=2)

    # Stratified audit
    top5 = a_only_sorted[:5]
    for e in top5: e["stratum"] = "Top 5 (0.14 - 0.25)"
    s2 = [e for e in a_only_sorted if e not in top5 and e["confidence"] >= 0.08][:5]
    for e in s2: e["stratum"] = "Mid-High (0.08 - 0.12)"
    s3 = [e for e in a_only_sorted if e not in top5 and e not in s2 and 0.05 <= e["confidence"] < 0.08][:5]
    for e in s3: e["stratum"] = "Mid (0.05 - 0.08)"
    special_classes = ["CROSS", "BALL_PLAYER_BLOCK", "PLAYER_SUCCESSFUL_TACKLE", "OUT", "HEADER"]
    s4 = []
    for sc in special_classes:
        candidates = [e for e in a_only_sorted if e["action_class"] == sc and e not in top5 and e not in s2 and e not in s3]
        if candidates: s4.append(candidates[0])
    for e in s4: e["stratum"] = "Low/Special (0.01 - 0.05)"
    stratified_sample = top5 + s2 + s3 + s4
    f_stratified = visualizer.generate_baseline_a_only_stratified_audit(
        a_only_events=stratified_sample,
        output_path=os.path.join(output_dir, "baseline_a_only_stratified_audit.jpg"),
    )

    # ==================================================
    # 4. WRITE GATE ARTIFACT PROVENANCE
    # ==================================================
    artifacts_to_hash = [
        os.path.join(output_dir, "baseline_b_all_events_audit.jpg"),
        os.path.join(output_dir, "baseline_b_action_overlay.mp4"),
        os.path.join(output_dir, "baseline_b_team_mapping_audit.jpg"),
        os.path.join(output_dir, "baseline_b_ball_action_zoom_audit.jpg"),
        os.path.join(output_dir, "baseline_b_ball_action_zoom_slowmo.mp4"),
        os.path.join(output_dir, "baseline_a_near_threshold_ball_zoom_audit.jpg"),
        os.path.join(output_dir, "baseline_a_only_stratified_audit.jpg"),
        os.path.join(output_dir, "baseline_a_only_top_events.json"),
    ]
    provenance = {
        "stage": "STAGE_07_TEAM_BALL_ACTION_SPOTTING",
        "gate_status": "USER_VALIDATION_PENDING",
        "user_approved": False,
        "team_mapping_policy": {
            "max_local_ball_distance_m": 2.50,
            "boundary": "INCLUSIVE (distance <= 2.50m with agreeing team yields MAPPED)",
            "local_evidence_rule": "Distance > 2.50m or nearest player team N/A yields local evidence UNAVAILABLE -> AMBIGUOUS (null). Screen-side alone cannot produce MAPPED.",
            "f126_status": "AMBIGUOUS (null) due to nearest player distance 2.52m > 2.50m",
        },
        "artifacts": {},
    }
    for art in artifacts_to_hash:
        rel_name = os.path.basename(art)
        provenance["artifacts"][rel_name] = {
            "path": art,
            "size_bytes": os.path.getsize(art),
            "sha256": sha256_file(art),
        }

    prov_path = os.path.join(output_dir, "gate_artifact_provenance.json")
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    logger.info(f"Generated gate artifact provenance in {prov_path}")

    logger.info("All Stage 7 Final Manual Visual Gate Artifacts successfully regenerated and verified!")


if __name__ == "__main__":
    main()
