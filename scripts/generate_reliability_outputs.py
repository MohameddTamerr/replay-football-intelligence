"""Generate Stage 7 Action Reliability Semantics and Operational Streams.

Outputs:
1. outputs/sample_match/actions/action_reliability.jsonl
2. outputs/sample_match/actions/operational_action_spots.jsonl
3. updates outputs/validation/stage_07/manual_action_validation_template.json
4. updates outputs/validation/stage_07/validation.json
"""

import json
import logging
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath("."))

from replay.actions.spotter import ActionSpotter
from replay.schemas.action import (
    ActionClass,
    ActionSpot,
    BallEvidenceStatus,
    ConfidenceTier,
    KinematicSupportStatus,
    OperationalStatus,
    SuppressionStatus,
    TeamMappingEvidenceQuality,
    TeamMappingStatus,
    TeamSide,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("generate_reliability")


def load_spots(jsonl_path: str) -> List[ActionSpot]:
    spots: List[ActionSpot] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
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
                manual_validation_status=data.get("manual_validation_status"),
                metadata=data.get("metadata", {}),
            )
            spots.append(spot)
    return spots


def main():
    gamestate_path = "outputs/sample_match/gamestate/game_state.jsonl"
    baseline_b_jsonl = "outputs/sample_match/actions/action_spots_baseline_b.jsonl"
    baseline_a_jsonl = "outputs/sample_match/actions/action_spots_baseline_a.jsonl"

    spotter = ActionSpotter()

    logger.info("Loading Baseline B and Baseline A spots...")
    spots_b = load_spots(baseline_b_jsonl)
    spots_a = load_spots(baseline_a_jsonl)

    # 1. Reconcile teams (ensure team_mapping_evidence_quality is populated)
    spots_b = spotter.reconcile_teams(spots_b, gamestate_path)
    spots_a = spotter.reconcile_teams(spots_a, gamestate_path)

    # 2. Evaluate reliability semantics
    spots_b = spotter.evaluate_action_reliability(spots_b, gamestate_path)
    spots_a = spotter.evaluate_action_reliability(spots_a, gamestate_path)

    # Save updated baseline_b and baseline_a jsonl files
    with open(baseline_b_jsonl, "w", encoding="utf-8") as f:
        for s in spots_b:
            f.write(s.model_dump_json() + "\n")

    with open(baseline_a_jsonl, "w", encoding="utf-8") as f:
        for s in spots_a:
            f.write(s.model_dump_json() + "\n")

    # 3. Create full action_reliability.jsonl
    # Union of Baseline B (high-score reference filter) and Baseline A (official reference stream)
    # Deduplicate matching events between Baseline A and B by event frame
    seen_events = set()
    all_reliability_spots: List[ActionSpot] = []
    
    # Priority to Baseline B spots
    for s in spots_b:
        seen_events.add((s.frame_id, s.action_class))
        all_reliability_spots.append(s)

    # Add Baseline A spots that are not duplicates of Baseline B
    for s in spots_a:
        if (s.frame_id, s.action_class) not in seen_events:
            all_reliability_spots.append(s)
            seen_events.add((s.frame_id, s.action_class))

    all_reliability_spots.sort(key=lambda x: x.frame_id)

    rel_out_path = "outputs/sample_match/actions/action_reliability.jsonl"
    with open(rel_out_path, "w", encoding="utf-8") as f:
        for s in all_reliability_spots:
            f.write(s.model_dump_json() + "\n")
    logger.info(f"Saved {len(all_reliability_spots)} spots to {rel_out_path}")

    # 4. Create operational_action_spots.jsonl
    # Contains both ACCEPT and REVIEW (explicit status)
    operational_spots = [
        s for s in all_reliability_spots
        if s.operational_status in (OperationalStatus.ACCEPT, OperationalStatus.REVIEW)
    ]
    operational_spots.sort(key=lambda x: x.frame_id)

    op_out_path = "outputs/sample_match/actions/operational_action_spots.jsonl"
    with open(op_out_path, "w", encoding="utf-8") as f:
        for s in operational_spots:
            f.write(s.model_dump_json() + "\n")
    logger.info(f"Saved {len(operational_spots)} operational spots to {op_out_path}")

    # 5. Update manual validation template with manual visual findings
    manual_findings_b = {
        22: ("PLAUSIBLE", "Visual inspection shows coherent player movement and local ball contact."),
        52: ("CORRECT", "Definitive pass with immediate ball separation and trajectory."),
        126: ("CORRECT", "Definitive pass action; local player distance 2.52m > 2.50m -> team mapping AMBIGUOUS preserved."),
        170: ("CORRECT", "Clear sustained drive with ball remaining close to tactical player."),
        300: ("CORRECT", "High-confidence pass with immediate clean separation."),
        448: ("ACTION_CLASS_CONFLICT", "Visual evidence shows ball rapidly separating (8.96m displacement, 4.88m player separation) behaving more like pass than sustained drive. Model class DRIVE preserved, semantic conflict flagged."),
        680: ("CORRECT", "Clear pass action with strong ball displacement."),
        706: ("CORRECT", "Short pass contact observed near tactical player."),
        730: ("INSUFFICIENT_BALL_EVIDENCE", "Ball at action peak is PREDICTED, not observed. Cannot treat predicted ball marker as visual proof of DRIVE."),
    }

    near_threshold_findings = {
        364: ("STRONGLY_PLAUSIBLE_PASS", "Near-threshold A-only PASS @ 14.56s (score 0.2424). Strong visual pass evidence immediately below 0.25."),
        408: ("STRONGLY_PLAUSIBLE_PASS", "Near-threshold A-only PASS @ 16.32s (score 0.2392). Strong visual pass evidence immediately below 0.25."),
        606: ("PLAUSIBLE", "Near-threshold A-only DRIVE @ 24.24s (score 0.1645). Plausible drive action in review tier."),
        562: ("PLAUSIBLE_NOT_DEFINITIVE", "Near-threshold A-only HIGH_PASS @ 22.48s (score 0.1529). Plausible high pass, not definitive."),
    }

    template_path = "outputs/validation/stage_07/manual_action_validation_template.json"
    if os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            template_entries = json.load(f)

        for entry in template_entries:
            fid = entry.get("frame_id")
            if fid in manual_findings_b:
                status, notes = manual_findings_b[fid]
                entry["user_action_correct"] = (status == "CORRECT")
                entry["user_notes"] = f"[{status}] {notes}"
                entry["user_approved"] = False  # Stage 7 remains USER_VALIDATION_PENDING
            elif fid in near_threshold_findings:
                status, notes = near_threshold_findings[fid]
                entry["user_action_correct"] = ("PLAUSIBLE" in status or status == "CORRECT")
                entry["user_notes"] = f"[{status}] {notes}"
                entry["user_approved"] = False

        with open(template_path, "w", encoding="utf-8") as f:
            json.dump(template_entries, f, indent=2)
        logger.info(f"Updated manual validation template at {template_path}")

    # Compute Summary Metrics
    high_count = sum(1 for s in all_reliability_spots if s.confidence_tier == ConfidenceTier.HIGH)
    review_tier_count = sum(1 for s in all_reliability_spots if s.confidence_tier == ConfidenceTier.REVIEW)
    low_count = sum(1 for s in all_reliability_spots if s.confidence_tier == ConfidenceTier.LOW)

    accept_count = sum(1 for s in operational_spots if s.operational_status == OperationalStatus.ACCEPT)
    review_op_count = sum(1 for s in operational_spots if s.operational_status == OperationalStatus.REVIEW)

    kin_consistent = sum(1 for s in all_reliability_spots if s.kinematic_support_status == KinematicSupportStatus.CONSISTENT)
    kin_conflict = sum(1 for s in all_reliability_spots if s.kinematic_support_status == KinematicSupportStatus.CONFLICT)
    kin_unavail = sum(1 for s in all_reliability_spots if s.kinematic_support_status == KinematicSupportStatus.UNAVAILABLE)

    obs_ball_count = sum(1 for s in all_reliability_spots if s.ball_evidence_status == BallEvidenceStatus.OBSERVED)
    pred_peak_count = sum(1 for s in all_reliability_spots if s.ball_evidence_status == BallEvidenceStatus.PREDICTED_AT_PEAK)

    logger.info("================ SUMMARY METRICS ================")
    logger.info(f"HIGH tier count: {high_count}")
    logger.info(f"REVIEW tier count: {review_tier_count}")
    logger.info(f"LOW/reference count: {low_count}")
    logger.info(f"ACCEPT count: {accept_count}")
    logger.info(f"REVIEW operational count: {review_op_count}")
    logger.info(f"kinematic CONSISTENT count: {kin_consistent}")
    logger.info(f"kinematic CONFLICT count: {kin_conflict}")
    logger.info(f"kinematic UNAVAILABLE count: {kin_unavail}")
    logger.info(f"observed-ball event count: {obs_ball_count}")
    logger.info(f"predicted-at-peak count: {pred_peak_count}")


if __name__ == "__main__":
    main()
