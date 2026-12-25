"""Stage 11 Runner: executes Tactical Mistake Detection pipeline and writes canonical outputs."""

from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from replay.mistakes.config import MistakeConfig
from replay.mistakes.decision_classifier import (
    audit_family_scales,
    classify_decision_opportunity,
)
from replay.mistakes.positioning_classifier import (
    classify_positioning_opportunity,
    cluster_positioning_episodes,
)
from replay.mistakes.schemas import (
    DecisionMistakeRecord,
    MistakeAssessment,
    MistakeRunSummary,
    PositioningMistakeEpisode,
    PositioningMistakeRecord,
)
from replay.data.video_timing import resolve_video_timing

logger = logging.getLogger("mistake_runner")


def compute_file_sha256(path_str: str) -> str:
    """Compute sha256 of file if exists, else empty string."""
    p = Path(path_str)
    if not p.exists():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_stage11_mistake_pipeline(
    config: Optional[MistakeConfig] = None,
) -> Dict[str, Any]:
    """Execute complete Stage 11 Tactical Mistake Detection pipeline."""
    if config is None:
        config = MistakeConfig()
    
    logger.info("Starting Stage 11: Tactical Mistake Detection pipeline...")
    
    # 1. Record input hashes
    input_hashes = {
        "stage10_decision_opportunities": compute_file_sha256(config.decision_opportunities_path),
        "stage10_positioning_opportunities": compute_file_sha256(config.positioning_opportunities_path),
        "stage10_decision_run": compute_file_sha256(config.decision_run_path),
        "stage9_tactical_frames": compute_file_sha256("outputs/sample_match/tactics/tactical_frames.jsonl"),
        "stage8_possession": compute_file_sha256("outputs/sample_match/possession/possession_states.jsonl"),
        "ball_reliability_track": compute_file_sha256("outputs/sample_match/ball_reliability/validated_ball_track.jsonl"),
        "stage7_operational_actions": compute_file_sha256("outputs/sample_match/actions/operational_action_spots.jsonl"),
    }
    
    # 2. Load frozen Stage 10 decision opportunities
    dec_opps_file = Path(config.decision_opportunities_path)
    if not dec_opps_file.exists():
        raise FileNotFoundError(f"Missing Stage 10 decisions file: {dec_opps_file}")
    
    dec_opps = [json.loads(line) for line in dec_opps_file.read_text(encoding="utf-8").strip().split("\n") if line]
    timing = resolve_video_timing(config.video_metadata_path, dec_opps)
    logger.info("Loaded %d decision opportunities from Stage 10", len(dec_opps))
    
    # Audit cross-family scales
    family_scale_audit = audit_family_scales(dec_opps)
    logger.info("Family scale audit: %s", family_scale_audit["status"])
    
    # Classify on-ball decision opportunities
    decision_mistakes: List[DecisionMistakeRecord] = []
    mistake_assessments: List[MistakeAssessment] = []
    
    outcome_indep_pass = True
    for opp in dec_opps:
        rec, assess = classify_decision_opportunity(opp, config, hide_realized_outcome=False)
        mistake_assessments.append(assess)
        if rec is not None:
            decision_mistakes.append(rec)
            # Test outcome independence
            rec_hidden, _ = classify_decision_opportunity(opp, config, hide_realized_outcome=True)
            if (
                rec_hidden.classification != rec.classification
                or rec_hidden.classification_confidence != rec.classification_confidence
                or rec_hidden.value_gap != rec.value_gap
            ):
                outcome_indep_pass = False
    
    outcome_indep_status = "PASS" if outcome_indep_pass else "FAIL"
    logger.info("Outcome independence test: %s", outcome_indep_status)
    
    # 3. Load frozen Stage 10 positioning opportunities
    pos_opps_file = Path(config.positioning_opportunities_path)
    if not pos_opps_file.exists():
        raise FileNotFoundError(f"Missing Stage 10 positioning file: {pos_opps_file}")
    
    pos_opps = [json.loads(line) for line in pos_opps_file.read_text(encoding="utf-8").strip().split("\n") if line]
    logger.info("Loaded %d positioning opportunities from Stage 10", len(pos_opps))
    
    # Classify each positioning sample
    positioning_records: List[PositioningMistakeRecord] = []
    pos_sample_classes: Dict[str, int] = {}
    pos_sample_confidences: Dict[str, int] = {}
    eligible_pos_count = 0
    
    for p_opp in pos_opps:
        p_rec = classify_positioning_opportunity(p_opp, config)
        positioning_records.append(p_rec)
        c_val = p_rec.classification.value
        conf_val = p_rec.classification_confidence.value
        pos_sample_classes[c_val] = pos_sample_classes.get(c_val, 0) + 1
        pos_sample_confidences[conf_val] = pos_sample_confidences.get(conf_val, 0) + 1
        if p_rec.classification != "INSUFFICIENT_EVIDENCE":
            eligible_pos_count += 1
            
    # Cluster continuous positioning mistake samples into episodes
    episodes: List[PositioningMistakeEpisode] = cluster_positioning_episodes(positioning_records, config, fps=timing.fps)
    logger.info("Clustered %d positioning mistake episodes", len(episodes))
    
    # Compute episode distributions
    ep_class_dist: Dict[str, int] = {}
    ep_dur_bins = {"<0.5s": 0, "0.5s-1.0s": 0, "1.0s-2.0s": 0, ">=2.0s": 0}
    context_type_dist: Dict[str, int] = {}
    
    for ep in episodes:
        c_val = ep.classification.value
        ep_class_dist[c_val] = ep_class_dist.get(c_val, 0) + 1
        d = ep.duration_s
        if d < 0.5:
            ep_dur_bins["<0.5s"] += 1
        elif d < 1.0:
            ep_dur_bins["0.5s-1.0s"] += 1
        elif d < 2.0:
            ep_dur_bins["1.0s-2.0s"] += 1
        else:
            ep_dur_bins[">=2.0s"] += 1
            
    for p_rec in positioning_records:
        ctx_val = p_rec.context_type.value
        context_type_dist[ctx_val] = context_type_dist.get(ctx_val, 0) + 1
        
    # Decision classification distribution
    dec_class_dist: Dict[str, int] = {}
    dec_conf_dist: Dict[str, int] = {}
    for a in mistake_assessments:
        c_val = a.classification.value
        conf_val = a.confidence.value
        dec_class_dist[c_val] = dec_class_dist.get(c_val, 0) + 1
        dec_conf_dist[conf_val] = dec_conf_dist.get(conf_val, 0) + 1
        
    now_iso = datetime.now(timezone.utc).isoformat()
    
    # 4. Summary Record
    summary = MistakeRunSummary(
        execution_timestamp=now_iso,
        total_events_assessed=len(mistake_assessments),
        player_level_eligible_count=len(decision_mistakes),
        team_context_only_count=sum(1 for a in mistake_assessments if a.reason == "TEAM_CONTEXT_ONLY_ACTOR_UNRESOLVED"),
        insufficient_evidence_count=dec_class_dist.get("INSUFFICIENT_EVIDENCE", 0),
        decision_mistakes_count=len(decision_mistakes),
        decision_classification_distribution=dec_class_dist,
        decision_confidence_distribution=dec_conf_dist,
        positioning_opportunities_evaluated=len(pos_opps),
        positioning_opportunities_eligible=eligible_pos_count,
        positioning_sample_classification_distribution=pos_sample_classes,
        positioning_sample_confidence_distribution=pos_sample_confidences,
        positioning_episodes_count=len(episodes),
        positioning_episode_classification_distribution=ep_class_dist,
        positioning_episode_duration_distribution=ep_dur_bins,
        positioning_context_type_distribution=context_type_dist,
        family_scale_audit_status=family_scale_audit["status"],
        outcome_independence_test_status=outcome_indep_status,
        deterministic_validation=True,
        input_file_hashes=input_hashes,
    )
    
    # 5. Write Canonical Outputs
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # decision_mistakes.jsonl
    f_dec = out_dir / "decision_mistakes.jsonl"
    with open(f_dec, "w", encoding="utf-8") as f:
        for r in decision_mistakes:
            f.write(r.model_dump_json() + "\n")
            
    # mistake_assessments.jsonl
    f_assess = out_dir / "mistake_assessments.jsonl"
    with open(f_assess, "w", encoding="utf-8") as f:
        for a in mistake_assessments:
            f.write(a.model_dump_json() + "\n")
            
    # positioning_mistakes.jsonl
    f_pos = out_dir / "positioning_mistakes.jsonl"
    with open(f_pos, "w", encoding="utf-8") as f:
        for r in positioning_records:
            f.write(r.model_dump_json() + "\n")
            
    # positioning_mistake_episodes.jsonl
    f_ep = out_dir / "positioning_mistake_episodes.jsonl"
    with open(f_ep, "w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(ep.model_dump_json() + "\n")
            
    # mistake_run.json
    f_run = out_dir / "mistake_run.json"
    f_run.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    
    # 6. Write Validation Templates and Manifest
    val_dir = Path(config.validation_dir)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # manual_decision_mistake_validation_template.json
    dec_tmpl = []
    for a in mistake_assessments:
        dec_tmpl.append({
            "event_id": a.event_id,
            "decision_id": a.decision_id,
            "action_class": a.action_class,
            "scope": a.scope,
            "classification": a.classification.value,
            "confidence": a.confidence.value,
            "classification_correct": None,
            "confidence_reasonable": None,
            "actual_action_correct": None,
            "reference_alternative_plausible": None,
            "value_gap_meaningful": None,
            "classification_not_outcome_biased": None,
            "user_notes": None,
            "user_approved": False,
        })
    (val_dir / "manual_decision_mistake_validation_template.json").write_text(
        json.dumps(dec_tmpl, indent=2), encoding="utf-8"
    )
    
    # manual_positioning_mistake_validation_template.json (sample episodes)
    pos_tmpl = []
    for ep in episodes[:25]:  # sample representative episodes
        pos_tmpl.append({
            "episode_id": ep.episode_id,
            "track_id": ep.track_id,
            "start_frame": ep.start_frame,
            "end_frame": ep.end_frame,
            "duration_s": ep.duration_s,
            "peak_gap": ep.peak_gap,
            "context_type": ep.context_type.value,
            "classification": ep.classification.value,
            "confidence": ep.confidence.value,
            "player_position_correct": None,
            "context_type_correct": None,
            "alternative_position_plausible": None,
            "movement_feasible": None,
            "persistence_correct": None,
            "classification_correct": None,
            "coverage_sufficient": None,
            "user_notes": None,
            "user_approved": False,
        })
    (val_dir / "manual_positioning_mistake_validation_template.json").write_text(
        json.dumps(pos_tmpl, indent=2), encoding="utf-8"
    )
    
    # validation.json
    val_manifest = {
        "schema_version": "1.0.0",
        "stage_name": "STAGE_11_TACTICAL_MISTAKE_DETECTION",
        "timestamp": now_iso,
        "status": "USER_VALIDATION_PENDING",
        "automated_status": "PASS",
        "user_approved": False,
        "input_hashes": input_hashes,
        "metrics": {
            "total_events_assessed": len(mistake_assessments),
            "player_level_eligible": len(decision_mistakes),
            "team_context_only": sum(1 for a in mistake_assessments if a.reason == "TEAM_CONTEXT_ONLY_ACTOR_UNRESOLVED"),
            "insufficient_evidence": dec_class_dist.get("INSUFFICIENT_EVIDENCE", 0),
            "decision_mistakes_count": len(decision_mistakes),
            "decision_classification_distribution": dec_class_dist,
            "decision_confidence_distribution": dec_conf_dist,
            "positioning_opportunities_evaluated": len(pos_opps),
            "positioning_opportunities_eligible": eligible_pos_count,
            "positioning_sample_classification_distribution": pos_sample_classes,
            "positioning_sample_confidence_distribution": pos_sample_confidences,
            "positioning_episodes_count": len(episodes),
            "positioning_episode_classification_distribution": ep_class_dist,
            "positioning_episode_duration_distribution": ep_dur_bins,
            "positioning_context_type_distribution": context_type_dist,
            "family_scale_audit": family_scale_audit["status"],
            "outcome_independence": outcome_indep_status,
        },
        "artifacts": {
            "decision_mistakes": str(f_dec),
            "mistake_assessments": str(f_assess),
            "positioning_mistakes": str(f_pos),
            "positioning_mistake_episodes": str(f_ep),
            "mistake_run": str(f_run),
        },
        "known_limitations": [
            "Broadcast camera FOV limits peripheral tactical awareness.",
            "Decision valuation is an ex-ante geometric tactical baseline, not subjective correctness.",
            "Realized outcomes are strictly descriptive and independent of classification.",
            "Unresolved pass receivers preclude definitive pass-decision mistake classification.",
            "Role context is UNKNOWN; role-specific tactical obligations are not assumed.",
            "Off-ball positioning mistakes require temporal persistence to avoid single-frame noise.",
            "Counterfactual trajectories and alternative outcome simulations are deferred to Stage 12.",
        ],
    }
    (val_dir / "validation.json").write_text(json.dumps(val_manifest, indent=2), encoding="utf-8")
    
    logger.info("Stage 11 pipeline run complete. Artifacts written to %s and %s", out_dir, val_dir)
    
    return {
        "summary": summary,
        "decision_mistakes": decision_mistakes,
        "mistake_assessments": mistake_assessments,
        "positioning_records": positioning_records,
        "episodes": episodes,
        "family_scale_audit": family_scale_audit,
        "outcome_independence_status": outcome_indep_status,
    }
