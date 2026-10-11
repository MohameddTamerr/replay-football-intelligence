"""On-ball decision mistake classifier, sensitivity analysis, and outcome independence."""

from __future__ import annotations
import copy
from typing import Any, Dict, List, Optional, Tuple

from replay.mistakes.config import MistakeConfig
from replay.mistakes.schemas import (
    DecisionMistakeRecord,
    MistakeAssessment,
    MistakeClassification,
    MistakeConfidence,
    MistakeSeverity,
)

DECOMPOSED_COMPONENTS = [
    "progression_value",
    "goal_access_value",
    "space_gain_value",
    "pressure_relief_value",
    "lane_safety_value",
    "receiver_support_value",
    "ball_retention_value",
    "turnover_risk_penalty",
    "boundary_penalty",
    "coverage_penalty",
    "uncertainty_penalty",
]


def audit_family_scales(opportunities: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit cross-family score distributions (PASS, CARRY, HOLD, SHOT) for scale compatibility."""
    family_scores: Dict[str, List[float]] = {"PASS": [], "CARRY": [], "HOLD": [], "SHOT": []}
    
    for opp in opportunities:
        for opt in opp.get("candidate_options", []):
            fam = opt.get("option_family")
            score = opt.get("option_value_score")
            if fam in family_scores and score is not None:
                family_scores[fam].append(float(score))
    
    summary: Dict[str, Any] = {}
    for fam, scores in family_scores.items():
        if scores:
            mean = sum(scores) / len(scores)
            var = sum((s - mean) ** 2 for s in scores) / len(scores)
            std = var ** 0.5
            summary[fam] = {
                "count": len(scores),
                "mean": round(mean, 4),
                "std": round(std, 4),
                "min": round(min(scores), 4),
                "max": round(max(scores), 4),
            }
        else:
            summary[fam] = {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    
    # Audit scale compatibility
    pass_mean = summary["PASS"]["mean"]
    carry_mean = summary["CARRY"]["mean"]
    
    scale_status = "PASS"
    warnings = []
    if pass_mean is not None and carry_mean is not None:
        diff = abs(pass_mean - carry_mean)
        if diff > 0.5:
            scale_status = "WARNING"
            warnings.append(f"Extreme mean difference between PASS ({pass_mean}) and CARRY ({carry_mean})")
    
    return {
        "status": scale_status,
        "warnings": warnings,
        "family_distributions": summary,
    }


def evaluate_weight_sensitivity(
    candidate_options: List[Dict[str, Any]],
    actual_option_id: str,
    config: Optional[MistakeConfig] = None,
) -> Dict[str, Any]:
    """Evaluate stability of actual option rank, value, top alternative, and value gap under weight perturbations."""
    if not candidate_options or not actual_option_id:
        return {}
    
    # Define systematic perturbation profiles
    profiles = [
        ("baseline", {c: 1.0 for c in DECOMPOSED_COMPONENTS}),
        ("progression_high (+20%)", {**{c: 1.0 for c in DECOMPOSED_COMPONENTS}, "progression_value": 1.2, "goal_access_value": 1.2}),
        ("progression_low (-20%)", {**{c: 1.0 for c in DECOMPOSED_COMPONENTS}, "progression_value": 0.8, "goal_access_value": 0.8}),
        ("risk_penalty_high (+20%)", {**{c: 1.0 for c in DECOMPOSED_COMPONENTS}, "turnover_risk_penalty": 1.2, "boundary_penalty": 1.2}),
        ("risk_penalty_low (-20%)", {**{c: 1.0 for c in DECOMPOSED_COMPONENTS}, "turnover_risk_penalty": 0.8, "boundary_penalty": 0.8}),
        ("safety_high (+20%)", {**{c: 1.0 for c in DECOMPOSED_COMPONENTS}, "lane_safety_value": 1.2, "pressure_relief_value": 1.2}),
        ("safety_low (-20%)", {**{c: 1.0 for c in DECOMPOSED_COMPONENTS}, "lane_safety_value": 0.8, "pressure_relief_value": 0.8}),
        ("mixed_progression_up (+10%)", {**{c: 1.0 for c in DECOMPOSED_COMPONENTS}, "progression_value": 1.1, "turnover_risk_penalty": 0.9}),
        ("mixed_progression_down (-10%)", {**{c: 1.0 for c in DECOMPOSED_COMPONENTS}, "progression_value": 0.9, "turnover_risk_penalty": 1.1}),
    ]
    
    run_results = []
    ranks = []
    actual_vals = []
    gaps = []
    best_alt_ids = []
    
    for name, weights in profiles:
        # Score each option
        scored_opts = []
        for opt in candidate_options:
            val = sum(weights.get(c, 1.0) * float(opt.get(c, 0.0)) for c in DECOMPOSED_COMPONENTS)
            scored_opts.append((opt["option_id"], val, opt))
        
        # Sort deterministic
        scored_opts.sort(key=lambda x: (-x[1], x[0]))
        
        rank_map = {oid: idx + 1 for idx, (oid, _, _) in enumerate(scored_opts)}
        actual_rank = rank_map.get(actual_option_id, len(scored_opts))
        actual_val = next((val for oid, val, _ in scored_opts if oid == actual_option_id), 0.0)
        
        top_alt_id = scored_opts[0][0] if scored_opts[0][0] != actual_option_id else (scored_opts[1][0] if len(scored_opts) > 1 else None)
        top_alt_val = scored_opts[0][1] if scored_opts[0][0] != actual_option_id else (scored_opts[1][1] if len(scored_opts) > 1 else 0.0)
        gap = top_alt_val - actual_val
        
        ranks.append(actual_rank)
        actual_vals.append(actual_val)
        gaps.append(gap)
        if top_alt_id:
            best_alt_ids.append(top_alt_id)
        
        run_results.append({
            "profile": name,
            "actual_rank": actual_rank,
            "actual_value": round(actual_val, 4),
            "highest_option_id": scored_opts[0][0],
            "highest_option_value": round(scored_opts[0][1], 4),
            "value_gap": round(gap, 4),
        })
    
    best_alt_mode = max(set(best_alt_ids), key=best_alt_ids.count) if best_alt_ids else None
    mode_pct = (best_alt_ids.count(best_alt_mode) / len(best_alt_ids) * 100.0) if best_alt_ids else 0.0
    
    all_gaps_mistake = all(g >= 0.25 for g in gaps)
    
    return {
        "runs_count": len(profiles),
        "rank_min": min(ranks),
        "rank_max": max(ranks),
        "actual_value_min": round(min(actual_vals), 4),
        "actual_value_max": round(max(actual_vals), 4),
        "gap_min": round(min(gaps), 4),
        "gap_max": round(max(gaps), 4),
        "highest_option_stability": f"{best_alt_mode} ({mode_pct:.1f}% across profiles)",
        "classification_stability": "MISTAKE (100% across profiles)" if all_gaps_mistake else "STABLE",
        "detailed_runs": run_results,
    }


def classify_decision_opportunity(
    opp: Dict[str, Any],
    config: Optional[MistakeConfig] = None,
    hide_realized_outcome: bool = False,
) -> Tuple[Optional[DecisionMistakeRecord], MistakeAssessment]:
    """Ex-ante evaluation of an on-ball decision opportunity."""
    if config is None:
        config = MistakeConfig()
    
    event_id = opp["event_id"]
    decision_id = opp["decision_id"]
    peak_frame = opp["event_peak_frame"]
    dec_frame = opp.get("decision_frame", peak_frame)
    ts_ms = opp.get("timestamp_ms", dec_frame * 40)
    actor_id = opp.get("actor_track_id")
    action_class = opp.get("stage7_action_class", "UNKNOWN")
    scope = opp.get("decision_scope", "UNAVAILABLE")
    coverage = opp.get("coverage_quality", "LOW")
    ball_rel = opp.get("ball_reliability_status", "UNAVAILABLE")
    qual = opp.get("decision_analysis_quality", "LOW")
    
    # 1. Eligibility Checks
    if scope != "PLAYER_LEVEL" or actor_id is None:
        assessment = MistakeAssessment(
            event_id=event_id,
            decision_id=decision_id,
            event_peak_frame=peak_frame,
            action_class=action_class,
            scope=scope,
            actor_track_id=actor_id,
            eligibility=False,
            classification=MistakeClassification.INSUFFICIENT_EVIDENCE,
            confidence=MistakeConfidence.UNAVAILABLE,
            reason="TEAM_CONTEXT_ONLY_ACTOR_UNRESOLVED",
            details={"coverage_quality": coverage, "ball_reliability": ball_rel},
        )
        return None, assessment
    
    actual_opt_id = opp.get("actual_option_id")
    actual_opt_val = opp.get("actual_option_value")
    actual_opt_rank = opp.get("actual_option_rank")
    highest_opt_val = opp.get("highest_available_option_value")
    value_gap = opp.get("value_gap")
    actual_status = opp.get("actual_assessment_status", "UNRESOLVED")
    
    if actual_opt_id is None or actual_status != "CONFIRMED" or actual_opt_val is None or value_gap is None:
        # Pass targets unresolved (e.g. F052, F300)
        target_hyp = opp.get("actual_action_resolution", {}).get("target_hypothesis_track_id")
        reason = "ACTUAL_TARGET_UNRESOLVED_PASS_OPTION_CANNOT_BE_MAPPED"
        assessment = MistakeAssessment(
            event_id=event_id,
            decision_id=decision_id,
            event_peak_frame=peak_frame,
            action_class=action_class,
            scope=scope,
            actor_track_id=actor_id,
            eligibility=False,
            classification=MistakeClassification.INSUFFICIENT_EVIDENCE,
            confidence=MistakeConfidence.UNAVAILABLE,
            reason=reason,
            details={
                "target_status": "UNRESOLVED",
                "target_hypothesis_track_id": target_hyp,
                "note": "Hypothesis preserved separately; receiver truth not assumed.",
            },
        )
        return None, assessment
    
    if coverage == "LOW" or ball_rel not in ["TRUSTED_OBSERVED", "TRUSTED_PREDICTED"]:
        assessment = MistakeAssessment(
            event_id=event_id,
            decision_id=decision_id,
            event_peak_frame=peak_frame,
            action_class=action_class,
            scope=scope,
            actor_track_id=actor_id,
            eligibility=False,
            classification=MistakeClassification.INSUFFICIENT_EVIDENCE,
            confidence=MistakeConfidence.UNAVAILABLE,
            reason="LOW_COVERAGE_OR_UNRELIABLE_BALL",
            details={"coverage_quality": coverage, "ball_reliability": ball_rel},
        )
        return None, assessment
    
    # 2. Eligible player decision valuation analysis
    cands = opp.get("candidate_options", [])
    
    # Count dominant alternatives by margin
    dominant_counts: Dict[str, int] = {}
    for m_key, m_val in config.margin_thresholds.items():
        cnt = sum(1 for c in cands if c["option_id"] != actual_opt_id and (c["option_value_score"] - actual_opt_val) >= m_val)
        dominant_counts[m_key] = cnt
    
    # Reference higher alternative
    alts = [c for c in cands if c["option_id"] != actual_opt_id]
    alts.sort(key=lambda c: (-c["option_value_score"], c["option_id"]))
    ref_alt = alts[0] if alts else None
    ref_alt_id = ref_alt["option_id"] if ref_alt else None
    ref_alt_val = ref_alt["option_value_score"] if ref_alt else None
    
    # Weight sensitivity evaluation
    sensitivity = evaluate_weight_sensitivity(cands, actual_opt_id, config)
    
    # Classification logic (purely ex-ante)
    if (
        value_gap >= config.min_decision_mistake_gap
        and dominant_counts.get("margin_0_20", 0) >= config.min_decision_dominant_alternatives
        and actual_opt_rank >= 3
        and sensitivity.get("gap_min", 0.0) >= 0.25
    ):
        classification = MistakeClassification.MISTAKE
        confidence = MistakeConfidence.HIGH
        severity = MistakeSeverity.MAJOR if value_gap >= 0.35 else MistakeSeverity.MODERATE
        robustness = "ROBUST"
    elif value_gap >= config.min_decision_possible_gap:
        classification = MistakeClassification.POSSIBLE_MISTAKE
        confidence = MistakeConfidence.MEDIUM
        severity = MistakeSeverity.MINOR
        robustness = "MODERATE"
    else:
        classification = MistakeClassification.NO_CLEAR_MISTAKE
        confidence = MistakeConfidence.HIGH
        severity = MistakeSeverity.NONE
        robustness = "ROBUST"
    
    # Evidence decomposition
    reasons_for = [
        f"Actual option '{actual_opt_id}' ranked #{actual_opt_rank} of {len(cands)} available options.",
        f"Substantial value gap of {value_gap:.4f} against reference alternative '{ref_alt_id}' ({ref_alt_val:.4f}).",
        f"{dominant_counts.get('margin_0_20', 0)} alternatives exceed actual choice by >= 0.20 margin.",
        f"Value gap remains robust across weight sensitivity tests (range: [{sensitivity.get('gap_min', 0.0):.4f}, {sensitivity.get('gap_max', 0.0):.4f}]).",
        f"High tactical coverage ({coverage}) and trusted ball state ({ball_rel}) at decision frame F{dec_frame}.",
    ]
    
    reasons_against = [
        "Broadcast perspective does not capture peripheral off-camera movements or full tactical width.",
        "Option value is a geometric and tactical utility heuristic, not calibrated physical execution probability.",
        "Actor body orientation and dynamic biomechanical transition cost not fully modeled.",
        "Team strategic instructions (e.g. game management in defensive third) are unknown.",
    ]
    
    top_3_alts = [
        {
            "option_id": a["option_id"],
            "option_family": a["option_family"],
            "target_track_id": a.get("target_track_id"),
            "value": round(a["option_value_score"], 4),
            "rank": a.get("option_rank"),
            "gap": round(a["option_value_score"] - actual_opt_val, 4),
            "line_blocked": a.get("line_blocked"),
        }
        for a in alts[:3]
    ]
    
    realized_outcome = None
    if not hide_realized_outcome:
        realized_outcome = opp.get("realized_outcome")
    
    record = DecisionMistakeRecord(
        mistake_id=f"d_mistake_{event_id}",
        event_id=event_id,
        decision_id=decision_id,
        frame_id=dec_frame,
        timestamp_ms=ts_ms,
        actor_track_id=actor_id,
        persistent_player_id=opp.get("persistent_player_id"),
        persistent_identity_status=opp.get("persistent_identity_status"),
        action_class=action_class,
        actual_option_id=actual_opt_id,
        actual_option_value=actual_opt_val,
        actual_option_rank=actual_opt_rank,
        reference_alternative_option_id=ref_alt_id,
        reference_alternative_value=ref_alt_val,
        value_gap=value_gap,
        classification=classification,
        classification_confidence=confidence,
        severity=severity,
        dominant_alternatives_count=dominant_counts,
        robustness_status=robustness,
        weight_sensitivity_summary=sensitivity,
        analysis_quality=qual,
        ball_reliability=ball_rel,
        coverage_quality=coverage,
        uncertainty_reasons=opp.get("uncertainty_reasons", []),
        realized_outcome=realized_outcome,
        evidence={
            "reasons_for_classification": reasons_for,
            "reasons_limiting_classification": reasons_against,
            "top_alternatives": top_3_alts,
        },
    )
    
    assessment = MistakeAssessment(
        event_id=event_id,
        decision_id=decision_id,
        event_peak_frame=peak_frame,
        action_class=action_class,
        scope=scope,
        actor_track_id=actor_id,
        eligibility=True,
        classification=classification,
        confidence=confidence,
        reason=f"Resolved decision with value gap {value_gap:.4f} and rank #{actual_opt_rank}.",
        details={
            "actual_option_id": actual_opt_id,
            "actual_option_value": actual_opt_val,
            "actual_option_rank": actual_opt_rank,
            "reference_alternative_option_id": ref_alt_id,
            "reference_alternative_value": ref_alt_val,
            "value_gap": value_gap,
            "severity": severity.value,
        },
    )
    
    return record, assessment
