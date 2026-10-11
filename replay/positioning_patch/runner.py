"""Execution pipeline for Pre-Stage-11 Positioning Value Comparability Patch."""

from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from replay.positioning_patch.evaluator import evaluate_position_state
from replay.positioning_patch.schemas import (
    FeasibleCandidateValuation,
    OpportunityValueAssessment,
    PositioningContext,
)

logger = logging.getLogger("positioning_value_patch")


def compute_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def determine_positioning_context(opp: Dict[str, Any]) -> str:
    """Classify geometric context type based on tactical phase, ball distance, and opponent distance."""
    phase = opp.get("tactical_phase", "ATTACKING")
    ball_dist = opp.get("ball_relative_position", {}).get("ball_distance_m")
    opp_dist = opp.get("current_position_features", {}).get("nearest_opponent_dist_m")

    b_dist = 999.0 if ball_dist is None else float(ball_dist)
    o_dist = 999.0 if opp_dist is None else float(opp_dist)

    if phase == "ATTACKING":
        if b_dist <= 15.0:
            return PositioningContext.ATTACKING_SUPPORT.value
        return PositioningContext.ATTACKING_SPACE_OCCUPATION.value
    else:  # DEFENDING
        if b_dist <= 8.0 or o_dist <= 3.0:
            return PositioningContext.PRESSURE_ACCESS.value
        elif o_dist <= 6.0:
            return PositioningContext.LANE_OBSTRUCTION.value
        elif b_dist <= 25.0:
            return PositioningContext.DEFENSIVE_COMPACTNESS.value
        else:
            return PositioningContext.DEFENSIVE_COVER.value


def evaluate_movement_feasibility(
    displacement_m: float,
    assumed_horizon_s: float = 1.0,
    max_speed_mps: float = 6.0,
) -> Tuple[float, float, float, bool]:
    """Calculate movement feasibility under documented time horizon."""
    dist_m = round(float(displacement_m), 2)
    horizon_s = round(float(assumed_horizon_s), 2)
    req_speed = round(dist_m / horizon_s, 2)
    is_feasible = req_speed <= max_speed_mps
    return dist_m, horizon_s, req_speed, is_feasible


def run_bounded_sensitivity(
    px: float,
    py: float,
    near_op: float,
    opp_goal_x: float,
    own_goal_x: float,
    ball_pt: Optional[Tuple[float, float]],
    context_type: str,
    feasible_cands: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run bounded weight sensitivity across baseline, +-10%, and +-20% perturbations."""
    perturbations = [
        {},  # baseline
        {"space": 1.10, "prog": 0.90, "access": 1.10, "goalside": 0.90, "depth": 0.90, "central": 0.90, "bound": 1.0},
        {"space": 0.90, "prog": 1.10, "access": 0.90, "goalside": 1.10, "depth": 1.10, "central": 1.10, "bound": 1.0},
        {"space": 1.20, "prog": 0.80, "access": 1.20, "goalside": 0.80, "depth": 0.80, "central": 0.80, "bound": 1.0},
        {"space": 0.80, "prog": 1.20, "access": 0.80, "goalside": 1.20, "depth": 1.20, "central": 1.20, "bound": 1.0},
        {"space": 1.10, "prog": 1.10, "access": 1.10, "goalside": 1.10, "depth": 1.10, "central": 1.10, "bound": 1.10},
        {"space": 0.90, "prog": 0.90, "access": 0.90, "goalside": 0.90, "depth": 0.90, "central": 0.90, "bound": 0.90},
        {"space": 1.20, "prog": 1.20, "access": 1.20, "goalside": 1.20, "depth": 1.20, "central": 1.20, "bound": 1.20},
        {"space": 0.80, "prog": 0.80, "access": 0.80, "goalside": 0.80, "depth": 0.80, "central": 0.80, "bound": 0.80},
    ]

    curr_vals = []
    best_cand_vals = []
    deltas = []
    best_ids = []

    for weights in perturbations:
        c_val, _ = evaluate_position_state(px, py, near_op, opp_goal_x, own_goal_x, ball_pt, context_type, weights)
        curr_vals.append(c_val)

        best_val = c_val
        best_id = "move_stay"
        for fc in feasible_cands:
            cx = fc["target_x"]
            cy = fc["target_y"]
            c_op = fc["cand_op_dist"]
            v, _ = evaluate_position_state(cx, cy, c_op, opp_goal_x, own_goal_x, ball_pt, context_type, weights)
            if v > best_val:
                best_val = v
                best_id = fc["movement_id"]

        best_cand_vals.append(best_val)
        deltas.append(round(best_val - c_val, 4))
        best_ids.append(best_id)

    baseline_best = best_ids[0]
    stability = round(sum(1 for bid in best_ids if bid == baseline_best) / len(best_ids), 2)

    return {
        "current_value_range": [round(min(curr_vals), 4), round(max(curr_vals), 4)],
        "best_alternative_value_range": [round(min(best_cand_vals), 4), round(max(best_cand_vals), 4)],
        "delta_range": [round(min(deltas), 4), round(max(deltas), 4)],
        "reference_alternative_stability": stability,
        "perturbations_tested": len(perturbations),
    }


def run_positioning_value_patch(
    stage10_opportunities_path: str = "outputs/sample_match/decisions/positioning_opportunities.jsonl",
    validated_ball_track_path: str = "outputs/sample_match/ball_reliability/validated_ball_track.jsonl",
    patch_output_dir: str = "outputs/sample_match/positioning_value_patch",
    mistakes_dir: str = "outputs/sample_match/mistakes",
) -> Dict[str, Any]:
    """Execute complete Pre-Stage-11 Positioning Value Comparability Patch."""
    out_dir = Path(patch_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load validated ball track
    ball_track: Dict[int, Tuple[float, float]] = {}
    with open(validated_ball_track_path, "r", encoding="utf-8") as f:
        for line in f:
            b = json.loads(line)
            if b.get("x") is not None and b.get("y") is not None:
                ball_track[b["frame_id"]] = (float(b["x"]), float(b["y"]))

    # 2. Re-evaluate all 3402 opportunities
    assessments: List[OpportunityValueAssessment] = []
    episodes_input: List[Dict[str, Any]] = []

    curr_vals: List[float] = []
    context_stats: Dict[str, Dict[str, List[float]]] = {}

    with open(stage10_opportunities_path, "r", encoding="utf-8") as f:
        for line in f:
            opp = json.loads(line)
            opp_id = opp["opportunity_id"]
            frame_id = opp["frame_id"]
            ts_ms = opp["timestamp_ms"]
            track_id = opp["track_id"]
            team = opp.get("team")
            qual = opp.get("positioning_analysis_quality", "LOW")
            coverage = opp.get("coverage_quality", "LOW")
            ball_rel = opp.get("ball_relative_position", {}).get("status", "TRUSTED")
            role_ctx = opp.get("role_context", "UNKNOWN")
            uncertainty = opp.get("uncertainty_reasons", [])

            px = float(opp["x"])
            py = float(opp["y"])
            near_op = float(opp["current_position_features"]["nearest_opponent_dist_m"])

            attack_dir = opp.get("attack_direction", "RIGHT")
            opp_goal_x = 52.5 if attack_dir == "RIGHT" else -52.5
            own_goal_x = -opp_goal_x

            ball_pt = ball_track.get(frame_id)
            context_type = determine_positioning_context(opp)

            # Evaluate STAY / current position using unified evaluator
            curr_val, curr_comps = evaluate_position_state(
                px, py, near_op, opp_goal_x, own_goal_x, ball_pt, context_type
            )
            curr_vals.append(curr_val)

            # Prepare feasible candidate evaluations
            cands_raw = opp.get("candidate_movement_options", [])
            evaluated_cands: List[FeasibleCandidateValuation] = []
            feasible_for_sens: List[Dict[str, Any]] = []

            best_feasible_cand: Optional[FeasibleCandidateValuation] = None
            max_feasible_val = curr_val

            for c in cands_raw:
                is_stay = bool(c.get("is_stay"))
                m_id = c["movement_id"]
                deg = float(c.get("direction_deg", 0.0))
                tx = float(c.get("target_x", px))
                ty = float(c.get("target_y", py))
                disp = float(c.get("displacement_m", 0.0))

                dist_m, horizon_s, req_speed, is_feasible = evaluate_movement_feasibility(
                    disp, assumed_horizon_s=1.0, max_speed_mps=6.0
                )

                if is_stay:
                    # STAY is evaluated through identical function
                    c_val = curr_val
                    c_comps = curr_comps
                    c_delta = 0.0
                else:
                    space_gain = float(c.get("decomposed_features", {}).get("space_gain_m", 0.0))
                    cand_op_dist = near_op + space_gain
                    c_val, c_comps = evaluate_position_state(
                        tx, ty, cand_op_dist, opp_goal_x, own_goal_x, ball_pt, context_type
                    )
                    c_delta = round(c_val - curr_val, 4)

                    if is_feasible:
                        feasible_for_sens.append({
                            "movement_id": m_id,
                            "target_x": tx,
                            "target_y": ty,
                            "cand_op_dist": cand_op_dist,
                        })

                cand_record = FeasibleCandidateValuation(
                    movement_id=m_id,
                    direction_deg=deg,
                    target_x=tx,
                    target_y=ty,
                    movement_distance_m=dist_m,
                    assumed_horizon_s=horizon_s,
                    required_speed_mps=req_speed,
                    feasible=is_feasible,
                    positioning_option_value=c_val,
                    decomposed_components=c_comps,
                    delta_vs_current=c_delta,
                )
                evaluated_cands.append(cand_record)

                if is_feasible and (c_val > max_feasible_val or best_feasible_cand is None):
                    max_feasible_val = c_val
                    best_feasible_cand = cand_record

            # Fallback if no alternative is strictly better than STAY
            if best_feasible_cand is None or max_feasible_val <= curr_val:
                stay_cand = next(c for c in evaluated_cands if c.movement_id == "move_stay")
                best_feasible_cand = stay_cand
                alt_delta = 0.0
            else:
                alt_delta = round(max_feasible_val - curr_val, 4)

            # Run bounded sensitivity analysis
            sens = run_bounded_sensitivity(
                px, py, near_op, opp_goal_x, own_goal_x, ball_pt, context_type, feasible_for_sens
            )

            # Build full assessment
            assessment = OpportunityValueAssessment(
                opportunity_id=opp_id,
                frame_id=frame_id,
                timestamp_ms=ts_ms,
                track_id=track_id,
                team=team,
                context_type=context_type,
                analysis_quality=qual,
                coverage_quality=coverage,
                ball_reliability=ball_rel,
                role_context=role_ctx,
                current_position={"x": px, "y": py},
                current_position_value=curr_val,
                current_position_components=curr_comps,
                movement_candidates=evaluated_cands,
                reference_alternative_movement=best_feasible_cand,
                alternative_delta=alt_delta,
                sensitivity_summary=sens,
                same_evaluator_verified=True,
                uncertainty_reasons=uncertainty,
            )
            assessments.append(assessment)

            # Record for episodes input
            episodes_input.append({
                "opportunity_id": opp_id,
                "frame_id": frame_id,
                "timestamp_ms": ts_ms,
                "track_id": track_id,
                "team": team,
                "context_type": context_type,
                "current_position": {"x": px, "y": py},
                "current_position_value": curr_val,
                "reference_alternative_movement": best_feasible_cand.movement_id,
                "reference_alternative_position": {
                    "x": best_feasible_cand.target_x,
                    "y": best_feasible_cand.target_y,
                },
                "reference_alternative_value": best_feasible_cand.positioning_option_value,
                "alternative_delta": alt_delta,
                "feasibility": {
                    "movement_distance_m": best_feasible_cand.movement_distance_m,
                    "required_speed_mps": best_feasible_cand.required_speed_mps,
                    "feasible": best_feasible_cand.feasible,
                },
                "sensitivity_delta_range": sens["delta_range"],
                "analysis_quality": qual,
                "coverage_quality": coverage,
                "ball_reliability": ball_rel,
                "role_context": role_ctx,
                "uncertainty_reasons": uncertainty,
            })

            # Record stats per context
            if context_type not in context_stats:
                context_stats[context_type] = {"stay": [], "cand": [], "delta": []}
            context_stats[context_type]["stay"].append(curr_val)
            context_stats[context_type]["cand"].append(best_feasible_cand.positioning_option_value)
            context_stats[context_type]["delta"].append(alt_delta)

    # 3. Write positioning_value_assessments.jsonl
    assessments_path = out_dir / "positioning_value_assessments.jsonl"
    with open(assessments_path, "w", encoding="utf-8") as f:
        for a in assessments:
            f.write(json.dumps(a.to_dict()) + "\n")

    # 4. Write positioning_value_episodes_input.jsonl
    episodes_input_path = out_dir / "positioning_value_episodes_input.jsonl"
    with open(episodes_input_path, "w", encoding="utf-8") as f:
        for ep in episodes_input:
            f.write(json.dumps(ep) + "\n")

    # 5. Invalidate existing Stage 11 positioning files with SUPERSEDED_PENDING_RECOMPUTE
    mistakes_dir_path = Path(mistakes_dir)
    pos_mistakes_path = mistakes_dir_path / "positioning_mistakes.jsonl"
    pos_episodes_path = mistakes_dir_path / "positioning_mistake_episodes.jsonl"
    mistake_run_path = mistakes_dir_path / "mistake_run.json"

    if pos_mistakes_path.exists():
        updated_pos_mistakes = []
        with open(pos_mistakes_path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                rec["status"] = "SUPERSEDED_PENDING_RECOMPUTE"
                rec["invalidation_reason"] = (
                    "STAY value was hard-coded to 0.5000 while alternatives used differential formula. "
                    "Superseded by Pre-Stage-11 Positioning Value Comparability Patch."
                )
                updated_pos_mistakes.append(rec)
        with open(pos_mistakes_path, "w", encoding="utf-8") as f:
            for rec in updated_pos_mistakes:
                f.write(json.dumps(rec) + "\n")

    if pos_episodes_path.exists():
        updated_pos_episodes = []
        with open(pos_episodes_path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                rec["status"] = "SUPERSEDED_PENDING_RECOMPUTE"
                rec["invalidation_reason"] = (
                    "STAY value was hard-coded to 0.5000 while alternatives used differential formula. "
                    "Superseded by Pre-Stage-11 Positioning Value Comparability Patch."
                )
                updated_pos_episodes.append(rec)
        with open(pos_episodes_path, "w", encoding="utf-8") as f:
            for rec in updated_pos_episodes:
                f.write(json.dumps(rec) + "\n")

    if mistake_run_path.exists():
        with open(mistake_run_path, "r", encoding="utf-8") as f:
            mrun = json.load(f)
        mrun["positioning_analysis_status"] = "SUPERSEDED_PENDING_RECOMPUTE"
        mrun["positioning_mistakes_status"] = "SUPERSEDED_PENDING_RECOMPUTE"
        mrun["positioning_episodes_status"] = "SUPERSEDED_PENDING_RECOMPUTE"
        mrun["positioning_invalidation_provenance"] = {
            "root_cause_confirmed": "STAY/current-position value was hard-coded to 0.5000 for all 3402 opportunities while movement alternatives were evaluated with a differential formula.",
            "decision_mistakes_status": "APPROVED_PRESERVED_F022",
            "replacement_patch": "PRE_STAGE_11_POSITIONING_VALUE_COMPARABILITY_PATCH",
        }
        with open(mistake_run_path, "w", encoding="utf-8") as f:
            json.dump(mrun, f, indent=2)

    # 6. Compute distribution statistics
    vals_arr = np.array(curr_vals)
    curr_distribution = {
        "min": round(float(np.min(vals_arr)), 4),
        "P10": round(float(np.percentile(vals_arr, 10)), 4),
        "P25": round(float(np.percentile(vals_arr, 25)), 4),
        "median": round(float(np.median(vals_arr)), 4),
        "P75": round(float(np.percentile(vals_arr, 75)), 4),
        "P90": round(float(np.percentile(vals_arr, 90)), 4),
        "max": round(float(np.max(vals_arr)), 4),
        "count_exactly_0_5000": int(np.sum(np.isclose(vals_arr, 0.5000, atol=1e-5))),
    }

    # Context distributions
    context_distribution: Dict[str, Any] = {}
    for c_name, st in sorted(context_stats.items()):
        d_arr = np.array(st["delta"])
        s_arr = np.array(st["stay"])
        c_arr = np.array(st["cand"])
        context_distribution[c_name] = {
            "opportunity_count": len(st["stay"]),
            "current_value": {
                "min": round(float(np.min(s_arr)), 4),
                "median": round(float(np.median(s_arr)), 4),
                "max": round(float(np.max(s_arr)), 4),
            },
            "best_alternative_value": {
                "min": round(float(np.min(c_arr)), 4),
                "median": round(float(np.median(c_arr)), 4),
                "max": round(float(np.max(c_arr)), 4),
            },
            "delta": {
                "min": round(float(np.min(d_arr)), 4),
                "median": round(float(np.median(d_arr)), 4),
                "max": round(float(np.max(d_arr)), 4),
                "P90": round(float(np.percentile(d_arr, 90)), 4),
                "P95": round(float(np.percentile(d_arr, 95)), 4),
            },
        }

    # 7. Write positioning_value_run.json
    run_meta = {
        "schema_version": "1.0.0",
        "patch_name": "PRE_STAGE_11_POSITIONING_VALUE_COMPARABILITY_PATCH",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED",
        "valuation_only": True,
        "classification_attempted": False,
        "provenance": {
            "root_cause": "STAY/current-position option was hard-coded to 0.5000 for all 3402 opportunities while alternatives used differential formulas.",
            "repair_applied": "Unified absolute position state evaluator for both STAY and alternatives, with identical features, normalization, weights, and zero-displacement invariant.",
            "frozen_stage10_preserved": True,
            "on_ball_f022_preserved": True,
        },
        "same_evaluator_verified": True,
        "stay_hardcoded": False,
        "total_opportunities_revalued": len(assessments),
        "current_position_value_distribution": curr_distribution,
        "context_distribution": context_distribution,
        "movement_feasibility_horizon_s": 1.0,
        "movement_feasibility_max_speed_mps": 6.0,
        "input_hashes": {
            "stage10_opportunities": compute_sha256(stage10_opportunities_path),
            "validated_ball_track": compute_sha256(validated_ball_track_path),
        },
        "output_hashes": {
            "positioning_value_assessments": compute_sha256(str(assessments_path)),
            "positioning_value_episodes_input": compute_sha256(str(episodes_input_path)),
        },
    }

    run_meta_path = out_dir / "positioning_value_run.json"
    with open(run_meta_path, "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    return run_meta
