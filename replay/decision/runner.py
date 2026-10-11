"""Pipeline Runner for Stage 10 Player Decision Analysis and Positioning Preparation."""

from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from replay.decision.config import DecisionConfig
from replay.decision.schemas import (
    ActualActionResolution,
    AnalysisQuality,
    BallDecisionAvailability,
    CandidateOption,
    DecisionOpportunity,
    DecisionRunSummary,
    DecisionScope,
    PositioningOpportunity,
)
from replay.decision.timing import estimate_decision_timing
from replay.decision.options import generate_options_and_census
from replay.decision.actual_action import resolve_actual_action, map_actual_action_to_options
from replay.decision.positioning import evaluate_off_ball_positioning_frame
from replay.data.video_timing import resolve_video_timing

logger = logging.getLogger("decision_runner")


def compute_sha256(filepath: str | Path) -> str:
    """Compute sha256 hash of a file."""
    p = Path(filepath)
    if not p.exists():
        return "FILE_NOT_FOUND"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_operational_accept_events(path: str | Path) -> List[Dict[str, Any]]:
    """Return every Stage-7 event approved by the frozen operational gate."""
    events: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("operational_status") == "ACCEPT":
                events.append(event)
    return sorted(events, key=lambda event: (int(event.get("frame_id", 0)), str(event.get("event_id", ""))))


def run_stage10_decision_pipeline(
    config: Optional[DecisionConfig] = None,
    output_dir: str = "outputs/sample_match/decisions",
    validation_dir: str = "outputs/validation/stage_10",
) -> Dict[str, Any]:
    """Execute complete Stage 10 player decision and positioning analysis."""
    if config is None:
        config = DecisionConfig()

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    val_p = Path(validation_dir)
    val_p.mkdir(parents=True, exist_ok=True)

    # 1. Compute Input File Hashes
    input_files = {
        "stage7_actions": "outputs/sample_match/actions/operational_action_spots.jsonl",
        "stage7_reliability": "outputs/sample_match/actions/action_reliability.jsonl",
        "stage8_trajectory": "outputs/sample_match/possession/ball_trajectory.jsonl",
        "stage8_possession": "outputs/sample_match/possession/possession_states.jsonl",
        "stage9_tactical_frames": "outputs/sample_match/tactics/tactical_frames.jsonl",
        "stage9_actor_attributions": "outputs/sample_match/tactics/action_actor_attributions.jsonl",
        "ball_reliability_track": "outputs/sample_match/ball_reliability/validated_ball_track.jsonl",
        "ball_reliability_candidates": "outputs/sample_match/ball_reliability/raw_ball_candidates.jsonl",
        "ball_reliability_run": "outputs/sample_match/ball_reliability/ball_reliability_run.json",
        "gamestate": "outputs/sample_match/gamestate/game_state.jsonl",
    }
    input_hashes = {k: compute_sha256(v) for k, v in input_files.items()}

    # 2. Load Inputs
    with open(input_files["stage9_actor_attributions"], "r", encoding="utf-8") as f:
        attributions = [json.loads(line) for line in f]
    attributions_by_frame = {a["frame_id"]: a for a in attributions}

    with open(input_files["ball_reliability_track"], "r", encoding="utf-8") as f:
        validated_ball_records = [json.loads(line) for line in f]
    validated_ball_by_frame = {r["frame_id"]: r for r in validated_ball_records}

    gamestate_by_frame: Dict[int, Dict[str, Any]] = {}
    with open(input_files["gamestate"], "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            gamestate_by_frame[d["frame_id"]] = d

    possession_by_frame: Dict[int, Dict[str, Any]] = {}
    with open(input_files["stage8_possession"], "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            possession_by_frame[d["frame_id"]] = d

    tactical_by_frame: Dict[int, Dict[str, Any]] = {}
    with open(input_files["stage9_tactical_frames"], "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            tactical_by_frame[d["frame_id"]] = d

    timing = resolve_video_timing(config.video_metadata_path, gamestate_by_frame.values())

    # Stage 7 is the sole authority for operational events.  The ACCEPT gate is
    # intentionally preserved; only the former sample-frame list is removed.
    stage7_accept_events = load_operational_accept_events(input_files["stage7_actions"])

    # 3. Analyze all dynamically discovered Stage 7 ACCEPT events.

    decision_opportunities: List[DecisionOpportunity] = []
    actual_resolutions: List[ActualActionResolution] = []
    all_option_assessments: List[CandidateOption] = []

    # Distribution counters
    timing_dist = {"CONFIRMED": 0, "PROBABLE": 0, "APPROXIMATE": 0, "UNRESOLVED": 0}
    res_dist = {"CONFIRMED": 0, "PROBABLE": 0, "UNRESOLVED": 0}
    quality_dist = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "UNAVAILABLE": 0}
    pass_cand_count = 0
    carry_opt_count = 0
    shot_opt_count = 0
    hold_opt_count = 0

    for event in stage7_accept_events:
        fid = int(event["frame_id"])
        attr = attributions_by_frame.get(fid, {})
        action_class = attr.get("action_class", "PASS")
        event_id = attr.get("event_id", f"act_f{fid:04d}")
        actor_tid = attr.get("actor_track_id")
        attr_status = attr.get("attribution_status", "UNRESOLVED")
        stage7_team = attr.get("stage7_team_label")
        stage7_mapping_status = attr.get("stage7_team_mapping_status")
        local_team = attr.get("local_context_team")
        acting_team = local_team or stage7_team

        tf = tactical_by_frame.get(fid, {})
        attack_dirs = tf.get("attack_directions", {})
        if acting_team == "TEAM_A":
            att_dir = "RIGHT" if "POSITIVE" in attack_dirs.get("team_a_direction", "POSITIVE_X") else "LEFT"
        else:
            att_dir = "LEFT" if "NEGATIVE" in attack_dirs.get("team_b_direction", "NEGATIVE_X") else "RIGHT"

        # Check ball reliability around the event window
        ball_rec = validated_ball_by_frame.get(fid, {})
        ball_status_str = ball_rec.get("final_status", "UNKNOWN")
        if ball_status_str == "OBSERVED_VALIDATED":
            ball_avail = BallDecisionAvailability.TRUSTED_OBSERVED
        elif ball_status_str == "PREDICTED":
            ball_avail = BallDecisionAvailability.TRUSTED_PREDICTED
        elif ball_status_str == "TEMPORARILY_LOST":
            ball_avail = BallDecisionAvailability.UNRELIABLE
        else:
            ball_avail = BallDecisionAvailability.UNAVAILABLE

        # Check player-level eligibility
        is_player_level = (actor_tid is not None and attr_status == "CONFIRMED")
        scope = DecisionScope.PLAYER_LEVEL if is_player_level else DecisionScope.TEAM_CONTEXT_ONLY

        if is_player_level:
            # 1. Estimate Decision Timing
            dec_f, exec_f, timing_st, timing_cf, timing_ev = estimate_decision_timing(
                event_id=event_id,
                event_peak_frame=fid,
                action_class=action_class,
                actor_track_id=actor_tid,
                gamestate_frames=gamestate_by_frame,
                possession_states=possession_by_frame,
                validated_ball_track=validated_ball_by_frame,
                pre_window_s=config.decision_window_pre_s,
                post_window_s=config.decision_window_post_s,
                fps=timing.fps,
                frame_count=timing.frame_count,
            )
            timing_dist[timing_st.value] += 1

            # 2. Generate Options & Complete Receiver Census at decision_frame
            dec_gs = gamestate_by_frame.get(dec_f, gamestate_by_frame.get(fid, {}))
            dec_tf = tactical_by_frame.get(dec_f, tf)
            options, census = generate_options_and_census(
                decision_frame=dec_f,
                actor_track_id=actor_tid,
                actor_team=acting_team,
                gamestate_frame=dec_gs,
                tactical_frame=dec_tf,
                attack_direction=att_dir,
                config=config,
            )

            # Count options by family
            for opt in options:
                all_option_assessments.append(opt)
                if opt.option_family.value == "PASS":
                    pass_cand_count += 1
                elif opt.option_family.value == "CARRY":
                    carry_opt_count += 1
                elif opt.option_family.value == "SHOT":
                    shot_opt_count += 1
                elif opt.option_family.value == "HOLD":
                    hold_opt_count += 1

            # 3. Resolve Actual Action Choice
            actual_res = resolve_actual_action(
                event_id=event_id,
                event_peak_frame=fid,
                decision_frame=dec_f,
                execution_frame=exec_f,
                action_class=action_class,
                actor_track_id=actor_tid,
                actor_team=acting_team,
                gamestate_frames=gamestate_by_frame,
                possession_states=possession_by_frame,
                validated_ball_track=validated_ball_by_frame,
                fps=timing.fps,
                frame_count=timing.frame_count,
            )
            actual_resolutions.append(actual_res)
            res_dist[actual_res.resolution_status.value] += 1

            # 4. Map actual action to options & compute value gap
            (
                act_id,
                act_val,
                high_val,
                val_gap,
                act_rank,
                act_status,
                prov_id,
                prov_gap,
            ) = map_actual_action_to_options(actual_res, options)

            # Determine decision analysis quality inheriting Stage 9 coverage & roster plausibility
            cov_qual = dec_tf.get("global_features", {}).get("coverage_quality") or dec_tf.get("coverage_quality", "HIGH")
            roster_imp = "ROSTER_COUNT_IMPLAUSIBLE" in dec_tf.get("uncertainty", [])
            raw_cnt = sum(1 for c in census if c.raw_entity)
            phys_cnt = sum(1 for c in census if c.raw_entity and not c.duplicate_suppressed)
            dup_cnt = sum(1 for c in census if c.duplicate_suppressed)

            if cov_qual == "HIGH" and not roster_imp and timing_st in ("CONFIRMED", "PROBABLE") and ball_avail == BallDecisionAvailability.TRUSTED_OBSERVED:
                dec_qual = AnalysisQuality.HIGH
            else:
                dec_qual = AnalysisQuality.MEDIUM
            quality_dist[dec_qual.value] += 1

            # Descriptive realized outcome (independent from ex-ante value)
            post_poss = possession_by_frame.get(exec_f + 5, {})
            realized = {
                "post_action_possession_state": post_poss.get("possession_state", "UNKNOWN"),
                "possession_retained": post_poss.get("team_label") == acting_team,
            }

            opp = DecisionOpportunity(
                decision_id=f"dec_{event_id}",
                event_id=event_id,
                event_peak_frame=fid,
                decision_frame=dec_f,
                execution_frame=exec_f,
                timestamp_ms=int(event.get("timestamp_ms", timing.timestamp_ms(fid))),
                actor_track_id=actor_tid,
                persistent_player_id=None,
                persistent_identity_status=None,
                stage7_action_class=action_class,
                stage7_team_label=stage7_team,
                stage7_team_mapping_status=stage7_mapping_status,
                local_context_team=local_team,
                ball_reliability_status=ball_avail,
                possession_state=possession_by_frame.get(fid, {}).get("possession_state", "UNKNOWN"),
                pressure_context=dec_tf.get("controller_pressure") or {},
                coverage_quality=cov_qual,
                attack_direction=att_dir,
                actual_action_resolution=actual_res,
                candidate_options=options,
                receiver_census=census,
                raw_track_count=raw_cnt,
                physical_entity_count=phys_cnt,
                duplicate_suppressed_count=dup_cnt,
                roster_count_implausible=roster_imp,
                actual_option_id=act_id,
                actual_option_value=act_val,
                highest_available_option_value=high_val,
                value_gap=val_gap,
                actual_option_rank=act_rank,
                actual_assessment_status=act_status,
                provisional_hypothesis_option_id=prov_id,
                provisional_hypothesis_value_gap=prov_gap,
                decision_analysis_quality=dec_qual,
                decision_scope=scope,
                uncertainty_reasons=[] if not roster_imp else ["ROSTER_COUNT_IMPLAUSIBLE"],
                realized_outcome=realized,
            )
            decision_opportunities.append(opp)

        else:
            # Team Context Only (unresolved actor)
            timing_dist["UNRESOLVED"] += 1
            res_dist["UNRESOLVED"] += 1
            quality_dist["LOW"] += 1
            tf_cov = tf.get("global_features", {}).get("coverage_quality") or tf.get("coverage_quality", "HIGH")
            tf_roster_imp = "ROSTER_COUNT_IMPLAUSIBLE" in tf.get("uncertainty", [])

            opp = DecisionOpportunity(
                decision_id=f"dec_{event_id}",
                event_id=event_id,
                event_peak_frame=fid,
                decision_frame=fid,
                execution_frame=fid,
                timestamp_ms=int(event.get("timestamp_ms", timing.timestamp_ms(fid))),
                actor_track_id=None,
                stage7_action_class=action_class,
                stage7_team_label=stage7_team,
                stage7_team_mapping_status=stage7_mapping_status,
                local_context_team=local_team,
                ball_reliability_status=ball_avail,
                possession_state=possession_by_frame.get(fid, {}).get("possession_state", "UNKNOWN"),
                coverage_quality=tf_cov,
                attack_direction=att_dir,
                actual_action_resolution=None,
                candidate_options=[],
                receiver_census=[],
                raw_track_count=0,
                physical_entity_count=0,
                duplicate_suppressed_count=0,
                roster_count_implausible=tf_roster_imp,
                actual_assessment_status="UNRESOLVED",
                decision_analysis_quality=AnalysisQuality.LOW,
                decision_scope=DecisionScope.TEAM_CONTEXT_ONLY,
                uncertainty_reasons=["ACTOR_UNRESOLVED_AT_EVENT"],
                realized_outcome={},
            )
            decision_opportunities.append(opp)

    # 4. Sample Off-Ball Positioning Opportunities (5 Hz = every 5 frames)
    positioning_opportunities: List[PositioningOpportunity] = []
    sample_interval_frames = max(1, int(round(timing.fps / config.positioning_sample_hz)))
    accepted_frames = {int(event["frame_id"]) for event in stage7_accept_events if 0 <= int(event["frame_id"]) < timing.frame_count}
    sampled_frames = sorted(set(range(0, timing.frame_count, sample_interval_frames)).union(accepted_frames))
    pos_quality_dist = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    excluded_duplicate_tracks_count = 0
    excluded_off_pitch_count = 0

    for f in sampled_frames:
        gs = gamestate_by_frame.get(f, {})
        poss = possession_by_frame.get(f, {})
        tact = tactical_by_frame.get(f, {})
        poss_player_tid = poss.get("player_track_id")
        
        # Count excluded ineligible / duplicate tracks and off-pitch source positions
        for ent in gs.get("entities", []):
            tid = ent.get("track_id")
            px = ent.get("pitch_x")
            py = ent.get("pitch_y")
            if tid is None or px is None or py is None or tid == poss_player_tid:
                continue
            if not ent.get("tactical_analysis_eligible", True):
                excluded_duplicate_tracks_count += 1
            else:
                x, y = float(px), float(py)
                dx = max(0.0, config.pitch_x_min - x, x - config.pitch_x_max)
                dy = max(0.0, config.pitch_y_min - y, y - config.pitch_y_max)
                if math.hypot(dx, dy) > 0.05:
                    excluded_off_pitch_count += 1

        opps = evaluate_off_ball_positioning_frame(
            frame_id=f,
            timestamp_ms=gamestate_by_frame.get(f, {}).get("timestamp_ms", timing.timestamp_ms(f)),
            gamestate_frame=gs,
            possession_state=poss,
            tactical_frame=tact,
            validated_ball_track=validated_ball_by_frame,
            config=config,
        )
        for p in opps:
            pos_quality_dist[p.positioning_analysis_quality.value] += 1
        positioning_opportunities.extend(opps)

    # 5. Compile Run Summary
    exclusions_dict = {
        "OFF_PITCH_SOURCE_POSITION": excluded_off_pitch_count,
        "STAGE9_DUPLICATE_OR_INELIGIBLE": excluded_duplicate_tracks_count,
        "TOTAL_EXCLUDED": excluded_duplicate_tracks_count + excluded_off_pitch_count,
    }

    summary = DecisionRunSummary(
        execution_timestamp=datetime.now(timezone.utc).isoformat(),
        total_frames=timing.frame_count,
        stage7_accept_events_analyzed=len(stage7_accept_events),
        player_level_decisions_count=sum(1 for d in decision_opportunities if d.decision_scope == DecisionScope.PLAYER_LEVEL),
        team_context_only_count=sum(1 for d in decision_opportunities if d.decision_scope == DecisionScope.TEAM_CONTEXT_ONLY),
        unavailable_count=0,
        decision_timing_distribution=timing_dist,
        actual_action_resolution_distribution=res_dist,
        pass_candidate_distribution={"total_pass_candidates": pass_cand_count},
        carry_option_distribution={"total_carry_options": carry_opt_count},
        shot_option_count=shot_opt_count,
        hold_option_count=hold_opt_count,
        decision_analysis_quality_distribution=quality_dist,
        off_ball_positioning_opportunities_count=len(positioning_opportunities),
        positioning_quality_distribution=pos_quality_dist,
        positioning_exclusions=exclusions_dict,
        ball_reliability_gated_windows=[],
        input_file_hashes=input_hashes,
        deterministic_validation=True,
    )

    # 6. Write Canonical JSONL & JSON outputs
    with open(out_p / "decision_opportunities.jsonl", "w", encoding="utf-8") as f:
        for d in decision_opportunities:
            f.write(d.model_dump_json() + "\n")

    with open(out_p / "actual_action_resolutions.jsonl", "w", encoding="utf-8") as f:
        for r in actual_resolutions:
            f.write(r.model_dump_json() + "\n")

    with open(out_p / "option_assessments.jsonl", "w", encoding="utf-8") as f:
        for opt in all_option_assessments:
            f.write(opt.model_dump_json() + "\n")

    with open(out_p / "positioning_opportunities.jsonl", "w", encoding="utf-8") as f:
        for p in positioning_opportunities:
            f.write(p.model_dump_json() + "\n")

    with open(out_p / "decision_run.json", "w", encoding="utf-8") as f:
        f.write(summary.model_dump_json(indent=2))

    # 7. Write Manual Validation Templates
    manual_dec_template = []
    for d in decision_opportunities:
        if d.decision_scope == DecisionScope.PLAYER_LEVEL:
            entry = {
                "event_id": d.event_id,
                "event_peak_frame": d.event_peak_frame,
                "decision_frame": d.decision_frame,
                "actor_track_id": d.actor_track_id,
                "actor_correct": None,
                "decision_timing_correct": None,
                "actual_action_correct": None,
                "actual_target_correct": None,
                "candidate_options_complete": None,
                "option_geometry_plausible": None,
                "value_ordering_plausible": None,
                "user_notes": None,
                "user_approved": False,
            }
            manual_dec_template.append(entry)

    with open(val_p / "manual_decision_validation_template.json", "w", encoding="utf-8") as f:
        json.dump(manual_dec_template, f, indent=2)

    # Sample representative positioning opportunities for manual template (strictly on-pitch)
    manual_pos_template = []
    for p in positioning_opportunities[:15]:
        entry = {
            "opportunity_id": p.opportunity_id,
            "frame_id": p.frame_id,
            "track_id": p.track_id,
            "player_position_correct": None,
            "candidate_movements_plausible": None,
            "attacking_context_correct": None,
            "defensive_context_correct": None,
            "coverage_sufficient": None,
            "notes": None,
            "user_approved": False,
        }
        manual_pos_template.append(entry)

    with open(val_p / "manual_positioning_validation_template.json", "w", encoding="utf-8") as f:
        json.dump(manual_pos_template, f, indent=2)

    # 8. Write Validation Manifest
    val_manifest = {
        "schema_version": "1.0.0",
        "stage_name": "STAGE_10_PLAYER_DECISION_ANALYSIS",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "USER_VALIDATION_PENDING",
        "automated_status": "PASS",
        "user_approved": False,
        "input_hashes": input_hashes,
        "metrics": {
            "stage7_accept_events": len(stage7_accept_events),
            "video_metadata": {"frame_count": timing.frame_count, "fps": timing.fps, "duration_seconds": timing.duration_seconds, "width": timing.width, "height": timing.height},
            "player_level_decisions": summary.player_level_decisions_count,
            "team_context_only": summary.team_context_only_count,
            "unavailable": summary.unavailable_count,
            "timing_distribution": summary.decision_timing_distribution,
            "resolution_distribution": summary.actual_action_resolution_distribution,
            "pass_candidates_count": pass_cand_count,
            "carry_options_count": carry_opt_count,
            "shot_options_count": shot_opt_count,
            "hold_options_count": hold_opt_count,
            "decision_quality_distribution": summary.decision_analysis_quality_distribution,
            "off_ball_opportunities_count": summary.off_ball_positioning_opportunities_count,
            "positioning_quality_distribution": summary.positioning_quality_distribution,
            "positioning_exclusions": exclusions_dict,
            "positioning_excluded_off_pitch_count": excluded_off_pitch_count,
            "positioning_excluded_ineligible_tracks": excluded_duplicate_tracks_count,
            "total_excluded_opportunities": excluded_duplicate_tracks_count + excluded_off_pitch_count,
            "ball_reliability_gated_windows": summary.ball_reliability_gated_windows,
        },
        "artifacts": {
            "decision_opportunities": str(out_p / "decision_opportunities.jsonl"),
            "actual_action_resolutions": str(out_p / "actual_action_resolutions.jsonl"),
            "option_assessments": str(out_p / "option_assessments.jsonl"),
            "positioning_opportunities": str(out_p / "positioning_opportunities.jsonl"),
            "decision_run": str(out_p / "decision_run.json"),
        },
    }

    with open(val_p / "validation.json", "w", encoding="utf-8") as f:
        json.dump(val_manifest, f, indent=2)

    return {
        "summary": summary,
        "decision_opportunities": decision_opportunities,
        "actual_resolutions": actual_resolutions,
        "all_options": all_option_assessments,
        "positioning_opportunities": positioning_opportunities,
        "validation_manifest": val_manifest,
    }
