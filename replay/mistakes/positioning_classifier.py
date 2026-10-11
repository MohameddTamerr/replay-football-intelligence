"""Off-ball positioning mistake classifier, context decomposition, and episode clustering."""

from __future__ import annotations
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from replay.mistakes.config import MistakeConfig
from replay.mistakes.schemas import (
    MistakeClassification,
    MistakeConfidence,
    MistakeSeverity,
    PositioningContextType,
    PositioningMistakeEpisode,
    PositioningMistakeRecord,
)


def determine_positioning_context(opp: Dict[str, Any]) -> PositioningContextType:
    """Classify geometric context type based on tactical phase, ball distance, and opponent distance."""
    phase = opp.get("tactical_phase", "ATTACKING")
    ball_dist = opp.get("ball_relative_position", {}).get("ball_distance_m")
    opp_dist = opp.get("current_position_features", {}).get("nearest_opponent_dist_m")
    
    b_dist = 999.0 if ball_dist is None else float(ball_dist)
    o_dist = 999.0 if opp_dist is None else float(opp_dist)
    
    if phase == "ATTACKING":
        if b_dist <= 15.0:
            return PositioningContextType.ATTACKING_SUPPORT
        return PositioningContextType.ATTACKING_SPACE_OCCUPATION
    else:  # DEFENDING
        if b_dist <= 8.0 or o_dist <= 3.0:
            return PositioningContextType.PRESSURE_ACCESS
        elif o_dist <= 6.0:
            return PositioningContextType.LANE_OBSTRUCTION
        elif b_dist <= 25.0:
            return PositioningContextType.DEFENSIVE_COMPACTNESS
        else:
            return PositioningContextType.DEFENSIVE_COVER


def classify_positioning_opportunity(
    opp: Dict[str, Any],
    config: Optional[MistakeConfig] = None,
) -> PositioningMistakeRecord:
    """Classify an individual sampled positioning opportunity."""
    if config is None:
        config = MistakeConfig()
        
    opp_id = opp["opportunity_id"]
    frame_id = opp["frame_id"]
    ts_ms = opp.get("timestamp_ms", frame_id * 40)
    track_id = opp["track_id"]
    team = opp.get("team")
    qual = opp.get("positioning_analysis_quality", "LOW")
    coverage = opp.get("coverage_quality", "LOW")
    valid_pitch = opp.get("pitch_position_valid", True)
    curr_x = float(opp.get("x", 0.0))
    curr_y = float(opp.get("y", 0.0))
    
    cands = opp.get("candidate_movement_options", [])
    stay_cand = next((c for c in cands if c.get("is_stay")), None)
    max_cand = max(cands, key=lambda c: c["positioning_option_value"]) if cands else None
    
    context_type = determine_positioning_context(opp)
    
    # 1. Eligibility Check
    if (
        not valid_pitch
        or qual == "LOW"
        or coverage == "LOW"
        or stay_cand is None
        or max_cand is None
    ):
        reasons = []
        if not valid_pitch:
            reasons.append("OFF_PITCH_SOURCE_POSITION")
        if qual == "LOW" or coverage == "LOW":
            reasons.append("LOW_POSITIONING_COVERAGE_OR_QUALITY")
        if stay_cand is None:
            reasons.append("STAY_OPTION_UNAVAILABLE")
            
        stay_val = float(stay_cand["positioning_option_value"]) if stay_cand else 0.0
        alt_val = float(max_cand["positioning_option_value"]) if max_cand else 0.0
        alt_x = float(max_cand.get("target_x", curr_x)) if max_cand else curr_x
        alt_y = float(max_cand.get("target_y", curr_y)) if max_cand else curr_y
        
        return PositioningMistakeRecord(
            mistake_id=f"pos_mistake_f{frame_id:04d}_t{track_id:03d}",
            opportunity_id=opp_id,
            frame_id=frame_id,
            timestamp_ms=ts_ms,
            track_id=track_id,
            team=team,
            context_type=context_type,
            current_position={"x": curr_x, "y": curr_y},
            current_position_value=stay_val,
            reference_alternative_position={"x": alt_x, "y": alt_y},
            reference_alternative_value=alt_val,
            value_gap=0.0,
            feasibility={"displacement_m": 0.0, "feasible": False},
            persistence_samples=1,
            classification=MistakeClassification.INSUFFICIENT_EVIDENCE,
            classification_confidence=MistakeConfidence.UNAVAILABLE,
            severity=MistakeSeverity.NONE,
            analysis_quality=qual,
            coverage_quality=coverage,
            ball_reliability=opp.get("ball_relative_position", {}).get("status", "UNAVAILABLE"),
            role_context=opp.get("role_context", "UNKNOWN"),
            uncertainty_reasons=reasons,
            evidence={"reason": "Insufficient tracking coverage or invalid source coordinates."},
        )
    
    # 2. Eligible Positioning Opportunity Valuation
    stay_val = float(stay_cand["positioning_option_value"])
    max_val = float(max_cand["positioning_option_value"])
    gap = round(max_val - stay_val, 4)
    alt_x = float(max_cand.get("target_x", curr_x))
    alt_y = float(max_cand.get("target_y", curr_y))
    disp_m = float(max_cand.get("displacement_m", 0.0))
    feasible = (disp_m <= config.max_movement_speed_mps * config.movement_time_horizon_s)
    
    if gap < config.min_positioning_possible_gap:
        classification = MistakeClassification.NO_CLEAR_MISTAKE
        confidence = MistakeConfidence.HIGH if qual == "HIGH" else MistakeConfidence.MEDIUM
        severity = MistakeSeverity.NONE
    elif gap < config.min_positioning_mistake_gap:
        classification = MistakeClassification.POSSIBLE_MISTAKE
        confidence = MistakeConfidence.MEDIUM if qual == "HIGH" else MistakeConfidence.LOW
        severity = MistakeSeverity.MINOR
    else:
        # gap >= 0.20
        if qual == "HIGH":
            classification = MistakeClassification.MISTAKE
            confidence = MistakeConfidence.HIGH
            severity = MistakeSeverity.MODERATE
        else:
            classification = MistakeClassification.POSSIBLE_MISTAKE
            confidence = MistakeConfidence.LOW
            severity = MistakeSeverity.MINOR
            
    return PositioningMistakeRecord(
        mistake_id=f"pos_mistake_f{frame_id:04d}_t{track_id:03d}",
        opportunity_id=opp_id,
        frame_id=frame_id,
        timestamp_ms=ts_ms,
        track_id=track_id,
        team=team,
        context_type=context_type,
        current_position={"x": curr_x, "y": curr_y},
        current_position_value=stay_val,
        reference_alternative_position={"x": alt_x, "y": alt_y},
        reference_alternative_value=max_val,
        value_gap=gap,
        feasibility={"displacement_m": disp_m, "feasible": feasible},
        persistence_samples=1,
        classification=classification,
        classification_confidence=confidence,
        severity=severity,
        analysis_quality=qual,
        coverage_quality=coverage,
        ball_reliability=opp.get("ball_relative_position", {}).get("status", "TRUSTED"),
        role_context=opp.get("role_context", "UNKNOWN"),
        uncertainty_reasons=[],
        evidence={
            "movement_id": max_cand.get("movement_id"),
            "displacement_m": disp_m,
            "direction_deg": max_cand.get("direction_deg"),
            "context_type": context_type.value,
        },
    )


def cluster_positioning_episodes(
    records: List[PositioningMistakeRecord],
    config: Optional[MistakeConfig] = None,
    fps: float = 25.0,
) -> List[PositioningMistakeEpisode]:
    """Cluster continuous positioning mistake samples for the same player into episodes."""
    if config is None:
        config = MistakeConfig()
        
    by_track: Dict[int, List[PositioningMistakeRecord]] = defaultdict(list)
    for r in records:
        by_track[r.track_id].append(r)
        
    episodes: List[PositioningMistakeEpisode] = []
    ep_counter = 1
    
    for tid, recs in by_track.items():
        recs.sort(key=lambda r: r.frame_id)
        
        curr_cluster: List[PositioningMistakeRecord] = []
        for r in recs:
            is_mistake_cand = (
                r.classification in [MistakeClassification.MISTAKE, MistakeClassification.POSSIBLE_MISTAKE]
                and r.analysis_quality != "LOW"
            )
            
            if is_mistake_cand:
                if curr_cluster:
                    if r.frame_id - curr_cluster[-1].frame_id <= config.max_episode_gap_frames:
                        curr_cluster.append(r)
                    else:
                        if len(curr_cluster) >= config.min_episode_samples:
                            episodes.append(_build_episode(curr_cluster, ep_counter, config, fps))
                            ep_counter += 1
                        curr_cluster = [r]
                else:
                    curr_cluster = [r]
            else:
                if len(curr_cluster) >= config.min_episode_samples:
                    episodes.append(_build_episode(curr_cluster, ep_counter, config, fps))
                    ep_counter += 1
                curr_cluster = []
                
        if len(curr_cluster) >= config.min_episode_samples:
            episodes.append(_build_episode(curr_cluster, ep_counter, config, fps))
            ep_counter += 1
            
    episodes.sort(key=lambda ep: (ep.start_frame, ep.track_id))
    return episodes


def _build_episode(
    cluster: List[PositioningMistakeRecord],
    ep_num: int,
    config: MistakeConfig,
    fps: float,
) -> PositioningMistakeEpisode:
    """Build a single PositioningMistakeEpisode from a cluster of continuous records."""
    start_frame = cluster[0].frame_id
    end_frame = cluster[-1].frame_id
    dur_s = round((end_frame - start_frame) / fps, 2)
    gaps = [r.value_gap for r in cluster]
    peak_gap = round(max(gaps), 4)
    median_gap = round(sorted(gaps)[len(gaps) // 2], 4)
    
    # Representative record is the peak gap sample
    rep = max(cluster, key=lambda r: r.value_gap)
    all_high = all(r.analysis_quality == "HIGH" for r in cluster)
    
    if (
        peak_gap >= config.min_positioning_mistake_gap
        and median_gap >= 0.18
        and len(cluster) >= config.min_mistake_episode_samples
        and all_high
    ):
        classification = MistakeClassification.MISTAKE
        confidence = MistakeConfidence.HIGH if dur_s >= 1.0 else MistakeConfidence.MEDIUM
    else:
        classification = MistakeClassification.POSSIBLE_MISTAKE
        confidence = MistakeConfidence.MEDIUM if all_high else MistakeConfidence.LOW
        
    return PositioningMistakeEpisode(
        episode_id=f"pos_ep_{ep_num:04d}",
        track_id=rep.track_id,
        team=rep.team,
        start_frame=start_frame,
        end_frame=end_frame,
        duration_s=dur_s,
        num_samples=len(cluster),
        peak_gap=peak_gap,
        median_gap=median_gap,
        context_type=rep.context_type,
        representative_frame=rep.frame_id,
        current_position=rep.current_position,
        current_position_value=rep.current_position_value,
        reference_alternative_position=rep.reference_alternative_position,
        reference_alternative_value=rep.reference_alternative_value,
        classification=classification,
        confidence=confidence,
        coverage_quality=rep.coverage_quality,
        evidence={
            "duration_frames": end_frame - start_frame,
            "samples_count": len(cluster),
            "peak_gap": peak_gap,
            "median_gap": median_gap,
            "context_type": rep.context_type.value,
        },
    )
