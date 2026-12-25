"""Pipeline runner for Broadcast Segment Filter V1.

Executes end-to-end broadcast footage filtering:
1. Camera cut and shot transition detection
2. Segment feature extraction across sampled frames
3. Conservative LIVE_PLAY / NON_PLAY / UNKNOWN classification
4. Multi-frame DINOv2 visual embedding and DTW temporal replay matching
5. State machine boundary enforcement
6. Serializes canonical JSONL and run metadata artifacts
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from replay.broadcast.ai_bridge import AIBridge
from replay.broadcast.config import BroadcastConfig
from replay.broadcast.replay_matcher import ReplayMatcher
from replay.broadcast.schemas import (
    BroadcastRunMetadata,
    BroadcastSegment,
    BroadcastSegmentType,
    CameraCut,
    ReplayLink,
)
from replay.broadcast.segment_classifier import classify_broadcast_segment
from replay.broadcast.segment_features import extract_segment_features
from replay.broadcast.shot_detector import detect_camera_cuts
from replay.broadcast.state_machine import BroadcastStateMachine

logger = logging.getLogger("broadcast.runner")


def run_broadcast_segment_filter(
    video_path: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[BroadcastConfig] = None,
    upstream_gamestate_path: Optional[Union[str, Path]] = None,
    mock_embeddings: bool = False,
) -> Tuple[List[BroadcastSegment], List[CameraCut], List[ReplayLink], BroadcastRunMetadata]:
    """Execute complete Broadcast Segment Filter pipeline.

    Returns:
        (segments, camera_cuts, replay_links, run_metadata)
    """
    start_total_t = time.perf_counter()
    cfg = config or BroadcastConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v_path = Path(video_path)

    runtime_breakdown: Dict[str, float] = {}

    # 1. Shot / Camera Cut Detection
    t0 = time.perf_counter()
    cuts, raw_segments, total_frames, fps, (w, h) = detect_camera_cuts(v_path, cfg)
    runtime_breakdown["cut_detection_seconds"] = round(time.perf_counter() - t0, 3)

    # 2. Load optional upstream GameState for acceleration if available
    upstream_gamestate: Optional[Dict[int, Dict[str, Any]]] = None
    if upstream_gamestate_path and Path(upstream_gamestate_path).exists():
        try:
            upstream_gamestate = {}
            with open(upstream_gamestate_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        upstream_gamestate[item["frame_id"]] = item
        except Exception as e:
            logger.warning("Could not read upstream GameState: %s", e)

    # 3. Feature Extraction & Initial Classification per Segment
    t0 = time.perf_counter()
    classified_segments: List[BroadcastSegment] = []
    for seg in raw_segments:
        seg = extract_segment_features(v_path, seg, cfg, upstream_gamestate=upstream_gamestate)
        seg = classify_broadcast_segment(seg, cfg)
        classified_segments.append(seg)
    runtime_breakdown["feature_extraction_seconds"] = round(time.perf_counter() - t0, 3)

    # 4. Replay Candidate Matching via DINOv2 & DTW
    t0 = time.perf_counter()
    ai_bridge = AIBridge(cfg, mock_mode=mock_embeddings)
    replay_matcher = ReplayMatcher(cfg, ai_bridge=ai_bridge)

    replay_links: List[ReplayLink] = []
    final_segments: List[BroadcastSegment] = []

    for idx, seg in enumerate(classified_segments):
        # Look for replays against earlier segments
        updated_seg, link = replay_matcher.match_segment_against_history(
            video_path=v_path,
            current_segment=seg,
            prior_segments=final_segments,
        )
        final_segments.append(updated_seg)
        if link is not None:
            replay_links.append(link)

    runtime_breakdown["replay_matching_seconds"] = round(time.perf_counter() - t0, 3)

    # 5. State Machine Orchestration
    state_machine = BroadcastStateMachine(cfg)
    processed_segments = state_machine.process_segments(final_segments)

    # 6. Aggregate Metadata
    live_count = sum(1 for s in processed_segments if s.segment_type == BroadcastSegmentType.LIVE_PLAY)
    replay_count = sum(1 for s in processed_segments if s.segment_type == BroadcastSegmentType.REPLAY)
    non_play_count = sum(1 for s in processed_segments if s.segment_type == BroadcastSegmentType.NON_PLAY)
    unknown_count = sum(1 for s in processed_segments if s.segment_type == BroadcastSegmentType.UNKNOWN)

    eligible_dur = round(sum(s.duration_seconds for s in processed_segments if s.analysis_eligible), 3)
    excluded_dur = round(sum(s.duration_seconds for s in processed_segments if not s.analysis_eligible), 3)
    total_dur = round(total_frames / max(fps, 1.0), 3)

    confirmed_links_count = sum(1 for r in replay_links if r.is_confirmed)
    candidate_links_count = sum(1 for r in replay_links if r.verification_status == "AMBIGUOUS_CANDIDATE" or (not r.is_confirmed and r.verification_status != "REJECTED_FALSE_MATCH"))
    rejected_links_count = sum(1 for r in replay_links if r.verification_status == "REJECTED_FALSE_MATCH")

    runtime_breakdown["total_seconds"] = round(time.perf_counter() - start_total_t, 3)

    metadata = BroadcastRunMetadata(
        video_path=str(v_path),
        video_hash=None,
        frame_count=total_frames,
        fps=fps,
        duration=total_dur,
        resolution=(w, h),
        number_of_cuts=len(cuts),
        number_of_segments=len(processed_segments),
        live_play_count=live_count,
        replay_count=replay_count,
        non_play_count=non_play_count,
        unknown_count=unknown_count,
        analysis_eligible_duration_seconds=eligible_dur,
        excluded_duration_seconds=excluded_dur,
        confirmed_replay_segments=replay_count,
        confirmed_canonical_links=confirmed_links_count,
        candidate_links=candidate_links_count,
        rejected_false_matches=rejected_links_count,
        replay_detection_availability=ai_bridge.status,
        dinov2_model_identifier=cfg.dinov2_model_id if ai_bridge.is_available else None,
        runtime_breakdown=runtime_breakdown,
        configuration_hash=cfg.get_hash(),
    )

    # 7. Write Canonical Artifacts
    # A) broadcast_segments.jsonl
    seg_file = out_dir / "broadcast_segments.jsonl"
    with open(seg_file, "w", encoding="utf-8") as f:
        for s in processed_segments:
            f.write(s.model_dump_json() + "\n")

    # B) camera_cuts.jsonl
    cuts_file = out_dir / "camera_cuts.jsonl"
    with open(cuts_file, "w", encoding="utf-8") as f:
        for c in cuts:
            f.write(c.model_dump_json() + "\n")

    # C) replay_links.jsonl
    rep_file = out_dir / "replay_links.jsonl"
    with open(rep_file, "w", encoding="utf-8") as f:
        for r in replay_links:
            f.write(r.model_dump_json() + "\n")

    # D) broadcast_run.json
    meta_file = out_dir / "broadcast_run.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadata.model_dump(), f, indent=2)

    logger.info(
        "Broadcast segment filtering complete: %d segments (%d LIVE, %d REPLAY, %d NON_PLAY, %d UNKNOWN)",
        len(processed_segments),
        live_count,
        replay_count,
        non_play_count,
        unknown_count,
    )

    return processed_segments, cuts, replay_links, metadata
