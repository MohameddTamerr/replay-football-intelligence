"""Run the existing broadcast filter with additive CV 4.0 semantics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.broadcast.runner import run_broadcast_segment_filter
from replay.broadcast.config import BroadcastConfig
from replay.broadcast.segment_classifier import classify_broadcast_segment
from replay.broadcast.segment_features import extract_segment_features
from replay.broadcast.shot_detector import detect_camera_cuts
from replay.broadcast.state_machine import BroadcastStateMachine
from replay.cv40.broadcast import build_cv40_segment_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mock-replay-embeddings", action="store_true", help="Smoke-test cut/scene plumbing without a real replay embedding model")
    parser.add_argument("--skip-replay-matching", action="store_true", help="Bounded long-video baseline: run cuts/features only and report replay detection unavailable")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.skip_replay_matching:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        config = BroadcastConfig()
        cut_started = time.perf_counter()
        cuts, raw_segments, frame_count, fps, resolution = detect_camera_cuts(args.video, config)
        cut_seconds = time.perf_counter() - cut_started
        features_started = time.perf_counter()
        segments = []
        for item in raw_segments:
            enriched = extract_segment_features(args.video, item, config)
            segments.append(classify_broadcast_segment(enriched, config))
        feature_seconds = time.perf_counter() - features_started
        segments = BroadcastStateMachine(config).process_segments(segments)
        links = []
        replay_availability = "UNAVAILABLE_SKIPPED_TO_BOUND_COST"
        legacy_path = args.output_dir / "broadcast_segments.jsonl"
        legacy_path.write_text("".join(segment.model_dump_json() + "\n" for segment in segments), encoding="utf-8")
        (args.output_dir / "camera_cuts.jsonl").write_text("".join(cut.model_dump_json() + "\n" for cut in cuts), encoding="utf-8")
        (args.output_dir / "replay_links.jsonl").write_text("", encoding="utf-8")
        runtime = {"cut_detection_seconds": round(cut_seconds, 3), "feature_extraction_seconds": round(feature_seconds, 3), "replay_matching_seconds": 0.0, "total_seconds": round(time.perf_counter() - started, 3)}
        segment_count_metadata = {"frame_count": frame_count, "fps": fps, "resolution": resolution}
    else:
        segments, cuts, links, metadata = run_broadcast_segment_filter(
            args.video,
            args.output_dir,
            mock_embeddings=args.mock_replay_embeddings,
        )
        replay_availability = metadata.replay_detection_availability
        runtime = metadata.runtime_breakdown
        segment_count_metadata = {"frame_count": metadata.frame_count, "fps": metadata.fps, "resolution": metadata.resolution}
    video_path = args.video.resolve()
    digest = hashlib.sha256()
    with video_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    source_hash = digest.hexdigest()
    source_id = f"{video_path.stem}:{source_hash[:12]}"
    legacy_segments = [json.loads(line) for line in (args.output_dir / "broadcast_segments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    cv40_segments = build_cv40_segment_manifest(
        legacy_segments,
        source_video_id=source_id,
        source_video_sha256=source_hash,
    )
    sidecar_path = args.output_dir / "cv40_segment_manifest.jsonl"
    sidecar_path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in cv40_segments), encoding="utf-8")
    summary = {
        "source_video_id": source_id,
        "video_sha256": source_hash,
        "frames": segment_count_metadata["frame_count"],
        "duration_seconds": round(segment_count_metadata["frame_count"] / max(segment_count_metadata["fps"], 1.0), 3),
        "fps": segment_count_metadata["fps"],
        "resolution": list(segment_count_metadata["resolution"]),
        "cuts": len(cuts),
        "segments": len(segments),
        "cv40_sidecar": sidecar_path.name,
        "scene_categories": {},
        "tracking_suitability": {},
        "replay_links": len(links),
        "replay_detection_availability": replay_availability,
        "runtime_breakdown": runtime,
        "human_review_status": "UNREVIEWED",
    }
    for segment in cv40_segments:
        category = segment["scene_category"]
        suitability = segment["tracking_suitability"]
        summary["scene_categories"][category] = summary["scene_categories"].get(category, 0) + 1
        summary["tracking_suitability"][suitability] = summary["tracking_suitability"].get(suitability, 0) + 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cv40_experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
