from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.data.metadata_extractor import probe_video_metadata


def jsonl_span(path: Path | None, fps: float) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"status": "MISSING", "path": str(path) if path else None, "frames": 0}
    count = 0
    first_frame = last_frame = first_ts = last_ts = None
    contiguous = True
    previous = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            frame = int(row["frame_id"])
            timestamp = int(row.get("timestamp_ms", round(frame * 1000 / fps)))
            if first_frame is None:
                first_frame, first_ts = frame, timestamp
            if previous is not None and frame != previous + 1:
                contiguous = False
            previous, last_frame, last_ts = frame, frame, timestamp
            count += 1
    return {
        "status": "PRESENT" if count else "EMPTY",
        "path": str(path.resolve()),
        "frames": count,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "first_timestamp_ms": first_ts,
        "last_timestamp_ms": last_ts,
        "span_ms": (last_ts - first_ts) if count else 0,
        "global_frames_contiguous": contiguous,
        "bytes": path.stat().st_size,
    }


def calibration_coverage(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"status": "MISSING", "path": str(path) if path else None, "frames": 0}
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("sample_homographies", payload.get("frames", []))
    declared = payload.get("total_interpolated_frames") or payload.get("total_frames") or len(samples)
    sample_ids = [row.get("frame_id") for row in samples if row.get("frame_id") is not None]
    return {
        "status": "PRESENT",
        "path": str(path.resolve()),
        "frames": int(declared),
        "sampled_homographies": len(sample_ids),
        "first_sample_frame": min(sample_ids) if sample_ids else None,
        "last_sample_frame": max(sample_ids) if sample_ids else None,
        "coverage_percent_claim": payload.get("coverage_percent"),
        "backend": payload.get("backend"),
        "bytes": path.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit real source and matching CV durations for Phase 3D 1.9")
    parser.add_argument("--config", default="configs/phase3d19_sources.json")
    parser.add_argument("--output-dir", default="outputs/validation/phase3d19")
    args = parser.parse_args()
    configuration = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    audited = []
    for spec in configuration["sources"]:
        video_path = ROOT / spec["video"]
        video = probe_video_metadata(video_path)
        fps = float(video.fps)
        artifacts = {
            "detections": jsonl_span(ROOT / spec["detections"] if spec.get("detections") else None, fps),
            "tracks": jsonl_span(ROOT / spec["tracks"] if spec.get("tracks") else None, fps),
            "calibration": calibration_coverage(ROOT / spec["calibration"] if spec.get("calibration") else None),
            "game_state": jsonl_span(ROOT / spec["game_state"] if spec.get("game_state") else None, fps),
        }
        game_state = artifacts["game_state"]
        reconstructable_ms = int(game_state.get("span_ms") or 0)
        verified_ms = 0
        validation_path = ROOT / spec["verified_scenario_validation"] if spec.get("verified_scenario_validation") else None
        if validation_path and validation_path.exists():
            validation = json.loads(validation_path.read_text(encoding="utf-8"))
            if validation.get("passed"):
                verified_ms = int(validation.get("metrics", {}).get("duration_ms") or 0)
        missing = [name for name, value in artifacts.items() if value["status"] != "PRESENT"]
        if artifacts["tracks"]["frames"] > artifacts["game_state"]["frames"]:
            missing.append("matching calibration/game-state coverage for existing tracking tail")
        audited.append({
            "source_id": spec["id"],
            "video": {
                "path": str(video_path.resolve()),
                "duration_ms": video.duration_ms,
                "frame_count": video.frame_count,
                "fps": fps,
                "width": video.width,
                "height": video.height,
                "bytes": video.file_size_bytes,
            },
            "artifacts": artifacts,
            "reconstructable_continuous_duration_ms": reconstructable_ms,
            "verified_scenario_duration_ms": verified_ms,
            "missing_dependencies": missing,
        })

    longest = max(audited, key=lambda item: item["reconstructable_continuous_duration_ms"])
    verified = max(audited, key=lambda item: item["verified_scenario_duration_ms"])
    output = {
        "schema_version": "replay.phase3d19-source-audit.v1",
        "sources": audited,
        "longest_source_video": max(audited, key=lambda item: item["video"]["duration_ms"])["source_id"],
        "longest_reconstructable_sequence": {
            "source_id": longest["source_id"],
            "duration_ms": longest["reconstructable_continuous_duration_ms"],
        },
        "longest_verified_scenario": {
            "source_id": verified["source_id"],
            "duration_ms": verified["verified_scenario_duration_ms"],
        },
        "interpretation": "Source duration alone is not reconstructable duration; verified duration requires a passing scenario validation.",
    }
    targets = []
    longest_reconstructable = longest["reconstructable_continuous_duration_ms"]
    longest_source_ms = max(item["video"]["duration_ms"] for item in audited)
    for seconds in (60, 120, 300):
        produced = longest_reconstructable >= seconds * 1000
        reason = None
        if not produced:
            reason = (
                "no source video reaches this duration"
                if longest_source_ms < seconds * 1000
                else "no continuous matching calibrated game-state artifact reaches this duration"
            )
        targets.append({
            "target_seconds": seconds,
            "produced": produced,
            "synthetic_or_concatenated_frames_used": False,
            "reason": reason,
        })
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "source_and_artifact_audit.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    (output_dir / "scenario_attempts.json").write_text(json.dumps({
        "schema_version": "replay.phase3d19-scenario-attempts.v1",
        "targets": targets,
        "longest_valid_duration_ms": verified["verified_scenario_duration_ms"],
        "claim_boundary": "Targets are produced only from continuous matching real CV artifacts; no padding or unrelated concatenation is allowed.",
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
