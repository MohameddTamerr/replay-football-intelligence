from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "outputs" / "validation" / "phase3d19"
PUBLIC = ROOT / "viewer" / "tactical-3d" / "public" / "data"


def read(relative: str):
    return json.loads((PHASE / relative).read_text(encoding="utf-8"))


def main() -> int:
    audit = read("source_and_artifact_audit.json")
    attempts = read("scenario_attempts.json")
    manifest = read("longest_valid/continuous_manifest.json")
    cold = read("longest_valid/performance_cold_run.json")
    resumed = read("longest_valid/performance_resume_run.json")
    events = read("longest_valid/events/before_after_comparison.json")
    status = {
        "schema_version": "replay.phase3d19-viewer-status.v1",
        "longest_verified_seconds": audit["longest_verified_scenario"]["duration_ms"] / 1000,
        "longest_source_seconds": max(source["video"]["duration_ms"] for source in audit["sources"]) / 1000,
        "chunk_count": len(manifest["chunks"]),
        "chunk_seconds": manifest["chunk_seconds"],
        "frame_count": manifest["frame_count"],
        "ball_states": manifest["ball_states"],
        "calibration_states": manifest["calibration_states"],
        "identities": manifest["identity_count"],
        "attempts": attempts["targets"],
        "event_counts": events["after"],
        "human_reviewed_events": 0,
        "performance": {
            "cold_materialization_fps": cold["frames_per_second"],
            "cold_wall_seconds": cold["wall_seconds"],
            "resume_wall_seconds": resumed["wall_seconds"],
            "resumed_chunks": resumed["resumed_chunks"],
            "peak_process_rss_mb": cold["peak_process_rss_mb"],
            "storage_mb_per_minute": cold["storage_mb_per_minute"],
            "scope": cold["workload"],
        },
        "claim_boundary": "29.96 seconds is the longest verified scenario. 60/120/300-second outputs are unavailable because matching calibrated game state does not exist.",
    }
    PUBLIC.mkdir(parents=True, exist_ok=True)
    (PUBLIC / "phase3d19_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(PHASE / "longest_valid" / "scenario_29_96s.json", PUBLIC / "sample_match_30s.json")
    print(json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
