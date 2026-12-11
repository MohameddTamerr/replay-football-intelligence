"""Create isolated Stage 5b evaluation summaries for every supplied test video.

This does not run detector/tracker/OCR again. It consumes existing Stage 4/5
artifacts when present, and writes an explicit blocked summary otherwise.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.identity.stage5b import Stage5BIdentityEngine


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="stage5b_full_20261016")
    args = parser.parse_args()
    root = ROOT
    out_root = root / "outputs" / "validation" / args.run_id
    videos = sorted((root / "data" / "test").glob("*.mp4"))
    engine = Stage5BIdentityEngine()
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False).stdout.strip()
    for video in videos:
        output = out_root / video.stem
        output.mkdir(parents=True, exist_ok=True)
        canonical = root / "outputs" / video.stem
        tracks = canonical / "tracking" / "tracklets.json"
        attrs = canonical / "identity" / "track_attributes.json"
        source_kind = "canonical"
        # broadcast_replay_test has a compatible, recovered Stage 4/5 slice
        # produced under this isolated validation run.
        if video.stem == "broadcast_replay_test":
            recovered = out_root / video.stem
            tracks = recovered / "upstream_recovery_v4" / "tracklets.json"
            attrs = recovered / "stage5_recovered_v4" / "track_attributes.json"
            source_kind = "recovered_189_frame_slice"
        if tracks.exists() and attrs.exists():
            artifact = engine.run_to_directory(output, track_attributes_path=attrs, tracklets_path=tracks)
            summary = {"status": "COMPLETED_NO_ROSTER", "video": str(video), "git_revision": revision,
                       "timestamp_utc": datetime.now(timezone.utc).isoformat(), "input_kind": source_kind,
                       "input_tracklets": str(tracks), "input_attributes": str(attrs), **artifact}
        else:
            summary = {"status": "BLOCKED_MISSING_STAGE4_STAGE5_ARTIFACTS", "video": str(video),
                       "git_revision": revision, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                       "reason": "No matching Stage 4 tracks/Stage 5 attributes were found; the engine does not invent inputs."}
        (output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"{video.name}: {summary['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
