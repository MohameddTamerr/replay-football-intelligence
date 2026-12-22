"""Recover Stage 5-compatible inputs from a compatible tracking JSONL artifact.

This is an artifact adapter, not tracking: it flattens per-frame wrappers and
derives immutable tracklet spans without changing any observations.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    frame_records = []
    with args.source.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if isinstance(record.get("tracks"), list):
                normalized_tracks = []
                for observation in record["tracks"]:
                    # Some combined-pipeline ball records inherit these fields
                    # from the wrapper instead of repeating them per entity.
                    copied = dict(observation)
                    copied.setdefault("frame_id", record.get("frame_id"))
                    copied.setdefault("timestamp_ms", record.get("timestamp_ms", 0))
                    # Stage 5's legacy reader expects the canonical mapping box
                    # shape even for non-human records it later ignores.
                    if isinstance(copied.get("bbox"), list) and len(copied["bbox"]) >= 4:
                        x1, y1, x2, y2 = copied["bbox"][:4]
                        copied["bbox"] = {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                          "confidence": copied.get("confidence", 0.0)}
                    rows.append(copied)
                    normalized_tracks.append(copied)
                frame_records.append({
                    "frame_id": record.get("frame_id"),
                    "timestamp_ms": record.get("timestamp_ms", 0),
                    "tracks": normalized_tracks,
                })
            else:
                rows.append(record)
                frame_records.append({
                    "frame_id": record.get("frame_id"),
                    "timestamp_ms": record.get("timestamp_ms", 0),
                    "tracks": [record],
                })
    groups = defaultdict(list)
    for row in rows:
        if "track_id" in row:
            groups[int(row["track_id"])].append(row)
    tracklets = []
    for tid, observations in sorted(groups.items()):
        observations.sort(key=lambda row: int(row.get("frame_id", 0)))
        first, last = observations[0], observations[-1]
        tracklets.append({
            "track_id": tid,
            "class_name": first.get("class_name", "unknown"),
            "role_hint": first.get("role_hint", "unknown"),
            "start_frame": int(first.get("frame_id", 0)),
            "end_frame": int(last.get("frame_id", 0)),
            "observation_count": len(observations),
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = args.output_dir / "tracks.jsonl"
    with tracks_path.open("w", encoding="utf-8") as handle:
        for row in frame_records:
            handle.write(json.dumps(row) + "\n")
    (args.output_dir / "tracklets.json").write_text(json.dumps(tracklets, indent=2), encoding="utf-8")
    (args.output_dir / "recovery_manifest.json").write_text(json.dumps({
        "source": str(args.source.resolve()), "observation_count": len(rows),
        "tracklet_count": len(tracklets),
        "purpose": "Stage 5 input recovery; observations copied without tracker rerun",
    }, indent=2), encoding="utf-8")
    print(f"Recovered {len(rows)} observations into {len(tracklets)} tracklets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
