"""Prepare a small stratified, explicitly unreviewed CV 4.0 scene review queue."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCES = {
    "sample_match": ROOT / "data/test/sample_match.mp4",
    "known_true_replay": ROOT / "data/test/known_true_replay.mp4",
    "broadcast_replay_test": ROOT / "data/test/broadcast_replay_test.mp4",
}


def read_segments(path: Path, limit: int, forced_unknown: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    unknowns = [row for row in rows if row.get("scene_category") == "UNKNOWN"]
    live = [row for row in rows if row.get("scene_category") != "UNKNOWN"]
    selected: list[dict] = []
    count_unknown = min(len(unknowns), forced_unknown if forced_unknown is not None else limit // 2)
    if count_unknown:
        indices = np.linspace(0, len(unknowns) - 1, count_unknown, dtype=int)
        selected.extend(unknowns[index] for index in sorted(set(indices.tolist())))
    slots = max(0, limit - len(selected))
    if slots and live:
        indices = np.linspace(0, len(live) - 1, min(slots, len(live)), dtype=int)
        selected.extend(live[index] for index in sorted(set(indices.tolist())))
    return sorted(selected, key=lambda row: int(row["start_frame"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run_root_002 = ROOT / "outputs/validation/cv40/stage_b/run_002"
    run_root_003 = ROOT / "outputs/validation/cv40/stage_b/run_003"
    plans = [
        ("sample_match", run_root_002 / "sample_match/cv40_segment_manifest.jsonl", 1, None),
        ("known_true_replay", run_root_002 / "known_true_replay/cv40_segment_manifest.jsonl", 5, 3),
        ("broadcast_replay_test", run_root_003 / "broadcast_replay_test_cut_only/cv40_segment_manifest.jsonl", 12, 8),
    ]
    queue = []
    tiles = []
    for source_id, manifest_path, limit, unknown_count in plans:
        source_path = SOURCES[source_id]
        if not manifest_path.is_file():
            continue
        segments = read_segments(manifest_path, limit, unknown_count)
        capture = cv2.VideoCapture(str(source_path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open source video: {source_path}")
        for row in segments:
            frame_id = (int(row["start_frame"]) + int(row["end_frame"])) // 2
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                continue
            item_id = f"{source_id}_seg_{row['segment_id']}"
            queue.append({
                "review_item_id": item_id,
                "source_video_id": row.get("source_video_id"),
                "source_video_path": source_path.relative_to(ROOT).as_posix(),
                "source_video_sha256": row.get("source_video_sha256"),
                "segment_manifest_path": manifest_path.relative_to(ROOT).as_posix(),
                "source_start_frame": int(row["start_frame"]),
                "source_end_frame": int(row["end_frame"]),
                "source_start_time_seconds": row.get("start_time_seconds"),
                "source_end_time_seconds": row.get("end_time_seconds"),
                "review_frame_id": frame_id,
                "prediction": {
                    "scene_category": row.get("scene_category", "UNKNOWN"),
                    "tracking_suitability": row.get("tracking_suitability", "UNKNOWN"),
                    "evidence": row.get("scene_evidence", []),
                },
                "review_status": "UNREVIEWED",
                "human_decision": {"scene_category": None, "tracking_suitability": None, "notes": None},
            })
            tile = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"{source_id} frame {frame_id}", (7, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            label = f"{row.get('scene_category')} / {row.get('tracking_suitability')}"
            cv2.putText(tile, label[:45], (7, 169), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        capture.release()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "replay.cv40.scene-review-queue.v1",
        "review_status": "UNREVIEWED",
        "prediction_is_not_ground_truth": True,
        "items": queue,
    }
    (args.output_dir / "scene_review_queue.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if tiles:
        columns = 4
        rows = (len(tiles) + columns - 1) // columns
        canvas = np.full((rows * 180, columns * 320, 3), (28, 32, 38), dtype=np.uint8)
        for index, tile in enumerate(tiles):
            y, x = divmod(index, columns)
            canvas[y * 180:(y + 1) * 180, x * 320:(x + 1) * 320] = tile
        cv2.imwrite(str(args.output_dir / "scene_review_contact_sheet.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps({"review_items": len(queue), "review_status": "UNREVIEWED", "output_dir": str(args.output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
