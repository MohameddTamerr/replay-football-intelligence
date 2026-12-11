"""Capture a reproducible, read-only Stage A CV 4.0 inventory."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "validation" / "cv40" / "stage_a" / "architecture_baseline.json"
SOURCES = [
    Path("data/test/sample_match.mp4"),
    Path("data/test/known_true_replay.mp4"),
    Path("data/test/broadcast_replay_test.mp4"),
]
RUNS = {
    "sample_match": Path("outputs/sample_match/broadcast/broadcast_run.json"),
    "known_true_replay": Path("outputs/known_true_replay_test/broadcast/broadcast_run.json"),
    "broadcast_replay_test": Path("outputs/broadcast_replay_test/broadcast/broadcast_run.json"),
}
PIPELINE_RUNS = {
    "sample_match": [
        "outputs/sample_match/detections/detection_run.json",
        "outputs/sample_match/tracking/tracking_run.json",
        "outputs/sample_match/gamestate/game_state_run.json",
    ],
    "known_true_replay": [
        "outputs/known_true_replay/detections/detection_run.json",
    ],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str | None:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    sources = []
    for relative in SOURCES:
        path = ROOT / relative
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open source video: {relative}")
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        sources.append({
            "source_video_id": path.stem,
            "path": relative.as_posix(),
            "sha256": sha256(path),
            "frames": frames,
            "fps": fps,
            "duration_seconds": round(frames / fps, 3) if fps else None,
            "resolution": [width, height],
        })

    broadcast_runs = {}
    for name, relative in RUNS.items():
        path = ROOT / relative
        if path.is_file():
            broadcast_runs[name] = json.loads(path.read_text(encoding="utf-8"))

    pipeline_runs = {}
    for source_name, paths in PIPELINE_RUNS.items():
        pipeline_runs[source_name] = {}
        for relative_name in paths:
            path = ROOT / relative_name
            if path.is_file():
                pipeline_runs[source_name][path.parent.name] = {
                    "path": relative_name,
                    "sha256": sha256(path),
                    "metadata": json.loads(path.read_text(encoding="utf-8")),
                }

    dirty_files = git("status", "--short") or ""
    report = {
        "schema_version": "replay.cv40.stage_a_inventory.v1",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git("rev-parse", "HEAD"),
        "working_tree_dirty": bool(dirty_files),
        "working_tree_status_sha256": hashlib.sha256(dirty_files.encode("utf-8")).hexdigest(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "sources": sources,
        "existing_broadcast_runs": broadcast_runs,
        "existing_pipeline_run_manifests": pipeline_runs,
        "ground_truth_status": {
            "dense_cross_match_scene_labels": "UNAVAILABLE",
            "dense_player_identity_labels": "UNAVAILABLE",
            "complete_tracking_ground_truth": "UNAVAILABLE",
            "independent_pitch_meter_labels": "UNAVAILABLE",
        },
        "production_defaults_changed": False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(OUT.relative_to(ROOT))
    print(json.dumps({"source_count": len(sources), "durations": {x["source_video_id"]: x["duration_seconds"] for x in sources}, "git_commit": report["git_commit"], "working_tree_dirty": report["working_tree_dirty"]}, indent=2))


if __name__ == "__main__":
    main()
