from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.scenario import GameStateScenarioAdapter


def load(relative: str):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the verified Phase 3D 1.9 artifact workflow")
    parser.add_argument("--output-dir", default="outputs/validation/phase3d19/performance")
    args = parser.parse_args()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    game_state = ROOT / "outputs/validation/phase3d19/longest_valid/continuous_game_state.jsonl"
    team_source = ROOT / "outputs/sample_match/gamestate/game_state.jsonl"
    video = ROOT / "data/test/sample_match.mp4"
    scenario_path = output_dir / "scenario_export_benchmark.json"
    process = psutil.Process()
    rss_before = process.memory_info().rss
    start = time.perf_counter()
    scenario = GameStateScenarioAdapter().convert(
        game_state,
        team_source,
        duration_seconds=30,
        scenario_id="sample-match-continuous-benchmark",
        scenario_title="Phase 3D 1.9 scenario export benchmark",
        video_path=video,
        video_uri="/data/sample_match_source.mp4",
    )
    conversion_seconds = time.perf_counter() - start
    serialization_start = time.perf_counter()
    temporary = scenario_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(scenario.model_dump(mode="json"), separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, scenario_path)
    serialization_seconds = time.perf_counter() - serialization_start
    rss_after = process.memory_info().rss

    detection = load("outputs/sample_match/detections/detection_run.json")
    tracking = load("outputs/sample_match/tracking/tracking_run.json")
    calibration = load("outputs/validation/stage_02/calibration_metrics.json")
    game_state_run = load("outputs/sample_match/gamestate/game_state_run.json")
    cold = load("outputs/validation/phase3d19/longest_valid/performance_cold_run.json")
    resumed = load("outputs/validation/phase3d19/longest_valid/performance_resume_run.json")
    duration_minutes = scenario.duration_ms / 60000
    benchmark = {
        "schema_version": "replay.phase3d19-performance.v1",
        "hardware_context": {
            "declared_by_user": "RTX 3050 4 GB VRAM, 32 GB RAM, Intel i5-12500",
            "detector_recorded_gpu": detection.get("gpu_name"),
            "detector_recorded_device": detection.get("device"),
        },
        "components": {
            "detection_existing_run": {
                "seconds": detection.get("total_runtime_seconds"),
                "fps": detection.get("inference_fps"),
                "peak_gpu_memory_mb": detection.get("peak_vram_mb"),
            },
            "calibration_existing_run": {
                "seconds": calibration.get("total_runtime_seconds"),
                "average_runtime_per_frame_ms": calibration.get("average_runtime_per_frame_ms"),
                "note": "Existing sample_match Stage 2 measurement; no new calibration defaults were run or changed.",
            },
            "tracking_existing_run": tracking.get("runtime"),
            "gamestate_existing_run": game_state_run.get("runtime_performance"),
            "continuous_chunk_materialization_cold": cold,
            "continuous_chunk_resume": resumed,
            "scenario_export": {
                "conversion_seconds": round(conversion_seconds, 6),
                "serialization_seconds": round(serialization_seconds, 6),
                "total_seconds": round(conversion_seconds + serialization_seconds, 6),
                "frames": len(scenario.frames),
                "output_bytes": scenario_path.stat().st_size,
                "rss_before_mb": round(rss_before / 1024 / 1024, 3),
                "rss_after_mb": round(rss_after / 1024 / 1024, 3),
            },
        },
        "storage": {
            "continuous_assembled_game_state_bytes": game_state.stat().st_size,
            "continuous_assembled_game_state_mb_per_minute": round((game_state.stat().st_size / 1024 / 1024) / duration_minutes, 3),
            "scenario_json_bytes": scenario_path.stat().st_size,
            "scenario_json_mb_per_minute": round((scenario_path.stat().st_size / 1024 / 1024) / duration_minutes, 3),
        },
        "unavailable": [
            "Historical peak RAM per upstream CV component was not recorded.",
            "End-to-end 60/120/300-second CV runtime is unavailable because those matching runs do not exist.",
            "GPU memory for non-detector historical components was not recorded.",
        ],
        "claim_boundary": "Existing upstream measurements and this phase's artifact/export measurements are not an end-to-end longer-match benchmark.",
    }
    (output_dir / "performance_benchmark.json").write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(benchmark, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
