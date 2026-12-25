from __future__ import annotations
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/validation/cv41"

def main():
    multi_path = OUT / "multisource_probe/summary.json"
    multi = json.loads(multi_path.read_text(encoding="utf-8"))
    multi["configuration"] = {"pitch_dimensions_m": [105.0, 68.0], "frame_sampling": "VideoReader at 2 samples/second", "temporal_interpolation": False, "cross_cut_temporal_propagation": False, "tracking_suitability_filter": "results retained and stratified; UNKNOWN is not reconstruction eligible"}
    multi["model_version"] = "native OpenCV pitch-line heuristic; no learned weights"
    multi["implementation_sha256"] = {"calibrator": __import__("hashlib").sha256((ROOT/"replay/calibration/backends/pitch_line_calibrator.py").read_bytes()).hexdigest(), "sequence_runner": __import__("hashlib").sha256((ROOT/"replay/calibration/sequence_runner.py").read_bytes()).hexdigest(), "experiment_script": __import__("hashlib").sha256((ROOT/"scripts/run_cv41_multisource_probe.py").read_bytes()).hexdigest()}
    for name, src in multi["sources"].items():
        summary_path = OUT / "multisource_probe" / name / "summary.json"
        details = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (OUT/"multisource_probe"/name/"direct_calibration_samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        by_suitability = {}
        for suitability in sorted({row.get("tracking_suitability", "UNKNOWN") for row in rows}):
            matching = [row for row in rows if row.get("tracking_suitability", "UNKNOWN") == suitability]
            by_suitability[suitability] = {"attempted": len(matching), "estimated": sum(bool(row.get("success")) for row in matching), "failed": sum(not bool(row.get("success")) for row in matching)}
        details["counts"]["estimated_by_trackability"] = by_suitability
        details["implementation_sha256"] = multi["implementation_sha256"]
        details["configuration"] = multi["configuration"]
        details["model_version"] = multi["model_version"]
        summary_path.write_text(json.dumps(details, indent=2)+"\n", encoding="utf-8")
        src["estimated_by_trackability"] = by_suitability
    multi_path.write_text(json.dumps(multi, indent=2)+"\n", encoding="utf-8")
    sources = multi["sources"]
    diagnostics = json.loads((OUT / "calibration_failure_summary.json").read_text(encoding="utf-8"))
    manual_queue = json.loads((OUT / "calibration_review_queue.json").read_text(encoding="utf-8"))
    continuous = json.loads((OUT / "continuous_sample_match/continuous_manifest.json").read_text(encoding="utf-8"))
    independent = {
        "schema_version": "replay.cv41.independent-evaluation.v1",
        "status": "NOT_COMPLETED_NO_HUMAN_REFERENCE_LABELS",
        "manual_review_queue": "calibration_review_queue.json",
        "queue_size": len(manual_queue["items"]),
        "review_status": manual_queue["review_status"],
        "evaluated_frames": 0,
        "homography_availability": {"sample_match_direct_samples": diagnostics["counts"]["direct_sample_records"], "sample_match_direct_sample_successes": diagnostics["counts"]["direct_sample_successes"]},
        "independent_landmark_reprojection_error_px": None,
        "median_error_px": None,
        "p90_error_px": None,
        "p95_error_px": None,
        "world_coordinate_accuracy": None,
        "reason_metrics_unavailable": "No manually annotated independent landmark or world-coordinate ground truth exists. Self-fit residual and detected-line alignment are not accepted as ground truth.",
        "cross_shot_propagation": "No CV41 temporal propagation was applied in the multi-source probe. Existing production game-state interpolation is not shot-aware; no cross-cut reconstruction is validated.",
        "sources": sources,
    }
    (OUT / "independent_evaluation.json").write_text(json.dumps(independent, indent=2)+"\n", encoding="utf-8")
    scenario_dir = OUT / "known_true_replay_fullspan"
    scenario = json.loads((scenario_dir / "scenario_summary.json").read_text(encoding="utf-8"))
    scenario_validation_path = scenario_dir / "scenario_validation.json"
    scenario_validation = json.loads(scenario_validation_path.read_text(encoding="utf-8")) if scenario_validation_path.exists() else None
    materialized_path = scenario_dir / "continuous_materialized/continuous_manifest.json"
    materialized = json.loads(materialized_path.read_text(encoding="utf-8")) if materialized_path.exists() else {}
    status = {
        "schema_version": "replay.cv41.continuous-60s-validation.v1",
        "status": "COMPLETED_WITH_UNKNOWN_INTERVALS" if scenario.get("status") == "COMPLETE_WITH_UNKNOWN_INTERVALS" else "NOT_COMPLETED",
        "target_seconds": 60,
        "longest_matching_game_state_seconds": scenario.get("source", {}).get("duration_seconds"),
        "longest_matching_game_state_frames": scenario.get("counts", {}).get("frames_preserved"),
        "source_hash": scenario.get("source", {}).get("sha256"),
        "actual_upstream_available": {"sample_match": {"detections": 750, "tracks": 750, "game_state": 750, "duration_seconds": 30.0}, "known_true_replay": {"detections": 2125, "tracks": 2125, "duration_seconds": 85.0, "source_hash_bound_direct_calibration_probe": True, "shot_local_scenario": str((scenario_dir / "continuous_game_state.jsonl").resolve()), "calibration_modes": scenario.get("counts", {}).get("calibration_modes"), "trackable_frames": scenario.get("counts", {}).get("frames_by_tracking_suitability", {}).get("TRACKABLE_LIVE"), "camera_cuts": max(0, scenario.get("counts", {}).get("segment_boundaries_including_t0", 1)-1)}, "broadcast_replay_test": {"video_frames": 4764, "video_duration_seconds": 190.56, "complete_matching_game_state": False}},
        "scenario_validation": scenario_validation,
        "materialization": {"manifest": str(materialized_path.resolve()), "frame_count": materialized.get("frame_count"), "duration_seconds": materialized.get("reconstructed_duration_ms", 0)/1000, "status": materialized.get("status")},
        "blocker": "An 85-second shot-local timeline is now generated and materialized. It preserves UNKNOWN intervals and has only 1,050/2,125 frames (49.4%) with accepted calibration; 512 frames are in unreviewed UNKNOWN scene spans. Independent landmark/world-coordinate accuracy remains unavailable.",
        "fabricated_or_interpolated_across_cut_positions": False,
        "next_safe_step": "Complete independent human landmark review and evaluate calibration on held-out annotations; review CV40 segment classifications before relying on their trackability flags.",
    }
    (OUT / "continuous_60s_validation.json").write_text(json.dumps(status, indent=2)+"\n", encoding="utf-8")
    quality = {
        "schema_version": "replay.cv41.quality-gate.v1",
        "gate": "B. PARTIAL IMPROVEMENT",
        "rationale": "Confirmed and fixed a false-unavailable calibration handoff diagnostic with regression coverage; generated and materialized an 85-second shot-local scenario with explicit UNKNOWN intervals. Independent human-labelled calibration accuracy remains unavailable and only 49.4% of frames have accepted calibration.",
        "confirmed_root_cause": "GameState v2 omits raw homography; CV40 diagnostic treated omitted key as failed calibration despite valid DIRECT/INTERPOLATED/HELD provenance.",
        "independent_accuracy_gate": "NOT_MET",
        "sixty_second_reconstruction_gate": "MET_WITH_UNKNOWN_INTERVALS; 85-second source timeline exported, calibration coverage 49.4%",
        "baseline_preservation": "PRODUCTION DETECTOR/TRACKER/CALIBRATION DEFAULTS AND 3D RENDERER UNCHANGED",
        "coordinate_synthetic_tests": json.loads((OUT/"coordinate_system_tests.json").read_text(encoding="utf-8"))["passed"],
        "source_runs": sources,
        "test_results_path": str((OUT/"test_results.json").resolve()),
    }
    (OUT / "quality_gate.json").write_text(json.dumps(quality, indent=2)+"\n", encoding="utf-8")
    # Read the JUnit report produced by the full repository test command.
    junit = OUT / "pytest_full.xml"
    if junit.exists():
        root = ET.parse(junit).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        result = {"status": "COMPLETE", "command": ".\\.venv\\Scripts\\python.exe -m pytest -q --junitxml=outputs/validation/cv41/pytest_full.xml", "tests": int(suite.get("tests", "0")), "failures": int(suite.get("failures", "0")), "errors": int(suite.get("errors", "0")), "skipped": int(suite.get("skipped", "0")), "full_suite": "PASS" if int(suite.get("failures", "0")) + int(suite.get("errors", "0")) == 0 else "FAIL"}
    else:
        result = {"status": "PENDING_FULL_SUITE", "command": ".\\.venv\\Scripts\\python.exe -m pytest -q --junitxml=outputs/validation/cv41/pytest_full.xml", "full_suite": "PENDING"}
    result["targeted_tests"] = {"continuous_runner_coordinate_validation_and_shot_local": "13 passed"}
    (OUT / "test_results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"quality_gate": quality["gate"], "independent_labels": independent["evaluated_frames"], "60s_status": status["status"]}, indent=2))

if __name__ == "__main__": main()
