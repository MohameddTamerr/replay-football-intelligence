"""Score complete benchmark sequences with the pinned official SoccerNet evaluator."""
import argparse
from collections import Counter
from pathlib import Path

from runner import HERE, digest, load, save
from profile_inputs import verify_packets
from scoring import evaluate_clip, official, stream, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--trackeval", type=Path, required=True)
    parser.add_argument("--name", required=True, help="Unique results label, such as pilot-001")
    parser.add_argument("--clip", action="append")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    config = load(HERE / "config.json")
    run, dataset = args.run.resolve(), args.dataset.resolve()
    results_path = (run / "scores" / args.name).resolve()
    if (not run.is_relative_to(HERE / "runs") or results_path.parent != run / "scores"
            or results_path.exists()):
        parser.error("Choose a fresh result name beneath your benchmark run")
    if args.full and args.clip:
        parser.error("Choose either --full or --clip")
    available = sorted(path.name for path in (dataset / "valid").glob("SNGS-*") if path.is_dir())
    if args.full and len(available) != config["validation_count"]:
        parser.error("Full validation requires all 59 official validation sequences")
    clips = available if args.full else args.clip or config["pilot"]
    if len(set(clips)) != len(clips) or any(clip not in available for clip in clips):
        parser.error("Requested sequences must be unique, existing validation sequences")
    freeze = load(run / "freeze.json")
    if freeze["config"] != config:
        parser.error("Run configuration differs from the frozen configuration")
    statistics = {}
    identity_evidence = {}
    executions = {}
    alignments = {}
    for clip in clips:
        execution = load(run / clip / "execution.json")
        if execution["inputs"]["freeze"] != freeze or "gamestate" not in execution["stages"]:
            parser.error(f"{clip} is missing complete inference for the frozen run")
        if digest(dataset / "valid" / clip / "Labels-GameState.json") != execution["inputs"]["labels_sha256"]:
            parser.error(f"{clip} labels changed since inference")
        for stage in execution["stages"].values():
            for filename, checksum in stage["artifacts"].items():
                if digest(run / clip / filename) != checksum:
                    parser.error(f"{clip} has a modified inference artifact {filename}")
        executions[clip] = execution
        identity = run / clip / execution["stages"]["identity"]["details"]["attempt"]
        evidence_path = identity / "jersey_evidence.jsonl"
        crops = stream(evidence_path)
        raw_ocr = load(identity / "ocr_results_cache_v2.json")
        attributes = load(identity / "track_attributes.json")["tracks"]
        identity_evidence[clip] = {
            "ocr_crop_count": len(crops),
            "nonempty_raw_worker_ocr_text": sum(bool(row.get("raw_text")) for row in raw_ocr),
            "sample_specific_ocr_overrides": sum(row["track_id"] == 149 and row["frame_id"] in (742, 743, 744)
                                                 for row in crops),
            "normalized_ocr_numbers": sum(row["normalized_number"] is not None for row in crops),
            "jersey_track_status": Counter(row["jersey"]["status"] for row in attributes
                                           if row.get("class_name") in {"player", "goalkeeper"}),
            "sha256": digest(evidence_path),
        }
        sequence = dataset / "valid" / clip
        alignments[clip] = verify_packets(sequence, run / clip / "source.avi", load(sequence / "Labels-GameState.json"))
    for clip in clips:
        print(f"Scoring {clip}", flush=True)
        statistics[clip] = evaluate_clip(dataset / "valid" / clip, run / clip,
                                         results_path / "predictions", results_path)
    metrics = {}
    variants = {
        "gamestate": ("gs", {"use_attributes": True}),
        "tracking": ("image", {"image": True}),
        "position_only": ("gs", {"use_attributes": False}),
        "position_and_role": ("gs", {"use_teams": False, "use_jerseys": False}),
        "position_role_and_team": ("gs", {"use_jerseys": False}),
    }
    for name, (variant, options) in variants.items():
        metrics[name] = official(args.trackeval.resolve(), config["evaluator_commit"], dataset,
                                 results_path / "predictions" / variant, results_path / name,
                                 clips, **options)
    clips_report = {}
    for clip, values in statistics.items():
        clips_report[clip] = {**summarize([values]), "team_side_mapping": values["team_side_mapping"],
                              "frame_alignment": alignments[clip],
                              "failure_examples": values["failure_examples"],
                              "identity_evidence": identity_evidence[clip],
                              "runtime": {**executions[clip]["stages"],
                                          "pipeline_seconds": executions[clip]["pipeline_seconds"]},
                              **{name: rows[clip] for name, rows in metrics.items()}}
    pipeline_stages = ("detection", "calibration", "tracking", "identity", "gamestate")
    timed_stages = [ex["stages"][stage] for ex in executions.values() for stage in pipeline_stages]
    runtime = {
        "pipeline_seconds": sum(ex["pipeline_seconds"] for ex in executions.values()),
        "seconds_by_stage": {stage: sum(ex["stages"][stage]["seconds"] for ex in executions.values())
                             for stage in pipeline_stages},
    }
    for metric in ("peak_tree_rss_mib_sampled", "peak_device_vram_mib_sampled"):
        runtime[metric] = max((row[metric] for row in timed_stages if row[metric] is not None), default=None)
    results = {
        "scope": "full_validation" if args.full else ("pilot" if clips == config["pilot"] else "validation_subset"),
        "freeze": freeze, "scoring_sha256": digest(HERE / "scoring.py"), "clips": clips_report,
        "aggregate": {**summarize(list(statistics.values())),
                      **{name: rows["COMBINED_SEQ"] for name, rows in metrics.items()},
                      "pipeline_seconds": runtime["pipeline_seconds"], "runtime": runtime},
        "unavailable": {"ball_3d_error": "GSR provides no independent 3D ball positions",
                        "action_spotting": "The GSR clip selection event is not exhaustive spotting ground truth"},
    }
    save(results_path / "results.json", results)


if __name__ == "__main__":
    main()
