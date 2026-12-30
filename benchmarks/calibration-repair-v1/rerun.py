"""Rerun and score the unchanged five-clip Phase 1 pilot with explicit calibration."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASE1 = HERE.with_name("cv-baseline-v1")
sys.path.insert(0, str(PHASE1))

from runner import digest, git, load, save, timed
from profile_inputs import verify_packets
from scoring import evaluate_clip, official, stream, summarize
from replay.calibration.explicit_timeline import explicit_calibration_index
from replay.data.video_reader import VideoReader
from replay.gamestate.reconstructor import GameStateReconstructor
from replay.identity.pipeline import IdentityPipeline
from replay.tracking import BallTracker, IdentityAwareTracker, ReIDFeatureExtractor, TrackingSequenceRunner

CALIBRATION = Path("outputs/validation/stage_02/calibration.json")
DETECTIONS = Path("outputs/sample_match/detections/detections.jsonl")
TRACKS = Path("outputs/sample_match/tracking/tracks.jsonl")
TRACKLETS = TRACKS.with_name("tracklets.json")
TRACKING_RUN = TRACKS.with_name("tracking_run.json")
REID_CACHE = TRACKS.with_name("osnet_msmt17_embeddings_cache.npz")
ATTRIBUTES = Path("outputs/sample_match/identity/track_attributes.json")
GAMESTATE = Path("outputs/sample_match/gamestate/game_state.jsonl")
APPROVALS = [Path(f"outputs/validation/{stage}/validation.json") for stage in ("stage_02", "stage_04")]


def frozen_artifact(source, state, stage, relative):
    expected = next((sha for name, sha in state["stages"][stage]["artifacts"].items()
                     if Path(name.replace(chr(92), "/")) == relative), None)
    path = source / relative
    if expected is None or digest(path) != expected:
        raise ValueError(f"Frozen {stage} artifact no longer matches its checksum: {path}")
    return expected


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def verify_reid(source, detection_sha, video_sha, weights_sha):
    """Validate parent lineage and ID coverage before trusting the local Phase 1 cache."""
    run = load(source / TRACKING_RUN)
    detector = load(source / DETECTIONS.with_name("detection_run.json"))
    if (run["tracker_backend"] != "identity_aware_tracker" or "OSNet MSMT17" not in run["reid_backend"]
            or run["source_detections_sha256"] != detection_sha):
        raise ValueError("The frozen tracking manifest does not match the OSNet cache inputs")
    if detector["source_video_sha256"] != video_sha or detector["weights_sha256"] != weights_sha:
        raise ValueError("The frozen detector manifest does not match the video or weights")
    ids = [str(det["detection_id"]) for frame in stream(source / DETECTIONS)
           for det in frame["detections"] if det["class_name"] != "ball"]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate detection IDs prevent verifying the OSNet cache")
    # This locally produced NumPy archive stores detection IDs as an object array.
    with np.load(source / REID_CACHE, allow_pickle=True) as cache:
        if (cache["detection_ids"].tolist() != ids or cache["embeddings"].shape != (len(ids), 512)
                or cache["kit_descriptors"].shape != (len(ids), 32)
                or not np.isfinite(cache["embeddings"]).all() or not np.isfinite(cache["kit_descriptors"]).all()):
            raise ValueError("OSNet cache IDs or features differ from the frozen detection stream")
    return digest(source / REID_CACHE)


def step(run, state, name, action, artifacts):
    previous = state["stages"].get(name)
    if previous is not None:
        for relative in artifacts:
            if digest(run / relative) != previous["artifacts"][relative.as_posix()]:
                raise ValueError(f"Completed {name} artifact has changed: {run / relative}")
        return
    print(f"{run.name} {name}", flush=True)
    details, elapsed = timed(action)
    state["stages"][name] = {**elapsed, "details": details, "artifacts": {
        relative.as_posix(): digest(run / relative) for relative in artifacts}}
    save(run / "execution.json", state)


def execute_clip(clip, args, provenance):
    source, run = args.baseline / clip, args.run / clip
    candidate = args.candidate / f"{clip}.json"
    labels_path = args.dataset / "valid" / clip / "Labels-GameState.json"
    original = load(source / "execution.json")
    label_sha = digest(labels_path)
    if original["inputs"]["freeze"] != provenance["freeze"] or original["inputs"]["labels_sha256"] != label_sha:
        raise ValueError(f"Phase 1 source or labels differ from the frozen pilot for {clip}")
    info = load(labels_path)["info"]
    count, fps = info["seq_length"], info["frame_rate"]
    rows = load(candidate)
    if explicit_calibration_index(rows, count) is None or any(
        row["timestamp_ms"] != round(i * 1000 / fps) for i, row in enumerate(rows)
    ):
        raise ValueError(f"Candidate timeline is absent or does not align with the video for {clip}")

    frozen = {
        "video": frozen_artifact(source, original, "input", Path("source.avi")),
        "detection": frozen_artifact(source, original, "detection", DETECTIONS),
        "detection_run": frozen_artifact(source, original, "detection", DETECTIONS.with_name("detection_run.json")),
        "calibration": frozen_artifact(source, original, "calibration", CALIBRATION),
        "tracks": frozen_artifact(source, original, "tracking", TRACKS),
        "tracklets": frozen_artifact(source, original, "tracking", TRACKLETS),
        "tracking_run": frozen_artifact(source, original, "tracking", TRACKING_RUN),
        "attributes": frozen_artifact(source, original, "identity", ATTRIBUTES),
    }
    if args.mode == "full":
        frozen["reid"] = verify_reid(source, frozen["detection"], frozen["video"],
                                     provenance["freeze"]["sha256"]["models/detection/yolo_football_player_detection.pt"])

    inputs = {"mode": args.mode, "labels_sha256": label_sha, "baseline_artifacts": frozen,
              "candidate_calibration_sha256": digest(candidate), "provenance": provenance}
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / "execution.json"
    state = load(state_path) if state_path.exists() else {"inputs": inputs, "stages": {}}
    if state["inputs"] != inputs:
        raise ValueError(f"Run {run} was initialized with different inputs. Select a fresh directory.")

    reused = [Path("source.avi"), DETECTIONS, DETECTIONS.with_name("detection_run.json")]
    if args.mode == "full":
        reused.append(REID_CACHE)
    else:
        reused.extend([TRACKS, TRACKLETS, TRACKING_RUN, ATTRIBUTES])

    def stage_inputs():
        for relative in reused:
            copy(source / relative, run / relative)
        copy(candidate, run / CALIBRATION)
        for relative in APPROVALS:
            approval = ROOT / relative
            if digest(approval) != provenance["freeze"]["sha256"][relative.as_posix()]:
                raise ValueError(f"Backend approval record differs from Phase 1: {approval}")
            copy(approval, run / relative)
        return {"reused": [path.as_posix() for path in reused]}

    step(run, state, "inputs", stage_inputs, [*reused, CALIBRATION, *APPROVALS])

    def track():
        engine = TrackingSequenceRunner(
            human_tracker=IdentityAwareTracker(calibration_path=run / CALIBRATION),
            ball_tracker=BallTracker(), reid_extractor=ReIDFeatureExtractor(model_family="osnet"),
        )
        with VideoReader(run / "source.avi") as reader:
            engine.run_tracking(reader, run / DETECTIONS, run / "outputs")
        return {"reid_cache_sha256": digest(run / REID_CACHE), "reused_reid_cache": True}

    def identify():
        attempt = run / ATTRIBUTES.parent / "attempts" / str(time.time_ns())
        IdentityPipeline(str(run / "source.avi"), str(run / TRACKS), str(run / TRACKLETS),
                         output_dir=str(attempt), max_crops_per_track=provenance["freeze"]["config"]["jersey_crops"]
                         ).run()
        copy(attempt / ATTRIBUTES.name, run / ATTRIBUTES)
        return {"attempt": attempt.relative_to(run).as_posix()}

    def reconstruct():
        result = GameStateReconstructor().reconstruct_game_state(
            run / TRACKS, run / TRACKLETS, run / ATTRIBUTES, run / CALIBRATION,
            (run / GAMESTATE).parent, total_frames=count, fps=fps,
        )
        return result["run_manifest"]["runtime_performance"]

    if args.mode == "full":
        step(run, state, "tracking", track, [TRACKS, TRACKLETS, TRACKING_RUN])
        step(run, state, "identity", identify, [ATTRIBUTES])
    step(run, state, "gamestate", reconstruct, [GAMESTATE, GAMESTATE.with_name("game_state_run.json")])
    return state


def score(args, clips, states, provenance):
    scores = args.run / "scores"
    predictions = scores / "predictions"
    result_path = scores / "results.json"
    if result_path.exists():
        previous = load(result_path)
        if previous["provenance"] != provenance or list(previous["clips"]) != clips:
            raise ValueError("This run already has scores for different inputs. Select a fresh run directory.")
        print(f"Verified existing scores at {result_path}", flush=True)
        return
    statistics, alignment = {}, {}
    for clip in clips:
        print(f"Scoring {clip}", flush=True)
        sequence = args.dataset / "valid" / clip
        run = args.run / clip
        alignment[clip] = verify_packets(sequence, run / "source.avi", load(sequence / "Labels-GameState.json"))
        statistics[clip] = evaluate_clip(sequence, run, predictions, scores)
    commit = provenance["freeze"]["config"]["evaluator_commit"]
    gs = official(args.trackeval, commit, args.dataset, predictions / "gs", scores / "gamestate", clips)
    tracking = official(args.trackeval, commit, args.dataset, predictions / "image", scores / "tracking", clips, image=True)
    save(result_path, {
        "scope": "phase2a_calibration_only_tracking_and_identity_frozen" if args.mode == "fixed-tracks"
                 else "phase2a_recomputed_tracking_and_identity",
        "provenance": provenance,
        "clips": {clip: {**summarize([statistics[clip]]), "frame_alignment": alignment[clip],
                         "failure_examples": statistics[clip]["failure_examples"], "gamestate": gs[clip],
                         "tracking": tracking[clip], "runtime": states[clip]["stages"]} for clip in clips},
        "aggregate": {**summarize(list(statistics.values())), "gamestate": gs["COMBINED_SEQ"],
                      "tracking": tracking["COMBINED_SEQ"]},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    baseline_runs = PHASE1 / "runs"
    parser.add_argument("--mode", choices=["full", "fixed-tracks"], default="full")
    parser.add_argument("--run", type=Path, help="Isolated run under Phase 2 runs")
    parser.add_argument("--baseline", type=Path, default=baseline_runs / "pilot-001")
    parser.add_argument("--dataset", type=Path, default=baseline_runs / "dataset")
    parser.add_argument("--trackeval", type=Path, default=baseline_runs / "sn-trackeval")
    parser.add_argument("--candidate", type=Path, default=HERE / "runs/candidate-calibration")
    parser.add_argument("--clip", action="append", help="Optionally select a subset of the frozen five clips")
    args = parser.parse_args()

    args.run = (args.run or HERE / "runs" / f"rerun-{args.mode}").resolve()
    for name in ("baseline", "dataset", "trackeval", "candidate"):
        setattr(args, name, getattr(args, name).resolve())
    runs = (HERE / "runs").resolve()
    if (args.run == runs or not args.run.is_relative_to(runs)
            or any(args.run == path or args.run.is_relative_to(path) or path.is_relative_to(args.run)
                   for path in (args.baseline, args.dataset, args.trackeval, args.candidate))):
        parser.error("Run must be a separate Phase 2 directory with no overlap with inputs")

    freeze = load(args.baseline / "freeze.json")
    config = load(PHASE1 / "config.json")
    if freeze["config"] != config or freeze["commit"] != config["baseline_commit"] or git(ROOT, "rev-parse", "HEAD") != freeze["commit"]:
        parser.error("Frozen Phase 1 configuration or workspace commit mismatch")
    if freeze.get("worker_override_variables", []) != sorted(name for name in os.environ if name.startswith("REPLAY_")):
        parser.error("Worker override variables differ from the frozen input run")
    for relative, expected in freeze["sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Frozen weight or configuration has changed: {relative}")
    for relative, expected in freeze["benchmark_code_sha256"].items():
        if digest(PHASE1 / relative) != expected:
            raise ValueError(f"Phase 1 benchmark source changed: {relative}")

    implementation = [Path(__file__), PHASE1 / "scoring.py",
                      ROOT / "replay/calibration/explicit_timeline.py",
                      ROOT / "replay/calibration/shot_local_orientation.py",
                      ROOT / "replay/gamestate/reconstructor.py",
                      ROOT / "replay/tracking/identity_tracker.py",
                      ROOT / "replay/tracking/pitch_gating.py"]
    provenance = {"freeze": freeze, "sha256": {
        path.relative_to(ROOT).as_posix(): digest(path) for path in implementation},
        "cache_lineage": "Local Phase 1 OSNet archive matched to verified source video and detection manifest; archive has no embedded weight digest."}
    clips = args.clip or config["pilot"]
    if len(set(clips)) != len(clips) or not set(clips) <= set(config["pilot"]):
        parser.error("Requested clips must be unique members of the frozen pilot")

    os.chdir(ROOT)
    states = {clip: execute_clip(clip, args, provenance) for clip in clips}
    score(args, clips, states, provenance)


if __name__ == "__main__":
    main()
