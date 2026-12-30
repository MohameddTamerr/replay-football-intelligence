"""Prepare the locked Phase 2B input cohort without inspecting calibration errors."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASE1 = HERE.parent / "cv-baseline-v1"
PHASE2A = HERE.parent / "calibration-repair-v1"
sys.path[:0] = [str(ROOT), str(PHASE1), str(PHASE2A)]

from fetch import REVISION
from holdout import CALIBRATION_SOURCES, WEIGHTS, prepare_clip
from runner import digest, git, load, save
from replay.broadcast.shot_detector import detect_camera_cuts
from replay.calibration.shot_local_orientation import resolve_timeline

LOCKED = ("SNGS-025", "SNGS-050", "SNGS-086")


def wait_for_packets(dataset: Path, clip: str, timeout: float) -> None:
    directory = dataset / "valid" / clip
    deadline = time.monotonic() + timeout
    while True:
        label_path = directory / "Labels-GameState.json"
        if label_path.exists():
            labels = load(label_path)
            image_root = directory / labels["info"]["im_dir"]
            if len(labels["images"]) == 750 and all((image_root / row["file_name"]).is_file()
                                                   for row in labels["images"]):
                return
        if time.monotonic() >= deadline:
            raise FileNotFoundError(f"Incomplete pinned archive extraction for {clip}")
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="append", choices=LOCKED)
    parser.add_argument("--wait-for-packets", type=float, default=0, metavar="SECONDS")
    args = parser.parse_args()
    clips = tuple(args.clip or LOCKED)
    if len(set(clips)) != len(clips):
        parser.error("Each locked clip may be selected once")
    os.chdir(ROOT)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    runs = HERE / "runs"
    dataset, input_root, output_root = (runs / name for name in ("dataset", "input", "phase2a"))
    phase1 = load(PHASE1 / "runs/pilot-001/freeze.json")
    phase2a = load(PHASE2A / "runs/release-producer-verification.json")
    producer = ROOT / "replay/calibration/shot_local_orientation.py"
    if git(ROOT, "rev-parse", "HEAD") != phase1["commit"]:
        raise ValueError("The checked-out baseline differs from the frozen pilot")
    if git(ROOT, "diff", "HEAD", "--name-only", "--", *(str(path) for path in CALIBRATION_SOURCES)):
        raise ValueError("Canonical calibration sources differ from Phase 1")
    weights_sha = digest(ROOT / WEIGHTS)
    if weights_sha != phase1["sha256"][WEIGHTS.as_posix()]:
        raise ValueError("Calibration weights differ from Phase 1")
    producer_sha = digest(producer)
    if producer_sha != phase2a["release_producer_sha256"]:
        raise ValueError("Phase 2A producer hash differs from its released benchmark")
    declaration = {
        "clips": list(LOCKED), "archive": "SoccerNet/SN-GSR-2024 valid.zip", "revision": REVISION,
        "stage2_commit": phase1["commit"], "stage2_weights_sha256": weights_sha,
        "phase2a_producer_sha256": producer_sha,
        "split_policy": "Fixed before Phase 2B calibration or positional error inspection",
        "commands": [
            ".venv/Scripts/python.exe benchmarks/cv-baseline-v1/fetch.py "
            "benchmarks/calibration-verification-v1/runs/dataset --clips " + " ".join(LOCKED),
            ".venv/Scripts/python.exe benchmarks/calibration-verification-v1/input.py",
        ],
    }
    split_file = runs / "input-lock.json"
    if split_file.exists():
        if load(split_file) != declaration:
            raise ValueError("Locked evaluation declaration differs")
    else:
        save(split_file, declaration)

    for clip in clips:
        wait_for_packets(dataset, clip, args.wait_for_packets)
        prepare_clip(clip, dataset, input_root, phase1["config"]["calibration_hz"], weights_sha)
        source = input_root / clip
        video = source / "source.avi"
        samples_path = source / "outputs/validation/stage_02/calibration.json"
        metadata = load(source / "source_metadata.json")
        output = output_root / f"{clip}.json"
        manifest_path = output.with_suffix(".input.json")
        provenance = {"clip": clip, "source_avi_sha256": digest(video),
                      "sparse_calibration_sha256": digest(samples_path),
                      "phase2a_producer_sha256": producer_sha,
                      "input_lock_sha256": digest(split_file)}
        if manifest_path.exists():
            prior = load(manifest_path)
            if prior["inputs"] != provenance or prior["timeline_sha256"] != digest(output):
                raise ValueError(f"Existing Phase 2A timeline does not match locked inputs for {clip}")
            print(f"{clip}: verified existing Phase 2A timeline.", flush=True)
            continue
        if output.exists():
            raise FileExistsError(output)
        started = time.perf_counter()
        cuts = sorted({cut.frame_id for cut in detect_camera_cuts(video)[0]})
        samples = load(samples_path)
        rows, diagnostics = resolve_timeline(video, samples, metadata["source_total_frames"],
                                             metadata["source_fps"], cuts)
        save(output, rows)
        save(manifest_path, {"inputs": provenance, "timeline_sha256": digest(output),
                             "seconds": time.perf_counter() - started,
                             "diagnostics": diagnostics, "packet_alignment": metadata["packet_alignment"]})
        print(f"{clip}: Phase 2A timeline ready.", flush=True)


if __name__ == "__main__":
    main()
