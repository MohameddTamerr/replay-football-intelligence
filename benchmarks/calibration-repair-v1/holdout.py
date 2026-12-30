"""Run frozen Phase 1 calibration on preselected GSR verification clips."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASE1 = HERE.parent / "cv-baseline-v1"
sys.path[:0] = [str(ROOT), str(PHASE1)]

from profile_inputs import verify_packets
from runner import digest, git, load, media, sample_records, save
from replay.calibration.backends.learned_pitch_calibrator import LearnedPitchCalibrator
from replay.calibration.sequence_runner import CalibrationSequenceRunner
from replay.data.video_reader import VideoReader

HOLDOUT = ("SNGS-052", "SNGS-059")
ADDITIONAL_HOLDOUT = ("SNGS-027", "SNGS-089")
WEIGHTS = Path("models/calibration/yolo_pitch_detection.pt")
WORKER = Path("external/pitch_calibration_worker.py")
CALIBRATION_SOURCES = (
    WORKER,
    Path("replay/calibration/backends/learned_pitch_calibrator.py"),
    Path("replay/calibration/sequence_runner.py"),
    Path("replay/calibration/pitch_model.py"),
)


def prepare_clip(clip, dataset, output, calibration_hz, weights_sha):
    clip_source = dataset / "valid" / clip
    label_path = clip_source / "Labels-GameState.json"
    labels = load(label_path)
    info = labels["info"]
    if info["name"] != clip or info["version"] != "1.3":
        raise ValueError(f"Unexpected sequence metadata for {clip}")
    # Only names, dimensions, and time metadata are supplied to the video stage.
    metadata_labels = {"info": info, "images": labels["images"]}
    run = output / clip
    run.mkdir(parents=True, exist_ok=True)
    avi = run / "source.avi"
    meta_path = run / "source_metadata.json"
    cal_path = run / "outputs/validation/stage_02/calibration.json"
    manifest_path = run / "calibration_run.json"

    if not avi.exists():
        media(clip_source / info["im_dir"], avi, metadata_labels)
    aligned = verify_packets(clip_source, avi, metadata_labels)
    provenance = {
        "sequence": clip,
        "source_total_frames": int(info["seq_length"]),
        "source_fps": float(info["frame_rate"]),
        "source_avi_sha256": digest(avi),
        "labels_sha256": digest(label_path),
        "packet_alignment": aligned,
        "calibration_weights_sha256": weights_sha,
    }
    if meta_path.exists() and load(meta_path) != provenance:
        raise ValueError(f"Cached source metadata no longer matches {clip}")
    if not meta_path.exists():
        save(meta_path, provenance)

    if manifest_path.exists():
        if load(manifest_path)["stage_2_sha256"] != digest(cal_path):
            raise ValueError(f"Cached calibration changed for {clip}")
        print(f"{clip}: verified existing Stage 2 result.", flush=True)
        return

    calibrator = LearnedPitchCalibrator(
        calib_python_path=ROOT / "external/replay-calib/Scripts/python.exe",
        weights_path=ROOT / WEIGHTS,
        worker_script_path=ROOT / WORKER,
        device="cpu",
    )
    available, failure = calibrator.check_availability()
    if not available:
        raise RuntimeError(failure)
    print(f"{clip}: aligned {aligned['sha256_verified_jpeg_packets']} frames; running canonical CPU calibration.", flush=True)
    started = time.perf_counter()
    with VideoReader(avi) as reader:
        samples, metrics = CalibrationSequenceRunner(calibrator).calibrate_video(
            reader, target_fps=calibration_hz, interpolate_missing=True
        )
    step = max(1, round(provenance["source_fps"] / calibration_hz))
    if [sample.frame_id for sample in samples] != list(range(0, provenance["source_total_frames"], step)):
        raise ValueError(f"Stage 2 cadence differs from the locked policy for {clip}")
    if not any(sample.success for sample in samples):
        raise RuntimeError(f"No successful calibration on {clip}: {samples[0].failure_reason}")
    save(cal_path, sample_records(samples))
    save(manifest_path, {
        "device": "cpu",
        "source_metadata_sha256": digest(meta_path),
        "stage_2_sha256": digest(cal_path),
        "calibration_target_hz": calibration_hz,
        "sample_stride_frames": step,
        "seconds": time.perf_counter() - started,
        "stage_2_metrics": metrics,
    })
    print(f"{clip}: wrote {len(samples)} frozen Stage 2 samples.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "runs/dataset")
    parser.add_argument("--out", type=Path, default=HERE / "runs/holdout-base")
    parser.add_argument("--clip", action="append", choices=HOLDOUT + ADDITIONAL_HOLDOUT)
    args = parser.parse_args()
    args.dataset, args.out = args.dataset.resolve(), args.out.resolve()
    phase1 = load(PHASE1 / "runs/pilot-001/freeze.json")
    if git(ROOT, "rev-parse", "HEAD") != phase1["commit"]:
        raise ValueError("The checked-out baseline commit differs from the frozen pilot")
    if git(ROOT, "diff", "HEAD", "--name-only", "--", *(str(path) for path in CALIBRATION_SOURCES)):
        raise ValueError("Calibration source differs from the frozen Phase 1 commit")
    weights_sha = digest(ROOT / WEIGHTS)
    if weights_sha != phase1["sha256"][WEIGHTS.as_posix()]:
        raise ValueError("Calibration weights differ from the frozen Phase 1 run")
    clips = args.clip or HOLDOUT
    if len(set(clips)) != len(clips):
        parser.error("Each clip may be selected only once")
    os.chdir(ROOT)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for clip in clips:
        prepare_clip(clip, args.dataset, args.out, phase1["config"]["calibration_hz"], weights_sha)


if __name__ == "__main__":
    main()
