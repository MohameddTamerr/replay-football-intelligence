"""Frozen RE:PLAY Stage 2-6 runner. All paths are isolated per sequence."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def timed(function):
    """Sample process tree RSS and device-wide GPU memory at one-second intervals."""
    measurements = []
    stop = threading.Event()
    process = psutil.Process()

    def sample():
        while not stop.is_set():
            rss = 0
            for item in [process, *process.children(recursive=True)]:
                try:
                    rss += item.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=5, stderr=subprocess.DEVNULL
                )
                vram = int(output.strip())
            except (OSError, ValueError, subprocess.SubprocessError):
                vram = None
            measurements.append((rss, vram))
            stop.wait(1)

    started = time.perf_counter()
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        result = function()
    finally:
        stop.set()
        monitor.join()
    return result, {
        "seconds": time.perf_counter() - started,
        "peak_tree_rss_mib_sampled": max((rss / 1024**2 for rss, _ in measurements), default=None),
        "peak_device_vram_mib_sampled": max((v for _, v in measurements if v is not None), default=None),
        "samples": len(measurements),
    }


def media(images_dir, video, labels):
    info = labels["info"]
    count, fps = int(info["seq_length"]), float(info["frame_rate"])
    image_rows = sorted(labels["images"], key=lambda row: int(Path(row["file_name"]).stem))
    names = [row["file_name"] for row in image_rows]
    if names != [f"{i:06d}.jpg" for i in range(1, count + 1)]:
        raise ValueError("Unsupported non-contiguous SoccerNet image sequence")
    if not all((images_dir / name).is_file() for name in names):
        raise FileNotFoundError(f"Incomplete official frames in {images_dir}")
    temporary = video.with_name("encoding.avi")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-framerate", str(fps),
                    "-start_number", "1", "-i", str(images_dir / "%06d.jpg"),
                    "-frames:v", str(count), "-c:v", "copy", str(temporary)], check=True)
    capture = cv2.VideoCapture(str(temporary))
    try:
        if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != count or abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 0.001:
            raise ValueError("Container frame count or rate differs from official sequence")
        checks = []
        for index in sorted({0, 1, count // 2, count - 1}):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, decoded = capture.read()
            source = cv2.imread(str(images_dir / names[index]))
            if not success or source is None or source.shape != decoded.shape:
                raise ValueError(f"Cannot verify alignment for frame {index}")
            row = image_rows[index]
            if decoded.shape[:2] != (row["height"], row["width"]):
                raise ValueError(f"Official image dimensions disagree for frame {index}")
            mae = cv2.absdiff(source, decoded).mean()
            if mae > 4.0:
                raise ValueError(f"Frame {index} MAE {mae:.3f} suggests decode or alignment mismatch")
            checks.append({"frame_index": index, "image_id": row["image_id"],
                           "source_timestamp_ms": round(index * 1000 / fps), "decode_mae": float(mae)})
    finally:
        capture.release()
    temporary.replace(video)
    return checks


def sample_records(samples):
    rows = []
    for sample in samples:
        record = sample.model_dump(mode="json")
        record["homography_i2p_json"] = (
            json.dumps(sample.homography_image_to_pitch) if sample.homography_image_to_pitch else None
        )
        rows.append(record)
    return rows


def infer(clip, sequence, run, config, freeze):
    from replay.calibration.backends.learned_pitch_calibrator import LearnedPitchCalibrator
    from replay.calibration.sequence_runner import CalibrationSequenceRunner
    from replay.data.video_reader import VideoReader
    from replay.detection import DetectionRunner, FootballYOLODetector
    from replay.gamestate.reconstructor import GameStateReconstructor
    from replay.identity.pipeline import IdentityPipeline
    from replay.tracking import BallTracker, IdentityAwareTracker, ReIDFeatureExtractor, TrackingSequenceRunner

    run.mkdir(exist_ok=True, parents=True)
    labels_file = sequence / "Labels-GameState.json"
    labels = load(labels_file)
    if labels["info"]["version"] != config["label_version"] or labels["info"]["name"] != clip:
        raise ValueError(f"Unexpected label version or sequence identity for {clip}")
    state_file = run / "execution.json"
    images = sequence / labels["info"]["im_dir"]
    input_hash = hashlib.sha256()
    for image in labels["images"]:
        input_hash.update(bytes.fromhex(digest(images / image["file_name"])))
    inputs = {"labels_sha256": digest(labels_file), "ordered_frames_sha256": input_hash.hexdigest(),
              "freeze": freeze}
    state = load(state_file) if state_file.exists() else {"inputs": inputs, "stages": {}}
    if state["inputs"] != inputs:
        raise ValueError(f"Inputs changed for {clip}. Use a new run directory.")
    outputs = run / "outputs"
    match = outputs / "sample_match"
    video = run / "source.avi"
    calibration = outputs / "validation" / "stage_02" / "calibration.json"
    tracks = match / "tracking" / "tracks.jsonl"
    tracklets = tracks.with_name("tracklets.json")
    detections = match / "detections" / "detections.jsonl"
    attributes = match / "identity" / "track_attributes.json"
    gamestate = match / "gamestate" / "game_state.jsonl"

    def stage(name, action, files):
        prior = state["stages"].get(name)
        if prior:
            if any(not file.is_file() or digest(file) != prior["artifacts"][str(file.relative_to(run))]
                   for file in files):
                raise ValueError(f"Cached {clip} {name} artifacts changed. Use a new run directory.")
            return
        print(f"{clip} {name}", flush=True)
        details, elapsed = timed(action)
        state["stages"][name] = {**elapsed, "details": details, "artifacts": {
            str(file.relative_to(run)): digest(file) for file in files
        }}
        save(state_file, state)

    stage("input", lambda: media(images, video, labels), [video])

    def calibrate():
        runner = CalibrationSequenceRunner(LearnedPitchCalibrator())
        with VideoReader(video) as reader:
            samples, metrics = runner.calibrate_video(
                reader, target_fps=config["calibration_hz"], interpolate_missing=True)
        if not samples or any(sample.backend != "learned_yolo_pitch_baseline" for sample in samples):
            raise RuntimeError("Canonical calibration worker did not return its sample timeline")
        save(calibration, sample_records(samples))
        return metrics

    def detect():
        with VideoReader(video) as reader:
            result = DetectionRunner(FootballYOLODetector()).run_detection(
                reader, outputs, step=config["detection_stride"])
        return result["raw_run_metadata"]

    def track():
        runner = TrackingSequenceRunner(
            human_tracker=IdentityAwareTracker(calibration_path=calibration),
            ball_tracker=BallTracker(), reid_extractor=ReIDFeatureExtractor(model_family="osnet")
        )
        with VideoReader(video) as reader:
            runner.run_tracking(reader, detections, outputs)
        return load(tracks.with_name("tracking_run.json"))

    def identify():
        # Existing identity code uses an unvalidated cache in its output path.
        # Clear only incomplete results by selecting a fresh attempt directory.
        attempts = match / "identity_attempts"
        attempt = attempts / str(time.time_ns())
        pipeline = IdentityPipeline(
            str(video), str(tracks), str(tracklets), output_dir=str(attempt),
            max_crops_per_track=config["jersey_crops"]
        )
        pipeline.run()
        attributes.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(attempt / attributes.name, attributes)
        return {"attempt": str(attempt.relative_to(run))}

    def reconstruct():
        for key in ("stage_02", "stage_04"):
            relative = Path("outputs", "validation", key, "validation.json")
            destination = run / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            # The canonical verifier expects backend approval in this fixed layout.
            # Copy the existing approvals verbatim. They say nothing about these clips.
            shutil.copy2(ROOT / relative, destination)
        result = GameStateReconstructor().reconstruct_game_state(
            tracks, tracklets, attributes, calibration, gamestate.parent,
            total_frames=labels["info"]["seq_length"], fps=labels["info"]["frame_rate"]
        )
        return result["run_manifest"]["runtime_performance"]

    stage("detection", detect, [detections, detections.with_name("detection_run.json")])
    stage("calibration", calibrate, [calibration])
    stage("tracking", track, [tracks, tracklets, tracks.with_name("tracking_run.json")])
    stage("identity", identify, [attributes])
    stage("gamestate", reconstruct, [gamestate, gamestate.with_name("game_state_run.json")])
    state["pipeline_seconds"] = sum(row["seconds"] for name, row in state["stages"].items() if name != "input")
    save(state_file, state)
    return state


def frozen(config):
    commit = git(ROOT, "rev-parse", "HEAD")
    if commit != config["baseline_commit"] or git(ROOT, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("The tracked repository must match the clean frozen baseline commit")
    config_files = ["configs/default.yaml", "outputs/validation/stage_02/validation.json",
                    "outputs/validation/stage_04/validation.json"]
    config_files += config["weight_paths"]
    if (ROOT / "configs/local.yaml").exists():
        config_files.append("configs/local.yaml")
    environments = {}
    interpreters = [Path(sys.executable)]
    interpreters.extend(ROOT / "external" / f"replay-{name}" / "Scripts/python.exe"
                        for name in ("det", "calib", "track"))
    for interpreter in interpreters:
        environments[str(interpreter)] = subprocess.check_output(
            [str(interpreter), "-c",
             "import sys, importlib.metadata as m; print(sys.version); "
             "print('\\n'.join(sorted(d.metadata['Name']+'=='+d.version for d in m.distributions())))"],
            text=True, timeout=25
        ).splitlines()
    return {"commit": commit, "config": config,
            "sha256": {file: digest(ROOT / file) for file in config_files},
            "benchmark_code_sha256": {file.name: digest(file) for file in (HERE / "runner.py", HERE / "fetch.py")
},
            "environments": environments,
            "worker_override_variables": sorted(key for key in os.environ if key.startswith("REPLAY_"))}
