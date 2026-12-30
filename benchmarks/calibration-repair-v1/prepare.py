"""Prepare label-free candidate calibration from frozen learned calibration and video."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/cv-baseline-v1"))

from runner import load, save
from replay.broadcast.shot_detector import detect_camera_cuts
from replay.calibration.shot_local_orientation import resolve_timeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=ROOT / "benchmarks/cv-baseline-v1/runs/pilot-001")
    parser.add_argument("--out", type=Path, default=HERE / "runs/candidate-calibration")
    parser.add_argument("--clip", action="append")
    parser.add_argument("--cuts", type=Path, default=HERE / "runs/cuts")
    args = parser.parse_args()
    clips = args.clip or load(ROOT / "benchmarks/cv-baseline-v1/config.json")["pilot"]
    for clip in clips:
        print(clip, flush=True)
        source = args.source_run / clip
        output = args.out / (clip + ".json")
        if output.exists():
            raise FileExistsError(output)
        video = source / "source.avi"
        samples = load(source / "outputs/validation/stage_02/calibration.json")
        metadata_path = source / "outputs/sample_match/detections/detection_run.json"
        info = load(metadata_path if metadata_path.exists() else source / "source_metadata.json")
        cut_file = args.cuts / (clip + ".json")
        frames, fps = int(info["source_total_frames"]), float(info["source_fps"])
        cuts = load(cut_file) if cut_file.exists() else [cut.frame_id for cut in detect_camera_cuts(video)[0]]
        rows, diagnostics = resolve_timeline(video, samples, frames, fps, cuts)
        save(output.with_suffix(".diagnostics.json"), diagnostics)
        save(output, rows)
