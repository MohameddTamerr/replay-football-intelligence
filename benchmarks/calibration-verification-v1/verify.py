"""Generate Phase 2B timelines from cached video and sparse direct outputs."""
import argparse
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cv-baseline-v1"))
from runner import digest, load, save
from replay.broadcast.shot_detector import detect_camera_cuts
from replay.calibration.geometry_verification import resolve
from replay.calibration.explicit_timeline import explicit_calibration_index

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=["development", "locked"], default="development")
    parser.add_argument("--out", type=Path, default=HERE / "runs/candidate-with-prior")
    args = parser.parse_args()
    phase1 = HERE.parent / "cv-baseline-v1/runs/pilot-001"
    phase2 = HERE.parent / "calibration-repair-v1/runs"
    for clip in load(HERE / "split.json")[args.set]:
        target = args.out / f"{clip}.json"
        if target.exists():
            raise FileExistsError(target)
        base = (phase1 if (phase1 / clip).exists() else phase2 / "holdout-base") if args.set == "development" else HERE / "runs/input"
        folder = base / clip
        video = folder / "source.avi"
        calibration = folder / "outputs/validation/stage_02/calibration.json"
        metadata = folder / "outputs/sample_match/detections/detection_run.json"
        info = load(metadata if metadata.exists() else folder / "source_metadata.json")
        assert digest(video) == (info.get("source_avi_sha256") or info["source_video_sha256"])
        cut = phase2 / "cuts" / f"{clip}.json"
        print(clip, flush=True)
        started = time.perf_counter()
        cuts = load(cut) if cut.exists() else [item.frame_id for item in detect_camera_cuts(video)[0]]
        prior_root = (HERE / "runs/phase2a" if args.set == "locked" else
                      phase2 / ("fresh-holdout" if clip == "SNGS-027" else "release-calibration"))
        prior_file = prior_root / (clip + ".json")
        prior = explicit_calibration_index(load(prior_file), info["source_total_frames"])
        rows, diagnostics = resolve(video, load(calibration), info["source_total_frames"], info["source_fps"], cuts, prior)
        diagnostics["prior_sha256"] = digest(prior_file)
        diagnostics.update({"seconds": time.perf_counter()-started, "video_sha256": digest(video),
                            "calibration_sha256": digest(calibration)})
        save(target.with_suffix(".verification.json"), diagnostics)
        save(target, rows)
