from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from replay.calibration.backends.pitch_line_calibrator import PitchLineCalibrator
from replay.calibration.sequence_runner import CalibrationSequenceRunner
from replay.calibration.visualizer import draw_pitch_overlay
from replay.data.video_reader import VideoReader


SOURCES = ("sample_match", "known_true_replay", "broadcast_replay_test")
OUT = ROOT / "outputs/validation/cv41/multisource_probe"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, np.generic): return obj.item()
    if isinstance(obj, dict): return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [jsonable(v) for v in obj]
    return obj


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"schema_version": "replay.cv41.multisource-probe.v1", "method": "replay_pitch_line_baseline direct samples, 2 Hz, no interpolation; exploratory and not independent accuracy", "configuration": {"pitch_dimensions_m": [105.0, 68.0], "frame_sampling": "VideoReader at 2 samples/second", "temporal_interpolation": False, "cross_cut_temporal_propagation": False, "tracking_suitability_filter": "results retained and stratified; UNKNOWN is not reconstruction eligible"}, "implementation_sha256": {"calibrator": digest(ROOT / "replay/calibration/backends/pitch_line_calibrator.py"), "sequence_runner": digest(ROOT / "replay/calibration/sequence_runner.py"), "experiment_script": digest(Path(__file__).resolve())}, "model_version": "native OpenCV pitch-line heuristic; no learned weights", "environment": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__}, "sources": {}}
    for name in SOURCES:
        video = ROOT / "data/test" / f"{name}.mp4"
        source_hash = digest(video)
        cap = cv2.VideoCapture(str(video))
        meta = {"frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "fps": float(cap.get(cv2.CAP_PROP_FPS)), "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
        cap.release()
        segment_path = ROOT / "outputs/validation/cv40/stage_b/run_002" / name / "cv40_segment_manifest.jsonl"
        if not segment_path.exists() and name == "broadcast_replay_test":
            segment_path = ROOT / "outputs/validation/cv40/stage_b/run_003/broadcast_replay_test_cut_only/cv40_segment_manifest.jsonl"
        segments = [json.loads(line) for line in segment_path.read_text(encoding="utf-8").splitlines() if line.strip()] if segment_path.exists() else []
        if segments and {str(row.get("source_video_sha256", "")) for row in segments} != {source_hash}:
            raise ValueError(f"{name}: CV40 segment manifest source hash mismatch")
        start = time.perf_counter()
        with VideoReader(video) as reader:
            runner = CalibrationSequenceRunner(PitchLineCalibrator())
            results, metrics = runner.calibrate_video(reader, target_fps=2.0, interpolate_missing=False)
        elapsed = time.perf_counter() - start
        target = OUT / name
        target.mkdir(parents=True, exist_ok=True)
        records = []
        for result in results:
            row = result.model_dump(mode="json")
            fid = int(result.frame_id)
            segment = next((s for s in segments if int(s.get("start_frame", -1)) <= fid <= int(s.get("end_frame", -2))), None)
            row["scene_category"] = segment.get("scene_category") if segment else "UNKNOWN"
            row["tracking_suitability"] = segment.get("tracking_suitability") if segment else "UNKNOWN"
            row["source_video_sha256"] = source_hash
            records.append(row)
        (target / "direct_calibration_samples.jsonl").write_text("".join(json.dumps(jsonable(row), separators=(",", ":")) + "\n" for row in records), encoding="utf-8")
        counts = {}
        for row in records:
            state = "ESTIMATED" if row.get("success") else "FAILED"
            counts[state] = counts.get(state, 0) + 1
        payload = {
            "source": {"name": name, "path": str(video.resolve()), "sha256": source_hash, **meta, "duration_seconds": meta["frame_count"] / meta["fps"] if meta["fps"] else None},
            "configuration": {"backend": "replay_pitch_line_baseline", "target_fps": 2.0, "interpolate_missing": False, "cross_cut_temporal_propagation": False, "segment_manifest": str(segment_path.resolve()) if segments else None, "segment_manifest_sha256": digest(segment_path) if segments else None},
            "counts": {"attempted_sampled_frames": len(results), **counts, "scene_categories": {}, "trackability": {}},
            "metrics": jsonable(metrics), "runtime_seconds_wall": elapsed,
            "claim_boundary": "Direct estimates and structural success only. Independent accuracy unavailable; fitted residual is not ground truth. Samples from UNKNOWN/untrackable scene spans are retained for audit but not authorization to reconstruct player coordinates.",
        }
        for row in records:
            for key in ("scene_category", "tracking_suitability"):
                bucket = "scene_categories" if key == "scene_category" else "trackability"
                label = row.get(key, "UNKNOWN") or "UNKNOWN"
                payload["counts"][bucket][label] = payload["counts"][bucket].get(label, 0) + 1
        payload["counts"]["estimated_by_trackability"] = {}
        for suitability in sorted({row.get("tracking_suitability", "UNKNOWN") for row in records}):
            matching = [row for row in records if row.get("tracking_suitability", "UNKNOWN") == suitability]
            payload["counts"]["estimated_by_trackability"][suitability] = {
                "attempted": len(matching), "estimated": sum(bool(row.get("success")) for row in matching),
                "failed": sum(not bool(row.get("success")) for row in matching),
            }
        # Representative direct-estimate and failure overlays. Failed attempts
        # display an explicit NO VALID CALIBRATION notice; no matrix is invented.
        successes = [i for i, result in enumerate(results) if result.success]
        failures = [i for i, result in enumerate(results) if not result.success]
        chosen = list(dict.fromkeys((successes[0] if successes else None, successes[len(successes)//2] if successes else None,
                                     successes[-1] if successes else None, failures[0] if failures else None,
                                     failures[len(failures)//2] if failures else None)))
        chosen = [i for i in chosen if i is not None]
        overlay_dir = target / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        tiles = []
        for i in chosen:
            result, row = results[i], records[i]
            frame_id = int(result.frame_id)
            cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id); ok, frame = cap.read(); cap.release()
            if not ok:
                continue
            if result.success:
                overlay = draw_pitch_overlay(frame, result)
                tag = "DIRECT ESTIMATE - NOT INDEPENDENTLY VERIFIED"
            else:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (overlay.shape[1], overlay.shape[0]), (0,0,180), 5)
                cv2.putText(overlay, "NO VALID CALIBRATION", (30, overlay.shape[0]//2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3, cv2.LINE_AA)
                tag = "NO VALID CALIBRATION"
            text = f"{name} | frame {frame_id} | {result.timestamp_ms} ms | {row.get('tracking_suitability')} | {tag}"
            cv2.putText(overlay, text[:130], (12, overlay.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,255), 2, cv2.LINE_AA)
            path = overlay_dir / f"frame_{frame_id:05d}_{'valid' if result.success else 'no_calibration'}.jpg"
            cv2.imwrite(str(path), overlay)
            tiles.append(cv2.resize(overlay, (640, 360)))
        if tiles:
            cols = 2
            rows_n = (len(tiles) + cols - 1) // cols
            sheet = np.zeros((rows_n*360, cols*640, 3), np.uint8)
            for i, tile in enumerate(tiles):
                y, x = (i//cols)*360, (i%cols)*640
                sheet[y:y+360, x:x+640] = tile
            cv2.imwrite(str(overlay_dir / "contact_sheet.jpg"), sheet)
        (target / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        summary["sources"][name] = {"source_sha256": source_hash, "frames": meta["frame_count"], "fps": meta["fps"], "resolution": [meta["width"], meta["height"]], "sampled_attempts": len(results), "estimated": counts.get("ESTIMATED", 0), "failed": counts.get("FAILED", 0), "runtime_seconds": round(elapsed, 3), "scene_categories": payload["counts"]["scene_categories"], "trackability": payload["counts"]["trackability"]}
        print(f"{name}: {len(results)} direct samples; {counts.get('ESTIMATED',0)} estimated; {elapsed:.1f}s")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
