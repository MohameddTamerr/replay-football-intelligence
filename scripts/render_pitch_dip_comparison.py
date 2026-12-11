"""Render sampled, evidence-labelled pitch/calibration diagnostic MP4s.

This is visualization-only: it reads saved calibration keyframes and calls the
existing pitch-paint extraction and YOLO detector without changing either.
"""
from __future__ import annotations
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from replay.calibration.temporal_pitch_tracker import extract_pitch_paint_evidence
from replay.calibration.visualizer import draw_pitch_overlay, draw_topdown_view
from replay.schemas.calibration import CalibrationResult

OUT = ROOT / "outputs" / "visualizations" / "pitch_dip_comparison"
VIDEOS = ("sample_match", "known_true_replay", "broadcast_replay_test")


def calibration_path(video: str) -> Path:
    return ROOT / "outputs" / "validation" / "combined_best_pipeline" / video / "calibration.json"


def panel(frame: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    out = frame.copy(); h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 48), (20, 20, 20), -1)
    cv2.putText(out, title, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, subtitle, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, .42, (170, 220, 220), 1, cv2.LINE_AA)
    return out


def dip_panel(frame: np.ndarray) -> np.ndarray:
    field, paint, _ = extract_pitch_paint_evidence(frame)
    view = cv2.cvtColor(paint, cv2.COLOR_GRAY2BGR)
    view[field == 0] = (35, 35, 35)
    segments = cv2.HoughLinesP(paint, 1, np.pi / 180, 25, minLineLength=25, maxLineGap=12)
    if segments is not None:
        for x1, y1, x2, y2 in segments[:, 0]: cv2.line(view, (x1, y1), (x2, y2), (0, 0, 255), 2, cv2.LINE_AA)
    return panel(view, "DIGITAL IMAGE PROCESSING", "green turf mask + morphology + white paint + Hough segments (red)")


def yolo_panel(frame: np.ndarray, model) -> np.ndarray:
    out = frame.copy()
    try:
        result = model(frame, verbose=False)[0]
        if result.keypoints is None or len(result.keypoints.xy) == 0:
            return panel(out, "YOLO PITCH KEYPOINTS", "no keypoints detected on this calibration sample")
        xy = result.keypoints.xy[0].cpu().numpy(); conf = result.keypoints.conf[0].cpu().numpy()
        count = 0
        for index, (point, score) in enumerate(zip(xy, conf)):
            if score <= .05: continue
            x, y = map(int, point); color = (0, 255, 0) if score >= .35 else (0, 165, 255)
            cv2.circle(out, (x, y), 5, color, -1, cv2.LINE_AA)
            cv2.putText(out, f"{index}:{score:.2f}", (x + 6, y - 5), cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1, cv2.LINE_AA); count += 1
        return panel(out, "YOLO PITCH KEYPOINTS", f"actual detector output: {count} visible landmarks; green >= 0.35, amber < 0.35")
    except Exception as exc:
        return panel(out, "YOLO PITCH KEYPOINTS UNAVAILABLE", f"detector error: {type(exc).__name__}")


def result_for(frame_id: int, fps: float, row: dict, backend: str) -> CalibrationResult:
    return CalibrationResult(frame_id=frame_id, timestamp_ms=round(frame_id * 1000 / fps), backend=backend,
        success=True, homography_pitch_to_image=row["homography_p2i"], homography_image_to_pitch=row["homography_i2p"],
        confidence=0.0, correspondence_count=0, is_interpolated=False,
        metadata={"source": "saved_calibration_keyframe"})


def fit(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size; ih, iw = image.shape[:2]; scale = min(w / iw, h / ih)
    resized = cv2.resize(image, (round(iw * scale), round(ih * scale)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w, 3), dtype=np.uint8); y = (h-resized.shape[0])//2; x = (w-resized.shape[1])//2
    canvas[y:y+resized.shape[0], x:x+resized.shape[1]] = resized; return canvas


def h264(temp: Path, final: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(temp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final)], check=True)
        temp.unlink(missing_ok=True)
    else: temp.replace(final)


def render(video: str, model) -> dict:
    source = ROOT / "data" / "test" / f"{video}.mp4"; data = json.loads(calibration_path(video).read_text(encoding="utf-8"))
    samples = data["sample_homographies"]; cap = cv2.VideoCapture(str(source)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out = OUT / video; out.mkdir(parents=True, exist_ok=True); size = (1280, 720); fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw = {name: out / (name + ".raw.mp4") for name in ("pitch_processing_comparison", "pitch_calibration_overlay", "pitch_topdown")}
    writers = {name: cv2.VideoWriter(str(path), fourcc, 4.0, size) for name, path in raw.items()}
    for sample in samples:
        fid = int(sample["frame_id"]); cap.set(cv2.CAP_PROP_POS_FRAMES, fid); ok, frame = cap.read()
        if not ok: continue
        res = result_for(fid, fps, sample, data.get("backend", "saved_calibration")); timestamp = f"F{fid} | {fid/fps:.2f}s | SAVED KEYFRAME"
        original = panel(frame, "ORIGINAL VIDEO", timestamp)
        dip = dip_panel(frame); yolo = yolo_panel(frame, model)
        final_overlay = draw_pitch_overlay(frame, res, line_color=(255, 255, 0), line_thickness=2)
        final_overlay = panel(final_overlay, "FINAL CALIBRATION", timestamp + " | cyan = projected pitch geometry")
        writers["pitch_processing_comparison"].write(np.vstack((np.hstack((fit(original,(640,360)), fit(dip,(640,360)))), np.hstack((fit(yolo,(640,360)), fit(final_overlay,(640,360)))))))
        writers["pitch_calibration_overlay"].write(fit(final_overlay, size))
        top = draw_topdown_view(res, image_width=frame.shape[1], image_height=frame.shape[0], canvas_size=(640, 360))
        top = panel(top, "TOP-DOWN PITCH", "yellow polygon = camera-visible region; no player positions supplied")
        writers["pitch_topdown"].write(np.hstack((fit(original,(640,720)), fit(top,(640,720)))))
    cap.release()
    for writer in writers.values(): writer.release()
    final = {}
    for name, temp in raw.items():
        path = out / f"{name}.mp4"; h264(temp, path); final[name] = str(path)
    return {"video": video, "samples": len(samples), "outputs": final}


def main() -> int:
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True); model = YOLO(str(ROOT / "models" / "calibration" / "yolo_pitch_detection.pt"))
    summary = {"runs": [render(video, model) for video in VIDEOS], "note": "Each output frame is a saved calibration keyframe; no unsaved frames were interpolated for visualization."}
    (OUT / "render_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8"); print(json.dumps(summary, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
