"""Optional semantic pitch-landmark predictors for annotation assistance.

Raw suggestions produced here are never ground truth.  They must pass through the
human-review workflow in :mod:`replay.annotation.ai_assistance`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import cv2
import psutil


# The local model has 32 outputs. Four positions (10, 11, 18, 19) are helper
# samples on penalty-box front lines, not intersections of painted markings.
# The center spot is not an output. Only exact RE:PLAY semantic matches are exposed.
YOLO32_TO_REPLAY29: dict[int, str] = {
    0: "corner_top_left", 1: "penalty_box_left_top_goal",
    2: "goal_area_left_top_goal", 3: "goal_area_left_bottom_goal",
    4: "penalty_box_left_bottom_goal", 5: "corner_bottom_left",
    6: "goal_area_left_top_outer", 7: "goal_area_left_bottom_outer",
    8: "penalty_spot_left", 9: "penalty_box_left_top_outer",
    12: "penalty_box_left_bottom_outer", 13: "halfway_top",
    14: "center_circle_top", 15: "center_circle_bottom", 16: "halfway_bottom",
    17: "penalty_box_right_top_outer", 20: "penalty_box_right_bottom_outer",
    21: "penalty_spot_right", 22: "goal_area_right_top_outer",
    23: "goal_area_right_bottom_outer", 24: "corner_top_right",
    25: "penalty_box_right_top_goal", 26: "goal_area_right_top_goal",
    27: "goal_area_right_bottom_goal", 28: "penalty_box_right_bottom_goal",
    29: "corner_bottom_right", 30: "center_circle_left", 31: "center_circle_right",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PitchLandmarkPredictor(ABC):
    """Interface for semantic football-pitch landmark suggestion models."""

    @abstractmethod
    def predict(self, image: Any) -> list[dict[str, Any]]:
        """Return zero or more semantic suggestions with score and provenance."""
        raise NotImplementedError

    @abstractmethod
    def predict_batch(
        self, video_path: Path | str, frame_ids: Sequence[int], cache_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Predict selected video frames, optionally reading/writing an exact-input cache."""
        raise NotImplementedError


class YoloPitchLandmarkPredictor(PitchLandmarkPredictor):
    """Adapter around RE:PLAY's isolated pretrained YOLOv8x-pose worker."""

    model_identifier = "martinjolif/yolo-football-pitch-detection:yolov8x-pose-32kp"

    def __init__(
        self,
        python_path: Path | str = "external/replay-calib/Scripts/python.exe",
        worker_path: Path | str = "external/pitch_calibration_worker.py",
        weights_path: Path | str = "models/calibration/yolo_pitch_detection.pt",
        device: str = "cpu",
        raw_score_threshold: float = 0.50,
    ):
        self.python_path = Path(python_path).resolve()
        self.worker_path = Path(worker_path).resolve()
        self.weights_path = Path(weights_path).resolve()
        self.device = device
        self.raw_score_threshold = float(raw_score_threshold)
        if not 0.0 <= self.raw_score_threshold <= 1.0:
            raise ValueError("raw_score_threshold must be in [0, 1]")
        for path in (self.python_path, self.worker_path, self.weights_path):
            if not path.exists():
                raise FileNotFoundError(path)
        self.weights_sha256 = sha256_file(self.weights_path)

    def _cache_key(self, video_path: Path, frame_ids: Sequence[int]) -> dict[str, Any]:
        return {"video_sha256": sha256_file(video_path), "frame_ids": [int(value) for value in frame_ids],
                "model_sha256": self.weights_sha256, "raw_score_threshold": self.raw_score_threshold,
                "device_requested": self.device}

    @staticmethod
    def _monitor(command: list[str]) -> tuple[int, float, int]:
        started = time.perf_counter()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        peak_rss = 0
        root = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                processes = [root, *root.children(recursive=True)]
                peak_rss = max(peak_rss, sum(item.memory_info().rss for item in processes if item.is_running()))
            except (psutil.Error, OSError):
                pass
            time.sleep(0.05)
        stdout, stderr = process.communicate()
        if process.returncode:
            raise RuntimeError(f"landmark worker failed ({process.returncode}): {(stderr or stdout)[-2000:]}")
        return process.returncode, time.perf_counter() - started, peak_rss

    def _translate(self, record: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
        suggestions: list[dict[str, Any]] = []
        seen: set[str] = set()
        for point in record.get("keypoints", []):
            index = int(point.get("index", -1))
            landmark_id = YOLO32_TO_REPLAY29.get(index)
            if landmark_id is None or landmark_id in seen:
                continue
            score = float(point.get("confidence", 0.0))
            xy = point.get("image_xy", [None, None])
            if len(xy) != 2 or xy[0] is None or xy[1] is None:
                continue
            x, y = float(xy[0]), float(xy[1])
            # Ultralytics uses zero coordinates for absent keypoints in some outputs.
            if score < self.raw_score_threshold or (x == 0.0 and y == 0.0) or not (0.0 <= x < width and 0.0 <= y < height):
                continue
            seen.add(landmark_id)
            suggestions.append({
                "suggestion_id": f"f{int(record['frame_id']):06d}:{landmark_id}",
                "landmark_id": landmark_id, "image_x": round(x, 3), "image_y": round(y, 3),
                "confidence": round(score, 6), "score_kind": "raw_model_keypoint_score_not_calibrated_probability",
                "source": "yolo_pitch", "model": self.model_identifier,
                "raw_model_score": round(score, 6), "visible": True,
                "model_version": self.model_identifier,
                "model_sha256": self.weights_sha256, "model_keypoint_index": index,
                "review_status": "pending",
            })
        return suggestions

    def predict(self, image: Any) -> list[dict[str, Any]]:
        if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
            raise ValueError("predict requires a BGR image array")
        height, width = image.shape[:2]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory); image_path = work / "frame.jpg"; output_path = work / "worker.json"
            if not cv2.imwrite(str(image_path), image):
                raise RuntimeError("failed to encode input image")
            command = [str(self.python_path), str(self.worker_path), "--model_path", str(self.weights_path),
                       "--image_path", str(image_path), "--output_json", str(output_path), "--device", self.device]
            self._monitor(command)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            records = payload.get("results", [])
            return self._translate(records[0], width, height) if records else []

    def predict_batch(
        self, video_path: Path | str, frame_ids: Sequence[int], cache_path: Path | str | None = None,
    ) -> dict[str, Any]:
        video = Path(video_path).resolve(); frames = [int(value) for value in frame_ids]
        if len(frames) != len(set(frames)):
            raise ValueError("duplicate frame_ids are not allowed")
        key = self._cache_key(video, frames)
        cache = Path(cache_path).resolve() if cache_path else None
        if cache and cache.exists():
            payload = json.loads(cache.read_text(encoding="utf-8"))
            if payload.get("cache_key") == key:
                payload["cache"] = {"hit": True, "path": str(cache)}
                return payload
        cap = cv2.VideoCapture(str(video))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "worker.json"
            command = [str(self.python_path), str(self.worker_path), "--model_path", str(self.weights_path),
                       "--video_path", str(video), "--frame_indices", ",".join(map(str, frames)),
                       "--output_json", str(output_path), "--device", self.device]
            _, elapsed, peak_rss = self._monitor(command)
            worker = json.loads(output_path.read_text(encoding="utf-8"))
        results = []
        for record in worker.get("results", []):
            results.append({"frame_id": int(record["frame_id"]), "timestamp_ms": int(record.get("timestamp_ms", 0)),
                            "suggestions": self._translate(record, width, height),
                            "worker_success": bool(record.get("success")),
                            "worker_failure_reason": record.get("failure_reason")})
        payload = {
            "schema_version": "replay.phase07.landmark-suggestions.v1", "cache_key": key,
            "predictor": {"class": type(self).__name__, "model": self.model_identifier,
                          "weights_path": str(self.weights_path), "weights_size_bytes": self.weights_path.stat().st_size,
                          "weights_sha256": self.weights_sha256, "device_requested": self.device,
                          "device_used": worker.get("device"), "score_kind": "raw_model_keypoint_score_not_calibrated_probability",
                          "semantic_outputs_supported": len(YOLO32_TO_REPLAY29)},
            "runtime": {"wall_seconds": round(elapsed, 6), "worker_seconds_including_load_and_warmup": worker.get("total_runtime_seconds"),
                        "mean_wall_seconds_per_frame": round(elapsed / max(1, len(frames)), 6),
                        "peak_process_tree_rss_bytes": peak_rss, "peak_gpu_memory_bytes": None,
                        "peak_gpu_memory_reason": "not measurable: selected isolated runtime is CPU-only"},
            "frames": results, "cache": {"hit": False, "path": str(cache) if cache else None},
            "ground_truth_status": "raw_suggestions_only_not_reviewed_annotations",
        }
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temp = cache.with_suffix(cache.suffix + ".tmp"); temp.write_text(json.dumps(payload, indent=2), encoding="utf-8"); temp.replace(cache)
        return payload

