"""Subprocess-isolated learned football pitch calibration backend (Baseline B).

Uses fine-tuned YOLOv8 32-keypoint pitch detection model executed inside the isolated
`replay-calib` environment to derive IFAB pitch landmark geometry and RANSAC homography.
"""

from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple, Sequence
import cv2
import numpy as np

from replay.calibration.base import BaseCalibrator
from replay.calibration.homography_validator import validate_homography
from replay.calibration.pitch_model import PitchModel
from replay.core.subprocess_runner import run_command
from replay.schemas.calibration import CalibrationResult

logger = logging.getLogger(__name__)


class LearnedPitchCalibrator(BaseCalibrator):
    """Subprocess adapter for learned YOLOv8 football pitch keypoint calibration (Baseline B).
    
    ENVIRONMENT ISOLATION GUARANTEE:
    - Never imports PyTorch or Ultralytics into replay-main.
    - Communicates across processes via JSON artifacts.
    - If the isolated environment or model weights are missing, fails gracefully
      with structured failure reasons without crashing the pipeline.
    """

    def __init__(
        self,
        pitch_model: Optional[PitchModel] = None,
        calib_python_path: Optional[str | Path] = None,
        weights_path: Optional[str | Path] = None,
        worker_script_path: Optional[str | Path] = None,
        backend_name: str = "learned_yolo_pitch_baseline",
        device: str = "cpu",
    ):
        super().__init__(backend_name=backend_name, pitch_model=pitch_model)
        self.device = device
        self.calib_python_path = self._resolve_python_executable(calib_python_path)
        self.weights_path = self._resolve_weights_path(weights_path)
        self.worker_script_path = self._resolve_worker_script(worker_script_path)
        self.is_loaded = self.check_availability()[0]

    def _resolve_python_executable(self, explicit: Optional[str | Path]) -> Optional[Path]:
        if explicit:
            return Path(explicit).resolve()
        env_val = os.environ.get("REPLAY_CALIB_PYTHON")
        if env_val:
            return Path(env_val).resolve()
        candidate = Path("external/replay-calib/Scripts/python.exe").resolve()
        if candidate.exists():
            return candidate
        return None

    def _resolve_weights_path(self, explicit: Optional[str | Path]) -> Optional[Path]:
        if explicit:
            return Path(explicit).resolve()
        env_val = os.environ.get("LEARNED_CALIB_WEIGHTS_PATH")
        if env_val:
            return Path(env_val).resolve()
        candidate = Path("models/calibration/yolo_pitch_detection.pt").resolve()
        if candidate.exists():
            return candidate
        return None

    def _resolve_worker_script(self, explicit: Optional[str | Path]) -> Optional[Path]:
        if explicit:
            return Path(explicit).resolve()
        candidate = Path("external/pitch_calibration_worker.py").resolve()
        if candidate.exists():
            return candidate
        return None

    def check_availability(self) -> Tuple[bool, str]:
        """Check if isolated environment, weights, and worker script are available."""
        if not self.calib_python_path or not self.calib_python_path.exists():
            return False, "Isolated python environment (replay-calib) not found at external/replay-calib"
        if not self.weights_path or not self.weights_path.exists():
            return False, "YOLO pitch detection weights not found at models/calibration/yolo_pitch_detection.pt"
        if not self.worker_script_path or not self.worker_script_path.exists():
            return False, "Pitch calibration worker script not found at external/pitch_calibration_worker.py"
        return True, "Learned pitch calibration backend available"

    def load_model(self, weights_path: Optional[str] = None, device: str = "cpu") -> None:
        if weights_path:
            self.weights_path = Path(weights_path).resolve()
        self.device = device
        available, _ = self.check_availability()
        self.is_loaded = available

    def unload_model(self) -> None:
        self.is_loaded = False

    def calibrate_frame(
        self,
        frame: Any,
        frame_id: int = 0,
        timestamp_ms: int = 0,
    ) -> CalibrationResult:
        """Calibrate a single frame via isolated worker subprocess."""
        available, reason = self.check_availability()
        if not available:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason=reason,
                metadata={"backend_available": False},
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            img_in = tmp_path / f"frame_{frame_id:06d}.jpg"
            json_out = tmp_path / "calibration_out.json"

            if hasattr(frame, "image"):
                bgr = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
            elif isinstance(frame, np.ndarray):
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.ndim == 3 and frame.shape[2] == 3 else frame
            else:
                return CalibrationResult(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    backend=self.backend_name,
                    success=False,
                    failure_reason="invalid_frame_data_type",
                )

            h, w = bgr.shape[:2]
            cv2.imwrite(str(img_in), bgr)

            cmd = [
                str(self.calib_python_path),
                str(self.worker_script_path),
                "--model_path", str(self.weights_path),
                "--image_path", str(img_in),
                "--output_json", str(json_out),
                "--device", self.device,
            ]

            try:
                run_command(cmd, timeout_seconds=45.0, check=True)
            except Exception as e:
                logger.warning(f"Learned calibrator worker failed: {e}")
                return CalibrationResult(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    backend=self.backend_name,
                    success=False,
                    failure_reason=f"worker_subprocess_error: {e}",
                )

            if not json_out.exists():
                return CalibrationResult(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    backend=self.backend_name,
                    success=False,
                    failure_reason="worker_produced_no_output_file",
                )

            try:
                with open(json_out, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)
            except Exception as e:
                return CalibrationResult(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    backend=self.backend_name,
                    success=False,
                    failure_reason=f"failed_to_parse_worker_json: {e}",
                )

            results_list = raw_data.get("results", [])
            if not results_list:
                return CalibrationResult(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    backend=self.backend_name,
                    success=False,
                    failure_reason="worker_returned_empty_results",
                )

            frame_data = results_list[0]
            return self._build_calibration_result(frame_data, bgr, frame_id, timestamp_ms)

    def calibrate_video_frames(
        self,
        video_path: Path | str,
        frame_indices: Sequence[int],
    ) -> List[CalibrationResult]:
        """Calibrate a sequence of frames from a video in a single efficient worker run."""
        available, reason = self.check_availability()
        vpath = Path(video_path).resolve()

        if not available:
            return [
                CalibrationResult(
                    frame_id=fid,
                    timestamp_ms=0,
                    backend=self.backend_name,
                    success=False,
                    failure_reason=reason,
                    metadata={"backend_available": False},
                )
                for fid in frame_indices
            ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            json_out = tmp_path / "batch_calibration_out.json"

            indices_str = ",".join(str(idx) for idx in frame_indices)
            cmd = [
                str(self.calib_python_path),
                str(self.worker_script_path),
                "--model_path", str(self.weights_path),
                "--video_path", str(vpath),
                "--frame_indices", indices_str,
                "--output_json", str(json_out),
                "--device", self.device,
            ]

            timeout_val = max(300.0, len(frame_indices) * 3.0 + 60.0)
            try:
                run_command(cmd, timeout_seconds=timeout_val, check=True)
            except Exception as e:
                logger.warning(f"Batch learned calibrator worker failed: {e}")
                return [
                    CalibrationResult(
                        frame_id=fid,
                        timestamp_ms=0,
                        backend=self.backend_name,
                        success=False,
                        failure_reason=f"batch_subprocess_error: {e}",
                    )
                    for fid in frame_indices
                ]

            if not json_out.exists():
                return [
                    CalibrationResult(
                        frame_id=fid,
                        timestamp_ms=0,
                        backend=self.backend_name,
                        success=False,
                        failure_reason="batch_worker_produced_no_output_file",
                    )
                    for fid in frame_indices
                ]

            try:
                with open(json_out, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)
            except Exception as e:
                return [
                    CalibrationResult(
                        frame_id=fid,
                        timestamp_ms=0,
                        backend=self.backend_name,
                        success=False,
                        failure_reason=f"batch_worker_json_parse_error: {e}",
                    )
                    for fid in frame_indices
                ]

            # Read each target frame by index to evaluate independent line metrics on actual image
            cap = cv2.VideoCapture(str(vpath))
            results_map = {res["frame_id"]: res for res in raw_data.get("results", [])}
            calib_results = []
            for fid in frame_indices:
                if fid in results_map:
                    fd = results_map[fid]
                    ts = fd.get("timestamp_ms", 0)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(fid))
                    ret, frame_bgr = cap.read()
                    if not ret or frame_bgr is None:
                        frame_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
                    calib_results.append(self._build_calibration_result(fd, frame_bgr, fid, ts))
                else:
                    calib_results.append(
                        CalibrationResult(
                            frame_id=fid,
                            timestamp_ms=0,
                            backend=self.backend_name,
                            success=False,
                            failure_reason="frame_missing_from_worker_output",
                        )
                    )
            cap.release()
            return calib_results

    def _build_calibration_result(
        self,
        frame_data: Dict[str, Any],
        bgr: np.ndarray,
        frame_id: int,
        timestamp_ms: int,
    ) -> CalibrationResult:
        """Construct canonical CalibrationResult and calculate independent line metrics."""
        h, w = bgr.shape[:2]

        if not frame_data.get("success", False) or "homography_pitch_to_image" not in frame_data:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason=frame_data.get("failure_reason", "calibration_failed"),
                correspondence_count=frame_data.get("correspondence_count", 0),
                reprojection_error_px=frame_data.get("reprojection_error_px"),
                metadata=frame_data,
            )

        H_p2i = np.array(frame_data["homography_pitch_to_image"], dtype=np.float64)
        H_i2p = np.array(frame_data["homography_image_to_pitch"], dtype=np.float64)
        reproj_err = frame_data.get("reprojection_error_px")
        corr_count = frame_data.get("correspondence_count", 0)

        # Validate with canonical HomographyValidator
        val_res = validate_homography(
            H_p2i,
            pitch_model=self.pitch_model,
            image_width=w,
            image_height=h,
            correspondence_count=corr_count,
            reprojection_error_px=reproj_err,
        )

        if not val_res.is_valid:
            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=False,
                failure_reason=val_res.failure_reason,
                reprojection_error_px=reproj_err,
                correspondence_count=corr_count,
                visible_pitch_fraction=val_res.visible_pitch_fraction,
                metadata=frame_data,
            )

        # Compute independent line alignment metrics against turf line markings
        indep_metrics = compute_visible_line_metrics(bgr, H_p2i, self.pitch_model)

        metadata = dict(frame_data)
        metadata.update(indep_metrics)
        metadata["fitted_correspondence_residual_px"] = reproj_err
        metadata["independent_line_marking_overlap_ratio"] = indep_metrics["visible_projected_line_overlap_ratio"]
        metadata["independent_line_alignment_distance_px"] = indep_metrics["visible_projected_line_median_distance_px"]

        return CalibrationResult(
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            backend=self.backend_name,
            success=True,
            homography_image_to_pitch=H_i2p.tolist(),
            homography_pitch_to_image=H_p2i.tolist(),
            confidence=float(frame_data.get("confidence", 0.75)),
            reprojection_error_px=reproj_err,
            correspondence_count=corr_count,
            visible_pitch_fraction=val_res.visible_pitch_fraction,
            is_interpolated=False,
            metadata=metadata,
        )


def compute_visible_line_metrics(
    bgr: np.ndarray,
    H_p2i: np.ndarray,
    pitch_model: PitchModel,
) -> Dict[str, Any]:
    """Compute independent alignment metrics strictly restricted to visible turf region.
    
    Definition:
    - Segments the green turf region in HSV.
    - Extracts white markings on turf.
    - Projects canonical pitch polylines to image space via H_p2i.
    - Evaluates ONLY projected line pixels that fall on/near detected turf (inside visible pitch).
    - visible_projected_line_overlap_ratio: fraction of visible line pixels within 5px of detected marking.
    - visible_projected_line_median_distance_px: median L2 distance to nearest detected marking.
    - visible_projected_line_p90_distance_px: 90th percentile L2 distance to nearest detected marking.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(hsv, (30, 35, 30), (88, 255, 255))
    dilated_turf = cv2.dilate(green_mask, np.ones((15, 15), np.uint8))
    white_mask = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
    line_mask = cv2.bitwise_and(white_mask, dilated_turf)
    dilated_lines = cv2.dilate(line_mask, np.ones((5, 5), np.uint8))
    # OpenCV's distance transform of an entirely empty foreground can contain
    # enormous sentinel values; handle "no independent paint evidence" explicitly.
    has_line_evidence = bool(np.any(line_mask))
    dist_map = (cv2.distanceTransform(cv2.bitwise_not(line_mask), cv2.DIST_L2, 3)
                if has_line_evidence else None)

    proj_canvas = np.zeros((h, w), dtype=np.uint8)
    for name, poly in pitch_model.get_all_pitch_polylines().items():
        homog = np.hstack([poly, np.ones((len(poly), 1))])
        proj = (H_p2i @ homog.T).T
        if not np.all(proj[:, 2] > 1e-4):
            continue
        uv = (proj[:, :2] / proj[:, 2:3]).astype(np.int32)
        for j in range(len(uv) - 1):
            p1 = tuple(uv[j])
            p2 = tuple(uv[j + 1])
            if -200 <= p1[0] <= w + 200 and -200 <= p1[1] <= h + 200:
                cv2.line(proj_canvas, p1, p2, 255, thickness=3)

    # Restrict evaluation to projected pixels falling on the detected turf
    vis_canvas = cv2.bitwise_and(proj_canvas, dilated_turf)
    vis_px = int(np.sum(vis_canvas > 0))

    if vis_px > 0 and has_line_evidence:
        overlap_mask = cv2.bitwise_and(vis_canvas, dilated_lines)
        ov_px = int(np.sum(overlap_mask > 0))
        overlap_ratio = round(ov_px / float(vis_px), 3)

        dists = dist_map[np.where(vis_canvas > 0)]
        med_dist = round(float(np.median(dists)), 2)
        p90_dist = round(float(np.percentile(dists, 90)), 2)
    else:
        overlap_ratio = 0.0
        med_dist = 999.0
        p90_dist = 999.0

    return {
        "visible_projected_line_overlap_ratio": overlap_ratio,
        "visible_projected_line_median_distance_px": med_dist,
        "visible_projected_line_p90_distance_px": p90_dist,
        "visible_projected_pixels_count": vis_px,
    }
