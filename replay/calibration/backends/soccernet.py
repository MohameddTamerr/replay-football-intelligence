"""Subprocess-isolated adapter for SoccerNet Camera Calibration baseline."""

from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from replay.calibration.base import BaseCalibrator
from replay.calibration.coordinates import convert_homography_soccernet_to_replay
from replay.calibration.homography_validator import validate_homography
from replay.calibration.pitch_model import PitchModel
from replay.core.subprocess_runner import run_command
from replay.schemas.calibration import CalibrationResult

logger = logging.getLogger(__name__)


class SoccerNetCalibrationAdapter(BaseCalibrator):
    """Subprocess adapter for the SoccerNet camera calibration baseline.
    
    ENVIRONMENT ISOLATION GUARANTEE:
    - Never imports PyTorch 1.10 or old SoccerNet research dependencies into replay-main.
    - Communicates across processes via JSON/JSONL artifacts.
    - If the isolated environment or model weights are missing, fails gracefully
      with structured failure reasons without crashing the pipeline.
    """

    def __init__(
        self,
        pitch_model: Optional[PitchModel] = None,
        calib_python_path: Optional[str | Path] = None,
        weights_path: Optional[str | Path] = None,
        worker_script_path: Optional[str | Path] = None,
    ):
        super().__init__(backend_name="soccernet", pitch_model=pitch_model)
        self.calib_python_path = self._resolve_python_executable(calib_python_path)
        self.weights_path = self._resolve_weights_path(weights_path)
        self.worker_script_path = self._resolve_worker_script(worker_script_path)
        self.is_loaded = self.check_availability()[0]

    def _resolve_python_executable(self, explicit: Optional[str | Path]) -> Optional[Path]:
        if explicit:
            p = Path(explicit).resolve()
            if p.exists():
                return p
        env_val = os.environ.get("REPLAY_CALIB_PYTHON")
        if env_val and Path(env_val).exists():
            return Path(env_val).resolve()
        # Default expected location
        candidate = Path("external/replay-calib/Scripts/python.exe").resolve()
        if candidate.exists():
            return candidate
        return None

    def _resolve_weights_path(self, explicit: Optional[str | Path]) -> Optional[Path]:
        if explicit:
            p = Path(explicit).resolve()
            if p.exists():
                return p
        env_val = os.environ.get("SOCCERNET_WEIGHTS_PATH")
        if env_val and Path(env_val).exists():
            return Path(env_val).resolve()
        candidate = Path("models/calibration/soccernet_weights.pth").resolve()
        if candidate.exists():
            return candidate
        return None

    def _resolve_worker_script(self, explicit: Optional[str | Path]) -> Optional[Path]:
        if explicit:
            p = Path(explicit).resolve()
            if p.exists():
                return p
        candidate = Path("external/soccernet_calibration/worker.py").resolve()
        if candidate.exists():
            return candidate
        return None

    def check_availability(self) -> Tuple[bool, str]:
        """Check if isolated environment and weights exist for SoccerNet inference."""
        if not self.calib_python_path or not self.calib_python_path.exists():
            return False, "Isolated python environment (replay-calib) not found. See docs/CALIBRATION_BACKENDS.md"
        if not self.weights_path or not self.weights_path.exists():
            return False, "SoccerNet weights not found at models/calibration/soccernet_weights.pth. See docs/CALIBRATION_BACKENDS.md"
        if not self.worker_script_path or not self.worker_script_path.exists():
            return False, "SoccerNet worker script not found at external/soccernet_calibration/worker.py"
        return True, "SoccerNet backend environment and weights available"

    def load_model(self, weights_path: Optional[str] = None, device: str = "cpu") -> None:
        if weights_path:
            self.weights_path = Path(weights_path).resolve()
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
        """Execute SoccerNet inference in isolated subprocess."""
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

        # Prepare input frame
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            img_in = tmp_path / f"frame_{frame_id:06d}.jpg"
            json_out = tmp_path / "calibration_out.json"

            if hasattr(frame, "image"):
                bgr = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
            elif isinstance(frame, np.ndarray):
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.shape[2] == 3 else frame
            else:
                return CalibrationResult(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    backend=self.backend_name,
                    success=False,
                    failure_reason="invalid_frame_data_type",
                )

            cv2.imwrite(str(img_in), bgr)

            cmd = [
                str(self.calib_python_path),
                str(self.worker_script_path),
                "--image", str(img_in),
                "--weights", str(self.weights_path),
                "--output", str(json_out),
            ]

            try:
                res = run_command(cmd, timeout_seconds=30.0, check=True)
            except Exception as e:
                logger.warning(f"SoccerNet worker subprocess failed: {e}")
                return CalibrationResult(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    backend=self.backend_name,
                    success=False,
                    failure_reason=f"soccernet_subprocess_execution_error: {e}",
                )

            if not json_out.exists():
                return CalibrationResult(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    backend=self.backend_name,
                    success=False,
                    failure_reason="soccernet_worker_produced_no_output_file",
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
                    failure_reason=f"failed_to_parse_soccernet_output_json: {e}",
                )

            if not raw_data.get("success", False) or "homography" not in raw_data:
                return CalibrationResult(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    backend=self.backend_name,
                    success=False,
                    failure_reason=raw_data.get("failure_reason", "soccernet_detected_insufficient_lines"),
                    correspondence_count=raw_data.get("correspondence_count", 0),
                    metadata=raw_data.get("metadata", {}),
                )

            # Convert SoccerNet pitch coordinate homography to canonical RE:PLAY
            H_sn = np.array(raw_data["homography"], dtype=np.float64)
            H_i2p, H_p2i = convert_homography_soccernet_to_replay(
                H_sn,
                flip_y=raw_data.get("flip_y", False),
            )

            # Validate homography
            h, w = bgr.shape[:2]
            reproj_err = raw_data.get("reprojection_error_px")
            val_res = validate_homography(
                H_p2i,
                pitch_model=self.pitch_model,
                image_width=w,
                image_height=h,
                correspondence_count=raw_data.get("correspondence_count", 0),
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
                    correspondence_count=raw_data.get("correspondence_count", 0),
                    visible_pitch_fraction=val_res.visible_pitch_fraction,
                )

            return CalibrationResult(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                backend=self.backend_name,
                success=True,
                homography_image_to_pitch=H_i2p.tolist(),
                homography_pitch_to_image=H_p2i.tolist(),
                confidence=float(raw_data.get("confidence", 0.7)),
                reprojection_error_px=reproj_err,
                correspondence_count=raw_data.get("correspondence_count", 0),
                visible_pitch_fraction=val_res.visible_pitch_fraction,
                is_interpolated=False,
                metadata=raw_data.get("metadata", {}),
            )
