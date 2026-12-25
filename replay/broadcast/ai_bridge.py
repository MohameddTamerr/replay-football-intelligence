"""Isolated AI Bridge for DINOv2 visual feature extraction.

Enforces clean architectural boundary:
The main RE:PLAY environment contains NO PyTorch/CUDA.
Visual embeddings are acquired either via an isolated external Python subprocess,
or gracefully degraded to REPLAY_DETECTION_UNAVAILABLE.
A deterministic synthetic mock mode is provided for unit testing and offline environments.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

from replay.broadcast.config import BroadcastConfig

logger = logging.getLogger("broadcast.ai_bridge")


class AIBridge:
    """Isolated bridge interface to DINOv2 visual embedding worker."""

    def __init__(
        self,
        config: Optional[BroadcastConfig] = None,
        mock_mode: bool = False,
    ):
        self.config = config or BroadcastConfig()
        self.mock_mode = mock_mode
        self._is_available: Optional[bool] = None
        self._availability_status: str = "INITIALIZING"
        self._worker_path: Optional[Path] = None

        if self.mock_mode:
            self._is_available = True
            self._availability_status = "AVAILABLE_MOCK_MODE"
        else:
            self._check_worker_availability()

    @property
    def is_available(self) -> bool:
        """True if visual embedding worker is operational."""
        return bool(self._is_available)

    @property
    def status(self) -> str:
        """Detailed availability status string."""
        return self._availability_status

    def _check_worker_availability(self) -> None:
        """Probe whether external worker Python environment and script exist."""
        worker_script = Path(__file__).parent / "dinov2_worker.py"
        if not worker_script.exists():
            self._is_available = False
            self._availability_status = "REPLAY_DETECTION_UNAVAILABLE"
            return

        self._worker_path = worker_script

        # Check candidate external python interpreters
        candidate_pythons = []
        if self.config.external_python_path:
            candidate_pythons.append(self.config.external_python_path)

        # Check system python from PATH
        import shutil
        sys_py = shutil.which("python")
        if sys_py and sys_py not in candidate_pythons:
            candidate_pythons.append(sys_py)

        # Check current executable
        if sys.executable not in candidate_pythons:
            candidate_pythons.append(sys.executable)

        # Check common Windows Python installation paths if running in a venv
        for p_cand in [
            r"C:\Users\user\AppData\Local\Programs\Python\Python313\python.exe",
            r"C:\Users\user\AppData\Local\Programs\Python\Python311\python.exe",
        ]:
            if Path(p_cand).exists() and p_cand not in candidate_pythons:
                candidate_pythons.append(p_cand)

        for py_path in candidate_pythons:
            try:
                res = subprocess.run(
                    [py_path, "-c", "import torch; import torchvision; print('OK')"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if res.returncode == 0 and "OK" in res.stdout:
                    self._is_available = True
                    self._availability_status = "AVAILABLE"
                    self._py_executable = py_path
                    logger.info("Found external PyTorch environment for DINOv2 at %s", py_path)
                    return
            except Exception:
                continue

        # If no environment contains torch, degrade gracefully
        self._is_available = False
        self._availability_status = "REPLAY_DETECTION_UNAVAILABLE"
        logger.info("No external PyTorch environment available. Degrading to %s", self._availability_status)

    def extract_frame_embeddings(
        self,
        video_path: Union[str, Path],
        frame_indices: List[int],
    ) -> Optional[np.ndarray]:
        """Extract 384-dimensional visual embeddings for specified frame indices.

        Returns:
            np.ndarray of shape (len(frame_indices), 384) or None if unavailable.
        """
        if not frame_indices:
            return np.zeros((0, 384), dtype=np.float32)

        # Mock / deterministic mode for isolated testing without PyTorch
        if self.mock_mode:
            return self._compute_deterministic_embeddings(video_path, frame_indices)

        if not self._is_available:
            return None

        # Call external worker script via subprocess
        try:
            req_data = {
                "video_path": str(video_path),
                "frame_indices": frame_indices,
                "model_id": self.config.dinov2_model_id,
            }
            proc = subprocess.run(
                [self._py_executable, str(self._worker_path)],
                input=json.dumps(req_data),
                capture_output=True,
                text=True,
                timeout=180,
            )
            if proc.returncode != 0:
                logger.warning("External DINOv2 worker exited with code %d: %s", proc.returncode, proc.stderr)
                return None

            resp = json.loads(proc.stdout)
            embeddings = np.array(resp.get("embeddings", []), dtype=np.float32)
            if len(embeddings) != len(frame_indices):
                return None
            return embeddings
        except Exception as e:
            logger.warning("Failed to invoke isolated DINOv2 worker: %s", e)
            return None

    def _compute_deterministic_embeddings(
        self,
        video_path: Union[str, Path],
        frame_indices: List[int],
    ) -> np.ndarray:
        """Deterministic, reproducible 384-d feature representation for tests without PyTorch.

        Extracts multi-scale spatial color histograms and gradient representations.
        """
        cap = cv2.VideoCapture(str(video_path))
        embeddings = []

        for fid in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ret, frame = cap.read()
            if not ret or frame is None:
                # Zero vector if read fails
                embeddings.append(np.zeros(384, dtype=np.float32))
                continue

            # Downsample to 64x64
            small = cv2.resize(frame, (64, 64))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

            # Spatial 2x2 grid HSV histograms: 4 cells * (16 H + 8 S + 8 V) = 128
            hist_feats = []
            for r in range(2):
                for c in range(2):
                    cell = hsv[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32]
                    h_hist = cv2.calcHist([cell], [0], None, [16], [0, 180]).flatten()
                    s_hist = cv2.calcHist([cell], [1], None, [8], [0, 256]).flatten()
                    v_hist = cv2.calcHist([cell], [2], None, [8], [0, 256]).flatten()
                    cell_feat = np.concatenate([h_hist, s_hist, v_hist])
                    norm = np.linalg.norm(cell_feat)
                    if norm > 0:
                        cell_feat /= norm
                    hist_feats.append(cell_feat)
            h_part = np.concatenate(hist_feats)  # length 128

            # Spatial gradient features: 128
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag, ang = cv2.cartToPolar(gx, gy)
            grad_small = cv2.resize(mag, (16, 8)).flatten()  # length 128
            gnorm = np.linalg.norm(grad_small)
            if gnorm > 0:
                grad_small /= gnorm

            # Downsampled luminance grid: 128
            lum_small = cv2.resize(gray, (16, 8)).astype(np.float32).flatten() / 255.0  # length 128
            lnorm = np.linalg.norm(lum_small)
            if lnorm > 0:
                lum_small /= lnorm

            # Total = 128 + 128 + 128 = 384 dimensions
            vec = np.concatenate([h_part, grad_small, lum_small]).astype(np.float32)
            vnorm = np.linalg.norm(vec)
            if vnorm > 0:
                vec /= vnorm
            embeddings.append(vec)

        cap.release()
        return np.array(embeddings, dtype=np.float32)
