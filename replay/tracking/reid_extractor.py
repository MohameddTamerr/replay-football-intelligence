"""ReID feature extraction manager with disk-level caching and subprocess isolation."""

from __future__ import annotations
import hashlib
import json
import logging
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional
import numpy as np

from replay.core.exceptions import ReplayError

logger = logging.getLogger(__name__)
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


def get_file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class ReIDFeatureExtractor:
    """Manages appearance embedding extraction and disk caching for multi-object tracking."""

    def __init__(
        self,
        python_path: Optional[Path | str] = None,
        worker_script: Optional[Path | str] = None,
        weights_path: Optional[Path | str] = None,
        model_family: str = "osnet",
        device: str = "cuda",
    ):
        self.python_path = Path(
            python_path or (WORKSPACE_ROOT / "external" / "replay-track" / "Scripts" / "python.exe")
        ).resolve()
        self.worker_script = Path(
            worker_script or (WORKSPACE_ROOT / "external" / "reid_worker.py")
        ).resolve()
        default_weights = (
            WORKSPACE_ROOT / "models" / "tracking" / "osnet_x0_25_msmt17.pth"
            if model_family == "osnet"
            else WORKSPACE_ROOT / "models" / "tracking" / "reid_mobilenet_v3_small.pth"
        )
        self.weights_path = Path(weights_path or default_weights).resolve()
        self.model_family = model_family
        self.device = device
        self._cached_embeddings: Dict[str, np.ndarray] = {}
        self._cached_kit_descriptors: Dict[str, np.ndarray] = {}

    def extract_or_load_embeddings(
        self,
        video_path: Path | str,
        detections_jsonl_path: Path | str,
        cache_path: Path | str,
        force_recompute: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Load embeddings and kit descriptors from disk cache or execute worker subprocess."""
        v_path = Path(video_path).resolve()
        det_path = Path(detections_jsonl_path).resolve()
        c_path = Path(cache_path).resolve()

        if not c_path.suffix:
            c_path = c_path.with_suffix(".npz")

        # 1. Check if cache exists
        if not force_recompute and c_path.exists() and c_path.stat().st_size > 1024:
            logger.info(f"Loading cached ReID appearance embeddings from {c_path.name}...")
            try:
                data = np.load(str(c_path), allow_pickle=True)
                det_ids = data["detection_ids"]
                feats = data["embeddings"]
                self._cached_embeddings = {
                    str(det_ids[i]): feats[i] for i in range(len(det_ids))
                }
                if "kit_descriptors" in data:
                    kit_feats = data["kit_descriptors"]
                    self._cached_kit_descriptors = {
                        str(det_ids[i]): kit_feats[i] for i in range(len(det_ids))
                    }
                logger.info(f"Loaded {len(self._cached_embeddings)} ReID embeddings and {len(self._cached_kit_descriptors)} kit descriptors from cache.")
                return self._cached_embeddings
            except Exception as e:
                logger.warning(f"Failed to read existing ReID cache ({e}), recomputing...")

        # 2. Execute worker subprocess inside external/replay-track
        logger.info(f"Extracting appearance embeddings ({self.model_family}) via {self.python_path.name} on {self.device}...")
        cmd = [
            str(self.python_path),
            str(self.worker_script),
            "--video-path",
            str(v_path),
            "--detections-jsonl",
            str(det_path),
            "--output-cache",
            str(c_path),
            "--model-family",
            self.model_family,
            "--device",
            self.device,
        ]
        if self.weights_path.exists():
            cmd.extend(["--weights-path", str(self.weights_path)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise ReplayError(f"ReID embedding extraction subprocess failed:\n{proc.stderr}")

        # Parse worker output
        data = np.load(str(c_path), allow_pickle=True)
        det_ids = data["detection_ids"]
        feats = data["embeddings"]
        self._cached_embeddings = {
            str(det_ids[i]): feats[i] for i in range(len(det_ids))
        }
        if "kit_descriptors" in data:
            kit_feats = data["kit_descriptors"]
            self._cached_kit_descriptors = {
                str(det_ids[i]): kit_feats[i] for i in range(len(det_ids))
            }
        logger.info(f"Extracted and cached {len(self._cached_embeddings)} embeddings to {c_path.name}")
        return self._cached_embeddings

    def get_embedding(self, detection_id: str) -> Optional[np.ndarray]:
        """Retrieve pre-extracted appearance embedding vector for a detection ID."""
        return self._cached_embeddings.get(str(detection_id))

    def get_kit_descriptor(self, detection_id: str) -> Optional[np.ndarray]:
        """Retrieve pre-extracted torso kit descriptor for a detection ID."""
        return self._cached_kit_descriptors.get(str(detection_id))
