"""Pitch coordinates projection and physical motion gating using Stage 2 calibration."""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from replay.schemas.common import PixelBoundingBox

logger = logging.getLogger(__name__)


class PitchMotionGater:
    """Projects image detections into pitch coordinates (meters) and enforces physical displacement gates."""

    def __init__(
        self,
        calibration_json_path: Optional[Path | str] = None,
        max_physical_speed_mps: float = 14.0,  # Max realistic football sprint speed (14 m/s ~ 50 km/h)
        max_jump_meters_per_frame: float = 2.0,  # Max single frame displacement at 25 FPS (0.04s * 14m/s = 0.56m, with 2.0m tolerance)
    ):
        self.max_physical_speed_mps = max_physical_speed_mps
        self.max_jump_meters = max_jump_meters_per_frame
        self.homographies_by_frame: Dict[int, np.ndarray] = {}
        self.registration_chain_by_frame: Dict[int, int] | None = None
        if calibration_json_path:
            self.load_calibration(calibration_json_path)

    def load_calibration(self, calibration_json_path: Path | str) -> int:
        """Load per-frame homographies from Stage 2 calibration artifact."""
        p = Path(calibration_json_path).resolve()
        if not p.exists():
            logger.warning("Calibration file not found at %s. Pitch gating will use fallback.", p)
            return 0

        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            from replay.calibration.explicit_timeline import explicit_calibration_index
            self.registration_chain_by_frame = None
            self.homographies_by_frame.clear()
            explicit = explicit_calibration_index(data)
            if explicit is not None:
                self.registration_chain_by_frame = {fid: entry["registration_chain"] for fid, entry in explicit.items()}
                self.homographies_by_frame = {fid: entry["homography_i2p"] for fid, entry in explicit.items()
                                              if entry["homography_i2p"] is not None}
                return len(self.homographies_by_frame)
            count = 0
            for item in data:
                f_id = item.get("frame_id")
                h_str = item.get("homography_i2p_json")
                if f_id is not None and h_str:
                    try:
                        h_mat = np.array(json.loads(h_str), dtype=np.float64)
                        if h_mat.shape == (3, 3):
                            self.homographies_by_frame[f_id] = h_mat
                            count += 1
                    except Exception:
                        pass
            logger.info("Loaded %d frame homographies from %s", count, p)
            return count
        except Exception as e:
            logger.warning("Could not parse calibration file: %e", e)
            return 0

    def get_homography_for_frame(self, frame_id: int, max_frame_dist: int = 30) -> Optional[np.ndarray]:
        """Get homography for frame, falling back to nearest calibrated frame within max_frame_dist."""
        if frame_id in self.homographies_by_frame:
            return self.homographies_by_frame[frame_id]
        if self.registration_chain_by_frame is not None or not self.homographies_by_frame:
            return None
        # Find nearest frame
        nearest_f = min(self.homographies_by_frame.keys(), key=lambda f: abs(f - frame_id))
        if abs(nearest_f - frame_id) <= max_frame_dist:
            return self.homographies_by_frame[nearest_f]
        return None

    def allows_pitch_association(self, prior_frame: int, frame: int) -> bool:
        chains = self.registration_chain_by_frame
        return chains is None or (prior_frame in self.homographies_by_frame and frame in self.homographies_by_frame
                                  and chains[prior_frame] == chains[frame])

    def project_bottom_center_to_pitch(
        self,
        bbox: PixelBoundingBox,
        frame_id: int,
    ) -> Optional[Tuple[float, float]]:
        """Project bbox bottom-center (player feet contact point) to pitch coordinates (meters)."""
        h_mat = self.get_homography_for_frame(frame_id)
        if h_mat is None:
            return None

        u = (bbox.x1 + bbox.x2) / 2.0
        v = bbox.y2  # Feet contact point

        pt_img = np.array([u, v, 1.0], dtype=np.float64)
        pt_pitch = h_mat @ pt_img
        if abs(pt_pitch[2]) < 1e-7:
            return None

        x_pitch = float(pt_pitch[0] / pt_pitch[2])
        y_pitch = float(pt_pitch[1] / pt_pitch[2])

        # Sanity check: pitch dimensions are 105m x 68m (+/- 10m buffer)
        if abs(x_pitch) > 70.0 or abs(y_pitch) > 50.0:
            return None

        return (x_pitch, y_pitch)

    def compute_pitch_displacement(
        self,
        pt1: Optional[Tuple[float, float]],
        pt2: Optional[Tuple[float, float]],
    ) -> Optional[float]:
        """Compute Euclidean distance in pitch meters between two projected points."""
        if pt1 is None or pt2 is None:
            return None
        return float(np.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1]))

    def is_displacement_physically_possible(
        self,
        pt_prev: Optional[Tuple[float, float]],
        pt_curr: Optional[Tuple[float, float]],
        frame_gap: int = 1,
    ) -> bool:
        """Check if displacement between two frames is physically feasible for a human player."""
        if pt_prev is None or pt_curr is None:
            # Fallback to image-space gating
            return True
        dist = np.hypot(pt_curr[0] - pt_prev[0], pt_curr[1] - pt_prev[1])
        allowed = self.max_jump_meters * max(1, frame_gap)
        return bool(dist <= allowed)
