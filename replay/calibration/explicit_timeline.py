"""Parse explicit calibration timelines without falling back across unknown frames."""
from __future__ import annotations

import json
import numpy as np

TIMELINE = "shot-local-v1"


def explicit_calibration_index(rows, expected_frames=None):
    """Return None for legacy sparse artifacts, or validate an explicit dense artifact."""
    if not any("calibration_timeline" in row for row in rows):
        return None
    if expected_frames is not None and len(rows) != expected_frames:
        raise ValueError("Explicit calibration must cover every source frame")
    result = {}
    for frame, row in enumerate(rows):
        if row.get("calibration_timeline") != TIMELINE or row.get("frame_id") != frame:
            raise ValueError("Explicit calibration must use contiguous zero-based source frames")
        mode = row["mode"]
        if mode not in {"DIRECT", "INTERPOLATED", "HELD", "UNAVAILABLE"}:
            raise ValueError(f"Invalid calibration mode at frame {frame}")
        matrix = inverse = None
        if mode != "UNAVAILABLE":
            anchor = row["source_anchor_frame"]
            if not 0 <= anchor < len(rows) or rows[anchor]["mode"] != "DIRECT":
                raise ValueError(f"Missing direct source anchor at frame {frame}")
            if (rows[anchor]["shot_id"], rows[anchor]["registration_chain"]) != (
                    row["shot_id"], row["registration_chain"]):
                raise ValueError(f"Calibration source crosses a camera or registration boundary at frame {frame}")
            matrix = np.asarray(json.loads(row["homography_i2p_json"]), dtype=float)
            inverse = np.asarray(json.loads(row["homography_p2i_json"]), dtype=float)
            if any(item.shape != (3, 3) or not np.isfinite(item).all() for item in (matrix, inverse)):
                raise ValueError(f"Nonfinite calibration at frame {frame}")
            product = matrix @ inverse
            if abs(product[2, 2]) < 1e-12 or not np.allclose(product / product[2, 2], np.eye(3), atol=1e-5):
                raise ValueError(f"Inconsistent calibration inverse at frame {frame}")
        elif any(row.get(key) is not None for key in ("homography_i2p_json", "homography_p2i_json")):
            raise ValueError(f"Unavailable calibration carries a matrix at frame {frame}")
        result[frame] = {
            "mode": mode, "homography_i2p": matrix, "homography_p2i": inverse,
            "confidence": float(row["confidence"]), "source": row["backend"],
            "status": "VALID" if matrix is not None else "UNAVAILABLE", "shot_id": row["shot_id"],
            "registration_chain": row["registration_chain"], "source_anchor_frame": row.get("source_anchor_frame"),
        }
    return result
