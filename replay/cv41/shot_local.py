"""Conservative, shot-local calibration expansion for CV 4.1 experiments."""
from __future__ import annotations

from typing import Any
import numpy as np

from replay.gamestate.coordinate_system import validate_homography_matrix


def expand_segment_calibrations(segments: list[dict[str, Any]], sample_rows: list[dict[str, Any]], max_anchor_gap: int = 12) -> tuple[dict[int, dict[str, Any]], int]:
    """Use direct matrices and bounded interpolation within each eligible segment.

    No extrapolation is performed. A failed sample breaks a gap because only
    adjacent successful anchors are considered and the frame bound is strict.
    """
    if max_anchor_gap < 1:
        raise ValueError("max_anchor_gap must be positive")
    by_segment: dict[str, list[dict[str, Any]]] = {str(s["segment_id"]): [] for s in segments}
    frame_to_segment = {}
    for segment in segments:
        sid = str(segment["segment_id"])
        for fid in range(int(segment["start_frame"]), int(segment["end_frame"]) + 1):
            if fid in frame_to_segment:
                raise ValueError("segments overlap")
            frame_to_segment[fid] = sid
    for row in sample_rows:
        fid = int(row["frame_id"])
        sid = frame_to_segment.get(fid)
        if sid is None or not row.get("success"):
            continue
        segment = next(s for s in segments if str(s["segment_id"]) == sid)
        if str(segment.get("tracking_suitability", "UNKNOWN")).upper() != "TRACKABLE_LIVE":
            continue
        hi = np.asarray(row.get("homography_image_to_pitch"), dtype=np.float64)
        hp = np.asarray(row.get("homography_pitch_to_image"), dtype=np.float64)
        valid_i, _ = validate_homography_matrix(hi)
        valid_p, _ = validate_homography_matrix(hp)
        if not valid_i or not valid_p or not np.all(np.isfinite(hi)) or not np.all(np.isfinite(hp)):
            continue
        by_segment[sid].append({"frame_id": fid, "H_i2p": hi, "H_p2i": hp, "confidence": float(row.get("confidence", 0.0)), "source": row.get("backend", "unknown")})

    result: dict[int, dict[str, Any]] = {}
    rejected_interpolations = 0
    for segment in segments:
        sid = str(segment["segment_id"])
        anchors = sorted(by_segment[sid], key=lambda a: a["frame_id"])
        for anchor in anchors:
            result[anchor["frame_id"]] = {"mode": "DIRECT", "H_i2p": anchor["H_i2p"], "H_p2i": anchor["H_p2i"], "confidence": anchor["confidence"], "anchor_frames": [anchor["frame_id"]], "segment_id": sid}
        for left, right in zip(anchors, anchors[1:]):
            gap = right["frame_id"] - left["frame_id"]
            if gap > max_anchor_gap or gap < 2:
                continue
            for fid in range(left["frame_id"] + 1, right["frame_id"]):
                alpha = (fid - left["frame_id"]) / float(gap)
                hp = (1.0 - alpha) * left["H_p2i"] + alpha * right["H_p2i"]
                if abs(float(hp[2, 2])) < 1e-10:
                    rejected_interpolations += 1
                    continue
                hp = hp / hp[2, 2]
                try:
                    hi = np.linalg.inv(hp)
                    if abs(float(hi[2, 2])) < 1e-10:
                        raise np.linalg.LinAlgError("normalization denominator is zero")
                    hi = hi / hi[2, 2]
                except np.linalg.LinAlgError:
                    rejected_interpolations += 1
                    continue
                valid, _ = validate_homography_matrix(hi)
                if not valid:
                    rejected_interpolations += 1
                    continue
                result[fid] = {"mode": "INTERPOLATED", "H_i2p": hi, "H_p2i": hp, "confidence": min(left["confidence"], right["confidence"]) * 0.8, "anchor_frames": [left["frame_id"], right["frame_id"]], "segment_id": sid}
    return result, rejected_interpolations


def project_point(H_i2p: np.ndarray, point: tuple[float, float] | list[float]) -> list[float] | None:
    p = np.asarray(H_i2p, dtype=np.float64) @ np.array([float(point[0]), float(point[1]), 1.0], dtype=np.float64)
    if not np.all(np.isfinite(p)) or abs(float(p[2])) < 1e-10:
        return None
    xy = p[:2] / p[2]
    return [float(xy[0]), float(xy[1])] if np.all(np.isfinite(xy)) else None
