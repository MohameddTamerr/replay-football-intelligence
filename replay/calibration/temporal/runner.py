"""Runner for an isolated, per-frame temporal calibration experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .feature_tracker import PitchFeatureTracker
from .measurement_gate import MeasurementGate
from .schemas import CalibrationState, SourceType, TemporalCalibrationRecord
from .state_machine import TemporalStateMachine


# Geometrically distributed IFAB anchors.  We filter their *tracked image
# positions*, then obtain each homography with RANSAC; no 3x3 EMA is used.
ANCHORS = np.array([
    [-52.5, -34.0], [-52.5, 34.0], [52.5, -34.0], [52.5, 34.0],
    [0.0, 0.0], [0.0, -9.15], [0.0, 9.15],
    [-36.0, -20.16], [-36.0, 20.16], [36.0, -20.16], [36.0, 20.16],
], dtype=np.float32)


def _matrix(value: Any) -> np.ndarray:
    if isinstance(value, str):
        value = json.loads(value)
    h = np.asarray(value, dtype=np.float64)
    return h / h[2, 2]


def _project(H: np.ndarray, points: np.ndarray = ANCHORS) -> np.ndarray:
    q = (H @ np.c_[points, np.ones(len(points))].T).T
    return q[:, :2] / q[:, 2:3]


def _motion_label(displacement: float) -> str:
    if displacement < 0.6:
        return "STATIC"
    if displacement < 4.0:
        return "SLOW_PAN"
    if displacement < 15.0:
        return "FAST_PAN"
    return "MIXED"


class TemporalCalibrationRunner:
    """Tracks a valid homography between sparse detector measurements.

    Representation: a geometrically distributed set of IFAB pitch anchors is
    propagated by forward/backward-verified optical flow.  Each propagated
    homography is regenerated with RANSAC from pitch-anchor correspondences.
    Thus the temporal state is constrained correspondence motion, not a direct
    average of homography entries.
    """

    def __init__(self, max_hold_frames: int = 10) -> None:
        self.gate = MeasurementGate()
        self.max_hold_frames = max_hold_frames

    @staticmethod
    def load_detector_records(path: Path | str) -> dict[int, dict[str, Any]]:
        records = json.loads(Path(path).read_text(encoding="utf-8"))
        out: dict[int, dict[str, Any]] = {}
        for r in records:
            if r.get("success", True) and r.get("homography_p2i_json"):
                out[int(r["frame_id"])] = r
        return out

    @staticmethod
    def load_cut_frames(segment_path: Path | str | None) -> set[int]:
        if not segment_path or not Path(segment_path).exists():
            return set()
        result = set()
        for line in Path(segment_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("camera_cut_before") or item.get("requires_recalibration"):
                result.add(int(item["start_frame"]))
        return result

    def run(
        self,
        video_path: Path | str,
        detector_records: dict[int, dict[str, Any]],
        cut_frames: Iterable[int] = (),
        max_frames: int | None = None,
    ) -> list[TemporalCalibrationRecord]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        cut_set = set(cut_frames)
        tracker, sm = PitchFeatureTracker(), TemporalStateMachine(self.max_hold_frames)
        H: np.ndarray | None = None
        last_conf = 0.0
        records: list[TemporalCalibrationRecord] = []
        fid = 0
        while max_frames is None or fid < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            cut = fid in cut_set and fid != 0
            if cut:
                H = None
                tracker = PitchFeatureTracker()
                sm.reset_for_cut()
            detector = detector_records.get(fid)
            old, new, flow_agreement = tracker.track(frame)
            tracked_count = len(new) if new is not None else 0
            predicted: np.ndarray | None = None
            motion = 0.0
            if H is not None and old is not None and new is not None and len(old) >= 4:
                # Anchor IDs remain fixed: source points are H's prior projections.
                H_step, mask = cv2.findHomography(old, new, cv2.RANSAC, 3.0)
                if H_step is not None:
                    proposed = H_step @ H
                    proposed /= proposed[2, 2]
                    step = float(np.median(np.linalg.norm(_project(proposed) - _project(H), axis=1)))
                    # Conservative experimental geometric-validity guard.  A
                    # proposed update beyond this is only admitted through an
                    # independently validated detector correction below.
                    if np.isfinite(step) and step <= 50.0:
                        predicted = proposed
                    motion = float(np.median(np.linalg.norm(new - old, axis=1)))
            source = SourceType.UNKNOWN
            rejection = None
            innovation = None
            reproj = None
            line_error = None
            corr = inliers = 0
            if detector is not None:
                measured = _matrix(detector["homography_p2i_json"])
                corr = int(detector.get("correspondence_count", 0))
                inliers = int(detector.get("inlier_count", corr))
                reproj = detector.get("fitted_correspondence_residual_px", detector.get("reprojection_error_px"))
                line_error = detector.get("visible_projected_line_median_distance_px", detector.get("independent_line_alignment_distance_px"))
                decision = self.gate.evaluate(predicted if predicted is not None else H, measured, ANCHORS, corr, inliers, reproj, line_error, flow_agreement if H is not None else None)
                # A large detector correction while verified pitch flow is
                # static is evidence of a bad update, not a fast pan.  This
                # does not cap legitimate high-motion updates.
                if predicted is not None and motion < 0.6 and decision.innovation_score > 45.0:
                    decision.status, decision.reason = "REJECTED_UPDATE", "static_flow_large_innovation"
                innovation, rejection = decision.innovation_score, decision.reason
                if decision.status == "ACCEPTED_UPDATE":
                    reacquired = sm.state in (CalibrationState.SEARCHING, CalibrationState.REACQUIRE, CalibrationState.UNKNOWN, CalibrationState.UNINITIALIZED)
                    H = measured
                    sm.accept(reacquired)
                    tracker.seed(frame, _project(H))
                    source = SourceType.REACQUIRED if reacquired else SourceType.DETECTOR_UPDATE
                    last_conf = float(detector.get("confidence", 0.0))
                else:
                    sm.state = CalibrationState.UPDATE_CANDIDATE if decision.status == "REJECTED_UPDATE" else CalibrationState.REACQUIRE
            elif predicted is not None:
                H = predicted
                sm.tracked(tracked_count >= 4)
                source = SourceType.TRACKED
                last_conf = max(0.0, last_conf * (0.997 if tracked_count >= 4 else 0.96))
            elif H is not None:
                state = sm.hold_or_unknown()
                source = SourceType.HELD if state == CalibrationState.HOLD else SourceType.UNKNOWN
                if source == SourceType.UNKNOWN:
                    H = None
                last_conf *= 0.92
            else:
                sm.state = CalibrationState.SEARCHING if sm.state == CalibrationState.UNINITIALIZED else CalibrationState.UNKNOWN
            inv = None
            if H is not None:
                try:
                    inv_m = np.linalg.inv(H)
                    inv = (inv_m / inv_m[2, 2]).tolist()
                except np.linalg.LinAlgError:
                    H = None
                    sm.state = CalibrationState.UNKNOWN
                    source = SourceType.UNKNOWN
            records.append(TemporalCalibrationRecord(
                frame_id=fid, timestamp_ms=int(round(fid * 1000.0 / fps)), state=sm.state.value,
                source_type=source.value, confidence=round(float(last_conf), 3),
                homography_pitch_to_image=H.tolist() if H is not None else None,
                homography_image_to_pitch=inv, correspondence_count=corr, tracked_feature_count=tracked_count,
                inlier_count=inliers, reprojection_error_px=reproj, line_alignment_error_px=line_error,
                optical_flow_agreement=round(float(flow_agreement), 3), innovation_score=None if innovation is None or not np.isfinite(innovation) else round(float(innovation), 3),
                camera_motion_class=_motion_label(motion), rejection_reason=rejection, cut_reset=cut,
            ))
            fid += 1
        cap.release()
        return records
