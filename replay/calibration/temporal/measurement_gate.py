"""Evidence gate for detector corrections; experimental values are documented."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class GateDecision:
    status: str
    innovation_score: float
    reason: str | None = None


class MeasurementGate:
    """Reject detector replacements that contradict a tracked camera prediction.

    The limits below are deliberately conservative *experimental* guards, not
    production thresholds.  They protect against degenerate geometry and gross
    disagreement while preserving valid rapid pans.
    """

    def __init__(self, min_correspondences: int = 4, min_inliers: int = 4) -> None:
        self.min_correspondences = min_correspondences
        self.min_inliers = min_inliers

    @staticmethod
    def _project(H: np.ndarray, points: np.ndarray) -> np.ndarray:
        q = (H @ np.c_[points, np.ones(len(points))].T).T
        return q[:, :2] / q[:, 2:3]

    def evaluate(
        self,
        predicted: np.ndarray | None,
        measurement: np.ndarray,
        anchors: np.ndarray,
        correspondence_count: int,
        inlier_count: int,
        reprojection_error: float | None,
        line_alignment_error: float | None,
        flow_agreement: float | None,
    ) -> GateDecision:
        if correspondence_count < self.min_correspondences or inlier_count < self.min_inliers:
            return GateDecision("REACQUIRE_CANDIDATE", float("inf"), "insufficient_geometry")
        if not np.isfinite(measurement).all() or abs(np.linalg.det(measurement)) < 1e-12:
            return GateDecision("REACQUIRE_CANDIDATE", float("inf"), "invalid_homography")
        if reprojection_error is not None and reprojection_error > 25.0:
            return GateDecision("REJECTED_UPDATE", float("inf"), "implausible_reprojection_error")
        if line_alignment_error is not None and line_alignment_error > 80.0:
            return GateDecision("REJECTED_UPDATE", float("inf"), "collapsed_line_alignment")
        if predicted is None:
            return GateDecision("ACCEPTED_UPDATE", 0.0)
        try:
            innovation = float(np.median(np.linalg.norm(self._project(predicted, anchors) - self._project(measurement, anchors), axis=1)))
        except (FloatingPointError, np.linalg.LinAlgError):
            return GateDecision("REACQUIRE_CANDIDATE", float("inf"), "projection_failure")
        # A large innovation is allowed only when tracked image motion supports it.
        if flow_agreement is not None and flow_agreement < 0.35 and innovation > 45.0:
            return GateDecision("REJECTED_UPDATE", innovation, "optical_flow_contradiction")
        return GateDecision("ACCEPTED_UPDATE", innovation)
