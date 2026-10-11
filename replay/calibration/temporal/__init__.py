"""Additive experimental temporal camera-calibration candidate.

This package deliberately does not alter the frozen Stage 2 calibrator or its
artifacts.  It tracks trustworthy projected pitch features between sparse
detector measurements and emits an auditable per-frame candidate.
"""

from .runner import TemporalCalibrationRunner
from .schemas import CalibrationState, SourceType, TemporalCalibrationRecord

__all__ = ["CalibrationState", "SourceType", "TemporalCalibrationRecord", "TemporalCalibrationRunner"]
