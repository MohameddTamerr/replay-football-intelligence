"""Calibration module and canonical interfaces."""

from replay.calibration.base import BaseCalibrator
from replay.calibration.pitch_model import PitchModel, PitchLineSegment
from replay.calibration.homography_validator import validate_homography, ValidationResult
from replay.calibration.coordinates import (
    soccernet_to_replay_coords,
    replay_to_soccernet_coords,
    topleft_to_replay_coords,
    replay_to_topleft_coords,
    convert_homography_soccernet_to_replay,
    convert_homography_topleft_to_replay,
    invert_homography,
)
from replay.calibration.backends.opencv_homography import OpenCVHomographyCalibrator
from replay.calibration.backends.pitch_line_calibrator import PitchLineCalibrator
from replay.calibration.backends.soccernet import SoccerNetCalibrationAdapter
from replay.calibration.sequence_runner import CalibrationSequenceRunner
from replay.calibration.visualizer import (
    draw_pitch_overlay,
    draw_topdown_view,
    create_calibration_contact_sheet,
    create_topdown_contact_sheet,
)
from replay.schemas.calibration import CalibrationResult

__all__ = [
    "BaseCalibrator",
    "PitchModel",
    "PitchLineSegment",
    "CalibrationResult",
    "validate_homography",
    "ValidationResult",
    "soccernet_to_replay_coords",
    "replay_to_soccernet_coords",
    "topleft_to_replay_coords",
    "replay_to_topleft_coords",
    "convert_homography_soccernet_to_replay",
    "convert_homography_topleft_to_replay",
    "invert_homography",
    "OpenCVHomographyCalibrator",
    "PitchLineCalibrator",
    "SoccerNetCalibrationAdapter",
    "CalibrationSequenceRunner",
    "draw_pitch_overlay",
    "draw_topdown_view",
    "create_calibration_contact_sheet",
    "create_topdown_contact_sheet",
]
