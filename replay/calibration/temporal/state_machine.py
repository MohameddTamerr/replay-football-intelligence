"""Evidence-driven state transitions for the additive candidate."""

from __future__ import annotations

from .schemas import CalibrationState


class TemporalStateMachine:
    def __init__(self, max_hold_frames: int = 10) -> None:
        self.state = CalibrationState.UNINITIALIZED
        self.hold_frames = 0
        self.max_hold_frames = max_hold_frames

    def reset_for_cut(self) -> CalibrationState:
        self.state = CalibrationState.SEARCHING
        self.hold_frames = 0
        return self.state

    def accept(self, reacquired: bool = False) -> CalibrationState:
        self.hold_frames = 0
        self.state = CalibrationState.LOCKED if reacquired or self.state in (CalibrationState.SEARCHING, CalibrationState.UNINITIALIZED, CalibrationState.REACQUIRE, CalibrationState.UNKNOWN) else CalibrationState.TRACKING
        return self.state

    def tracked(self, enough_features: bool) -> CalibrationState:
        if enough_features:
            self.hold_frames = 0
            self.state = CalibrationState.TRACKING
        else:
            self.state = CalibrationState.LOW_CONFIDENCE
        return self.state

    def hold_or_unknown(self) -> CalibrationState:
        self.hold_frames += 1
        self.state = CalibrationState.HOLD if self.hold_frames <= self.max_hold_frames else CalibrationState.UNKNOWN
        if self.state == CalibrationState.UNKNOWN:
            self.state = CalibrationState.REACQUIRE
        return self.state
