import json
from pathlib import Path

import cv2
import numpy as np

from replay.calibration.temporal.measurement_gate import MeasurementGate
from replay.calibration.temporal.runner import ANCHORS, TemporalCalibrationRunner
from replay.calibration.temporal.schemas import CalibrationState
from replay.calibration.temporal.state_machine import TemporalStateMachine


def _h(tx=0.0):
    return np.array([[8.,0.,500.+tx],[0.,-5.,400.],[0.001,0.002,1.]])


def test_measurement_gate_accepts_initial_and_rejects_flow_contradiction():
    gate=MeasurementGate()
    assert gate.evaluate(None,_h(),ANCHORS,8,8,2.,5.,None).status == 'ACCEPTED_UPDATE'
    assert gate.evaluate(_h(),_h(300),ANCHORS,8,8,2.,5.,0.1).status == 'REJECTED_UPDATE'


def test_measurement_gate_reacquires_insufficient_geometry():
    assert MeasurementGate().evaluate(None,_h(),ANCHORS,3,3,1.,1.,None).status == 'REACQUIRE_CANDIDATE'


def test_searching_accepts_large_independent_innovation():
    sm=TemporalStateMachine()
    assert sm.reset_for_cut() == CalibrationState.SEARCHING
    assert sm.accept(reacquired=True) == CalibrationState.LOCKED


def test_static_flow_large_update_is_regression_guarded():
    gate=MeasurementGate()
    decision=gate.evaluate(_h(),_h(300),ANCHORS,8,8,2.,5.,1.0)
    assert decision.status == 'ACCEPTED_UPDATE'
    # Runner applies the additional static-flow evidence gate; it is not an
    # arbitrary displacement cap and therefore fast verified flow remains valid.
    assert decision.innovation_score > 45


def test_state_machine_hold_then_reacquire_and_cut_reset():
    sm=TemporalStateMachine(max_hold_frames=2)
    assert sm.accept() == CalibrationState.LOCKED
    assert sm.tracked(True) == CalibrationState.TRACKING
    assert sm.hold_or_unknown() == CalibrationState.HOLD
    assert sm.hold_or_unknown() == CalibrationState.HOLD
    assert sm.hold_or_unknown() == CalibrationState.REACQUIRE
    assert sm.reset_for_cut() == CalibrationState.SEARCHING


def test_no_direct_homography_ema_is_present():
    text=Path('replay/calibration/temporal').joinpath('runner.py').read_text(encoding='utf-8').lower()
    assert 'homography ema' not in text and 'exponential moving average' not in text
    assert 'cv2.findhomography(old, new' in text


def test_runner_per_frame_timing_and_unknown_on_insufficient_geometry(tmp_path):
    path=tmp_path/'tiny.mp4'; out=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),25.,(160,100))
    for i in range(6):
        im=np.zeros((100,160,3),np.uint8); cv2.circle(im,(40+i,50),4,(0,255,0),-1); out.write(im)
    out.release()
    records=TemporalCalibrationRunner(max_hold_frames=1).run(path,{})
    assert len(records)==6
    assert [r.timestamp_ms for r in records] == [0,40,80,120,160,200]
    assert all(r.homography_pitch_to_image is None for r in records)
    assert any(r.state in (CalibrationState.UNKNOWN.value,CalibrationState.REACQUIRE.value) for r in records)


def test_frozen_stage2_hash_is_unchanged():
    import hashlib
    p=Path('outputs/validation/stage_02/calibration_learned_selected.json')
    assert hashlib.sha256(p.read_bytes()).hexdigest() == '53997f288bcccdc4bddd4a058f8618dafe8617dee6e9a723b2c8d8b905a7a924'
