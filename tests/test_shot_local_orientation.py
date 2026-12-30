"""Regression checks for label-free shot-local orientation repair."""
import json

import numpy as np
import pytest

from replay.calibration.explicit_timeline import TIMELINE, explicit_calibration_index
from replay.calibration import shot_local_orientation as repair
from replay.gamestate.reconstructor import GameStateReconstructor
from replay.tracking.pitch_gating import PitchMotionGater


def sample(frame, matrix, confidence=.8):
    return {"frame_id": frame, "success": True, "homography_image_to_pitch": matrix.tolist(),
            "confidence": confidence}


def pose():
    return np.array([[.15, 0, -48], [0, -.15, 28], [0, 0, 1.0]])


def test_global_assignment_rejects_incompatible_goal_end_with_good_local_axes():
    matrix = pose()
    wrong_end = matrix.copy()
    wrong_end[0, 2] += 72
    probes = np.array([(x, y) for x in (128, 200, 272, 344) for y in (130, 190, 270)])
    anchors = [(i * 12, wrong_end if i == 3 else matrix, np.eye(3)) for i in range(7)]
    assert set(repair.consistent_anchors(anchors, probes)) == {0, 12, 24, 48, 60, 72}
    assert not repair.consistent_anchors(anchors[:2], probes)


def test_unresolved_orientation_tie_abstains():
    matrix = pose()
    competing = matrix.copy()
    competing[0, 2] += 60
    probes = np.array([(x, y) for x in (140, 200, 260, 320) for y in (130, 190, 270)])
    anchors = [(i * 12, matrix if i < 3 else competing, np.eye(3)) for i in range(6)]
    assert repair.consistent_anchors(anchors, probes) == {}


def test_shot_break_keeps_unknown_and_tracker_cannot_fall_back(monkeypatch, tmp_path):
    matrix = pose()
    motion = {frame: (int(frame >= 7), int(frame >= 7), np.eye(3)) for frame in (0, 2, 4, 6, 7, 8)}
    monkeypatch.setattr(repair, "motion_timeline", lambda *args: (motion, (640, 360), []))
    records, _ = repair.resolve_timeline(tmp_path / "fixture.avi", [sample(i, matrix) for i in (0, 2, 4, 7)],
                                         9, 25, {7})
    assert records[6]["source_anchor_frame"] == 4
    assert records[6]["confidence"] == pytest.approx(.64)
    assert [row["mode"] for row in records[7:]] == ["UNAVAILABLE", "UNAVAILABLE"]
    assert records[7]["shot_id"] == 1
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(records))
    index = GameStateReconstructor().load_calibration_index(path, 9, 25)
    tracker = PitchMotionGater(path)
    assert index[7]["homography_i2p"] is None
    assert tracker.get_homography_for_frame(7) is None
    assert not tracker.allows_pitch_association(6, 7)

    records[7] = {**records[6], "frame_id": 7, "shot_id": 1, "registration_chain": 1}
    with pytest.raises(ValueError, match="boundary"):
        explicit_calibration_index(records, 9)


def test_legacy_payload_does_not_become_a_dense_timeline():
    assert explicit_calibration_index([{"frame_id": 0, "success": True}]) is None
    with pytest.raises(ValueError, match="contiguous"):
        explicit_calibration_index([{"calibration_timeline": TIMELINE, "frame_id": 4}])

def test_image_registration_recovers_motion_and_rejects_unrelated_cut():
    import cv2

    rng = np.random.default_rng(27)
    previous = rng.integers(0, 256, size=(270, 480), dtype=np.uint8)
    previous = cv2.GaussianBlur(previous, (5, 5), 0)
    shift = np.array([[1, 0, 7], [0, 1, -4]])
    current = cv2.warpAffine(previous, shift.astype(float), (480, 270))
    matrix = repair.register_pair(previous, current)
    assert matrix is not None
    probe = np.array([[80, 70], [180, 130], [360, 190]])
    np.testing.assert_allclose(repair.project(matrix, probe), probe + [7, -4], atol=.3)
    unrelated = cv2.GaussianBlur(rng.integers(0, 256, size=(270, 480), dtype=np.uint8), (5, 5), 0)
    assert repair.register_pair(previous, unrelated) is None

def test_near_tie_without_large_geometric_disagreement_keeps_supported_anchors():
    matrix = pose()
    alternative = matrix.copy()
    alternative[0, 2] += 10
    probes = np.array([(x, y) for x in (140, 200, 260, 320) for y in (130, 190, 270)])
    anchors = [(i * 12, matrix if i < 3 else alternative, np.eye(3)) for i in range(6)]
    assert set(repair.consistent_anchors(anchors, probes)) == set(range(0, 72, 12))
