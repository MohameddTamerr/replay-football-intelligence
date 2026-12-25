"""Synthetic, targeted checks for bounded pitch-lock tracking registration."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from replay.calibration.pitch_lock import registration
from replay.calibration.pitch_model import PitchModel


def _project(homography, points):
    projected = (homography @ np.c_[points, np.ones(len(points))].T).T
    return projected[:, :2] / projected[:, 2:3]


@pytest.fixture()
def synthetic_scene():
    """Known line evidence plus a far unrelated white-line distractor."""
    model = PitchModel()
    points = registration.canonical_samples(model)
    truth = np.array([[7.0, 0.0, 450.0], [0.0, 7.0, 270.0], [0.0, 0.0, 1.0]])
    paint = np.zeros((600, 1000), dtype=np.uint8)
    for segment in model.get_line_segments():
        endpoints = np.rint(_project(truth, np.array([segment.p1, segment.p2], dtype=float))).astype(int)
        cv2.line(paint, tuple(endpoints[0]), tuple(endpoints[1]), 255, 3)
    circle = np.rint(_project(truth, model.get_center_circle_points(180))).astype(int)
    cv2.polylines(paint, [circle], True, 255, 3)
    # A competing set of strong paint evidence far beyond the local trust
    # region.  Tracking must not jump to it.
    shifted = np.roll(paint, 80, axis=1)
    paint = np.maximum(paint, shifted)
    dist = cv2.distanceTransform(255 - paint, cv2.DIST_L2, 3)
    return truth, points, dist, np.full_like(paint, 255)


def _offset(homography, tx=0.0, ty=0.0):
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]]) @ homography


def _error(homography, truth, points):
    return float(np.median(np.linalg.norm(_project(homography, points) - _project(truth, points), axis=1)))


def test_max_nfev_candidate_path_has_no_unbound_local_error(monkeypatch, synthetic_scene):
    truth, _, dist, field = synthetic_scene
    monkeypatch.setattr(
        registration,
        "least_squares",
        lambda *args, **kwargs: SimpleNamespace(x=np.zeros(2), success=False, status=0, nfev=20),
    )
    returned, accepted, _, _ = registration.refine_homography(truth, dist, field, translation_only=True)
    assert accepted is True
    assert np.allclose(returned, truth)


@pytest.mark.parametrize("tx,ty", [(10, 0), (-10, 0), (0, 10), (0, -10), (5, 0), (-5, 0)])
def test_translation_only_recovers_local_offsets(synthetic_scene, tx, ty):
    truth, points, dist, field = synthetic_scene
    predicted = _offset(truth, tx, ty)
    returned, accepted, before, after = registration.refine_homography(predicted, dist, field, translation_only=True)
    assert accepted
    assert after < before
    assert _error(returned, truth, points) < _error(predicted, truth, points)


@pytest.mark.parametrize("tx,ty", [(10, 0), (-10, 0), (0, 10), (0, -10)])
def test_local_delta_recovers_local_offsets(synthetic_scene, tx, ty):
    truth, points, dist, field = synthetic_scene
    predicted = _offset(truth, tx, ty)
    returned, accepted, _, _ = registration.refine_homography(predicted, dist, field)
    assert accepted
    assert _error(returned, truth, points) < _error(predicted, truth, points)


def test_local_delta_recovers_small_zoom(synthetic_scene):
    truth, points, dist, field = synthetic_scene
    predicted = registration._local_delta(np.array([0.0, 0.0, 0.02, 0.02, 0.0]), (499.5, 299.5), False) @ truth
    returned, accepted, _, _ = registration.refine_homography(predicted, dist, field)
    assert accepted
    assert _error(returned, truth, points) < _error(predicted, truth, points)


def test_far_wrong_line_cannot_capture_tracking_update(synthetic_scene):
    truth, points, dist, field = synthetic_scene
    predicted = _offset(truth, 10, 0)
    returned, accepted, _, _ = registration.refine_homography(predicted, dist, field, translation_only=True)
    assert accepted
    assert _error(returned, truth, points) < 10
    assert _error(returned, predicted, points) < 20


def test_worse_candidate_is_rejected(monkeypatch, synthetic_scene):
    truth, _, dist, field = synthetic_scene
    monkeypatch.setattr(
        registration,
        "least_squares",
        lambda *args, **kwargs: SimpleNamespace(x=np.array([10_000.0, 10_000.0]), success=False, status=0, nfev=20),
    )
    returned, accepted, _, _ = registration.refine_homography(truth, dist, field, translation_only=True)
    assert not accepted
    assert np.allclose(returned, truth)


def test_degenerate_homography_is_rejected(synthetic_scene):
    _, _, dist, field = synthetic_scene
    returned, accepted, _, _ = registration.refine_homography(np.zeros((3, 3)), dist, field)
    assert not accepted
    assert np.array_equal(returned, np.zeros((3, 3)))


def test_check_excludes_out_of_view_samples_and_reports_coverage():
    dist = np.zeros((40, 40), dtype=np.float32)
    field = np.full((40, 40), 255, dtype=np.uint8)
    samples = np.array([[10.0, 10.0], [1000.0, 1000.0]])
    result = registration.visible_matched_check_error(np.eye(3), dist, field, samples)
    assert result["visible_check_samples"] == 1
    assert result["matched_check_samples"] == 1
    assert result["visibility_coverage"] == 0.5
    assert result["pixel_error"] == 0.0


def test_image_space_anchor_guard_rejects_large_scale_escape(synthetic_scene):
    truth, _, dist, field = synthetic_scene
    candidate, accepted, _, _ = registration.refine_homography(truth, dist, field)
    assert accepted
    assert np.max(np.linalg.norm(_project(candidate, registration.canonical_samples()) - _project(truth, registration.canonical_samples()), axis=1)) < 30
