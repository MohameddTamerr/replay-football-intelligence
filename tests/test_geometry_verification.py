import cv2
import numpy as np

from replay.calibration.geometry_verification import MARKINGS, PaintEvidence, candidates_at, choose
from replay.calibration.shot_local_orientation import project


def known_image():
    world_to_pixel = np.array([[5.1, 0, 320], [0, -4.3, 180], [0, 0, 1.]])
    image = np.full((360, 640, 3), (41, 130, 55), dtype=np.uint8)
    for _, points, _ in MARKINGS:
        coords = np.rint(project(world_to_pixel, points)).astype(np.int32)
        cv2.polylines(image, [coords], False, (240, 240, 240), 2, cv2.LINE_AA)
    probes = project(world_to_pixel, np.array([(x,y) for x in (-42,-18,0,18,42) for y in (-25,0,25)]))
    return image, np.linalg.inv(world_to_pixel), probes


def test_wrong_box_correspondence_loses_to_observed_field_geometry():
    image, known, probes = known_image()
    wrong = known.copy()
    wrong[0, 2] += 28
    selected, reason = choose(PaintEvidence(image), [(1, wrong), (2, known)], probes)
    assert reason is None and selected[1] == 2
    assert "observed_junction" in selected[3]


def test_visually_equivalent_orientation_competitors_abstain():
    image, known, probes = known_image()
    alternative = np.diag([-1., -1., 1.]) @ known
    selected, reason = choose(PaintEvidence(image), [(1, known), (2, alternative)], probes)
    assert selected is None and reason == "competing_geometries"


def test_blank_turf_is_not_evidence():
    image, known, probes = known_image()
    image[:] = (41, 130, 55)
    assert choose(PaintEvidence(image), [(1, known)], probes) == (None, "insufficient_independent_paint")


def test_hypotheses_cannot_jump_between_registration_chains():
    eye = np.eye(3)
    motion = {0: (0,0,eye), 10: (1,1,eye), 12: (1,1,eye)}
    assert [source for source, _ in candidates_at(10, {0:eye, 12:eye}, motion, 25)] == [12]
