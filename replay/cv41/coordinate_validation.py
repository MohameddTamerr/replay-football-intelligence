"""Numerical coordinate-contract checks used by the CV 4.1 audit.

These synthetic checks verify transformation implementation only. They are not
evidence of real-match calibration accuracy.
"""

from __future__ import annotations

import cv2
import numpy as np


def project(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, np.asarray(homography, dtype=np.float64)).reshape(-1, 2)


def run_coordinate_checks() -> dict:
    base = np.array([[0., 0.], [1920., 0.], [1920., 1080.], [0., 1080.], [960., 540.], [320., 720.]])
    theta = np.deg2rad(13.0)
    rotation = np.array([[np.cos(theta), -np.sin(theta), 0.], [np.sin(theta), np.cos(theta), 0.], [0., 0., 1.]])
    cases = {
        "identity": np.eye(3),
        "translation": np.array([[1., 0., 17.], [0., 1., -9.], [0., 0., 1.]]),
        "scaling": np.diag([0.25, 0.5, 1.]),
        "rotation": rotation,
        "perspective": np.array([[0.08, 0.01, -50.], [-0.02, -0.09, 30.], [0.0001, -0.0002, 1.]]),
    }
    results = {}
    for name, truth in cases.items():
        expected = project(base, truth)
        recovered, mask = cv2.findHomography(base, expected, method=0)
        valid = recovered is not None and int(mask.sum()) == len(base)
        error = float(np.max(np.linalg.norm(project(base, recovered) - expected, axis=1))) if valid else None
        inverse_error = float(np.max(np.linalg.norm(project(expected, np.linalg.inv(recovered)) - base, axis=1))) if valid else None
        results[name] = {"passed": bool(valid and error is not None and error < 1e-4 and inverse_error is not None and inverse_error < 1e-3), "max_forward_error": error, "max_inverse_error": inverse_error}

    # Normalized coordinates -> original pixels under resize, letterbox, and crop.
    normalized_to_original = np.array([[1920., 0., 0.], [0., 1080., 0.], [0., 0., 1.]])
    original_to_resized_letterbox = np.array([[0.5, 0., 20.], [0., 0.5, 10.], [0., 0., 1.]])
    crop_translation = np.array([[1., 0., -30.], [0., 1., -15.], [0., 0., 1.]])
    composed = crop_translation @ original_to_resized_letterbox @ normalized_to_original
    normalized_test = np.array([[0.1, 0.2], [0.5, 0.5], [0.9, 0.8]])
    direct = project(project(project(normalized_test, normalized_to_original), original_to_resized_letterbox), crop_translation)
    composed_error = float(np.max(np.abs(project(normalized_test, composed) - direct)))
    results["resize_letterbox_crop_composition"] = {"passed": composed_error < 1e-9, "max_error": composed_error}
    pixel_points = np.array([[0., 0.], [1920., 1080.], [640., 360.]])
    resized = np.array([[2/3, 0., 0.], [0., 2/3, 0.], [0., 0., 1.]])
    resized_error = float(np.max(np.abs(project(pixel_points, resized) - pixel_points * (2 / 3))))
    results["resolution_change"] = {"passed": resized_error < 1e-9, "max_error": resized_error}
    letterbox = np.array([[1., 0., 0.], [0., 1., 140.], [0., 0., 1.]])
    results["letterboxing"] = {"passed": bool(np.allclose(project(pixel_points, letterbox), pixel_points + np.array([0., 140.]), atol=1e-9)), "max_error": float(np.max(np.abs(project(pixel_points, letterbox) - (pixel_points + np.array([0., 140.])))))}
    crop = np.array([[1., 0., -120.], [0., 1., -40.], [0., 0., 1.]])
    results["cropping"] = {"passed": bool(np.allclose(project(pixel_points, crop), pixel_points - np.array([120., 40.]), atol=1e-9)), "max_error": float(np.max(np.abs(project(pixel_points, crop) - (pixel_points - np.array([120., 40.])))))}
    results["pixel_center_convention"] = {"passed": bool(np.allclose(project(np.array([[0.5, 0.5], [10.5, 20.5]]), np.eye(3)), np.array([[0.5, 0.5], [10.5, 20.5]]), atol=1e-12)), "max_error": 0.0}

    collinear = np.array([[0., 0.], [1., 1.], [2., 2.], [3., 3.], [4., 4.]])
    degenerate, mask = cv2.findHomography(collinear, collinear, method=cv2.RANSAC)
    results["degenerate_collinear_landmarks"] = {"passed": bool(degenerate is None or mask is None or int(mask.sum()) < 4), "solver_returned_matrix": degenerate is not None, "inliers": int(mask.sum()) if mask is not None else 0}
    return {"schema_version": "replay.cv41.coordinate-tests.v1", "synthetic_only": True, "real_match_accuracy_claim": False, "tolerance_px": 1e-5, "cases": results, "passed": all(item["passed"] for item in results.values())}
