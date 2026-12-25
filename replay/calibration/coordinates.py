"""Canonical coordinate conversion utilities for sports pitch transformations."""

from __future__ import annotations
from typing import Tuple
import numpy as np


def topleft_to_replay_coords(
    points: np.ndarray,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> np.ndarray:
    """Convert points from Top-Left origin convention [0, L] x [0, W] to canonical RE:PLAY.
    
    Top-Left Convention:
    - (0.0, 0.0) is Top-Left pitch corner (Left Goal line, Far Touchline).
    - X in [0, L] (Left to Right).
    - Y in [0, W] (Far Touchline to Near Touchline, pointing downwards).
    
    Canonical RE:PLAY Convention:
    - (0.0, 0.0) is Pitch Center.
    - X in [-L/2, +L/2] (Left Goal line to Right Goal line).
    - Y in [-W/2, +W/2] (Near Touchline to Far Touchline, pointing upwards).
    """
    pts = np.asarray(points, dtype=np.float64)
    orig_shape = pts.shape
    pts_2d = pts.reshape(-1, 2)

    x_replay = pts_2d[:, 0] - (pitch_length_m / 2.0)
    y_replay = (pitch_width_m / 2.0) - pts_2d[:, 1]

    return np.column_stack([x_replay, y_replay]).reshape(orig_shape)


def replay_to_topleft_coords(
    points: np.ndarray,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> np.ndarray:
    """Convert points from canonical RE:PLAY to Top-Left origin convention."""
    pts = np.asarray(points, dtype=np.float64)
    orig_shape = pts.shape
    pts_2d = pts.reshape(-1, 2)

    x_tl = pts_2d[:, 0] + (pitch_length_m / 2.0)
    y_tl = (pitch_width_m / 2.0) - pts_2d[:, 1]

    return np.column_stack([x_tl, y_tl]).reshape(orig_shape)


def soccernet_to_replay_coords(
    points: np.ndarray,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    flip_y: bool = False,
) -> np.ndarray:
    """Convert points from SoccerNet pitch coordinate convention to canonical RE:PLAY.
    
    SoccerNet standard uses center origin (0, 0) with [-52.5, 52.5] and [-34, 34].
    When flip_y=True, inverts the Y axis if the external camera model inverted top/bottom.
    """
    pts = np.asarray(points, dtype=np.float64)
    orig_shape = pts.shape
    pts_2d = pts.reshape(-1, 2).copy()

    if flip_y:
        pts_2d[:, 1] = -pts_2d[:, 1]

    return pts_2d.reshape(orig_shape)


def replay_to_soccernet_coords(
    points: np.ndarray,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    flip_y: bool = False,
) -> np.ndarray:
    """Convert points from canonical RE:PLAY to SoccerNet coordinate convention."""
    return soccernet_to_replay_coords(points, pitch_length_m, pitch_width_m, flip_y=flip_y)


def get_topleft_to_replay_affine(
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> np.ndarray:
    """Return 3x3 transformation matrix T such that P_replay = T @ P_topleft."""
    hl = pitch_length_m / 2.0
    hw = pitch_width_m / 2.0
    return np.array([
        [1.0,  0.0, -hl],
        [0.0, -1.0,  hw],
        [0.0,  0.0, 1.0],
    ], dtype=np.float64)


def convert_homography_topleft_to_replay(
    H_image_to_pitch_tl: np.ndarray,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an image-to-topleft homography to canonical RE:PLAY homographies.
    
    Returns:
        (H_image_to_pitch_replay, H_pitch_to_image_replay)
    """
    T = get_topleft_to_replay_affine(pitch_length_m, pitch_width_m)
    H_img2pitch = T @ H_image_to_pitch_tl
    H_img2pitch = H_img2pitch / H_img2pitch[2, 2]
    H_pitch2img = np.linalg.inv(H_img2pitch)
    H_pitch2img = H_pitch2img / H_pitch2img[2, 2]
    return H_img2pitch, H_pitch2img


def convert_homography_soccernet_to_replay(
    H_image_to_pitch_sn: np.ndarray,
    flip_y: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a SoccerNet image-to-pitch homography to canonical RE:PLAY homographies."""
    if flip_y:
        T = np.array([
            [1.0,  0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0,  0.0, 1.0],
        ], dtype=np.float64)
        H_img2pitch = T @ H_image_to_pitch_sn
    else:
        H_img2pitch = H_image_to_pitch_sn.copy()

    H_img2pitch = H_img2pitch / H_img2pitch[2, 2]
    H_pitch2img = np.linalg.inv(H_img2pitch)
    H_pitch2img = H_pitch2img / H_pitch2img[2, 2]
    return H_img2pitch, H_pitch2img


def invert_homography(H: np.ndarray) -> np.ndarray:
    """Invert 3x3 homography matrix with numerical conditioning and normalization."""
    H_mat = np.asarray(H, dtype=np.float64)
    if H_mat.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homography matrix, got shape {H_mat.shape}")

    det = np.linalg.det(H_mat)
    if np.abs(det) < 1e-12:
        raise ValueError(f"Homography matrix is singular or degenerate (det={det:.2e})")

    inv = np.linalg.inv(H_mat)
    if np.abs(inv[2, 2]) > 1e-12:
        inv = inv / inv[2, 2]
    return inv
