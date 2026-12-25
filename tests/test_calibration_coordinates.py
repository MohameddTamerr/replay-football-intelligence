"""Unit tests for calibration coordinate conversions and homography transforms."""

import pytest
import numpy as np
from replay.calibration.coordinates import (
    topleft_to_replay_coords,
    replay_to_topleft_coords,
    soccernet_to_replay_coords,
    replay_to_soccernet_coords,
    get_topleft_to_replay_affine,
    convert_homography_topleft_to_replay,
    convert_homography_soccernet_to_replay,
    invert_homography,
)


class TestCalibrationCoordinates:
    def test_topleft_to_replay_roundtrip(self):
        # Known points in top-left convention [0, 105] x [0, 68]:
        # (0, 0) top-left -> (-52.5, 34.0) in RE:PLAY
        # (52.5, 34) center -> (0.0, 0.0) in RE:PLAY
        # (105, 68) bottom-right -> (52.5, -34.0) in RE:PLAY
        tl_pts = np.array([
            [0.0, 0.0],
            [52.5, 34.0],
            [105.0, 68.0],
            [25.0, 10.0],
        ])

        replay_pts = topleft_to_replay_coords(tl_pts, pitch_length_m=105.0, pitch_width_m=68.0)
        assert np.allclose(replay_pts[0], [-52.5, 34.0])
        assert np.allclose(replay_pts[1], [0.0, 0.0])
        assert np.allclose(replay_pts[2], [52.5, -34.0])

        # Roundtrip back
        reconstructed_tl = replay_to_topleft_coords(replay_pts, pitch_length_m=105.0, pitch_width_m=68.0)
        assert np.allclose(reconstructed_tl, tl_pts)

    def test_soccernet_coordinates(self):
        # Center origin
        sn_pts = np.array([
            [0.0, 0.0],
            [-52.5, 34.0],
            [52.5, -34.0],
        ])
        replay_pts = soccernet_to_replay_coords(sn_pts, flip_y=False)
        assert np.allclose(replay_pts, sn_pts)

        # Inverted Y
        replay_pts_flipped = soccernet_to_replay_coords(sn_pts, flip_y=True)
        assert np.allclose(replay_pts_flipped[:, 1], -sn_pts[:, 1])

        # Roundtrip
        back_sn = replay_to_soccernet_coords(replay_pts_flipped, flip_y=True)
        assert np.allclose(back_sn, sn_pts)

    def test_topleft_affine_matrix(self):
        T = get_topleft_to_replay_affine(pitch_length_m=105.0, pitch_width_m=68.0)
        assert T.shape == (3, 3)

        tl_center = np.array([52.5, 34.0, 1.0])
        replay_center = T @ tl_center
        assert np.allclose(replay_center[:2], [0.0, 0.0])

        tl_corner = np.array([0.0, 0.0, 1.0])
        replay_corner = T @ tl_corner
        assert np.allclose(replay_corner[:2], [-52.5, 34.0])

    def test_convert_homography_topleft(self):
        # Create a synthetic image-to-topleft homography
        # For simplicity, identity-like scaling from [1920, 1080] to [105, 68]
        sx = 105.0 / 1920.0
        sy = 68.0 / 1080.0
        H_i2tl = np.array([
            [sx, 0.0, 0.0],
            [0.0, sy, 0.0],
            [0.0, 0.0, 1.0],
        ])

        H_i2p, H_p2i = convert_homography_topleft_to_replay(H_i2tl, 105.0, 68.0)
        assert H_i2p.shape == (3, 3)
        assert H_p2i.shape == (3, 3)
        assert np.isclose(H_i2p[2, 2], 1.0)
        assert np.isclose(H_p2i[2, 2], 1.0)

        # Check image center (960, 540) maps to pitch center (0, 0)
        img_center = np.array([960.0, 540.0, 1.0])
        p_center = H_i2p @ img_center
        p_center = p_center[:2] / p_center[2]
        assert np.allclose(p_center, [0.0, 0.0], atol=1e-5)

        # Invertibility check
        prod = H_i2p @ H_p2i
        prod = prod / prod[2, 2]
        assert np.allclose(prod, np.eye(3), atol=1e-5)

    def test_convert_homography_soccernet(self):
        H_sn = np.array([
            [0.1, 0.0, 10.0],
            [0.0, 0.1, 20.0],
            [0.0, 0.0, 1.0],
        ])
        H_i2p, H_p2i = convert_homography_soccernet_to_replay(H_sn, flip_y=False)
        assert np.allclose(H_i2p, H_sn)
        assert np.isclose(H_i2p[2, 2], 1.0)
        assert np.isclose(H_p2i[2, 2], 1.0)

    def test_invert_homography(self):
        H = np.array([
            [1.2, 0.3, 50.0],
            [-0.1, 0.9, 120.0],
            [0.0005, -0.0002, 1.0],
        ])
        H_inv = invert_homography(H)
        assert np.isclose(H_inv[2, 2], 1.0)
        prod = H @ H_inv
        prod = prod / prod[2, 2]
        assert np.allclose(prod, np.eye(3), atol=1e-5)

        # Test singular matrix raises ValueError
        singular_H = np.array([
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [0.0, 0.0, 1.0],
        ])
        with pytest.raises(ValueError, match="singular or degenerate"):
            invert_homography(singular_H)
