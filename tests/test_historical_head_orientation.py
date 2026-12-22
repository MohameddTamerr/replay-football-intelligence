from __future__ import annotations

import numpy as np

from scripts.estimate_historical_head_orientation import head_crop


def test_head_crop_preserves_tracker_box_provenance_geometry() -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    crop, evidence = head_crop(frame, {"x1": 100, "y1": 200, "x2": 150, "y2": 300})
    assert evidence["head_width_px"] == 28
    assert evidence["head_height_px"] == 28
    assert evidence["head_bbox_xyxy"] == [111, 200, 139, 228]
    assert crop.shape == (28, 28, 3)


def test_head_crop_clips_at_image_boundary() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    crop, evidence = head_crop(frame, {"x1": -20, "y1": -10, "x2": 20, "y2": 90})
    assert evidence["head_bbox_xyxy"][0] == 0
    assert evidence["head_bbox_xyxy"][1] == 0
    assert crop.size > 0
