import numpy as np

from replay.cv41.shot_local import expand_segment_calibrations, project_point


def _sample(frame_id, *, success=True, h=None):
    h = np.asarray(h if h is not None else np.eye(3), dtype=float)
    try:
        inverse = np.linalg.inv(h)
    except np.linalg.LinAlgError:
        inverse = np.zeros((3, 3))
    return {
        "frame_id": frame_id,
        "success": success,
        "homography_image_to_pitch": h.tolist(),
        "homography_pitch_to_image": inverse.tolist(),
        "confidence": 0.8,
        "backend": "test",
    }


def test_shot_local_expansion_is_bounded_and_does_not_extrapolate():
    segments = [{"segment_id": "a", "start_frame": 0, "end_frame": 12, "tracking_suitability": "TRACKABLE_LIVE"}]
    expanded, rejected = expand_segment_calibrations(segments, [_sample(0), _sample(12)])
    assert set(expanded) == set(range(13))
    assert expanded[0]["mode"] == "DIRECT"
    assert expanded[6]["mode"] == "INTERPOLATED"
    assert expanded[6]["anchor_frames"] == [0, 12]
    assert rejected == 0


def test_failed_sample_breaks_interpolation_gap():
    segments = [{"segment_id": "a", "start_frame": 0, "end_frame": 24, "tracking_suitability": "TRACKABLE_LIVE"}]
    expanded, _ = expand_segment_calibrations(segments, [_sample(0), _sample(12, success=False), _sample(24)])
    assert set(expanded) == {0, 24}


def test_interpolation_never_crosses_segment_or_unknown_interval():
    segments = [
        {"segment_id": "a", "start_frame": 0, "end_frame": 11, "tracking_suitability": "TRACKABLE_LIVE"},
        {"segment_id": "unknown", "start_frame": 12, "end_frame": 17, "tracking_suitability": "UNKNOWN"},
        {"segment_id": "b", "start_frame": 18, "end_frame": 29, "tracking_suitability": "TRACKABLE_LIVE"},
    ]
    expanded, _ = expand_segment_calibrations(segments, [_sample(0), _sample(12), _sample(18)])
    assert set(expanded) == {0, 18}
    assert expanded[18]["segment_id"] == "b"


def test_degenerate_homography_is_not_used_and_projection_can_be_unknown():
    segments = [{"segment_id": "a", "start_frame": 0, "end_frame": 12, "tracking_suitability": "TRACKABLE_LIVE"}]
    bad = _sample(0, h=np.zeros((3, 3)))
    bad["homography_pitch_to_image"] = np.zeros((3, 3)).tolist()
    expanded, _ = expand_segment_calibrations(segments, [bad, _sample(12)])
    assert set(expanded) == {12}
    assert project_point(np.zeros((3, 3)), (10, 20)) is None

