"""Unit tests for deterministic timestamp and frame index conversions."""

import pytest
from replay.data.timestamps import frame_to_timestamp, timestamp_to_frame


class TestTimestampConversions:
    def test_standard_25fps_conversions(self):
        fps = 25.0
        # Frame 0 -> 0 ms
        assert frame_to_timestamp(0, fps) == 0
        assert timestamp_to_frame(0, fps) == 0

        # Frame 25 -> 1000 ms (1 second)
        assert frame_to_timestamp(25, fps) == 1000
        assert timestamp_to_frame(1000, fps) == 25

        # Frame 1 -> 40 ms
        assert frame_to_timestamp(1, fps) == 40
        assert timestamp_to_frame(40, fps) == 1

        # Intermediate timestamps round correctly
        assert timestamp_to_frame(38, fps) == 1
        assert timestamp_to_frame(20, fps) == 1  # 20ms * 25 / 1000 = 0.5 -> 1
        assert timestamp_to_frame(15, fps) == 0  # 15ms * 25 / 1000 = 0.375 -> 0

    def test_standard_30fps_conversions(self):
        fps = 30.0
        assert frame_to_timestamp(0, fps) == 0
        assert frame_to_timestamp(30, fps) == 1000
        assert timestamp_to_frame(1000, fps) == 30

    def test_fractional_fps_broadcast(self):
        # 29.97 fps (NTSC broadcast)
        fps = 29.97
        t_ms = frame_to_timestamp(30, fps)
        assert abs(t_ms - 1001) <= 1
        assert timestamp_to_frame(1001, fps) == 30

        # 59.94 fps
        fps_high = 59.94
        t_ms_high = frame_to_timestamp(60, fps_high)
        assert abs(t_ms_high - 1001) <= 1

        # 23.976 fps (Cinema)
        fps_cine = 23.976
        t_ms_cine = frame_to_timestamp(24, fps_cine)
        assert abs(t_ms_cine - 1001) <= 1

    def test_invalid_negative_frame_raises(self):
        with pytest.raises(ValueError):
            frame_to_timestamp(-1, 25.0)

    def test_invalid_negative_timestamp_raises(self):
        with pytest.raises(ValueError):
            timestamp_to_frame(-50, 25.0)

    def test_invalid_zero_or_negative_fps_raises(self):
        with pytest.raises(ValueError):
            frame_to_timestamp(10, 0.0)
        with pytest.raises(ValueError):
            timestamp_to_frame(100, -25.0)
