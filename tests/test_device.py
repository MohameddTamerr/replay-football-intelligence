"""Unit tests for device detection, NVIDIA GPU probing, and CPU fallback."""

import pytest
from replay.core.device import DeviceInfo, get_device_info, resolve_device


class TestDeviceManagement:
    def test_cpu_fallback_works_unconditionally(self):
        info = get_device_info(preferred="cpu", allow_fallback=True)
        assert isinstance(info, DeviceInfo)
        assert info.selected_device == "cpu"
        assert info.device_name == "CPU"
        assert resolve_device(preferred="cpu") == "cpu"
        assert "CPU explicitly requested" in info.selection_reason

    def test_device_info_properties(self):
        info = get_device_info(preferred="cuda", allow_fallback=True)
        assert info.selected_device in ["cuda", "cpu"]
        assert isinstance(info.cuda_available, bool)
        assert isinstance(info.nvidia_gpu_detected, bool)
        assert isinstance(info.driver_detected, bool)
        assert isinstance(info.pytorch_installed, bool)
        assert len(info.selection_reason) > 0
