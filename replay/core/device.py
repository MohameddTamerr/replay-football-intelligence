"""Device management and hardware discovery utilities (NVIDIA hardware, Driver, and PyTorch)."""

from __future__ import annotations
import logging
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceInfo:
    """Detailed hardware and runtime environment information."""
    # Physical Hardware
    nvidia_gpu_detected: bool
    gpu_name: str
    physical_vram_gb: Optional[float]
    driver_detected: bool
    driver_version: Optional[str]

    # PyTorch Runtime
    pytorch_installed: bool
    pytorch_version: Optional[str]
    pytorch_cuda_build: bool
    cuda_available: bool
    cuda_capability: Optional[tuple[int, int]]
    torch_vram_gb: Optional[float]

    # RE:PLAY Decision
    selected_device: str  # "cuda" or "cpu"
    selection_reason: str

    @property
    def device_type(self) -> str:
        """Backward-compatible alias for selected_device."""
        return self.selected_device

    @property
    def device_name(self) -> str:
        """Backward-compatible alias for selected device name."""
        if self.selected_device == "cuda" and self.gpu_name != "N/A":
            return self.gpu_name
        return "CPU"

    @property
    def total_memory_gb(self) -> Optional[float]:
        """Backward-compatible alias for available VRAM."""
        return self.torch_vram_gb or self.physical_vram_gb


def probe_nvidia_smi() -> tuple[bool, str, Optional[float], bool, Optional[str]]:
    """Probe physical NVIDIA hardware and driver version using nvidia-smi.
    
    Returns:
        (gpu_detected, gpu_name, vram_gb, driver_detected, driver_version)
    """
    smi_path = shutil.which("nvidia-smi")
    if not smi_path:
        return False, "N/A", None, False, None

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        line = proc.stdout.strip()
        if not line:
            return False, "N/A", None, False, None

        parts = [p.strip() for p in line.split(",")]
        name = parts[0] if len(parts) > 0 else "NVIDIA GPU"
        driver = parts[1] if len(parts) > 1 else None
        vram_gb = None
        if len(parts) > 2 and "MiB" in parts[2]:
            try:
                mib_val = float(parts[2].replace("MiB", "").strip())
                vram_gb = round(mib_val / 1024.0, 2)
            except ValueError:
                pass

        return True, name, vram_gb, driver is not None, driver
    except Exception as e:
        logger.debug(f"nvidia-smi probe non-fatal exception: {e}")
        return False, "N/A", None, False, None


def get_device_info(preferred: str = "cuda", allow_fallback: bool = True) -> DeviceInfo:
    """Inspect system hardware and determine the active compute device.
    
    Distinguishes physical NVIDIA hardware and driver presence from PyTorch CUDA availability.
    Never raises an exception if CUDA or PyTorch is absent.
    """
    # 1. Physical Hardware Probe
    hw_detected, hw_name, hw_vram, driver_detected, driver_ver = probe_nvidia_smi()

    # 2. PyTorch Probe
    pyt_installed = False
    pyt_ver = None
    pyt_cuda_build = False
    cuda_avail = False
    cuda_cap = None
    torch_vram = None

    try:
        import torch
        pyt_installed = True
        pyt_ver = torch.__version__
        pyt_cuda_build = getattr(torch.version, "cuda", None) is not None
        cuda_avail = torch.cuda.is_available()

        if cuda_avail:
            if not hw_detected:
                hw_detected = True
                hw_name = torch.cuda.get_device_name(0)
            cuda_cap = torch.cuda.get_device_capability(0)
            props = torch.cuda.get_device_properties(0)
            torch_vram = round(props.total_memory / (1024 ** 3), 2)
    except Exception as e:
        logger.debug(f"PyTorch probe skipped or failed: {e}")

    # 3. RE:PLAY Selection Logic
    if preferred == "cuda" and cuda_avail:
        selected = "cuda"
        reason = "CUDA-enabled PyTorch detected and active"
    elif preferred == "cuda":
        selected = "cpu"
        if hw_detected and not pyt_installed:
            reason = "NVIDIA hardware detected, but PyTorch is not installed in this environment"
        elif hw_detected and not pyt_cuda_build:
            reason = "NVIDIA hardware detected, but installed PyTorch is a CPU-only build"
        elif hw_detected and not cuda_avail:
            reason = "NVIDIA hardware detected, but CUDA is unavailable in current runtime"
        else:
            reason = "No NVIDIA GPU hardware detected"
    else:
        selected = "cpu"
        reason = "CPU explicitly requested by configuration"

    return DeviceInfo(
        nvidia_gpu_detected=hw_detected,
        gpu_name=hw_name,
        physical_vram_gb=hw_vram,
        driver_detected=driver_detected,
        driver_version=driver_ver,
        pytorch_installed=pyt_installed,
        pytorch_version=pyt_ver,
        pytorch_cuda_build=pyt_cuda_build,
        cuda_available=cuda_avail,
        cuda_capability=cuda_cap,
        torch_vram_gb=torch_vram,
        selected_device=selected,
        selection_reason=reason,
    )


def resolve_device(preferred: str = "cuda", allow_fallback: bool = True) -> str:
    """Convenience string helper returning 'cuda' or 'cpu'."""
    info = get_device_info(preferred=preferred, allow_fallback=allow_fallback)
    return info.selected_device
