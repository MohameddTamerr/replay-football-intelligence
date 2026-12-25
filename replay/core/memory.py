"""Memory management utilities and GPU cache hygiene."""

from __future__ import annotations
import gc
import logging
import os
from contextlib import contextmanager
from typing import Dict, Generator, Optional

logger = logging.getLogger(__name__)


def clean_memory(verbose: bool = False) -> Dict[str, Optional[float]]:
    """Perform in-process memory cleanup: Python garbage collection & optional CUDA cache purge.
    
    CRITICAL ARCHITECTURAL NOTE:
    `torch.cuda.empty_cache()` merely releases cached unallocated memory back to the
    NVIDIA driver; it does NOT defragment VRAM or release memory held by persistent PyTorch
    tensors or third-party C++ libraries. The primary RE:PLAY strategy for guaranteed 100%
    VRAM reclamation between heavy inference stages is ISOLATED SUBPROCESS TERMINATION.
    """
    # 1. Force Python Garbage Collection
    collected = gc.collect()

    vram_allocated_mb: Optional[float] = None
    vram_reserved_mb: Optional[float] = None

    # 2. Optional CUDA cleanup
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            vram_allocated_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
            vram_reserved_mb = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 2)
    except Exception as e:
        logger.debug(f"CUDA cache purge skipped: {e}")

    stats = {
        "gc_collected_objects": float(collected),
        "vram_allocated_mb": vram_allocated_mb,
        "vram_reserved_mb": vram_reserved_mb,
        "ram_rss_mb": get_process_ram_mb(),
    }

    if verbose:
        logger.info(f"Memory cleanup complete: {stats}")

    return stats


def get_process_ram_mb() -> Optional[float]:
    """Return the Resident Set Size (RSS) memory of the current process in MB."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return round(process.memory_info().rss / (1024 ** 2), 2)
    except Exception:
        return None


@contextmanager
def stage_memory_guard(stage_name: str, clean_on_exit: bool = True) -> Generator[None, None, None]:
    """Context manager ensuring memory cleanup is executed before and after a pipeline stage."""
    logger.debug(f"Entering stage memory guard for '{stage_name}'")
    clean_memory(verbose=False)
    try:
        yield
    finally:
        if clean_on_exit:
            logger.debug(f"Exiting stage memory guard for '{stage_name}' - cleaning memory")
            clean_memory(verbose=False)
