"""Core orchestration, hardware utilities, and base classes for RE:PLAY."""

from replay.core.artifacts import ArtifactDescriptor, ArtifactManager, MatchManifest
from replay.core.config import ReplayConfig, get_config, load_config
from replay.core.device import DeviceInfo, get_device_info, resolve_device
from replay.core.exceptions import (
    ArtifactError,
    ConfigurationError,
    DeviceError,
    ReplayError,
    SchemaValidationError,
    StageExecutionError,
    SubprocessExecutionError,
)
from replay.core.logging import setup_logging
from replay.core.memory import clean_memory, get_process_ram_mb, stage_memory_guard
from replay.core.pipeline import Pipeline, PipelineSummary
from replay.core.stage import BaseStage, DummyStage, StageContext, StageResult
from replay.core.subprocess_runner import SubprocessResult, run_command

__all__ = [
    # Artifacts
    "ArtifactDescriptor",
    "ArtifactManager",
    "MatchManifest",
    # Config
    "ReplayConfig",
    "get_config",
    "load_config",
    # Device
    "DeviceInfo",
    "get_device_info",
    "resolve_device",
    # Exceptions
    "ArtifactError",
    "ConfigurationError",
    "DeviceError",
    "ReplayError",
    "SchemaValidationError",
    "StageExecutionError",
    "SubprocessExecutionError",
    # Logging
    "setup_logging",
    # Memory
    "clean_memory",
    "get_process_ram_mb",
    "stage_memory_guard",
    # Pipeline
    "Pipeline",
    "PipelineSummary",
    # Stage
    "BaseStage",
    "DummyStage",
    "StageContext",
    "StageResult",
    # Subprocess
    "SubprocessResult",
    "run_command",
]
