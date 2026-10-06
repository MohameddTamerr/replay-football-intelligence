"""Centralized configuration loading and validation using Pydantic v2."""

from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseModel, ConfigDict, Field
from replay.core.exceptions import ConfigurationError


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = "RE:PLAY"
    version: str = "2.0.0.dev0"


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    outputs_dir: Path = Path("outputs")
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    logs_dir: Path = Path("outputs/logs")


class VideoConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    target_fps: float = 25.0
    max_clip_duration_s: float = 30.0


class PitchConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    length_m: float = Field(105.0, gt=50.0, lt=150.0)
    width_m: float = Field(68.0, gt=30.0, lt=100.0)
    origin: str = "center"
    max_ball_height_m: float = 15.0


class DeviceConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    preferred: str = "cuda"  # "cuda" or "cpu"
    allow_cpu_fallback: bool = True
    max_vram_gb: float = 4.0
    empty_cache_on_cleanup: bool = True


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    resume: bool = True
    hash_validation: bool = True
    stop_on_failure: bool = True


class ArtifactsConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    root: Path = Path("outputs")
    manifest_filename: str = "manifest.json"
    overwrite: bool = False


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    level: str = "INFO"
    console: bool = True
    file: bool = True
    filename: str = "replay.log"


class SubprocessConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    timeout_seconds: int = 600
    conda_base_env: str = "base"
    legacy_sn_env: str = "replay-sn-py39"
    action_spotting_env: str = "replay-action"


class ReplayConfig(BaseModel):
    """Top-level RE:PLAY configuration."""
    model_config = ConfigDict(extra="ignore")

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    pitch: PitchConfig = Field(default_factory=PitchConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    artifacts: ArtifactsConfig = Field(default_factory=ArtifactsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    subprocess: SubprocessConfig = Field(default_factory=SubprocessConfig)

    def resolve_paths(self, base_dir: Path) -> ReplayConfig:
        """Resolve all relative paths against the project root directory."""
        self.paths.outputs_dir = (base_dir / self.paths.outputs_dir).resolve()
        self.paths.data_dir = (base_dir / self.paths.data_dir).resolve()
        self.paths.models_dir = (base_dir / self.paths.models_dir).resolve()
        self.paths.logs_dir = (base_dir / self.paths.logs_dir).resolve()
        self.artifacts.root = (base_dir / self.artifacts.root).resolve()
        return self


def find_project_root() -> Path:
    """Locate the project root by searching upwards for pyproject.toml or configs directory."""
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists() or (parent / "configs" / "default.yaml").exists():
            return parent
    return Path.cwd()


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into base dictionary."""
    merged = dict(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


_CACHED_CONFIG: Optional[ReplayConfig] = None


def load_config(
    config_path: Optional[Path | str] = None,
    project_root: Optional[Path] = None,
    use_cache: bool = True,
) -> ReplayConfig:
    """Load configuration from default YAML, apply local overrides, and validate."""
    global _CACHED_CONFIG
    if use_cache and _CACHED_CONFIG is not None and config_path is None:
        return _CACHED_CONFIG

    root = project_root or find_project_root()
    default_config_path = root / "configs" / "default.yaml"
    local_config_path = root / "configs" / "local.yaml"

    config_dict: Dict[str, Any] = {}

    if default_config_path.exists():
        try:
            with open(default_config_path, "r", encoding="utf-8") as f:
                content = yaml.safe_load(f)
                if content:
                    config_dict = content
        except Exception as e:
            raise ConfigurationError(f"Failed to read default configuration from {default_config_path}: {e}")

    # Merge local override if exists
    if local_config_path.exists():
        try:
            with open(local_config_path, "r", encoding="utf-8") as f:
                local_content = yaml.safe_load(f)
                if local_content:
                    config_dict = _deep_merge(config_dict, local_content)
        except Exception as e:
            raise ConfigurationError(f"Failed to read local configuration from {local_config_path}: {e}")

    # Merge explicit config_path if provided
    if config_path is not None:
        explicit_path = Path(config_path)
        if not explicit_path.is_absolute():
            explicit_path = root / explicit_path
        if not explicit_path.exists():
            raise ConfigurationError(f"Specified configuration file does not exist: {explicit_path}")
        try:
            with open(explicit_path, "r", encoding="utf-8") as f:
                explicit_content = yaml.safe_load(f)
                if explicit_content:
                    config_dict = _deep_merge(config_dict, explicit_content)
        except Exception as e:
            raise ConfigurationError(f"Failed to read specified config from {explicit_path}: {e}")

    # Environment variable overrides
    if "REPLAY_DEVICE" in os.environ:
        if "device" not in config_dict:
            config_dict["device"] = {}
        config_dict["device"]["preferred"] = os.environ["REPLAY_DEVICE"]

    try:
        config = ReplayConfig(**config_dict)
        config.resolve_paths(root)
    except Exception as e:
        raise ConfigurationError(f"Configuration validation failed: {e}")

    if use_cache:
        _CACHED_CONFIG = config
    return config


def get_config() -> ReplayConfig:
    """Return the active global configuration."""
    return load_config()
