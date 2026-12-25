"""Unit tests for centralized configuration loading, overrides, and paths."""

import os
from pathlib import Path
import pytest
from replay.core.config import ReplayConfig, find_project_root, load_config


class TestConfigLoading:
    def test_default_config_loads_properly(self):
        config = load_config(use_cache=False)
        assert isinstance(config, ReplayConfig)
        assert config.project.name == "RE:PLAY"
        assert config.pitch.length_m == 105.0
        assert config.pitch.width_m == 68.0
        assert config.pipeline.resume is True

    def test_paths_resolve_to_absolute(self):
        root = find_project_root()
        config = load_config(use_cache=False)
        assert config.paths.outputs_dir.is_absolute()
        assert config.paths.data_dir.is_absolute()
        assert str(root) in str(config.paths.outputs_dir)

    def test_explicit_config_override(self, tmp_path: Path):
        override_file = tmp_path / "custom.yaml"
        override_file.write_text(
            """
            pitch:
              length_m: 110.0
              width_m: 72.0
            device:
              preferred: "cpu"
            """,
            encoding="utf-8",
        )

        config = load_config(config_path=override_file, use_cache=False)
        assert config.pitch.length_m == 110.0
        assert config.pitch.width_m == 72.0
        assert config.device.preferred == "cpu"

    def test_env_var_override(self, monkeypatch):
        monkeypatch.setenv("REPLAY_DEVICE", "cpu")
        config = load_config(use_cache=False)
        assert config.device.preferred == "cpu"
