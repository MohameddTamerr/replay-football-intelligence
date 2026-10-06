"""Unit tests for ArtifactManager, manifests, hashing, and caching."""

from pathlib import Path
import pytest
from replay.core.artifacts import ArtifactManager
from replay.core.exceptions import ArtifactError


class TestArtifactManager:
    def test_stage_dir_creation(self, tmp_path: Path):
        mgr = ArtifactManager(root_dir=tmp_path, match_id="match_test")
        stage_dir = mgr.get_stage_dir("detection")
        assert stage_dir.exists()
        assert stage_dir.is_dir()
        assert "detection" in str(stage_dir)

    def test_artifact_registration_and_manifest(self, tmp_path: Path):
        mgr = ArtifactManager(root_dir=tmp_path, match_id="match_test")
        target_file = mgr.get_artifact_path("detection", "detections.parquet")
        target_file.write_bytes(b"dummy parquet binary content")

        descriptor = mgr.register_artifact(
            stage_name="detection",
            filename="detections.parquet",
            artifact_type="parquet",
            metadata={"num_detections": 22},
        )

        assert descriptor.stage_name == "detection"
        assert descriptor.filename == "detections.parquet"
        assert descriptor.file_size_bytes == len(b"dummy parquet binary content")
        assert descriptor.source_hash is not None

        # Verify manifest on disk
        manifest = mgr.read_manifest()
        assert "detection/detections.parquet" in manifest.artifacts
        assert manifest.artifacts["detection/detections.parquet"].file_size_bytes == len(b"dummy parquet binary content")

    def test_artifact_exists_logic(self, tmp_path: Path):
        mgr = ArtifactManager(root_dir=tmp_path, match_id="match_test")
        assert not mgr.artifact_exists("tracking", "tracks.parquet")

        target_file = mgr.get_artifact_path("tracking", "tracks.parquet")
        target_file.write_text("{}", encoding="utf-8")
        assert mgr.artifact_exists("tracking", "tracks.parquet")

    def test_hash_computation(self, tmp_path: Path):
        mgr = ArtifactManager(root_dir=tmp_path, match_id="match_test")
        sample_file = tmp_path / "sample.txt"
        sample_file.write_text("Hello Football Intelligence", encoding="utf-8")

        h1 = mgr.compute_file_hash(sample_file)
        h2 = mgr.compute_file_hash(sample_file)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 length

        config_hash = mgr.compute_config_hash({"pitch": {"length": 105.0}})
        assert len(config_hash) == 64
