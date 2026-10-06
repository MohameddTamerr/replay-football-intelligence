"""Unit tests for Stage 1 pipeline integration."""

from pathlib import Path
import pytest
from replay.core.config import load_config
from replay.core.pipeline import Pipeline
from replay.data.ingestion_stage import VideoIngestionStage


class TestVideoIngestionStage:
    def test_pipeline_ingestion_stage_execution(self, synthetic_video_path: Path, tmp_path: Path):
        cfg = load_config(use_cache=False)
        cfg.paths.outputs_dir = tmp_path

        stage = VideoIngestionStage(video_path=synthetic_video_path)
        pipeline = Pipeline(config=cfg, match_id="test_match_ingest")
        pipeline.add_stage(stage)

        summary = pipeline.run()
        assert summary.successful_stages == 1
        assert summary.failed_stages == 0

        # Verify output artifact
        meta_file = tmp_path / "test_match_ingest" / "metadata" / "video_metadata.json"
        assert meta_file.exists()
        assert meta_file.stat().st_size > 0

        # Verify manifest registration
        manifest = pipeline.artifacts.read_manifest()
        assert "metadata/video_metadata.json" in manifest.artifacts
        assert manifest.artifacts["metadata/video_metadata.json"].artifact_type == "json"
