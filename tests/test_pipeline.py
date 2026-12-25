"""Unit tests for BaseStage, DummyStage, and Pipeline orchestrator."""

from pathlib import Path
import pytest
from replay.core.config import load_config
from replay.core.pipeline import Pipeline
from replay.core.stage import DummyStage


class TestPipelineOrchestration:
    def test_successful_multi_stage_pipeline(self, tmp_path: Path):
        config = load_config(use_cache=False)
        config.paths.outputs_dir = tmp_path

        stage1 = DummyStage(
            name="stage1_ingest",
            produced=[("stage1_ingest", "meta.json")],
        )
        stage2 = DummyStage(
            name="stage2_detect",
            required=[("stage1_ingest", "meta.json")],
            produced=[("stage2_detect", "boxes.json")],
        )

        pipeline = Pipeline(config=config, match_id="test_match_001")
        pipeline.add_stage(stage1).add_stage(stage2)

        summary = pipeline.run()
        assert summary.total_stages == 2
        assert summary.successful_stages == 2
        assert summary.failed_stages == 0
        assert summary.resumed_stages == 0

        # Run again: should resume both stages from cache
        summary_resume = pipeline.run()
        assert summary_resume.resumed_stages == 2
        assert summary_resume.stage_results["stage1_ingest"].resumed_from_cache is True
        assert summary_resume.stage_results["stage2_detect"].resumed_from_cache is True

    def test_failed_stage_halts_pipeline(self, tmp_path: Path):
        config = load_config(use_cache=False)
        config.paths.outputs_dir = tmp_path
        config.pipeline.stop_on_failure = True

        stage1 = DummyStage(name="stage1", produced=[("stage1", "a.json")])
        stage2_fail = DummyStage(name="stage2_broken", should_fail=True)
        stage3_never = DummyStage(name="stage3_unreached")

        pipeline = Pipeline(config=config, match_id="test_fail_match")
        pipeline.add_stage(stage1).add_stage(stage2_fail).add_stage(stage3_never)

        summary = pipeline.run()
        assert summary.successful_stages == 1
        assert summary.failed_stages == 1
        assert "stage3_unreached" not in summary.stage_results

    def test_missing_prerequisite_artifact_fails_cleanly(self, tmp_path: Path):
        config = load_config(use_cache=False)
        config.paths.outputs_dir = tmp_path

        # Stage requires an artifact that was never produced
        stage_orphan = DummyStage(
            name="orphan_stage",
            required=[("non_existent_stage", "missing.json")],
            produced=[("orphan_stage", "out.json")],
        )

        pipeline = Pipeline(config=config, match_id="test_missing_match")
        pipeline.add_stage(stage_orphan)

        summary = pipeline.run()
        assert summary.failed_stages == 1
        assert summary.successful_stages == 0
