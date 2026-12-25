"""Pipeline orchestrator for sequential, resumable stage execution."""

from __future__ import annotations
import logging
import time
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict
from replay.core.artifacts import ArtifactManager
from replay.core.config import ReplayConfig
from replay.core.device import resolve_device
from replay.core.exceptions import StageExecutionError
from replay.core.stage import BaseStage, StageContext, StageResult

logger = logging.getLogger(__name__)


class PipelineSummary(BaseModel):
    """Execution summary across all executed pipeline stages."""
    model_config = ConfigDict(extra="ignore")

    match_id: str
    total_stages: int
    successful_stages: int
    failed_stages: int
    resumed_stages: int
    total_duration_seconds: float
    stage_results: Dict[str, StageResult]


class Pipeline:
    """Sequential pipeline runner coordinating BaseStage implementations."""

    def __init__(
        self,
        config: ReplayConfig,
        match_id: str,
        clip_id: str = "main",
        stages: Optional[List[BaseStage]] = None,
    ):
        self.config = config
        self.match_id = match_id
        self.clip_id = clip_id
        self.stages: List[BaseStage] = stages or []
        self.artifacts = ArtifactManager(
            root_dir=config.paths.outputs_dir,
            match_id=match_id,
        )
        self.device = resolve_device(
            preferred=config.device.preferred,
            allow_fallback=config.device.allow_cpu_fallback,
        )

    def add_stage(self, stage: BaseStage) -> Pipeline:
        """Append a stage to the execution sequence."""
        self.stages.append(stage)
        return self

    def run(self) -> PipelineSummary:
        """Run all configured stages in order."""
        logger.info(f"Starting pipeline run for match '{self.match_id}' ({len(self.stages)} stages)")
        overall_start = time.perf_counter()

        context = StageContext(
            match_id=self.match_id,
            clip_id=self.clip_id,
            config=self.config,
            artifacts=self.artifacts,
            device=self.device,
        )

        results: Dict[str, StageResult] = {}
        resumed_count = 0
        success_count = 0
        failed_count = 0

        for stage in self.stages:
            logger.info(f"Executing stage: {stage.name} (v{stage.version})")
            try:
                result = stage.run(context)
                results[stage.name] = result

                if result.resumed_from_cache:
                    logger.info(f"Stage '{stage.name}' resumed from cache ({result.duration_seconds:.2f}s)")
                    resumed_count += 1
                else:
                    logger.info(f"Stage '{stage.name}' completed successfully ({result.duration_seconds:.2f}s)")
                success_count += 1

            except Exception as e:
                failed_count += 1
                logger.error(f"Stage '{stage.name}' failed: {e}")
                results[stage.name] = StageResult(
                    stage_name=stage.name,
                    success=False,
                    warnings=[str(e)],
                )
                if self.config.pipeline.stop_on_failure:
                    logger.warning("Pipeline halted due to stage failure (pipeline.stop_on_failure=True)")
                    break

        total_duration = round(time.perf_counter() - overall_start, 4)
        summary = PipelineSummary(
            match_id=self.match_id,
            total_stages=len(self.stages),
            successful_stages=success_count,
            failed_stages=failed_count,
            resumed_stages=resumed_count,
            total_duration_seconds=total_duration,
            stage_results=results,
        )

        logger.info(
            f"Pipeline finished: {success_count}/{len(self.stages)} stages passed "
            f"({resumed_count} cached, {failed_count} failed) in {total_duration:.2f}s"
        )
        return summary
