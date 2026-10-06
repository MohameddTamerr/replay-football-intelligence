"""Abstract pipeline stage interface and execution contract."""

from __future__ import annotations
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict
from replay.core.artifacts import ArtifactDescriptor, ArtifactManager
from replay.core.config import ReplayConfig
from replay.core.exceptions import StageExecutionError
from replay.core.memory import clean_memory


class StageResult(BaseModel):
    """Result summary of a pipeline stage execution."""
    model_config = ConfigDict(extra="ignore")

    stage_name: str
    success: bool
    resumed_from_cache: bool = False
    duration_seconds: float = 0.0
    artifacts: List[ArtifactDescriptor] = []
    warnings: List[str] = []
    metadata: Dict[str, Any] = {}


@dataclass
class StageContext:
    """Execution context provided to each pipeline stage."""
    match_id: str
    clip_id: str
    config: ReplayConfig
    artifacts: ArtifactManager
    device: str = "cpu"
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseStage(ABC):
    """Abstract base class for all RE:PLAY pipeline stages."""

    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version

    @property
    @abstractmethod
    def required_artifacts(self) -> List[tuple[str, str]]:
        """List of (stage_name, filename) tuples required as input for this stage."""
        pass

    @property
    @abstractmethod
    def produced_artifacts(self) -> List[tuple[str, str]]:
        """List of (stage_name, filename) tuples produced by this stage."""
        pass

    def validate_inputs(self, context: StageContext) -> bool:
        """Verify that all required input artifacts exist on disk before execution."""
        for stage_name, filename in self.required_artifacts:
            if not context.artifacts.artifact_exists(stage_name, filename):
                raise StageExecutionError(
                    self.name,
                    f"Required input artifact missing: {stage_name}/{filename}",
                )
        return True

    def validate_outputs(self, context: StageContext) -> bool:
        """Verify that all promised output artifacts were successfully created."""
        for stage_name, filename in self.produced_artifacts:
            if not context.artifacts.artifact_exists(stage_name, filename):
                raise StageExecutionError(
                    self.name,
                    f"Stage completed but produced artifact is missing: {stage_name}/{filename}",
                )
        return True

    def should_resume(self, context: StageContext) -> bool:
        """Check if all outputs already exist and resume is enabled in configuration."""
        if not context.config.pipeline.resume:
            return False

        for stage_name, filename in self.produced_artifacts:
            if not context.artifacts.artifact_exists(stage_name, filename):
                return False
        return True

    def cleanup(self, context: StageContext) -> None:
        """Stage-level teardown and memory cleanup."""
        clean_memory(verbose=False)

    @abstractmethod
    def execute(self, context: StageContext) -> StageResult:
        """Execute the core processing logic for this stage."""
        pass

    def run(self, context: StageContext) -> StageResult:
        """Template method governing input validation, caching, execution, and cleanup."""
        start_time = time.perf_counter()

        # Check for cached results
        if self.should_resume(context):
            duration = round(time.perf_counter() - start_time, 4)
            manifest = context.artifacts.read_manifest()
            cached_artifacts = [
                manifest.artifacts[f"{s}/{f}"]
                for s, f in self.produced_artifacts
                if f"{s}/{f}" in manifest.artifacts
            ]
            return StageResult(
                stage_name=self.name,
                success=True,
                resumed_from_cache=True,
                duration_seconds=duration,
                artifacts=cached_artifacts,
                metadata={"reason": "reused_cached_artifacts"},
            )

        # Validate prerequisites
        self.validate_inputs(context)

        try:
            result = self.execute(context)
            self.validate_outputs(context)
            result.duration_seconds = round(time.perf_counter() - start_time, 4)
            return result
        except Exception as e:
            if not isinstance(e, StageExecutionError):
                raise StageExecutionError(self.name, str(e)) from e
            raise
        finally:
            self.cleanup(context)


class DummyStage(BaseStage):
    """Minimal stage implementation for unit testing and pipeline verification."""

    def __init__(
        self,
        name: str = "dummy",
        required: Optional[List[tuple[str, str]]] = None,
        produced: Optional[List[tuple[str, str]]] = None,
        should_fail: bool = False,
    ):
        super().__init__(name=name, version="1.0.0")
        self._required = required or []
        self._produced = produced or [(name, "output.json")]
        self._should_fail = should_fail

    @property
    def required_artifacts(self) -> List[tuple[str, str]]:
        return self._required

    @property
    def produced_artifacts(self) -> List[tuple[str, str]]:
        return self._produced

    def execute(self, context: StageContext) -> StageResult:
        if self._should_fail:
            raise StageExecutionError(self.name, "Intentional dummy stage failure for testing")

        registered = []
        for stage_name, filename in self._produced:
            target_path = context.artifacts.get_artifact_path(stage_name, filename)
            target_path.write_text('{"dummy": "data"}', encoding="utf-8")
            desc = context.artifacts.register_artifact(
                stage_name=stage_name,
                filename=filename,
                artifact_type="json",
                metadata={"test": True},
            )
            registered.append(desc)

        return StageResult(
            stage_name=self.name,
            success=True,
            artifacts=registered,
        )
