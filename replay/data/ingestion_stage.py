"""Stage 1 Pipeline Stage: Video Ingestion & Metadata Artifact Producer."""

from __future__ import annotations
import json
from pathlib import Path
from typing import List, Optional
from replay.core.stage import BaseStage, StageContext, StageResult
from replay.data.metadata_extractor import probe_video_metadata
from replay.schemas.video import VideoMetadata


class VideoIngestionStage(BaseStage):
    """Pipeline Stage 1: Inspects video container/stream and persists video_metadata.json."""

    def __init__(self, video_path: Path | str, name: str = "stage_01_ingest"):
        super().__init__(name=name, version="1.0.0")
        self.video_path = Path(video_path).resolve()

    @property
    def required_artifacts(self) -> List[tuple[str, str]]:
        # Root ingestion stage requires no upstream artifacts
        return []

    @property
    def produced_artifacts(self) -> List[tuple[str, str]]:
        return [("metadata", "video_metadata.json")]

    def execute(self, context: StageContext) -> StageResult:
        if not self.video_path.exists():
            raise FileNotFoundError(f"Source video does not exist: {self.video_path}")

        meta: VideoMetadata = probe_video_metadata(self.video_path)

        # Write metadata JSON artifact
        stage_dir = context.artifacts.get_stage_dir("metadata")
        meta_file = stage_dir / "video_metadata.json"

        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta.model_dump(), f, indent=2)

        desc = context.artifacts.register_artifact(
            stage_name="metadata",
            filename="video_metadata.json",
            artifact_type="json",
            source_hash=meta.source_hash,
            metadata={
                "fps": meta.fps,
                "resolution": meta.resolution_str,
                "duration_ms": meta.duration_ms,
                "video_codec": meta.video_codec,
            },
        )

        return StageResult(
            stage_name=self.name,
            success=True,
            artifacts=[desc],
            metadata={"match_id": meta.match_id},
        )
