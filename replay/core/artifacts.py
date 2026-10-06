"""Artifact management, serialization tracking, and disk caching."""

from __future__ import annotations
import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field
from replay.core.exceptions import ArtifactError


class ArtifactDescriptor(BaseModel):
    """Metadata describing a saved pipeline artifact."""
    model_config = ConfigDict(extra="ignore")

    stage_name: str
    artifact_type: str  # "parquet", "json", "jsonl", "mp4", "gltf"
    filename: str
    path: str  # String path relative to match directory
    schema_version: str = "2.0.0"
    created_at: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    source_hash: Optional[str] = None
    config_hash: Optional[str] = None
    file_size_bytes: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MatchManifest(BaseModel):
    """Manifest tracking all artifacts produced for a given match execution."""
    model_config = ConfigDict(extra="ignore")

    match_id: str
    schema_version: str = "2.0.0"
    updated_at: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    artifacts: Dict[str, ArtifactDescriptor] = Field(default_factory=dict)


class ArtifactManager:
    """Manages disk artifacts, manifests, and content hashes for a match."""

    def __init__(self, root_dir: Path | str, match_id: str):
        self.root_dir = Path(root_dir)
        self.match_id = match_id
        self.match_dir = self.root_dir / match_id
        self.manifest_file = self.match_dir / "manifest.json"
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Create match root and standard subdirectories if not present."""
        self.match_dir.mkdir(parents=True, exist_ok=True)

    def get_stage_dir(self, stage_name: str) -> Path:
        """Return and create the output directory for a specific pipeline stage."""
        stage_dir = self.match_dir / stage_name
        stage_dir.mkdir(parents=True, exist_ok=True)
        return stage_dir

    def get_artifact_path(self, stage_name: str, filename: str) -> Path:
        """Return the target file path for an artifact."""
        return self.get_stage_dir(stage_name) / filename

    def artifact_exists(self, stage_name: str, filename: str) -> bool:
        """Check if an artifact exists on disk with non-zero size."""
        target = self.get_artifact_path(stage_name, filename)
        return target.exists() and target.stat().st_size > 0

    def compute_file_hash(self, file_path: Path) -> str:
        """Compute SHA-256 hash of a file on disk."""
        if not file_path.exists():
            raise ArtifactError(f"Cannot hash non-existent file: {file_path}")
        sha = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha.update(chunk)
        return sha.hexdigest()

    def compute_config_hash(self, config_data: Any) -> str:
        """Compute SHA-256 hash of a configuration object or dictionary."""
        if hasattr(config_data, "model_dump"):
            dumped = config_data.model_dump()
        elif hasattr(config_data, "__dict__"):
            dumped = config_data.__dict__
        else:
            dumped = config_data
        raw = json.dumps(dumped, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def read_manifest(self) -> MatchManifest:
        """Read the match manifest from disk or return a fresh instance."""
        if not self.manifest_file.exists():
            return MatchManifest(match_id=self.match_id)
        try:
            with open(self.manifest_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return MatchManifest(**data)
        except Exception as e:
            raise ArtifactError(f"Failed to read manifest file {self.manifest_file}: {e}")

    def write_manifest(self, manifest: MatchManifest) -> None:
        """Save the updated manifest to disk."""
        manifest.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        try:
            with open(self.manifest_file, "w", encoding="utf-8") as f:
                json.dump(manifest.model_dump(), f, indent=2)
        except Exception as e:
            raise ArtifactError(f"Failed to write manifest file {self.manifest_file}: {e}")

    def register_artifact(
        self,
        stage_name: str,
        filename: str,
        artifact_type: str,
        source_hash: Optional[str] = None,
        config_hash: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ArtifactDescriptor:
        """Register a newly produced artifact into the match manifest."""
        target_path = self.get_artifact_path(stage_name, filename)
        if not target_path.exists():
            raise ArtifactError(f"Cannot register missing artifact: {target_path}")

        file_size = target_path.stat().st_size
        file_hash = self.compute_file_hash(target_path)

        # Path relative to match directory
        rel_path = str(target_path.relative_to(self.match_dir)).replace("\\", "/")

        descriptor = ArtifactDescriptor(
            stage_name=stage_name,
            artifact_type=artifact_type,
            filename=filename,
            path=rel_path,
            source_hash=source_hash or file_hash,
            config_hash=config_hash,
            file_size_bytes=file_size,
            metadata=metadata or {},
        )

        manifest = self.read_manifest()
        key = f"{stage_name}/{filename}"
        manifest.artifacts[key] = descriptor
        self.write_manifest(manifest)
        return descriptor
