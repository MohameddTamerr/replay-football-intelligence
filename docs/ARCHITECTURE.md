# RE:PLAY v2 — System Architecture & Design Specification

## 1. Executive Overview

**RE:PLAY** is a modular football intelligence platform designed to ingest raw broadcast video, reconstruct the canonical ground-truth state of the match on a standardized 2D/3D pitch, detect high-leverage tactical decisions and mistakes, evaluate counterfactual alternatives, and recreate situations for interactive 2D analysis, 3D simulation, and VR cognitive training.

### 1.1 Core Engineering Principles

1. **Layered Schema Hierarchy**: Raw perception outputs (bounding boxes, camera parameters, tracklets) are strictly separated from ground-truth spatial state (`GameState`) and higher-level tactical inference (`TacticalState`, `DecisionAssessment`). Perception outputs can exist, be inspected, and be cached before tactical analytics are invoked.
2. **Backend-Independent Adapter Layer**: Detection, tracking, and calibration algorithms are strictly isolated behind conceptual interfaces (`BaseDetector`, `BaseTracker`, `BaseCalibrator`). No specific neural architecture (such as YOLOv8 or ByteTrack) is hardcoded as the permanent architecture. All backends are pluggable and evaluated through automated benchmarks.
3. **Artifact-First Pipeline**: Every pipeline stage produces a stable, disk-cached artifact (`.parquet` or `.json`). Downstream stages consume artifacts directly without re-executing upstream models.
4. **Multi-Environment Process Isolation**: As detailed in [docs/ENVIRONMENTS.md](file:///c:/Users/user/Downloads/RE;PLAY/docs/ENVIRONMENTS.md), legacy research environments (e.g. `sn-gamestate` with Python 3.9 and TrackLab) execute in isolated subprocesses. The main RE:PLAY runtime operates under modern Python 3.10/3.11.
5. **Hardware-Aware Execution**: Tailored specifically for consumer-grade hardware (**NVIDIA RTX 3050 4GB VRAM**, 32GB RAM, Intel i5-12500 on Windows). The orchestrator enforces single-GPU subprocess concurrency (`MAX_GPU_SUBPROCESSES = 1`), explicit VRAM reclamation upon subprocess exit, and CPU fallback for geometric and tactical calculations.

---

## 2. Artifact-First Pipeline Flow

Every major stage reads the previous stage's artifact from disk and outputs its own immutable artifact. This enables resumable execution, step-by-step validation, and zero VRAM overlap.

```mermaid
graph TD
    A[Raw Video: match.mp4] -->|Stage 1: Ingestion| B[video_metadata.json & clips/]
    B -->|Stage 2: Calibration| C[calibration.parquet]
    B -->|Stage 3: Detection| D[detections.parquet]
    D -->|Stage 4: Tracking & ReID| E[tracks.parquet]
    E -->|Stage 5: Identity & Jersey| F[identity.parquet]
    
    C -->|Stage 6: State Fusion| G[gamestate.parquet]
    E -->|Stage 6: State Fusion| G
    F -->|Stage 6: State Fusion| G
    
    B -->|Stage 7: Action Spotting| H[events.parquet]
    G -->|Stage 8: Possession & Ball Flight| I[possession.parquet]
    H -->|Stage 8: Possession & Ball Flight| I
    
    G -->|Stage 9: Tactical Features| J[tactical.parquet]
    I -->|Stage 9: Tactical Features| J
    
    J -->|Stage 10: Decision Analysis| K[decisions.parquet]
    K -->|Stage 11: Mistake Detection| L[mistakes.json]
    L -->|Stage 12: Alternatives| M[counterfactuals.json]
    
    L -->|Stage 13: Clip Extraction| N[mistake_clips/]
    M -->|Stage 14: 2D Tactical Replay| O[2D Web Viewer]
    M -->|Stage 15: 3D Digital Twin| P[3D Scenario Asset glTF]
    P -->|Stage 16: VR Training| Q[VR Scenario OpenXR/WebXR]
```

---

## 3. Canonical Schema Hierarchy

To avoid over-nesting while strictly preserving the boundary between perception and tactical inference, RE:PLAY defines a **four-tier schema hierarchy**:

```
+-------------------------------------------------------------------------+
| Tier 1: PerceptionState                                                 |
| - frame_id, timestamp_ms, camera_state, detections, raw_tracks, ball    |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| Tier 2: GameState (Ground-Truth Spatial Pitch Reconstruction)           |
| - pitch_coordinates (X, Y in meters), player identities, velocities    |
| - ball 3D/pitch position, possession, match event context               |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| Tier 3: TacticalState                                                   |
| - pitch control surface, passing lanes openness, spatial pressure       |
| - defensive line height, team compactness, expected threat (xT)         |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| Tier 4: DecisionAssessment                                              |
| - observed action vs alternative decisions, mistake score, explanation  |
+-------------------------------------------------------------------------+
```

### 3.1 Pydantic v2 Schema Specification

```python
from __future__ import annotations
from enum import Enum
from typing import List, Optional, Tuple, Dict, Any
from pydantic import BaseModel, Field

# ---------------------------------------------------------
# Common Primitives
# ---------------------------------------------------------

class EntityRole(str, Enum):
    PLAYER = "player"
    GOALKEEPER = "goalkeeper"
    REFEREE = "referee"
    BALL = "ball"
    UNKNOWN = "unknown"

class TeamSide(str, Enum):
    HOME = "home"
    AWAY = "away"
    REFEREE = "referee"
    UNKNOWN = "unknown"

class BoundingBox(BaseModel):
    xmin: float = Field(..., ge=0.0, le=1.0)
    ymin: float = Field(..., ge=0.0, le=1.0)
    xmax: float = Field(..., ge=0.0, le=1.0)
    ymax: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)

class PitchPoint(BaseModel):
    x: float = Field(..., description="Pitch length in meters [-52.5, +52.5]")
    y: float = Field(..., description="Pitch width in meters [-34.0, +34.0]")
    z: float = Field(default=0.0, description="Height in meters above turf [0.0, 15.0]")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

class Velocity2D(BaseModel):
    vx: float = Field(..., description="Velocity X in m/s")
    vy: float = Field(..., description="Velocity Y in m/s")
    speed_kmh: float = Field(..., description="Scalar speed in km/h")

# ---------------------------------------------------------
# Tier 1: PerceptionState (Raw Vision Artifacts)
# ---------------------------------------------------------

class CameraParameters(BaseModel):
    camera_id: str = "main_broadcast"
    homography_matrix: Optional[List[List[float]]] = Field(
        default=None, description="3x3 projective homography matrix (image -> pitch)"
    )
    is_calibrated: bool = False
    calibration_confidence: float = 0.0
    field_keypoints_detected: int = 0
    backend: str = "tvcalib"

class DetectionItem(BaseModel):
    detection_id: int
    role: EntityRole
    bbox: BoundingBox
    feature_embedding: Optional[List[float]] = None

class TrackedEntity(BaseModel):
    track_id: int
    role: EntityRole
    bbox: BoundingBox
    team_side: TeamSide = TeamSide.UNKNOWN
    jersey_number: Optional[int] = None
    track_age: int = 1

class PerceptionState(BaseModel):
    frame_id: int
    timestamp_ms: int
    camera: CameraParameters
    detections: List[DetectionItem]
    tracks: List[TrackedEntity]
    ball_detection: Optional[DetectionItem] = None

# ---------------------------------------------------------
# Tier 2: GameState (Pitch-Coordinate Canonical Ground Truth)
# ---------------------------------------------------------

class PlayerState(BaseModel):
    track_id: int
    player_id: Optional[str] = None
    jersey_number: Optional[int] = None
    team_side: TeamSide
    role: EntityRole
    bbox: BoundingBox
    pitch_pos: PitchPoint
    velocity: Optional[Velocity2D] = None
    body_orientation_rad: Optional[float] = None

class BallState(BaseModel):
    bbox: Optional[BoundingBox] = None
    pitch_pos: PitchPoint
    velocity: Optional[Velocity2D] = None
    is_in_flight: bool = False
    confidence: float = 1.0

class PossessionInfo(BaseModel):
    controlling_team: TeamSide = TeamSide.UNKNOWN
    controlling_player_track_id: Optional[int] = None
    state: str = "open_play"  # open_play, set_piece, loose_ball

class ActionSpot(BaseModel):
    action_type: str  # pass, shot, drive, tackle, turnover
    team: TeamSide
    confidence: float
    time_offset_seconds: float
    actors: List[int] = Field(default_factory=list)

class GameState(BaseModel):
    match_id: str
    clip_id: str
    frame_id: int
    timestamp_ms: int
    camera: CameraParameters
    ball: BallState
    players: List[PlayerState]
    possession: PossessionInfo = Field(default_factory=PossessionInfo)
    event_context: Optional[ActionSpot] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

# ---------------------------------------------------------
# Tier 3: TacticalState (Spatial Intelligence & Metrics)
# ---------------------------------------------------------

class PassingLane(BaseModel):
    passer_track_id: int
    receiver_track_id: int
    receiver_pitch_pos: PitchPoint
    openness_score: float = Field(..., ge=0.0, le=1.0)
    interception_risk: float = Field(..., ge=0.0, le=1.0)
    expected_threat_gain: float = 0.0

class DefensiveShape(BaseModel):
    defensive_line_x: float
    compactness_width: float
    compactness_length: float
    centroid_x: float
    centroid_y: float

class TacticalState(BaseModel):
    frame_id: int
    timestamp_ms: int
    possession_team: TeamSide
    pressure_on_ball_carrier: float = Field(..., ge=0.0, le=1.0)
    pitch_control_map_id: Optional[str] = None
    defensive_shape_home: DefensiveShape
    defensive_shape_away: DefensiveShape
    passing_lanes: List[PassingLane] = Field(default_factory=list)
    risk_index: float = 0.0

# ---------------------------------------------------------
# Tier 4: DecisionAssessment & Mistakes
# ---------------------------------------------------------

class AlternativeDecision(BaseModel):
    decision_type: str  # progressive_pass, switch_play, retain_possession
    target_pitch_pos: PitchPoint
    target_player_track_id: Optional[int] = None
    projected_success_rate: float
    projected_xt_gain: float
    explanation: str

class DecisionAssessment(BaseModel):
    assessment_id: str
    clip_id: str
    frame_id: int
    timestamp_ms: int
    actor_track_id: int
    observed_action: str
    is_mistake: bool
    mistake_severity: float = Field(default=0.0, ge=0.0, le=1.0)  # 0: None, 1: Fatal
    primary_category: Optional[str] = None  # missed_open_man, risky_dribble, broken_line
    explanation: str
    alternatives: List[AlternativeDecision] = Field(default_factory=list)
```

---

## 4. Multi-Backend Conceptual Interfaces

RE:PLAY defines abstract base classes for perception components to guarantee backend independence. No single library or architecture is hardcoded.

### 4.1 `BaseDetector` Interface

```python
from abc import ABC, abstractmethod
from typing import List
import numpy as np

class BaseDetector(ABC):
    """Abstract interface for football entity detection."""

    @abstractmethod
    def load_model(self, model_path: str, device: str = "cuda") -> None:
        """Initialize weights and allocate device memory."""
        pass

    @abstractmethod
    def detect_frame(self, frame: np.ndarray) -> List[DetectionItem]:
        """Detect players, referees, and the ball in an RGB frame."""
        pass

    @abstractmethod
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[DetectionItem]]:
        """Batched detection with memory bounding."""
        pass

    @abstractmethod
    def unload_model(self) -> None:
        """Release device memory immediately."""
        pass
```
**Candidate Backends**:
- `TrackLabDetectorAdapter` (`sn-gamestate` / YOLO baseline)
- `UltralyticsDetectorAdapter` (YOLOv8 / YOLOv10 / RT-DETR)
- `DeformableDETRAdapter` (Research benchmark)

---

### 4.2 `BaseTracker` Interface

```python
from abc import ABC, abstractmethod
from typing import List

class BaseTracker(ABC):
    """Abstract interface for multi-object tracking and association."""

    @abstractmethod
    def init_tracker(self, config: Dict[str, Any]) -> None:
        """Configure Kalman parameters, association thresholds, and memory."""
        pass

    @abstractmethod
    def update(self, detections: List[DetectionItem], frame_id: int) -> List[TrackedEntity]:
        """Update tracks given detections for a frame."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset internal track states for a new clip."""
        pass
```
**Candidate Backends**:
- `ByteTrackAdapter` (Fast, high MOTA, CPU-bound association)
- `StrongSORTAdapter` (ReID embedding fusion + OSNet/BPBreID)
- `BoTSORTAdapter` (Camera motion compensation + ReID)

---

### 4.3 `BaseCalibrator` Interface

```python
from abc import ABC, abstractmethod
import numpy as np

class BaseCalibrator(ABC):
    """Abstract interface for camera calibration and homography estimation."""

    @abstractmethod
    def load_model(self, weights_path: str, device: str = "cuda") -> None:
        """Load calibration models (keypoint segmenters / parameter regressors)."""
        pass

    @abstractmethod
    def estimate_homography(self, frame: np.ndarray, frame_id: int) -> CameraParameters:
        """Compute the 3x3 projective homography from image to pitch coordinates."""
        pass

    @abstractmethod
    def benchmark_metrics(self) -> Dict[str, float]:
        """Return diagnostic metrics: reprojection error, field line coverage, compute latency."""
        pass

    @abstractmethod
    def unload_model(self) -> None:
        """Release GPU memory."""
        pass
```
**Candidate Backends**:
- `TVCalibAdapter` (`SoccerNet/sn-calibration` pan-tilt-zoom optimization)
- `PnLCalibAdapter` (Perspective-n-Lines field line matching)
- `NoBellsCalibratorAdapter` (Direct line-segmentation baseline)
- `LegacyReplayCalibratorAdapter` (Existing RE:PLAY keypoint RANSAC method)

#### Calibrator Benchmarking Criteria:
1. **Accuracy**: Mean Reprojection Error (MRE) on known field landmarks (< 0.5m target).
2. **Coverage**: Percentage of frames in a broadcast match with valid calibration (> 85% target).
3. **Temporal Stability**: Frame-to-frame variance in homography matrix parameters (minimizing pitch jitter).
4. **Runtime & VRAM**: Milliseconds per frame and peak VRAM allocation on RTX 3050 (target < 1.2 GB VRAM).

---

## Application layer

`replay/server/` reads the pipeline's finished artifacts and serves them to the interfaces in `viewer/`. It never writes to `outputs/` and never changes a pipeline result: a coach verdict is stored beside the pipeline's answer. It adds no framework (standard library HTTP server, SQLite, Pydantic). See [viewer/README.md](../viewer/README.md) and [UI_INTEGRATION.md](UI_INTEGRATION.md).

## 5. Modular Directory Layout

```
RE;PLAY/
├── configs/
│   ├── base.yaml                   # Global runtime, device & logging configs
│   ├── detection.yaml              # Detection backend configuration (Ultralytics / TrackLab)
│   ├── tracking.yaml               # Tracker backend configuration (ByteTrack / StrongSORT)
│   ├── calibration.yaml            # Calibration backend configuration (TVCalib / PnL / Legacy)
│   ├── identity.yaml               # Team classification & jersey recognition configs
│   ├── action_spotting.yaml        # sn-teamspotting configuration
│   └── tactical.yaml               # Pitch control, passing lanes & mistake rules
├── docs/
│   ├── ARCHITECTURE.md             # This comprehensive architecture document
│   ├── ROADMAP.md                  # Stage 0 to Stage 16 roadmap and execution plan
│   ├── EXTERNAL_COMPONENTS.md      # SoccerNet & third-party component breakdown
│   ├── ENVIRONMENTS.md             # Multi-environment Python isolation specification
│   └── DATASETS.md                 # Dataset catalog, storage requirements & access rules
├── replay/
│   ├── __init__.py
│   ├── core/                       # Core infrastructure & orchestration
│   │   ├── config.py               # Pydantic-based settings loader
│   │   ├── pipeline.py             # Resumable stage runner & checkpoint manager
│   │   ├── exceptions.py           # Domain-specific typed exceptions
│   │   ├── registry.py             # Component registry (Factory Pattern)
│   │   └── memory.py               # VRAM monitoring & automatic garbage cleaner
│   ├── schemas/                    # Layered Canonical Data Schemas
│   │   ├── __init__.py
│   │   ├── perception.py           # PerceptionState, DetectionItem, TrackedEntity
│   │   ├── gamestate.py            # GameState, PlayerState, BallState, PossessionInfo
│   │   ├── calibration.py          # CameraParameters, PitchPoint
│   │   ├── events.py               # ActionSpot, TeamBallAction
│   │   ├── tactical.py             # TacticalState, PassingLane, DefensiveShape
│   │   └── decision.py             # DecisionAssessment, AlternativeDecision, Mistakes
│   ├── data/                       # Ingestion, video decoders, cache storage
│   │   ├── video_reader.py         # Memory-safe chunked video reader (No AI)
│   │   ├── metadata_extractor.py   # Codec, resolution, FPS, duration inspection
│   │   └── cache.py                # Disk-backed Parquet / JSONL cache manager
│   ├── detection/                  # Detection interface & adapters
│   │   ├── base.py                 # BaseDetector abstract interface
│   │   ├── ultralytics_adapter.py  # Ultralytics backend adapter
│   │   └── tracklab_adapter.py     # sn-gamestate / TrackLab detector adapter
│   ├── tracking/                   # Tracking interface & adapters
│   │   ├── base.py                 # BaseTracker abstract interface
│   │   ├── bytetrack_adapter.py    # ByteTrack backend adapter
│   │   └── strongsort_adapter.py   # StrongSORT / ReID adapter
│   ├── calibration/                # Calibration interface & adapters
│   │   ├── base.py                 # BaseCalibrator abstract interface
│   │   ├── tvcalib_adapter.py      # SoccerNet sn-calibration adapter
│   │   ├── pnl_adapter.py          # PnLCalib adapter
│   │   └── legacy_adapter.py       # Previous RE:PLAY calibration method
│   ├── identity/                   # Team assignment & jersey recognition
│   │   ├── team_classifier.py      # Kit-color clustering (HSV/LAB K-Means)
│   │   └── jersey_recognizer.py    # Jersey OCR keyframe adapter
│   ├── gamestate/                  # State fusion & smoothing engine
│   │   ├── projector.py            # Image-to-pitch homography projection
│   │   ├── filter.py               # Kalman / Savitzky-Golay trajectory smoother
│   │   └── fusion.py               # Perception + calibration -> canonical GameState
│   ├── events/                     # Action spotting adapters
│   │   └── teamspotting_adapter.py # SoccerNet sn-teamspotting adapter
│   ├── possession/                 # Ball physics & possession resolver
│   │   ├── ball_trajectory.py      # 3D parabolic in-flight ball trajectory solver
│   │   └── possession_resolver.py  # Spatial proximity & contact possession resolver
│   ├── tactical/                   # Tactical feature extraction
│   │   ├── pitch_control.py        # Spearman / Voronoi spatial control model
│   │   ├── passing_lanes.py        # Passing lane openness & interception risk
│   │   └── shape.py                # Defensive compactness & pressing intensity
│   ├── decision/                   # Decision analysis & mistake evaluation
│   │   ├── evaluator.py            # Decision quality scoring
│   │   └── mistake_rules.py        # Tactical mistake detection engine
│   ├── alternatives/               # Counterfactual generation
│   │   └── counterfactual.py       # "What-if" alternative decision synthesizer
│   ├── clips/                      # Video sub-clip extraction
│   │   └── extractor.py            # FFmpeg-based lossless keyframe clip extractor
│   ├── scenario/                   # Scenario generation for 2D/3D
│   │   ├── builder.py              # Compiles GameState sequence into simulation schema
│   │   └── exporter.py             # Exports scenario format (JSON/glTF)
│   ├── visualization/              # 2D tactical replay rendering
│   │   ├── pitch_2d.py             # High-quality Matplotlib/OpenCV 2D pitch renderer
│   │   └── web_server.py           # Lightweight FastAPI / WebSocket server for UI
│   ├── evaluation/                 # Metrics & benchmarks
│   │   └── tracking_eval.py        # HOTA, MOTA, IDF1 benchmark wrappers
│   ├── subprocesses/               # Subprocess runners for isolated environments
│   │   ├── sn_gamestate_runner.py  # Runner executing in replay-sn-py39
│   │   └── action_spotting_runner.py # Runner executing in replay-action
│   └── integrations/               # External component conversions
│       └── soccernet/              # Schema converters for SoccerNet formats
├── models/                         # Checkpoints & weights (git-ignored)
├── data/                           # Raw & cached dataset directory (git-ignored)
├── outputs/                        # Rendered clips, tactical reports, visualisations
├── scripts/                        # Utility & CLI runner scripts
│   ├── run_pipeline.py             # CLI entrypoint for running full pipeline
│   ├── export_clip.py              # Extract specific mistake clip
│   └── benchmark_calibration.py    # Benchmark calibration backends
└── tests/                          # Automated unit and integration tests
    ├── test_schemas.py             # Validate PerceptionState, GameState, TacticalState
    ├── test_video_reader.py        # Test chunked video reading & memory bounds
    ├── test_calibration.py         # Test homography projection accuracy
    └── test_tactical.py            # Test pitch control & passing metrics
```
