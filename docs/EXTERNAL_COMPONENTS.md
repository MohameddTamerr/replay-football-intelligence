# RE:PLAY v2 — External Components & SoccerNet Integration Analysis

## 1. Integration Strategy

RE:PLAY strictly avoids "fork-and-copy" of full external repositories. Copying external research codebases directly into the core platform introduces dependency conflicts, couples data structures to competition formats, and threatens runtime stability on Windows and low-VRAM hardware.

Instead, RE:PLAY adopts an **Adapter & Subprocess Isolation Strategy**:
1. **Accurate Functional Responsibility**: Each external repository is mapped strictly to its actual domain of competence.
2. **Environment Isolation**: Repositories requiring legacy dependencies (such as `sn-gamestate` needing Python 3.9 + TrackLab) execute in dedicated environments (`replay-sn-py39`) and communicate via disk artifacts.
3. **Backend Independence**: RE:PLAY defines internal abstract base classes (`BaseDetector`, `BaseTracker`, `BaseCalibrator`). External implementations are pluggable backends that can be benchmarked and swapped.
4. **Canonical Schema Conversion**: Outputs from any external tool are parsed through explicit adapters into versioned RE:PLAY schemas.

---

## 2. Corrected Repository Breakdown

### 2.1 `SoccerNet/sn-gamestate`
- **Official Repository**: [https://github.com/SoccerNet/sn-gamestate](https://github.com/SoccerNet/sn-gamestate)
- **Primary Domain**: **Game State Reconstruction** (the comprehensive benchmark and baseline pipeline built on TrackLab).
- **Core Responsibilities**:
  - Athlete detection and pitch localization.
  - Body-part ReID (BPBreID) and multi-person tracking.
  - Camera calibration (pitch keypoint association to homography).
  - Jersey number recognition and team affiliation baseline.
  - Minimap / pitch-coordinate 2D projection.
- **Role in RE:PLAY**:
  - Primary reference and benchmark baseline for Stages 2–6.
  - Plug-in backend for comparative evaluation against lightweight modern alternatives.
- **Environment**: Isolated `replay-sn-py39` (Python 3.9, TrackLab pinned dependencies).
- **Integration Method**: Subprocess execution producing intermediate Parquet/JSON artifacts; adapted into canonical `PerceptionState` and `GameState`.
- **Licensing**: **GPL-3.0 License** (Copyleft. Must remain strictly isolated from the main RE:PLAY codebase via subprocess boundaries and artifact exchange; current package requires Python >=3.9,<3.10).
- **Hardware Feasibility (RTX 3050 4GB)**: Feasible when executed in an isolated subprocess with batch sizes capped (detection batch size 1, ReID batch size 16). Exiting the subprocess guarantees 100% VRAM reclamation.

---

### 2.2 `SoccerNet/sn-teamspotting`
- **Official Repository**: [https://github.com/SoccerNet/sn-teamspotting](https://github.com/SoccerNet/sn-teamspotting)
- **Primary Domain**: **Team Ball Action Spotting**.
- **Core Responsibilities**:
  - Ingesting untrimmed football match video.
  - Temporal action localization (identifying timestamps of passes, shots, drives, tackles).
  - Action classification.
  - Identifying the **team** performing the action (Home vs. Away / Team A vs. Team B).
- **CRITICAL NOTE**: `sn-teamspotting` is **NOT** a kit-color clustering tool. It is a high-level temporal action spotting framework that labels both the event and the offending/possessing team.
- **Role in RE:PLAY**: Event / Action Spotting backend for **Stage 7 (Team Action Spotting)**.
- **Environment**: Isolated `replay-action` or `replay-main` (Python 3.10).
- **Integration Method**: Subprocess/Adapter producing `events.parquet`.
- **Licensing**: **GPL-3.0 License** (Copyleft. Important licensing implications: must be executed via CLI subprocess to prevent GPL contamination of the core RE:PLAY platform).
- **Hardware Feasibility (RTX 3050 4GB)**: Requires feature extraction with lightweight backbones (e.g., MobileNetV3 / 2D CNN at 2 fps) + 1D temporal network. Subprocess-isolated inference takes ~600 MB VRAM.

---

### 2.3 `SoccerNet/SoccerNet-v3`
- **Official Repository**: [https://github.com/SoccerNet/SoccerNet-v3](https://github.com/SoccerNet/SoccerNet-v3)
- **Primary Domain**: **Dataset, Annotation Resource & Dataloader**.
- **Core Responsibilities**:
  - Rich multimodal annotations across broadcast matches: player bounding boxes, pitch lines, team labels, jersey numbers.
  - Live-action to replay correspondences (linking main broadcast views to slow-motion replays).
  - Multi-view camera synchronization references.
- **CRITICAL NOTE**: `SoccerNet-v3` does **NOT** serve as RE:PLAY's runtime action spotting head. It is a dataset, dataloader, and annotation resource for training, evaluation, and future multi-view research.
- **Role in RE:PLAY**:
  - Evaluation ground truth and annotation converter.
  - Reference for live-to-replay correspondence in future research stages.
- **Environment**: `replay-main` (Python 3.10/3.11) via SoccerNet pip package or dataset utilities.
- **Integration Method**: Data only / Reference only.
- **Licensing**: Academic / Research use.

---

### 2.4 `SoccerNet/sn-calibration`
- **Official Repository**: [https://github.com/SoccerNet/sn-calibration](https://github.com/SoccerNet/sn-calibration)
- **Primary Domain**: **Camera Calibration & Field Homography Estimation**.
- **Core Responsibilities**:
  - Pitch keypoint and line segmentation.
  - 3×3 projective homography matrix estimation (image plane to FIFA 105m × 68m pitch).
  - Pan-tilt-zoom camera parameter estimation.
- **Role in RE:PLAY**:
  - Implements the TVCalib adapter conforming to `BaseCalibrator` for **Stage 2 (Camera Calibration Baselines)**.
  - Benchmarked directly against PnLCalib, No-Bells-Just-Whistles, and previous RE:PLAY calibration implementations.
- **Environment**: `replay-main` or modern PyTorch subprocess.
- **Integration Method**: Adapter (`replay/calibration/tvcalib_adapter.py`).
- **Licensing**: MIT License.
- **Hardware Feasibility (RTX 3050 4GB)**: Keypoint network inference at 960×540 in FP16 takes ~1.1 GB VRAM. Homography RANSAC runs on CPU.

---

### 2.5 `SoccerNet/sn-tracking`
- **Official Repository**: [https://github.com/SoccerNet/sn-tracking](https://github.com/SoccerNet/sn-tracking)
- **Primary Domain**: **Multi-Object Tracking (MOT) Baselines**.
- **Core Responsibilities**:
  - Tracking algorithms tuned for broadcast football (ByteTrack, BoT-SORT, StrongSORT).
  - Occlusion handling, camera motion compensation (GMC), and pitch-plane Kalman filtering.
- **Role in RE:PLAY**:
  - Tracking adapter options for **Stage 4 (Multi-Object Tracking & ReID)**.
- **Environment**: `replay-main` (Python 3.10/3.11).
- **Integration Method**: Adapter (`replay/tracking/bytetrack_adapter.py`, `replay/tracking/strongsort_adapter.py`).
- **Licensing**: MIT License.
- **Hardware Feasibility (RTX 3050 4GB)**: Tracking association and Kalman filtering execute 100% on CPU. ReID features extracted in micro-batches (<800 MB VRAM).

---

### 2.6 `SoccerNet/sn-jersey`
- **Official Repository**: [https://github.com/SoccerNet/sn-jersey](https://github.com/SoccerNet/sn-jersey)
- **Primary Domain**: **Jersey Number Recognition**.
- **Core Responsibilities**:
  - Deep learning OCR models for recognizing 1- and 2-digit jersey numbers from low-resolution, blurred player crops.
- **Role in RE:PLAY**:
  - Jersey OCR adapter for **Stage 5 (Team Affiliation & Jersey Recognition)**.
- **Environment**: `replay-main` or isolated subprocess.
- **Integration Method**: Adapter (`replay/identity/jersey_adapter.py`).
- **Licensing**: MIT License.
- **Hardware Feasibility (RTX 3050 4GB)**: Feasible when invoked selectively on high-confidence keyframes (batch size = 8, ~700 MB VRAM).

---

### 2.7 `SoccerNet/sn-trackeval`
- **Official Repository**: [https://github.com/SoccerNet/sn-trackeval](https://github.com/SoccerNet/sn-trackeval)
- **Primary Domain**: **Tracking Evaluation Metrics**.
- **Core Responsibilities**:
  - Standardized computation of HOTA, MOTA, MOTP, IDF1, DetA, and AssA.
- **Role in RE:PLAY**:
  - Evaluation metric runner for benchmarking tracking backends against ground truth splits.
- **Environment**: `replay-main` (Python 3.10/3.11).
- **Integration Method**: Metric only (`replay/evaluation/tracking_eval.py`).
- **Licensing**: MIT License / TrackEval license.
- **Hardware Feasibility (RTX 3050 4GB)**: Pure CPU execution. 0 MB VRAM.

---

### 2.8 `SoccerNet/sn-grounding` (Future Research)
- **Official Repository**: [https://github.com/SoccerNet/sn-grounding](https://github.com/SoccerNet/sn-grounding)
- **Primary Domain**: **Replay Grounding**.
- **Core Responsibilities**: Identifying and grounding the original live-action timestamp represented by a broadcast replay (linking a replay sequence to its corresponding live match action). It is NOT commentary-text-to-video grounding.
- **Role in RE:PLAY**: Automated live-action ↔ replay grounding to aggregate multiple camera angles of the same tactical event in post-v2 research.

---

### 2.9 `SoccerNet/sn-nvs` (Future Research)
- **Official Repository**: [https://github.com/SoccerNet/sn-nvs](https://github.com/SoccerNet/sn-nvs)
- **Primary Domain**: **Novel View Synthesis (3D Neural Reconstruction)**.
- **Role in RE:PLAY**: Reference for multi-view calibration and 3D camera geometry. Note: Neural Radiance Fields / 3DGS training requires >16GB VRAM and is bypassed in RE:PLAY in favor of **Parametric Digital Twin 3D Avatars** running in WebGL/Unity for Stage 15/16.

---

### 2.10 `SoccerNet/SoccerNet` (Core Pip Package)
- **Official Repository**: [https://github.com/SoccerNet/SoccerNet](https://github.com/SoccerNet/SoccerNet)
- **Primary Domain**: **Dataset Client & Utility Package**.
- **Role in RE:PLAY**: Scripting utility for downloading evaluation splits and benchmark labels on demand.

---

### 2.11 `martinjolif/yolo-football-pitch-detection`
- **Model Source**: [https://huggingface.co/martinjolif/yolo-football-pitch-detection](https://huggingface.co/martinjolif/yolo-football-pitch-detection)
- **Primary Domain**: **Football Pitch Keypoint Localization (32 IFAB Landmarks)**.
- **Base Architecture**: Ultralytics YOLOv8x Pose fine-tuned on football pitch keypoint datasets.
- **Role in RE:PLAY**: Selected Stage 2 Calibration Backend (Baseline B — `learned_yolo_pitch_baseline`). Provides superior geometric alignment with center circle, halfway line, and penalty boxes.
- **Weights Path**: `models/calibration/yolo_pitch_detection.pt` (SHA-256: `06623b51f77f51695cde731da146596e6df73c95a5b4776f6afe7094389ed209`).
- **Environment**: Isolated subprocess environment (`external/replay-calib` with Python 3.11, PyTorch CPU / CUDA, Ultralytics 8.4.173).
- **Licensing**: **AGPL-3.0 License**.
- **Licensing Boundary & Replaceability Policy**:
  - The model and weights are published under AGPL-3.0.
  - RE:PLAY documents the license without making broader legal or commercial compatibility claims.
  - The backend is strictly isolated within a subprocess boundary (`external/pitch_calibration_worker.py`), communicating with `replay-main` via standard CLI/JSON exchange.
  - This isolation guarantees that the calibration backend can be swapped out for alternatively-licensed or proprietary models in future development without structural refactoring.

### 2.12 `martinjolif/yolo-football-player-detection`
- **Model Source**: [https://huggingface.co/martinjolif/yolo-football-player-detection](https://huggingface.co/martinjolif/yolo-football-player-detection)
- **Primary Domain**: **Football Entity Detection (Player, Goalkeeper, Referee, Ball)**.
- **Base Architecture**: Ultralytics YOLO11m fine-tuned specifically on broadcast football footage.
- **Role in RE:PLAY**: Selected Stage 3 Detection Backend (`FootballYOLODetector`). Accurately detects on-pitch players, referees, goalkeepers, and footballs without tracking or ReID.
- **Weights Path**: `models/detection/yolo_football_player_detection.pt` (SHA-256: `69c652bfa9814ef882c439617f04b8fd5749b6b8455aaa3c36110bc2e802aadd`, size: 38.70 MB).
- **Environment**: Isolated subprocess environment (`external/replay-det` with Python 3.11, PyTorch 2.6.0+cu124 CUDA, Ultralytics 8.4.173).
- **Hardware Performance**: Peak VRAM < 300 MB on NVIDIA GeForce RTX 3050 Laptop GPU (4 GB). Average runtime ~35-50 ms/frame.
- **Licensing**: **AGPL-3.0 License**.
- **Licensing Boundary & Isolation Policy**:
  - The model and weights are licensed under AGPL-3.0.
  - Subprocess boundary execution (`external/detection_worker.py`) guarantees zero shared-memory linkage with `replay-main`.
  - RE:PLAY documents the license without making broader legal or commercial compatibility claims.
  - The detection backend conforms to abstract `BaseDetector`, permitting seamless future replacement with proprietary or alternatively-licensed models.

### 2.13 `reid_mobilenet_v3_small`
- **Model Source**: PyTorch Torchvision Model Zoo (MobileNet-V3 Small Feature Extractor).
- **Primary Domain**: **Appearance Feature Embedding for Re-Identification (ReID)**.
- **Base Architecture**: MobileNet-V3 Small (576-dim L2-normalized feature representation).
- **Role in RE:PLAY**: Baseline B ReID backbone (`StrongSORTReIDBaseline`). Extracts appearance vectors for player crops to maintain visual identity across crossings and occlusions.
- **Weights Path**: `models/tracking/reid_mobilenet_v3_small.pth` (SHA-256: `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f`, size: 9.83 MB).
- **Environment**: Isolated subprocess environment (`external/replay-track` with Python 3.11, PyTorch 2.6.0+cu124 CUDA, Torchvision 0.21.0).
- **Hardware Performance**: Batched crop feature extraction on NVIDIA GeForce RTX 3050 Laptop GPU (4 GB) in ~10-15 ms/frame.
- **Licensing**: **BSD 3-Clause License**.

---

## 3. Comprehensive External Component Matrix

| Repository / Model | Domain / Purpose | RE:PLAY Stage | Use Type | Integration Method | Environment | License | Required Now? | Replacement / Fallback |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`martinjolif/yolo-pitch`** | 32-Keypoint Pitch Pose Localization | Stage 2 (Calibration) | **Runtime (Selected Winner)** | Subprocess Adapter | `external/replay-calib` | **AGPL-3.0** | **YES (Baseline B)** | `replay_pitch_line_baseline` (Baseline A retained) |
| **`martinjolif/yolo-detection`** | Football Player, GK, Referee, Ball Detection | Stage 3 (Detection) | **Runtime (Selected Winner)** | Subprocess Adapter | `external/replay-det` | **AGPL-3.0** | **YES (Stage 3)** | Generic COCO YOLO / TrackLab detector |
| **`reid_mobilenet_v3_small`** | Player Appearance Feature Embedding | Stage 4 (MOT & ReID) | **Runtime (Baseline B)** | Subprocess / Worker | `external/replay-track` | **BSD-3-Clause**| **YES (Stage 4)** | Pure motion IoU (Baseline A) |
| **`SoccerNet/sn-gamestate`** | Game state reconstruction (detection, ReID, tracking, pitch projection) | Stages 2, 3, 4, 6 | Reference & Baseline | Subprocess | `replay-sn-py39` | **GPL-3.0** | **NO** | Native RE:PLAY lightweight modular pipeline |
| **`SoccerNet/sn-teamspotting`** | Team Ball Action Spotting (temporal localization + team) | Stage 7 | Runtime & Evaluation | Subprocess / Adapter | `replay-action` | **GPL-3.0** | **NO** | Rule-based action spotter / fine-tuned ActionFormer |
| **`SoccerNet/SoccerNet-v3`** | Dataset annotations, live-to-replay correspondences | Future / Reference | Reference only | Data only | `replay-main` | Research | **NO** | Standard broadcast single-view video |
| **`SoccerNet/sn-calibration`** | Pitch keypoints & homography (TVCalib) | Stage 2 | Runtime & Evaluation | Adapter | `replay-main` | MIT | **NO** | PnLCalib / No-Bells-Just-Whistles / Existing RE:PLAY Calib |
| **`SoccerNet/sn-tracking`** | MOT tracking algorithms & football motion models | Stage 4 | Reference & Evaluation | Adapter | `replay-main` | MIT | **NO** | ByteTrack / StrongSORT via RE:PLAY native backends |
| **`SoccerNet/sn-jersey`** | Jersey number OCR from player crops | Stage 5 | Runtime & Evaluation | Adapter | `replay-main` | MIT | **NO** | Lightweight PARSeq / CRNN or manual roster mapping |
| **`SoccerNet/sn-trackeval`** | Tracking benchmarks (HOTA, MOTA, IDF1) | Evaluation | Evaluation | Metric only | `replay-main` | MIT | **NO** | Built-in SciPy Hungarian metric runner |
| **`SoccerNet/sn-grounding`** | Replay Grounding (linking replay to live-action timestamp) | Future Research | Reference only | Subprocess | `replay-main` | MIT | **NO** | N/A (Deferred) |
| **`SoccerNet/sn-nvs`** | Multi-view 3D Neural View Synthesis | Future Research | Reference only | Reference only | Cloud / High-VRAM | Research | **NO** | Parametric 3D Avatars (Three.js/WebGL/Unity) |
| **`SoccerNet/SoccerNet`** | Dataset download client and evaluation API | Tooling | Tooling | CLI / Script | `replay-main` | MIT | **NO** | Direct HTTP / manual sample clips |


