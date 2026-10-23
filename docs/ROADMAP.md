# RE:PLAY v2 — Engineering Roadmap: Stage 0 to VR

## 1. Roadmap Overview

The transformation of raw broadcast video into an immersive VR tactical training simulation requires a disciplined, multi-stage engineering pipeline. To adhere to hardware constraints (NVIDIA RTX 3050 4GB VRAM, 32GB RAM, Intel i5-12500 on Windows) and ensure strict separation of concerns, RE:PLAY is divided into **17 sequential stages (Stage 0 to Stage 16)** followed by future research tracks.

```mermaid
graph TD
    S0[Stage 0: Foundation & Contracts] --> S1[Stage 1: Video Ingestion No AI]
    S1 --> S2[Stage 2: Camera Calibration Baselines]
    S1 --> S3[Stage 3: Player/Ball Detection]
    S3 --> S4[Stage 4: MOT & ReID]
    S4 --> S5[Stage 5: Team & Jersey Identity]
    S2 --> S6[Stage 6: Game State Reconstruction]
    S4 --> S6
    S5 --> S6
    S1 --> S7[Stage 7: Team Action Spotting]
    S6 --> S8[Stage 8: Ball Possession & Physics]
    S7 --> S8
    S6 --> S9[Stage 9: Tactical Feature Extraction]
    S8 --> S9
    S9 --> S10[Stage 10: Player Decision Analysis]
    S10 --> S11[Stage 11: Tactical Mistake Detection]
    S11 --> S12[Stage 12: Counterfactual Decision Generation]
    S11 --> S13[Stage 13: Automatic Mistake Clip Extraction]
    S12 --> S14[Stage 14: 2D Tactical Replay]
    S12 --> S15[Stage 15: 3D Digital Twin Simulation]
    S15 --> S16[Stage 16: VR Tactical Decision Training]
```

---

## 2. Stage Breakdown & Execution Contracts

### Stage 0 — Project Foundation & Data Contracts
- **Objective**: Establish the core architecture, four-tier canonical schemas, pipeline runner with artifact caching, memory management utilities, and unit testing harness.
- **Inputs**: None.
- **Primary Artifact**: `replay/schemas/` package, `replay/core/` runtime.
- **External Repositories**: None.
- **Hardware / Device**: Pure CPU, 0 MB VRAM.
- **Deliverables**:
  - Pydantic v2 schemas: `PerceptionState`, `GameState`, `TacticalState`, `DecisionAssessment`.
  - Resumable pipeline manager with Parquet/JSON disk caching.
  - VRAM guard and automatic garbage collection utilities (`replay/core/memory.py`).
  - Unit tests validating schema serialization and coordinate constraints.

---

### Stage 1 — Video Ingestion & Metadata API (No AI)
- **Objective**: Ingest broadcast video files, extract precise stream metadata, provide a deterministic frame-index to timestamp API, and implement lossless sub-clip cutting without loading full videos into memory.
- **Inputs**: Raw broadcast match video (`.mp4`, `.mkv`, `.ts`).
- **Primary Artifact**: `video_metadata.json`, standardized sample clip chunks (`clips/*.mp4`).
- **External Repositories**: None (standard FFmpeg / PyAV / OpenCV).
- **Implementation**:
  - Memory-safe chunked video reader yielding NumPy RGB frames.
  - PTS/DTS timestamp alignment to handle variable framerate (VFR) broadcast footage.
  - Fast keyframe seeking and non-reencoding clip extraction.
- **Hardware / Device**: Pure CPU / Disk I/O. 0 MB VRAM.

---

### Stage 2 — Camera Calibration Baselines & Evaluation
- **Objective**: Detect pitch keypoints/lines and estimate the 3×3 projective homography matrix $H_t$ from 2D pixel coordinates to the metric 105m × 68m FIFA pitch plane.
- **Inputs**: Video frames from Stage 1.
- **Primary Artifact**: `calibration.parquet` (per-frame homography matrix, reprojection error, calibration status).
- **Conceptual Interface**: `BaseCalibrator`.
- **Candidate Backends**:
  - Existing RE:PLAY calibration method (`LegacyReplayCalibrator`).
  - TVCalib adapter (`SoccerNet/sn-calibration`).
  - PnLCalib adapter (Perspective-n-Lines).
  - No-Bells-Just-Whistles line segmenter.
- **Evaluation Criteria**: Accuracy (Mean Reprojection Error < 0.5m), coverage (>85% broadcast frames), temporal stability (low frame-to-frame homography jitter), runtime (<30ms/frame), VRAM (<1.2 GB).
- **Hardware / Device**: GPU (FP16 keypoint network, ~1.1 GB VRAM) + CPU (RANSAC homography fitting).

---

### Stage 3 — Player, Referee & Ball Detection
- **Objective**: Detect all dynamic participants (players, goalkeepers, referees) and the ball in candidate video frames.
- **Inputs**: Video frames from Stage 1.
- **Primary Artifact**: `detections.parquet` (frame ID, detection ID, bbox `[xmin, ymin, xmax, ymax]`, role, confidence).
- **Conceptual Interface**: `BaseDetector`.
- **Candidate Backends**:
  - Ultralytics backend (YOLOv8 / YOLOv10 / RT-DETR).
  - TrackLab detector backend (`SoccerNet/sn-gamestate` via isolated subprocess).
  - Fine-tuned football detector with dedicated ball crop-refinement head.
- **Hardware / Device**: Isolated GPU subprocess. FP16 batch size = 1. ~1.2 GB VRAM. Subprocess exits upon stage completion.

---

### Stage 4 — Multi-Object Tracking (MOT) & ReID
- **Objective**: Link detections across frames into continuous, identity-consistent tracklets with camera motion compensation.
- **Inputs**: `detections.parquet` + video frames.
- **Primary Artifact**: `tracks.parquet` (track ID, frame ID, bbox, trajectory state).
- **Conceptual Interface**: `BaseTracker`.
- **Candidate Backends**:
  - ByteTrack adapter (high-speed association, Kalman filter on CPU).
  - StrongSORT / BoT-SORT adapter (ReID appearance embedding fusion).
  - TrackLab BPBreID baseline (`SoccerNet/sn-gamestate` subprocess).
- **Hardware / Device**: Association runs on CPU. ReID embedding extraction runs on GPU in micro-batches (batch size 16, ~800 MB VRAM).

---

### Stage 5 — Team Affiliation & Jersey Recognition
- **Objective**: Assign every player tracklet to Team Home, Team Away, or Referee, and recognize visible jersey numbers.
- **Inputs**: `tracks.parquet` + player image crops.
- **Primary Artifact**: `identity.parquet` (track ID, `team_side`, `jersey_number`, confidence).
- **Implementation**:
  - Team Affiliation: Unsupervised kit color clustering (HSV/LAB K-Means / GMM on player torso masks) running on CPU.
  - Jersey Recognition: `SoccerNet/sn-jersey` OCR head or lightweight CRNN/PARSeq evaluated exclusively on sampled, motion-blur-filtered keyframe crops.
- **Hardware / Device**: Kit clustering on CPU (0 MB VRAM). Jersey OCR on GPU (~700 MB VRAM on keyframes).

---

### Stage 6 — Game State Reconstruction
- **Objective**: Project image-plane detections onto metric pitch coordinates $(X, Y)$ using camera calibration, apply temporal trajectory smoothing, and resolve velocities into the canonical `GameState`.
- **Inputs**: `calibration.parquet`, `tracks.parquet`, `identity.parquet`.
- **Primary Artifact**: `gamestate.parquet` (canonical `GameState` records per frame).
- **Implementation**:
  - Bottom-center bounding box foot contact projection using calibrated homography $H_t$.
  - Savitzky-Golay / Extended Kalman Filter (EKF) smoothing on $(X, Y)$ to derive velocities $(v_x, v_y)$ and speed in km/h.
  - Coordinate system normalization: standard FIFA 105.0m × 68.0m coordinates with center origin $(0, 0)$.
- **Hardware / Device**: Pure CPU vector operations (NumPy/SciPy). 0 MB VRAM.

---

### Stage 7 — Team Action Spotting
- **Objective**: Spot and temporally localize discrete match actions (passes, shots, drives, turnovers) and attribute the action to the executing team.
- **Inputs**: Video stream from Stage 1.
- **Primary Artifact**: `events.parquet` (timestamp, action type, team side, confidence, temporal window).
- **External Integration**:
  - `SoccerNet/sn-teamspotting` adapter executing in isolated `replay-action` subprocess.
- **Hardware / Device**: GPU FP16 feature extraction (~600 MB VRAM) + CPU temporal convolution.

---

### Stage 8 — Ball Possession & Trajectory Understanding
- **Objective**: Resolve ball-player contact, determine continuous team and player possession states, and calculate 3D in-flight ball parabolic curves.
- **Inputs**: `gamestate.parquet`, `events.parquet`.
- **Primary Artifact**: `possession.parquet` (controlling player track ID, possession team, open play vs set piece, ball 3D flight flag).
- **Implementation**:
  - Spatial proximity thresholding and foot-to-ball distance envelopes.
  - 3D ballistic trajectory solver for aerial crosses and shots (avoiding flat 2D homography projection distortion).
- **Hardware / Device**: Pure CPU physics and proximity solvers. 0 MB VRAM.

---

### Stage 9 — Tactical Feature Extraction
- **Objective**: Compute spatial intelligence metrics across the pitch: pitch control surfaces, spatial pressure on the ball carrier, available passing lanes, and defensive compactness.
- **Inputs**: `gamestate.parquet`, `possession.parquet`.
- **Primary Artifact**: `tactical.parquet` (pitch control maps, passing lane openness scores, defensive line height, compactness).
- **Implementation**:
  - Pitch Control Model: Time-to-intercept model (Spearman / Voronoi formulation) for all 22 players over a 50×32 metric grid.
  - Passing Lane Openness: Ray-casting between ball carrier and eligible teammates with defender interception cones.
  - Defensive Line & Compactness: Convex hull and centroid regression of outfield defenders.
- **Hardware / Device**: Vectorized NumPy / SciPy on CPU (< 15ms per frame). 0 MB VRAM.

---

### Stage 10 — Player Decision Analysis
- **Objective**: Evaluate the decision made by the player in possession at the moment of action against the active tactical landscape.
- **Inputs**: `tactical.parquet`, `possession.parquet`, `events.parquet`.
- **Primary Artifact**: `decisions.parquet` (decision timestamp, actor track ID, observed action, tactical context snapshot).
- **Implementation**:
  - Correlates observed action with the passing lanes and space available at the moment of decision.
  - Quantifies decision quality via Expected Threat (xT) delta and completion probability.
- **Hardware / Device**: Pure CPU logic. 0 MB VRAM.

---

### Stage 11 — Tactical Mistake Detection
- **Objective**: Flag critical tactical errors (e.g. passing into an intercepted lane, missing an unmarked runner, failing to relieve pressure, breaking defensive line).
- **Inputs**: `decisions.parquet`, `tactical.parquet`.
- **Primary Artifact**: `mistakes.json` (mistake ID, timestamp, actor ID, mistake classification, severity score, explanation).
- **Implementation**:
  - Heuristic and rule-based expert engine:
    - *Closed Lane Turnover*: Pass attempted into lane with >60% intercept risk when an open lane (>85% openness) was available.
    - *Blind Backpass*: Negative pass under zero pressure that surrenders substantial attacking territory.
    - *Offside Line Step-Out*: Defender breaking defensive line integrity and playing opponents onside.
- **Hardware / Device**: Pure CPU execution. 0 MB VRAM.

---

### Branch feature — RE:PLAY Talent ID (live practice)
- **Objective**: Live practice player detection → rolling per-player stats, role-weighted Talent ID scores, weak spots, improvement recommendations, and optional position/role-change trials.
- **Module**: `replay/talent_id/` (see [TALENT_ID.md](TALENT_ID.md))
- **Reuses**: Stages 3–6 detect/track/pitch, Stages 8–11 ball/tactical/decision/mistake signals; adds RTMPose adapter + feature vectors + rule-weighted/XGBoost scorer.
- **CLI**: `python -m replay talent-id run`
- **Status**: Scaffolded on `player-analysis` (artifact dry-run live loop; camera + RTMPose worker next).

### Stage 12 — Counterfactual / Better Decision Generation
- **Objective**: Synthesize realistic, high-value alternative decisions that the player should have made instead of the mistake.
- **Inputs**: `mistakes.json`, `gamestate.parquet`, `tactical.parquet`.
- **Primary Artifact**: `counterfactuals.json` (alternative pass target, suggested movement vector, projected xT gain, tactical rationale).
- **Implementation**:
  - Biomechanically bounded trajectory generator: enforces human passing velocity limits (< 30 m/s) and body orientation constraints.
  - Evaluates alternative outcome branches against the defense's response envelope.
- **Hardware / Device**: Pure CPU optimization. 0 MB VRAM.

---

### Stage 13 — Automatic Mistake Clip Extraction
- **Objective**: Extract synchronized broadcast video clips showing the mistake scenario (-5s lead-in to +3s resolution) for immediate coaching review.
- **Inputs**: `mistakes.json`, source video from Stage 1.
- **Primary Artifact**: `outputs/clips/mistake_{id}_{type}.mp4`.
- **Implementation**:
  - FFmpeg keyframe-accurate seeking and lossless cutting without full-file re-encoding.
- **Hardware / Device**: Pure CPU / Disk I/O. 0 MB VRAM.

---

### Stage 14 — 2D Tactical RE:PLAY
- **Objective**: Render an interactive 2D pitch visualizer displaying player dots, team colors, jersey numbers, ball movement, pitch control heatmaps, and a "ghost" alternative decision overlay.
- **Inputs**: `gamestate.parquet`, `tactical.parquet`, `counterfactuals.json`.
- **Primary Artifact**: Lightweight HTML5/Canvas/WebGL interactive viewer served via FastAPI.
- **Implementation**:
  - Canvas 2D / SVG pitch renderer.
  - Playback controls: play/pause, scrub, speed, toggle pitch control heatmap, toggle alternative pass trajectory.
- **Hardware / Device**: Browser client rendering / CPU web server. 0 MB VRAM.

---

### Stage 15 — 3D Digital Twin Simulation
- **Objective**: Reconstruct the tactical scenario in a 3D environment, translating metric $(X, Y, Z)$ coordinates into a digital twin with animated parametric 3D player avatars and physics-driven ball.
- **Inputs**: `gamestate.parquet`, `counterfactuals.json`.
- **Primary Artifact**: 3D scenario bundle (glTF / JSON asset payload for Three.js / WebGL / Unity).
- **Implementation**:
  - Low-poly parametric avatars with running/passing animation blend trees.
  - Multiple camera angles: broadcast view, tactical bird's-eye view, and player first-person view.
- **Hardware / Device**: Standard 3D rasterization in browser/Unity. < 800 MB VRAM on RTX 3050.

---

### Stage 16 — VR Tactical Decision Training
- **Objective**: Place the player inside the virtual boots of the decision-maker in immersive VR. The simulation pauses at the decision moment, prompting the trainee to spot and execute the optimal alternative play.
- **Inputs**: 3D Scenario bundle from Stage 15.
- **Primary Artifact**: Interactive VR experience (WebXR / OpenXR application).
- **Implementation**:
  - First-person VR viewpoint matched to player eye-height.
  - Trainee head-rotation and gaze tracking (verifying field scanning).
  - Controller-based pass targeting and instant tactical feedback scoring.
- **Hardware / Device**: Tethered PC-VR via RTX 3050 or standalone WebXR on Meta Quest.

---

### Future Research Tracks (Post-v2)
- **Replay Grounding**: Associating broadcast replay clips with live-action timestamps using `SoccerNet/sn-grounding` and `SoccerNet/SoccerNet-v3` correspondences.
- **Novel View Synthesis (NVS)**: Multi-camera neural field reconstruction (`SoccerNet/sn-nvs`) when cloud GPU resources (>16GB VRAM) are available.
- **Commentary & Audio Understanding**: Speech-to-text and NLP extraction of tactical commentary to corroborate mistake detection.

---

## 3. Hardware Feasibility Matrix (RTX 3050 4GB Profile)

| Stage | Process | Target Device | Peak VRAM | Feasibility on RTX 3050 | Mitigation / Architecture Rule |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | Foundation & Contracts | CPU | 0 MB | **100% Native** | Pure Python & Pydantic v2 |
| **Stage 1** | Video Ingestion (No AI) | CPU | 0 MB | **100% Native** | Chunked PyAV / OpenCV reader |
| **Stage 2** | Camera Calibration | GPU (FP16) + CPU | ~1.1 GB | **100% Native** | 960×540 input resize; RANSAC on CPU |
| **Stage 3** | Player/Ball Detection | GPU Subprocess | ~1.2 GB | **100% Native** | Subprocess isolation; batch size = 1 |
| **Stage 4** | MOT & ReID | CPU + GPU Subproc | ~800 MB | **100% Native** | ByteTrack on CPU; batched ReID crops |
| **Stage 5** | Team & Jersey Identity | CPU + GPU Subproc | ~700 MB | **100% Native** | Kit clustering on CPU; jersey on keyframes |
| **Stage 6** | Game State Reconstruction | CPU | 0 MB | **100% Native** | Vectorized NumPy / SciPy projection |
| **Stage 7** | Team Action Spotting | GPU Subprocess | ~600 MB | **100% Native** | 2 fps sampling + 1D TCN in subprocess |
| **Stage 8** | Ball Possession & Physics| CPU | 0 MB | **100% Native** | 3D parabolic math on CPU |
| **Stage 9** | Tactical Features | CPU | 0 MB | **100% Native** | 50×32 grid pitch control on CPU |
| **Stage 10**| Decision Analysis | CPU | 0 MB | **100% Native** | Analytical logic on CPU |
| **Stage 11**| Mistake Detection | CPU | 0 MB | **100% Native** | Rule engine on CPU |
| **Stage 12**| Counterfactual Decisions| CPU | 0 MB | **100% Native** | Trajectory synthesis on CPU |
| **Stage 13**| Mistake Clip Extraction | CPU | 0 MB | **100% Native** | FFmpeg stream copy |
| **Stage 14**| 2D Tactical Replay | Browser / WebGL | 0 MB | **100% Native** | HTML5 Canvas / FastAPI |
| **Stage 15**| 3D Digital Twin | GPU Rasterizer | ~800 MB | **100% Native** | Low-poly avatars (WebGL/Unity) |
| **Stage 16**| VR Decision Training | OpenXR / WebXR | ~1.8 GB | **Feasible** | Optimized draw calls & baked lighting |

---

## 4. Technical Risks & Defenses

1. **VRAM Exhaustion via Long-Running Processes**:
   - *Defense*: Isolated subprocess execution. When Stage 3 (Detection) finishes, its Python process terminates, forcing the Windows driver to reclaim 100% of VRAM before Stage 4 begins.
2. **Camera Calibration Divergence on Close-Ups**:
   - *Defense*: Multi-backend benchmarking (`BaseCalibrator`). Automatic fallback to dead reckoning and `CameraParameters.is_calibrated = False` flag when pitch keypoints drop below threshold.
3. **Tracklet Fragmentation in Crowded Penalty Boxes**:
   - *Defense*: Backend-independent tracker interface (`BaseTracker`) allowing automated comparison between ByteTrack, BoT-SORT, and StrongSORT with pitch-coordinate spatial gating.
4. **Aerial Ball Coordinate Misprojection**:
   - *Defense*: Dedicated in-flight parabolic solver in Stage 8 replacing flat ground-plane homography projection.
5. **Impractical Counterfactual Proposals**:
   - *Defense*: Biomechanical velocity limits (<30 m/s), passing angle constraints, and defender reaction cones in Stage 12.

---

## 5. Recommended Exact Scope for Stage 0 Implementation

To build the foundation without premature coupling or heavy downloads, **Stage 0** should encompass:

1. **Package Scaffolding**: Create the clean `replay/` package structure with proper `__init__.py` markers.
2. **Four-Tier Canonical Schemas**:
   - `replay/schemas/perception.py`: `PerceptionState`, `DetectionItem`, `TrackedEntity`, `CameraParameters`.
   - `replay/schemas/gamestate.py`: `GameState`, `PlayerState`, `BallState`, `PossessionInfo`.
   - `replay/schemas/tactical.py`: `TacticalState`, `PassingLane`, `DefensiveShape`.
   - `replay/schemas/decision.py`: `DecisionAssessment`, `AlternativeDecision`.
3. **Hardware & Memory Utilities**:
   - `replay/core/memory.py`: VRAM usage monitor, explicit CUDA cache flushing, and garbage collection helpers.
4. **Configuration Infrastructure**:
   - `replay/core/config.py`: Pydantic settings loading from `configs/base.yaml`.
5. **Artifact & Pipeline Runner**:
   - `replay/core/pipeline.py`: Base stage class and orchestrator supporting cached disk artifacts (`.parquet`, `.json`).
6. **Abstract Perception Interfaces**:
   - `replay/detection/base.py`: `BaseDetector` contract.
   - `replay/tracking/base.py`: `BaseTracker` contract.
   - `replay/calibration/base.py`: `BaseCalibrator` contract.
7. **Automated Test Suite**:
   - `tests/test_schemas.py`: Verifying serialization, validation, and immutability across all schema tiers.
   - `tests/test_memory.py`: Verifying memory monitors.
