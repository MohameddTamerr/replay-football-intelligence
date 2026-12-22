# RE:PLAY Phase 0 — Baseline Architecture Audit

## Scope and evidence rules

This audit describes the checkout as inspected on 2026-10-17. “Implemented” means executable code and tests or persisted artifacts exist. “Experimental” means code exists outside the canonical stage path, is explicitly described as a candidate/shadow path, or lacks end-to-end acceptance evidence. “Missing” means the capability is described in documentation or desired architecture but no implementation was found.

The working tree contained pre-existing modified and untracked files. Phase 0 preserved them. Claims below are tied to source, tests, or persisted outputs; design documents are not treated as proof of implementation.

## Actual implemented flow

```mermaid
flowchart LR
    V[Video file / live source] --> B[Broadcast segmentation and camera cuts]
    V --> I[VideoReader and metadata]
    I --> C1[PitchLineCalibrator: HSV + Hough]
    I --> C2[LearnedPitchCalibrator: YOLO 32 keypoints]
    C1 --> H[OpenCV homography + plausibility validator]
    C2 --> H
    I --> D[Football YOLO detector]
    D --> T1[ByteTrack baseline]
    D --> T2[StrongSORT-style ReID]
    D --> T3[IdentityAwareTracker + CMC + kit/ReID]
    H --> G[GameStateReconstructor]
    T1 --> G
    T2 --> G
    T3 --> G
    G --> X[Possession / tactics / decisions / mistakes]

    H -. sparse measurements .-> E1[Linear homography interpolation]
    H -. experimental .-> E2[Temporal state machine + optical flow + cut reset]
    H -. experimental .-> E3[Continuous optical flow + line refinement]
    E1 --> G
    E2 -. not canonical .-> G
    E3 -. not canonical .-> G
```

## Component inventory

| Area | Status | Actual implementation and evidence |
|---|---|---|
| Video ingestion | Implemented | `replay/data/video_reader.py`, metadata extraction, timestamp/frame helpers, clip extraction, contact sheets, and `IngestionStage`; `video_metadata.json` is registered through `ArtifactManager`. |
| Broadcast preprocessing | Implemented, separate from core calibration | `replay/broadcast` detects hard cuts, classifies segments, filters replays, and writes `broadcast_segments.jsonl`, `camera_cuts.jsonl`, `replay_links.jsonl`, and `broadcast_run.json`. |
| Player/ball detection | Implemented | `BaseDetector`, football-specific YOLO adapter, subprocess worker, `DetectionRunner`; canonical outputs are `detections.jsonl` and `detection_run.json`. Model weights are present at `models/detection/yolo_football_player_detection.pt`. |
| Tracking | Implemented with multiple baselines | ByteTrack, a ReID/StrongSORT-style baseline, identity-aware tracking, Kalman filtering, camera-motion compensation, kit descriptors, pitch gating, ball trackers, and tracking diagnostics. Outputs are `tracks.jsonl`, `tracklets.json`, and `tracking_run.json`. |
| Pitch segmentation | Partially implemented | The native path uses fixed HSV turf/white masks. Learned calibration uses YOLO pose keypoints, not segmentation. No executable DeepLabV3 implementation was found; it appears only in a CLI description of the unavailable SoccerNet backend. |
| Line extraction | Implemented heuristic | `PitchLineCalibrator` uses `cv2.HoughLinesP`; continuous refinement uses a white-paint mask, morphology, Hough reinforcement, and a distance transform. |
| Line/keypoint correspondence | Partially implemented | Learned landmarks are associated by fixed output index to 32 canonical points. The native line baseline selects longest vertical and extreme horizontal lines, assuming halfway/touchline semantics. There is no general semantic line-assignment solver. |
| Homography estimation | Implemented | Learned and direct backends use `cv2.findHomography` with RANSAC; the heuristic path also calls OpenCV. `HomographyValidator` checks finite/invertible/plausible geometry. No repository implementation explicitly performs normalized DLT despite earlier project descriptions. |
| Camera parameter estimation | Missing for production | The repository carries planar image↔pitch homographies. No intrinsic matrix, distortion model, rotation/translation recovery, `solvePnP`, or tested camera decomposition path was found. |
| Temporal calibration | Canonical path partial; experimental paths implemented | `CalibrationSequenceRunner` samples frames and can linearly interpolate matrix entries. `GameStateReconstructor` also interpolates/holds sparse calibration. `replay/calibration/temporal` adds state, gating, optical flow, and cut reset experimentally. `TemporalPitchTracker` propagates every frame and refines lines, but is not wired as the canonical Stage 2 output. |
| Calibration confidence | Implemented heuristic | Learned confidence combines inlier count and inlier self-fit residual. Native confidence combines turf, line count, span, and line overlap. Neither is calibrated against correctness labels. |
| Evaluation | Partial, now foundational | Existing runners persist descriptive coverage, self-fit, line-overlap, runtime, and proxy tracking diagnostics. Phase 0 adds `replay/evaluation/phase0.py` and `scripts/run_phase0_evaluation.py`, which persist diagnostics and explicitly mark unsupported accuracy metrics unavailable. |
| Logging/diagnostics | Implemented, inconsistent integration | Python logging, stage results, manifest hashes, validation JSON, overlays, contact sheets, CSV/JSON/JSONL/Parquet artifacts, and many audit scripts exist. Some scripts write directly outside `ArtifactManager`; artifact provenance is therefore not uniform. |
| Unified game state | Partially implemented | `GameStateFrame` and `GameState` contain frame, entity, pitch, calibration, identity, and provenance fields. They do not yet provide the complete camera/source/uncertainty/observation-origin contract required for both camera modes and engines. |
| 3D/VR export | Missing | The stage catalog describes later 3D/VR stages, but no Unity/Unreal exporter or production 3D reconstruction was found. |

## Architectural observations

The codebase is more complete than the old `docs/ARCHITECTURE.md` file layout suggests, but it is not one consistently orchestrated pipeline. The CLI has stage-specific demo commands through Stage 9 plus `live` and `calibrate`; later stage descriptions in `stage_catalog.py` are roadmap metadata, not proof that all 17 stages are operational.

The strongest reusable boundaries are `BaseDetector`, `BaseTracker`, `BaseCalibrator`, Pydantic schemas, `ArtifactManager`, and JSONL frame artifacts. The largest architectural gap is that camera-cut information and calibration strategy selection are not a shared contract: broadcast segmentation knows cuts, the experimental temporal runner can consume them, while the continuous tracker and canonical reconstruction path can still propagate or interpolate without that context.

## Current output formats

- Metadata: JSON (`video_metadata.json`).
- Calibration: JSON, CSV, and optionally Parquet, with homographies serialized as JSON strings in tabular records; validation images/videos are JPEG/MP4.
- Detection/tracking/broadcast/game state: frame-oriented JSONL plus JSON run manifests and summaries.
- Identity: JSON/JSONL plus NPZ feature caches and crop JPEGs.
- Diagnostics: JSON, JSONL, CSV, JPEG, MP4, and plots.
- Artifact manifest: JSON containing hashes and descriptors when stages use `ArtifactManager`.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_video_reader.py tests/test_detection.py tests/test_tracking.py tests/test_calibration_sequence.py tests/test_learned_pitch_calibrator.py -q

.\.venv\Scripts\python.exe scripts/run_phase0_evaluation.py `
  --output-dir outputs/validation/phase0/sample_match `
  --calibration outputs/validation/stage_02/calibration.json `
  --tracks outputs/sample_match/tracking/tracks.jsonl `
  --calibration-runtime outputs/validation/stage_02/calibration_metrics_baseline_b.json `
  --tracking-runtime outputs/sample_match/tracking/tracking_run.json
```

The second command writes `evaluation.json`, `calibration_transitions.csv`, and `tracking_teleports.csv` rather than relying on terminal output.
