# RE:PLAY — Complete Project Handoff

**Audit date:** 2026-10-16 (Africa/Cairo)  
**Audited revision:** `267fd50` plus an already-dirty working tree. This audit deliberately did not reset, delete, or edit implementation/output files.  
**Evidence levels:** *verified* means inspected in source or a generated artifact; *reported* means a committed/generated manifest claims it; *unvalidated* means there is no independent ground truth or completed fresh run.

## 1. Project overview and actual scope

RE:PLAY is a Python football-broadcast analysis prototype. Its implemented path is video ingestion → camera/pitch calibration and object detection → tracking/team/jersey enrichment → 2-D projected game state → action/possession/tactical/decision/mistake analyses. The source tree contains real implementations through Stage 11 and broadcast/replay and ball-reliability support modules. Stages 12–16 exist only in the roadmap/catalog; no corresponding implementation package exists.

The canonical roadmap is in `replay/core/stage_catalog.py`. It should not be confused with a single runnable end-to-end pipeline: `replay/core/pipeline.py` is a generic `BaseStage` sequencer, while practical runs are stage-specific CLI demos/runners and scripts that exchange JSON/JSONL artifacts under `outputs/`.

## 2. Repository structure and entry points

| Path | Verified purpose | Status |
|---|---|---|
| `replay/cli.py`, `replay/__main__.py` | `python -m replay`: doctor, video tools, stage demos/validation | implemented |
| `replay/core/` and `replay/schemas/` | Pydantic configuration, artifact manager, generic runner, contracts | implemented |
| `replay/data/` | ffprobe metadata, frame reads, FFmpeg clips/contact sheets | implemented |
| `replay/calibration/` | pitch model, homography backends, sequence/temporal/pitch-lock logic | implemented but validation-limited |
| `replay/detection/` | YOLO adapter, JSONL parsing and validation rendering | implemented, weights present |
| `replay/tracking/` | ByteTrack-like, Kalman, CMC, OSNet/ReID, kit and ball trackers | implemented but needs multi-video validation |
| `replay/identity/` | torso-kit clustering and OCR evidence aggregation | implemented; no roster/person identity |
| `replay/gamestate/` | foot-point projection and state fusion | implemented, planar only |
| `replay/actions/`, `possession/`, `tactics/`, `decision/`, `mistakes/` | Stages 7–11 analyses and visual audits | implemented; outputs are inference/proxy results |
| `replay/broadcast/`, `ball_reliability/`, `positioning_patch/`, `live/` | replay/cut filtering, ball gates, later patches/live helpers | implemented/experimental support areas |
| `external/` | subprocess workers and vendored T-DEED code | external integration; environments may be absent |
| `models/` | five local weights: pitch YOLO, detection YOLO, T-DEED, OSNet and MobileNet ReID | present; no jersey-OCR checkpoint |
| `tests/` | 50+ unit/regression suites, including calibration/tracking/broadcast | present |

Configuration is primarily `configs/default.yaml`; `configs/local.example.yaml` is the override template. Python requirements list only the core stack (`numpy`, OpenCV, Pydantic, YAML, psutil); model integrations invoke isolated workers and therefore require their configured external environments.

## 3. Actual architecture and data contracts

```mermaid
flowchart LR
  V[video] --> S1[1 ingestion/data]
  S1 --> S2[2 calibration]
  S1 --> S3[3 detection]
  S3 --> S4[4 tracking]
  S4 --> S5[5 team + jersey]
  S2 --> S6[6 GameState]
  S4 --> S6
  S5 --> S6
  S1 --> S7[7 T-DEED actions]
  S6 --> S8[8 possession/trajectory]
  S7 --> S8
  S6 --> S9[9 tactics]
  S8 --> S9 --> S10[10 decisions] --> S11[11 mistakes]
  S1 --> B[broadcast/replay filter]
  S3 --> R[ball-reliability gate]
  R --> S10
```

Typical artifact formats are JSON/JSONL, `npz`, media, and occasional parquet helpers—not the uniformly-parquet architecture described in older docs. Important contracts: detection records contain pixel boxes; Stage 4 adds temporary `track_id` and observation/prediction provenance; Stage 5 adds anonymous team/jersey attributes; Stage 6 projects bottom-centre feet to a 105×68 m pitch (`x ∈ [-52.5,52.5]`, `y ∈ [-34,34]`) and retains raw/filtered positions; later stages require `tactical_analysis_eligible == true` for human tracks. Ball pitch position remains a **Z=0 ground-plane approximation**, not 3-D reconstruction.

## 4. Stage inventory and ownership

| ID | Actual owner modules | Inputs → outputs | Classification and evidence |
|---|---|---|---|
| 0 | `core/`, `schemas/` | config/contracts → artifacts/stage results | Implemented; unit tests exist. |
| 1 | `data/` | video → metadata, frames, clips | Complete/validated on all three local files via ffprobe reader. |
| 2 | `calibration/` | frames → homographies/calibration JSON | Implemented but requires validation. Learned YOLO 32-keypoint backend, OpenCV RANSAC/DLT correspondences, heuristic Hough/morphology line backend, temporal feature/measurement gates and pitch lock. No PnP and no metric GT. Sample manifest reports 100% coverage and 7.51 px median visible-line proxy, not metre error. |
| 3 | `detection/` | frames → detection JSONL | Implemented but requires validation. `FootballYOLODetector` delegates to external worker/model. |
| 4 | `tracking/` | detections + frames/calibration → tracks/tracklets | Implemented but requires validation. Kalman box motion, IoU/appearance association, optional CMC, OSNet x0.25 embeddings, torso HSV kit and pitch jump gates; separate ball tracker. IDs are temporal, not player identities. |
| 5 | `identity/` | tracks + crops → team/jersey evidence | Partial. K-means torso-kit teams and multi-frame OCR aggregation exist; OCR worker availability/accuracy is unverified and no roster linkage exists. |
| 6 | `gamestate/` | calibration + tracks + attributes → `GameState` JSONL | Implemented but requires geometric validation. |
| 7 | `actions/` + `external/tdeed/` | video → raw scores/candidates/action spots | Experimental/implemented. T-DEED with official Soft-NMS plus a conservative hard-NMS comparison. Team reconciliation can remain null. |
| 8 | `possession/` | game state/actions → trajectory/possession | Implemented but proxy-based. Contact/distance and temporal hysteresis; no true 3-D ball solve in observed output. |
| 9 | `tactics/` | Stage 6/8 → tactical frames/lanes/pressure/shape | Implemented but not ground-truth validated. Geometric Voronoi/space, lanes, pressure and shape. |
| 10 | `decision/` | actions, possession, tactics → options/assessments | Implemented, rule/proxy based. |
| 11 | `mistakes/`, `positioning_patch/` | decisions/tactics → mistake assessments | Implemented but user validation pending. |
| 12–16 | catalog/docs only | planned counterfactual, clips, 2-D, 3-D, VR | Missing. Do not represent as implemented. |

Cross-cutting ownership: `broadcast/` owns shot/cut/replay matching; `ball_reliability/` owns ball-candidate validation/gating; `live/` is a separate live-engine path, not the canonical batch stages. Keep future roster identity in a new Stage 5/6-adjacent `identity/roster_assignment.py`, not in `tracking/`.

## 5. Calibration, tracking, and identity findings

**Calibration.** `LearnedPitchCalibrator` calls the external pitch worker for 32 football-pitch keypoints. `OpenCVHomographyCalibrator` uses `cv2.findHomography(..., RANSAC)`; the heuristic pitch-line backend applies green/white masks, morphology, Hough-lines and intersections. `CalibrationSequenceRunner` interpolates short gaps; `temporal/` tracks pitch features and rejects implausible measurements; `pitch_lock/` adds image line registration/semantic checks. There is no DeepLabV3, PnP, camera intrinsics/extrinsics solve, or verified metric reprojection dataset. Resolution is explicitly restored from worker coordinates, but thresholds in classical/validation code are pixel-based, so 640×360 coverage must be treated as unvalidated. Failures are expected on close-ups, cuts, insufficient markings, ambiguity and wrong keypoints. Visual plausibility is not accuracy.

**Player/ball tracking.** `IdentityAwareTracker` uses Kalman prediction, appearance and kit distances, and calibrated-pitch gating; `OneEuroFilter`/box smoothing exist but need lag testing. It terminates/starts temporary tracklets according to association/miss logic and has explicit predicted states. `BallTracker` and `EnhancedBallTracker` use candidate filtering, Kalman prediction/gating and reset/reacquisition safeguards. The ball-reliability evaluator rejects unreliable candidates and feeds a decision-stage gate. Current source does not contain labelled identity or ball trajectories, so ID switches, lag, OCR accuracy and ball jump rates are only descriptive/proxy metrics.

**Identity.** Team classification and jersey OCR evidence aggregation exist. There is no confirmed player-name assignment, roster model, substitution manager, global one-to-one assignment, or dependable cross-cut identity. `tactics/identity.py` is a conservative persistent-*track* bridge; it is not roster identity.

## 6. Test-video inventory and baseline evidence

| File | Properties | Annotations | Audit result |
|---|---|---|---|
| `data/test/broadcast_replay_test.mp4` | H.264/AAC, 1920×1080, 25 fps, 4,764 frames, 190.56 s | none discovered | readable; existing replay validation is `USER_VALIDATION_PENDING`. |
| `data/test/known_true_replay.mp4` | H.264/AAC, 640×360, 25 fps, 2,125 frames, 85.00 s | none discovered despite name | readable; existing validation is `USER_VALIDATION_PENDING`. |
| `data/test/sample_match.mp4` | H.264, 1920×1080, 25 fps, 750 frames, 30.00 s, no audio | none discovered | readable; canonical artifacts and most historical stage manifests target this video. |

The local sample-match manifests report: Stage 2 learned calibration 100% solution coverage, 7.51 px median visible-line distance and 1,278.1 ms/frame; Stage 4 192 total tracks, 13 fragmentation-proxy events, 3 suspected switches, 83.1% observed ball coverage and 16.9% predicted ball frames; Stage 9 ran all 750 frames in 25.94 seconds; Stage 10 accepted seven action events and reached three player-level decisions; Stage 11 automated status is pass but user approval is pending. These are historical artifact claims, not a fresh run and not accuracy scores.

Fresh audit test evidence: `tests/test_tracking.py` completed with **29 passed**; `tests/test_calibration_sequence.py` completed with **4 passed**; `tests/test_identity.py` completed with **23 passed**. Broader grouped runs were started but the desktop execution transport detached before a final aggregate summary could be captured, so they are not claimed as passed. These are unit/regression checks, not video-accuracy validation. Run the commands in §9 in a persistent terminal and preserve the captured output as the fresh baseline.

## 7. Repository state, risks, and changes made

`git status` before this audit was materially dirty: tracked source changes concentrate on calibration, tracking, identity, gamestate/CLI and tests; generated output files were modified/deleted; new tracking/live/diagnostic modules and output directories exist. The most recent commits are `267fd50` (Stages 9–11) and `7c43be1` (Stages 0–8). Treat all current working-tree changes as user work; reconcile/review them before release.

No implementation algorithms were changed in this audit. The only audit changes are this handoff and `docs/STAGE_CHANGELOG.md`.

High-priority risks: (1) no labelled video ground truth, so calibration/identity claims cannot be measured; (2) many documents describe an older desired architecture and paths that differ from source; (3) full pipeline reproducibility depends on non-versioned external worker environments; (4) stages 12–16 are roadmap-only; (5) mutable historical outputs and a dirty tree undermine baseline repeatability.

## 8. Identity-engine integration plan

Add a **Stage 5b: roster-backed identity association** after team/jersey output and before Stage 6. Inputs: Stage 4 tracklets/appearance embeddings, Stage 5 team/OCR evidence, roster (team, number, availability/substitution time, optional role), and optional Stage 6 pitch history. Output separate identity hypotheses with evidence, confidence, validity interval, and `UNKNOWN`; never overwrite temporary `track_id`.

Strong signals: high-quality multi-frame jersey consensus constrained to roster/team; persistent ReID within a camera segment. Medium: continuity across short occlusion/cut only with appearance plus time constraints. Weak: projected pitch position, formation and role; use only as tie-breakers. Use a time-windowed bipartite/global assignment with one active identity per team at a time; add substitution intervals and explicit release/reacquisition rules. Required tests: conflicting OCR, same-number/team conflict, blurred/unknown evidence, occlusion, cut, substitution, simultaneous assignment and no-roster fallback. Dependency: pitch coordinates help but identity must continue safely when calibration is unavailable.

## 9. Reproduction commands

```powershell
.\.venv\Scripts\python.exe -m replay doctor
.\.venv\Scripts\python.exe -m replay video-info data/test/sample_match.mp4
.\.venv\Scripts\pytest.exe tests\test_calibration_sequence.py tests\test_tracking.py tests\test_identity.py tests\test_gamestate.py -v
.\.venv\Scripts\python.exe -m replay demo stage-2 --video data/test/sample_match.mp4
.\.venv\Scripts\python.exe -m replay demo stage-4 --video data/test/sample_match.mp4
.\.venv\Scripts\python.exe -m replay demo stage-5 --video data/test/sample_match.mp4
```

Before a new multi-video run, create `outputs/validation/audit-YYYYMMDD/<video-stem>/{calibration,detections,tracking,identity,gamestate,evaluation,visualizations,logs}` and record config hash, model checksums, git revision and command. Do not overwrite existing `outputs/validation/stage_*` results.

## 10. Roadmap and engineering decisions to preserve

1. Keep stage ownership and artifact provenance explicit; retain raw observations separately from predictions and derived tactical claims.
2. Preserve pixel coordinate boxes until Stage 6; only calibrated foot anchors create metric pitch coordinates.
3. Do not equate track ID with person identity and do not force team, OCR, player or possession certainty.
4. Validate every algorithm on all three local videos, including 640×360, before changing defaults; use labelled keypoints/tracks if metric claims are required.
5. Freeze a clean baseline commit/output manifest before further fixes; then make small, stage-local changes with regression tests.
