<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/replay-wordmark.png">
    <img src="docs/media/replay-wordmark-light-mode.png" width="216" alt="RE:PLAY wordmark">
  </picture>
</p>

<h1 align="center">RE:PLAY</h1>

<p align="center"><strong>AI Sports Intelligence &amp; Mixed Reality Training Platform</strong></p>
<p align="center">Arab Academy for Science, Technology &amp; Maritime Transport</p>

A coach can pause a match and point out a passing option. RE:PLAY gives the player a way to revisit that choice from the pitch. It reconstructs the play from broadcast footage so you can select a player and switch between tactical, third-person, and first-person views.

[Watch the demo](#watch-the-five-minute-demo) · [Explore the screenshots](#one-play-three-views) · [Try the prototype](#try-the-prototype) · [Pipeline setup and validation](#pipeline-setup-and-validation)

## Watch the five-minute demo

<p align="center">
  <a href="https://www.youtube.com/watch?v=22JeDOkJAJc"><img src="docs/media/replay-demo-thumbnail.png" width="760" alt="Watch RE:PLAY turn football broadcast footage into a 3D player view"></a>
</p>

[Watch the demo on YouTube](https://www.youtube.com/watch?v=22JeDOkJAJc) · [Full shot list](https://github.com/MohameddTamerr/replay-football-intelligence/blob/video/video/SHOTLIST.md)

| Time | What you’ll see |
| --- | --- |
| [0:00](https://www.youtube.com/watch?v=22JeDOkJAJc&t=0s) | The same play in three synchronized views |
| [0:40](https://www.youtube.com/watch?v=22JeDOkJAJc&t=40s) | Broadcast footage, player and ball tracking, and pitch reconstruction |
| [1:49](https://www.youtube.com/watch?v=22JeDOkJAJc&t=109s) | Player selection and camera switching in the viewer |
| [2:29](https://www.youtube.com/watch?v=22JeDOkJAJc&t=149s) | Decision and scanning exercises |
| [3:17](https://www.youtube.com/watch?v=22JeDOkJAJc&t=197s) | Coach review, annotations, and calibration coverage |
| [4:10](https://www.youtube.com/watch?v=22JeDOkJAJc&t=250s) | Validation results, calibration limits, and headset features on the roadmap |

## One play, three views

The three captures show the same instant, **0.880 s (source frame 22)**, from the [30-second reconstruction](https://github.com/MohameddTamerr/replay-football-intelligence/blob/video/viewer/tactical-3d/public/data/sample_match_30s.json). Open any image to see the full-resolution PNG.

| Tactical view | Position occupancy | First person |
| --- | --- | --- |
| [![Overhead reconstruction and Coach Mode panel](https://raw.githubusercontent.com/MohameddTamerr/replay-football-intelligence/video/docs/screenshots/01_tactical.png)](https://github.com/MohameddTamerr/replay-football-intelligence/blob/video/docs/screenshots/01_tactical.png) | [![P019's path and occupancy heatmap](https://raw.githubusercontent.com/MohameddTamerr/replay-football-intelligence/video/docs/screenshots/02_heatmap.png)](https://github.com/MohameddTamerr/replay-football-intelligence/blob/video/docs/screenshots/02_heatmap.png) | [![Reconstructed eye-level view from P019](https://raw.githubusercontent.com/MohameddTamerr/replay-football-intelligence/video/docs/screenshots/03_first_person.png)](https://github.com/MohameddTamerr/replay-football-intelligence/blob/video/docs/screenshots/03_first_person.png) |
| See the team shape and P019's position at the selected instant. | Follow P019's path and compare the selected instant with occupancy across the clip. | See the play from P019's observed position at player height, using simulated body heading. |

Frame 22 is the peak of the flagged event. The decision analysis uses frame 10 and identifies P019 as the reference passing option. The viewer flags a missing ball sample at frame 22. An eye-level view from the player who made the decision, P030, would require a verified position for that instant. [Watch this play in the demo](https://www.youtube.com/watch?v=22JeDOkJAJc&t=95s)

<details>
<summary>Regenerate the three PNGs</summary>

Use the `video` branch, install Google Chrome, and place the original 30-second clip at `data/test/sample_match.mp4`. The capture script checks the clip against the bundled scenario. From the repository root in Windows PowerShell:

```powershell
npm.cmd ci --prefix viewer/tactical-3d
node scripts/capture-screenshots.mjs docs/media/replay-wordmark.png
```

The output is three **3840 × 2160** PNGs in `docs/screenshots/`, captured from a 1920 × 1080 viewport at device scale factor 2.

</details>

## Try the prototype

### The full app: UI A, UI B and 3D together

```bash
python -m pip install -r requirements/base.txt
python -m replay serve
```

Open `http://127.0.0.1:8000/`. Uploads, sessions, notes, verdicts and teams are saved on your computer and shared by both interfaces. See [viewer/README.md](viewer/README.md) for the 3D build, the API and the tests.

The `video` branch contains both viewers and the bundled 30-second reconstruction.

### Tactical 3D viewer

From the repository root in Windows PowerShell:

```powershell
git switch video
cd viewer/tactical-3d
npm.cmd ci
npm.cmd run dev
```

Open the URL printed by Vite and append `?scenario=full-30s`. Select a player, then switch between the tactical, third-person, and first-person cameras. For synchronized playback, place the original clip at `viewer/tactical-3d/public/data/sample_match_source.mp4` before starting the viewer.

### UI B walkthrough

Open `viewer/ui-b/index.html` from the `video` checkout. The gallery contains ten desktop and mobile sample screens and runs offline.

<p align="center">
  <img src="https://raw.githubusercontent.com/MohameddTamerr/replay-football-intelligence/video/viewer/ui-b/img/frames/web-analysis-dark.png" width="560" alt="Desktop Analysis screen in dark mode">
  <img src="https://raw.githubusercontent.com/MohameddTamerr/replay-football-intelligence/video/viewer/ui-b/img/frames/mobile-teams-dark.png" width="150" alt="Mobile Teams screen in dark mode">
</p>

1. Choose **Web · Teams (light)** and pick a club. The hours, club state, and chart label update in the details panel.
2. Open **Analysis**, then **Home**, to see how each page presents the bundled sample data.
3. Return to the gallery, open **Mobile · Teams (dark)**, and use the tab bar to move between pages. Press **T** to switch themes.

The layouts live in `web.html` and `mobile.html`. `assets/ui.js` handles navigation, theme switching, and club selection. `assets/ui.css` defines the design. On a static host you can open a specific view using `web.html?theme=dark#analysis` or `mobile.html?theme=dark#teams`.

## Documentation

| Guide | Covers |
| --- | --- |
| [Architecture](docs/ARCHITECTURE.md) | Pipeline stages, data contracts, and backend interfaces |
| [Coordinate system](docs/COORDINATE_SYSTEM.md) | Pitch dimensions and coordinate conventions |
| [Environments](docs/ENVIRONMENTS.md) | Python environments and process isolation |
| [Datasets](docs/DATASETS.md) and [external components](docs/EXTERNAL_COMPONENTS.md) | Data sources and third-party dependencies |
| [App guide](viewer/README.md) and [UI integration](docs/UI_INTEGRATION.md) | Running UI A and UI B, the API, what is connected and what is not |
| [Roadmap](docs/ROADMAP.md) | Planned development, including headset training |

## Pipeline setup and validation

<details>
<summary>Open the Python setup and stage-by-stage validation guide</summary>

### Follow the evidence

Start with the [environment setup](#quickstart--environment-setup), then jump to the stage you want to inspect. Each stage pairs runnable commands with artifacts you can use to check the result.

| Stage | What to look for |
| --- | --- |
| [0 · Foundations](#validate-stage-0) | Validation manifest and pipeline diagnostics |
| [1 · Ingestion](#validate-stage-1-video-ingestion--metadata-api) | Frame timestamps and clip boundaries |
| [2 · Calibration](#validate-stage-2-camera-calibration-baselines) | Pitch lines aligned with the broadcast |
| [3 · Detection](#validate-stage-3-player--referee--goalkeeper--ball-detection) | Player, official, and ball detections |
| [4 · Tracking](#validate-stage-4-multi-object-tracking--reid) | Identities that follow players across frames |
| [5 · Team and jersey](#validate-stage-5-team-affiliation--jersey-number-recognition) | Team assignment and jersey evidence |
| [6 · Reconstruction](#validate-stage-6-game-state-reconstruction) | Observations mapped onto a metric pitch |
| [7 · Action spotting](#validate-stage-7-team-ball-action-spotting) | Candidate actions aligned with the ball and play |

### Current Status: Stage 0 (Project Foundation & Data Contracts)

> [!NOTE]
> **Stage 0 Status: PASS (USER APPROVED)**
>
> The canonical data contracts, configuration system, hardware memory guards, artifact-first pipeline orchestrator, and multi-environment subprocess wrappers are fully implemented, verified via automated test suites, and user-approved.
>
> Stage 0 serves as the immutable contract baseline for all subsequent perception, tracking, and tactical simulation stages.

---

### Architectural Principles

1. **Four-Tier Canonical Schemas**: Perception outputs (`PerceptionState`) are strictly decoupled from physical ground-truth state (`GameState`), spatial metrics (`TacticalState`), and cognitive assessments (`DecisionAssessment`).
2. **Backend-Independent Interfaces**: Abstract contracts (`BaseDetector`, `BaseTracker`, `BaseCalibrator`) allow plugging in Ultralytics, SoccerNet/TrackLab, TVCalib, or custom algorithms without altering downstream code.
3. **Artifact-First & Resumable Execution**: Every stage persists immutable disk artifacts (`.parquet` and `.json`) with cryptographic content hashing. Long video processing jobs can be paused, resumed, or debugged without recomputing earlier stages.
4. **Hardware-Safe Process Isolation**: Designed to run smoothly on consumer hardware (**Intel i5-12500, 32GB RAM, NVIDIA RTX 3050 4GB VRAM** on Windows 11). Heavy models run in isolated subprocesses that exit upon stage completion, guaranteeing 100% VRAM reclamation.
5. **Multi-Environment Strategy**: Isolates legacy dependencies (such as `sn-gamestate` needing Python 3.9 + TrackLab) from the modern Python 3.10/3.11 core via disk artifacts and CLI subprocess execution.

---

### Documentation Links

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Global architecture specification and data contracts.
- [docs/ROADMAP.md](docs/ROADMAP.md): Detailed 17-stage implementation roadmap from Stage 0 to Stage 16 (VR).
- [docs/COORDINATE_SYSTEM.md](docs/COORDINATE_SYSTEM.md): Canonical metric pitch coordinate system and spatial conventions.
- [docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md): Multi-environment strategy and process isolation boundaries.
- [docs/EXTERNAL_COMPONENTS.md](docs/EXTERNAL_COMPONENTS.md): SoccerNet component breakdown and licensing analysis.
- [docs/DATASETS.md](docs/DATASETS.md): Dataset catalog, storage requirements, and on-demand download policy.

---

### Quickstart & Environment Setup

#### 1. Main Environment Requirements
- **OS**: Windows 10/11 or Linux
- **Python**: **Python 3.11 preferred** (Python 3.10 supported)
- **RAM**: 16GB+ (32GB recommended)
- **GPU**: NVIDIA RTX 3050 (4GB VRAM) or higher, with CPU fallback

#### 2. Create and Activate `replay-main` Environment
On Windows, use the Python launcher to create a Python 3.11 virtual environment:
```powershell
# Using Python 3.11 via py launcher and virtualenv
py -3.11 -m virtualenv .venv

# Activate the environment in PowerShell
.\.venv\Scripts\Activate.ps1

# Or in Windows Command Prompt (cmd.exe)
.\.venv\Scripts\activate.bat
```

#### 3. Install Dependencies
```bash
pip install -r requirements/base.txt
pip install -r requirements/dev.txt
```

---

### Validate Stage 0

To complete the mandatory validation gate for Stage 0:

1. **Activate `replay-main`**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Run automated tests**:
   ```bash
   pytest tests/ -v
   ```
3. **Run CLI help**:
   ```bash
   python -m replay --help
   ```
4. **Run diagnostic doctor**:
   ```bash
   python -m replay doctor
   ```
5. **Run Stage 0 manual validation demo**:
   ```bash
   python -m replay demo stage-0
   ```
6. **Inspect the validation manifest**:
   Inspect [outputs/validation/stage_00/validation.json](outputs/validation/stage_00/validation.json).

> [!IMPORTANT]
> **Stage 0 is USER APPROVED and marked PASS.**
> Stage 0 serves as the immutable contract baseline.

---

### Validate Stage 1 (Video Ingestion & Metadata API)

Stage 1 provides a reliable, deterministic video ingestion engine without AI or GPU overhead.

#### Required Input
- Path: `data/test/sample_match.mp4`
- Recommended: 30–60 second football broadcast clip (1080p/720p, 25fps or 30fps)
- *Note: Do not automatically download match footage.*

#### Commands
1. **Run full automated test suite**:
   ```bash
   pytest tests/ -v
   ```
2. **Inspect video metadata**:
   ```bash
   python -m replay video info data/test/sample_match.mp4
   ```
3. **Run Stage 1 manual validation demo**:
   ```bash
   python -m replay demo stage-1 --video data/test/sample_match.mp4
   ```

#### Validation Artifacts to Inspect
Inspect the generated artifacts in `outputs/validation/stage_01/`:
- [outputs/validation/stage_01/contact_sheet.jpg](outputs/validation/stage_01/contact_sheet.jpg): Visual contact sheet showing sampled frames at 0%, 25%, 50%, 75%, and ~95% with overlaid frame indices and timestamps.
- [outputs/validation/stage_01/frame_25pct.jpg](outputs/validation/stage_01/frame_25pct.jpg): Exact frame extracted at 25% of match duration.
- [outputs/validation/stage_01/frame_75pct.jpg](outputs/validation/stage_01/frame_75pct.jpg): Exact frame extracted at 75% of match duration.
- `outputs/validation/stage_01/validation_clip.mp4`: Timestamp-accurate 5-second sub-clip extracted near the middle of the video.
- [outputs/validation/stage_01/video_metadata.json](outputs/validation/stage_01/video_metadata.json): Authoritative ffprobe/container metadata with match ID and source hash.
- [outputs/validation/stage_01/validation.json](outputs/validation/stage_01/validation.json): Stage 1 validation manifest.

#### Signs of Failure (What to Check For)
When reviewing the visual artifacts, verify that none of the following defects exist:
- **Wrong timestamps**: Time progression in the contact sheet overlays does not match actual video timeline.
- **Repeated identical frames**: Frames at 0%, 25%, 50%, 75% are duplicates or seeking failed to advance.
- **Corrupted images**: Macroblocking, digital tearing, incomplete decoding, or garbled pixel channels.
- **Black frames**: Decoder returning empty/uninitialized zero frames instead of broadcast content.
- **Wrong clip boundaries**: `validation_clip.mp4` starts or ends outside the requested 5-second window.
- **Stretched resolution**: Distorted aspect ratio (e.g. 16:9 squeezed into 4:3 or stretched).
- **Video orientation incorrect**: Broadcast video rotated or flipped incorrectly.
- **Metadata obviously inconsistent**: FPS, duration, resolution, or frame count do not match the real file properties.

> [!IMPORTANT]
> **Stage 1 Status: PASS (USER APPROVED)**
>
> Video ingestion, frame extraction, metadata extraction, and visual contact sheet validation across the authoritative duration of `data/test/sample_match.mp4` are fully verified and user approved.

---

### Validate Stage 2 (Camera Calibration Baselines)

Stage 2 establishes the first computer-vision stage of RE:PLAY: detecting football pitch markings, estimating the 2D projective transformation (homography) between the broadcast camera view and the canonical pitch coordinate space, and outputting standardized `CalibrationResult` records.

#### Architectural Rule
Stage 2 supports multiple calibration backends behind the `BaseCalibrator` interface:
1. **`replay_pitch_line_baseline`**: Native RE:PLAY OpenCV geometric heuristic baseline detecting green turf contours, field lines via Hough transform, and halfway/touchline intersections. Zero external weights required.
2. **`opencv_homography`**: Direct RANSAC homography estimation from point correspondences for synthetic benchmarks and ground-truth testing.
3. **`soccernet`**: Subprocess adapter interfacing with `SoccerNet/sn-calibration` research baselines (isolated in `replay-calib` Python 3.9 environment to protect `replay-main`). See [docs/CALIBRATION_BACKENDS.md](docs/CALIBRATION_BACKENDS.md).

#### Commands
1. **Run full automated test suite inside `replay-main`**:
   ```bash
   .\.venv\Scripts\pytest.exe tests/ -v
   ```
2. **Inspect registered calibration backends**:
   ```bash
   .\.venv\Scripts\python.exe -m replay calibration info
   ```
3. **Run camera calibration sequence on video**:
   ```bash
   .\.venv\Scripts\python.exe -m replay calibrate data/test/sample_match.mp4 --backend replay_pitch_line_baseline --calibration-fps 2
   ```
4. **Run Stage 2 manual validation demo**:
   ```bash
   .\.venv\Scripts\python.exe -m replay demo stage-2 --video data/test/sample_match.mp4
   ```

#### Validation Artifacts to Inspect
Inspect the generated artifacts in `outputs/validation/stage_02/`:
- [outputs/validation/stage_02/calibration_contact_sheet.jpg](outputs/validation/stage_02/calibration_contact_sheet.jpg): Visual contact sheet sampling frames at 0%, 25%, 50%, 75%, and ~95% with projected canonical pitch geometry (lines, center circle, penalty boxes) overlaid on the real broadcast video.
- [outputs/validation/stage_02/topdown_contact_sheet.jpg](outputs/validation/stage_02/topdown_contact_sheet.jpg): Top-down tactical pitch view (105m × 68m) showing the projected camera field-of-view frustum and visible pitch region.
- `outputs/validation/stage_02/calibration_overlay.mp4`: Continuous validation video showing broadcast match footage with dynamically overlaid canonical pitch lines across camera panning motion, distinctly tagging RAW vs INTERPOLATED.
- [outputs/validation/stage_02/calibration_metrics.json](outputs/validation/stage_02/calibration_metrics.json): Numerical metrics including solution coverage percentage, fitted correspondence residuals (self-fit consistency), and independent line alignment overlap metrics.
- [outputs/validation/stage_02/calibration_samples.csv](outputs/validation/stage_02/calibration_samples.csv): Frame-by-frame tabular log recording confidence, fitted correspondence residuals, independent overlap ratio, interpolation status, and failure reasons.
- [outputs/validation/stage_02/validation.json](outputs/validation/stage_02/validation.json): Stage 2 validation manifest (`status: USER_VALIDATION_PENDING`).

#### What a GOOD Calibration Looks Like
When reviewing the visual artifacts, verify that:
- **Projected halfway line** lies accurately over the painted halfway line on the grass.
- **Center circle** matches the physical geometry and curvature of the real center circle.
- **Penalty-box lines** align closely with the painted penalty lines when visible.
- **Touchlines and goal lines** do not drift or shoot off erratically into the stands.
- **Orientation is correct**: Far touchline is near the top of the broadcast frame, near touchline is near the bottom, left and right halves are not mirrored or inverted.
- **Top-down view**: Camera frustum points toward the center or playing half of the pitch, with a realistic field of view.
- **Video overlay**: Pitch markings follow the camera smoothly during pans without shaking or desynchronizing.

#### BAD Signs (Rejection Criteria)
Reject calibration if any of the following defects appear:
- **Floating pitch lines**: Pitch markings projected in the air, in the crowd, or floating above the turf.
- **Mirrored / Inverted pitch**: Left and right halves reversed, or near and far touchlines inverted.
- **Wrong pitch half**: The camera is focused on the midfield or left half, but the homography projects the right penalty box.
- **Center circle misalignment**: Center circle projected meters away from the actual turf circle.
- **Sudden homography jumps**: Severe flickering or erratic line jumps between adjacent frames without camera cuts.
- **False success during cuts**: Replay graphics, crowd close-ups, or bench shots erroneously marked as successful calibrations.
- **Extreme geometric distortion**: Degenerate perspective projections causing acute triangular line convergence on the field.
- **Frozen calibration**: Pitch overlay remaining stationary while the broadcast camera is clearly panning.

> [!IMPORTANT]
> **Stage 2 Status: PASS (USER APPROVED)**
>
> Camera calibration baselines were evaluated and user approved. Selected Winner: `learned_yolo_pitch_baseline` (Baseline B). Baseline A (`replay_pitch_line_baseline`) is retained as a regression/debugging baseline.

---

### Validate Stage 3 (Player / Referee / Goalkeeper / Ball Detection)

Stage 3 provides football-specific object detection across broadcast match footage, producing canonical `DetectionItem` records in original 1920×1080 source image space.

#### Architectural Boundary: Detection Only
- **NO tracking algorithms**: Kalman filters, ByteTrack, and StrongSORT are strictly excluded.
- **NO persistent track IDs**: Only frame-local unique IDs (e.g. `f000100_d01`). Tracking begins in Stage 4.
- **NO ReID or team classification**: Role classification is downstream.

#### Commands
1. **Run full automated test suite**:
   ```bash
   .\.venv\Scripts\pytest.exe tests/ -v
   ```
2. **Run Stage 3 manual validation demo**:
   ```bash
   .\.venv\Scripts\python.exe -m replay demo stage-3 --video data/test/sample_match.mp4
   ```

#### Validation Artifacts to Inspect
Inspect the generated artifacts in `outputs/validation/stage_03/`:
- [outputs/validation/stage_03/detection_contact_sheet.jpg](outputs/validation/stage_03/detection_contact_sheet.jpg): Contact sheet sampling frames at 0%, 25%, 50%, 75%, and 95% showing full detections, person count, and ball count.
- `outputs/validation/stage_03/detection_overlay.mp4`: Continuous 30-second video (750 frames @ 25 FPS) showing dynamic bounding boxes, class labels, and confidence scores.
- [outputs/validation/stage_03/ball_detection_montage.jpg](outputs/validation/stage_03/ball_detection_montage.jpg): Multi-panel montage showing full frame + zoomed crop around detected balls across the match.
- [outputs/validation/stage_03/ball_low_confidence_montage.jpg](outputs/validation/stage_03/ball_low_confidence_montage.jpg): Debug montage showing candidate balls detected between debug threshold (0.05) and production threshold (0.15).
- [outputs/validation/stage_03/crowded_scene_montage.jpg](outputs/validation/stage_03/crowded_scene_montage.jpg): High player-density scenes evaluating bounding box separation during tackles and clusters.
- [outputs/validation/stage_03/detection_metrics.json](outputs/validation/stage_03/detection_metrics.json): Descriptive volume and sanity metrics (frame coverage, median counts, runtime, FPS).
- [outputs/validation/stage_03/manual_gold_template.json](outputs/validation/stage_03/manual_gold_template.json): Template populated with contact-sheet frame IDs for optional spot-check verification.
- [outputs/validation/stage_03/validation.json](outputs/validation/stage_03/validation.json): Stage 3 validation manifest (`status: USER_VALIDATION_PENDING`).

#### What a GOOD Detection Looks Like
When reviewing the visual artifacts, verify that:
- **High recall on pitch**: Nearly every visible on-field player, goalkeeper, and referee has a tight bounding box.
- **Minimal duplicates**: Few duplicate or redundant person boxes on the same player.
- **Referee detected**: Referees are detected accurately (either as `referee` or `sports_person`).
- **Ball detection**: Ball appears regularly in detections when clearly visible in the camera frame.
- **Tight boxes**: Bounding boxes tightly follow human silhouettes and foot contact points.
- **Low background noise**: No large numbers of false positives in spectator crowds or advertising boards.
- **Source pixel space**: Bounding boxes match original 1920×1080 resolution without coordinate shifting.

#### BAD Signs (Rejection Criteria)
Reject or flag detection if any of the following defects appear:
- **Frequent missed players**: Several clearly visible on-field players consistently have no bounding boxes.
- **Ad board detections**: Bounding boxes heavily placed around sponsor boards or sideline graphics.
- **Crowd false positives**: Heavy detection false alarms on spectators in the stands.
- **Ball never detected**: Ball is clearly visible in broadcast but completely absent from detections.
- **Duplicate boxes**: Multiple overlapping boxes on single players.
- **Shifted / Scaled boxes**: Bounding boxes appear translated, squashed, or misaligned with player silhouettes.
- **Temporal freezing**: Detections freeze in place while the broadcast camera pans.
- **Desynchronization**: Detections visibly lag behind or precede actual frame motion.

> [!IMPORTANT]
> **Stage 3 Status: PASS (USER APPROVED)**
>
> Player, goalkeeper, referee, and ball detections across the full 30-second sequence of `data/test/sample_match.mp4` (750 frames) have been visually inspected and approved by the user. Raw detection artifacts (`detections.jsonl`) are frozen as the canonical input for Stage 4 tracking.

---

### Validate Stage 4 (Multi-Object Tracking & ReID)

Stage 4 performs spatio-temporal multi-object tracking and appearance re-identification, consuming frozen Stage 3 detections to maintain persistent visual continuity (`track_id`).

#### Semantic Rule
A Stage 4 `track_id` is **purely a visual trajectory identifier**. It does **NOT** denote jersey number, team affiliation, or real player identity (which are handled in Stage 5).

#### Commands
1. **Run full automated test suite**:
   ```bash
   .\.venv\Scripts\pytest.exe tests/ -v
   ```
2. **Run Stage 4 manual validation demo**:
   ```bash
   .\.venv\Scripts\python.exe -m replay demo stage-4 --video data/test/sample_match.mp4
   ```

#### Validation Artifacts to Inspect
Inspect the generated artifacts in `outputs/validation/stage_04/`:
- `outputs/validation/stage_04/tracking_overlay.mp4`: Continuous 30-second video (750 frames @ 25 FPS) showing dynamic bounding boxes, Track IDs (`player T017`, `BALL T001`), motion trails, and prediction flags (`[PRED]`).
- `outputs/validation/stage_04/tracking_backend_comparison.mp4`: Synchronized split-screen video comparing Baseline A (ByteTrack pure motion) on the left with Baseline B (StrongSORT + ReID) on the right.
- [outputs/validation/stage_04/tracking_contact_sheet.jpg](outputs/validation/stage_04/tracking_contact_sheet.jpg): Sequential mini-sequences (5s, 10s, 15s, 20s, 25s) displaying $t, t+5, t+10, t+15$ to verify ID consistency over time.
- [outputs/validation/stage_04/track_lifespan_montage.jpg](outputs/validation/stage_04/track_lifespan_montage.jpg): Early, middle, and late crops of long player trajectories verifying that appearance remains consistent.
- [outputs/validation/stage_04/suspected_id_switches.jpg](outputs/validation/stage_04/suspected_id_switches.jpg): Debug montage showing candidate frames where spatial jumps or appearance shifts occurred.
- [outputs/validation/stage_04/occlusion_recovery_montage.jpg](outputs/validation/stage_04/occlusion_recovery_montage.jpg): Panels showing tracks before, during occlusion gaps, and after recovery.
- [outputs/validation/stage_04/crowded_tracking_montage.jpg](outputs/validation/stage_04/crowded_tracking_montage.jpg): High-density player cluster montage verifying that crossing players maintain separate IDs.
- [outputs/validation/stage_04/ball_tracking_montage.jpg](outputs/validation/stage_04/ball_tracking_montage.jpg): Trajectory montage showing raw ball detections vs tracked ball position.
- [outputs/validation/stage_04/tracking_metrics.json](outputs/validation/stage_04/tracking_metrics.json): Descriptive tracking metrics for both baselines.
- [outputs/validation/stage_04/manual_tracking_gold_template.json](outputs/validation/stage_04/manual_tracking_gold_template.json): Template for manual spot-check ID verification.
- [outputs/validation/stage_04/validation.json](outputs/validation/stage_04/validation.json): Stage 4 validation manifest (`status: USER_VALIDATION_PENDING`).

#### What a GOOD Tracking Looks Like
- **ID Stability**: The same visible player maintains their Track ID across smooth movement and running.
- **Occlusion Survival**: A player who briefly disappears behind a teammate recovers their Track ID upon reappearance.
- **Few ID Swaps**: Two players crossing each other during a tackle or pass do not swap Track IDs.
- **No ID Recycling**: Terminated tracks are never reused for unrelated incoming players.
- **Ball Trajectory Continuity**: The football track reliably follows the true ball trajectory, rejects boot-tip false alarms, and bridges short motion-blur gaps.
- **Predicted Observation Clarity**: Extrapolated frames are explicitly labeled `[PRED]` with distinct styling.

#### BAD Signs (Rejection Criteria)
- **ID Flickering**: Player IDs change every few seconds without occlusion.
- **Crossing ID Swaps**: Crossing players swap Track IDs after passing each other.
- **Track Teleportation**: A track jumps across the pitch to an unrelated player.
- **Recycled Dead IDs**: An ID belonging to an off-screen player suddenly appears on a new substitute.
- **Ball Track Instability**: Ball track jumps to sideline billboards, white boots, or turf markings.
- **Runaway Predictions**: Ghost bounding boxes persist indefinitely long after an entity exited the frame.

> [!IMPORTANT]
> **Stage 4 Status: PASS (USER APPROVED)**
>
> Stage 4 multi-object tracking and ReID using Baseline C (`IdentityAwareTracker` with OSNet x0.25 MSMT17 person ReID, torso kit appearance consistency, and pitch-aware motion gating) is approved. Its canonical tracking outputs (`tracks.jsonl`, `tracklets.json`) serve as immutable input for Stage 5.

---

### Validate Stage 5 (Team Affiliation & Jersey Number Recognition)

Stage 5 enriches canonical Stage 4 tracking outputs with anonymous team affiliation (`TEAM_A`, `TEAM_B`, `REFEREE`, `UNKNOWN`) and tracklet-level recognized jersey numbers (`#8`, `#10`, `#?`), consuming frozen immutable Stage 4 tracking artifacts.

#### Semantic Rules
1. **No Real Player Names**: Stage 5 outputs anonymous identifiers (`Track T034 | TEAM_A | #8`), NOT real player names. Real roster identity belongs to subsequent stages.
2. **Strict Referee Isolation**: Referees are strictly isolated (`REFEREE`) and NEVER forced into `TEAM_A` or `TEAM_B`.
3. **Goalkeeper Affiliation**: Goalkeepers are never clustered directly by kit color with outfield players (due to unique keeper kits); their affiliation is inferred from pitch side and defending outfield proximity.
4. **Honest UNKNOWN Jersey Numbers**: When jersey digits are unreadable, blurred, distant, or facing away, `#?` (`jersey_number = null`) is the honest expected output.

#### Commands
1. **Run full automated test suite**:
   ```bash
   .\.venv\Scripts\pytest.exe tests/ -v
   ```
2. **Run Stage 5 manual validation demo**:
   ```bash
   .\.venv\Scripts\python.exe -m replay demo stage-5 --video data/test/sample_match.mp4
   ```

#### Validation Artifacts to Inspect
Inspect the generated artifacts in `outputs/validation/stage_05/`:
- `outputs/validation/stage_05/team_overlay.mp4`: Full 30-second video (750 frames @ 25 FPS) showing track-level team affiliations (`T034 | TEAM_A`, `T090 | TEAM_B`, `T102 | REF`, `T024 | GK`).
- `outputs/validation/stage_05/identity_overlay.mp4`: Full 30-second video showing combined team and jersey numbers (`T034 | TEAM_A | #8`, `T090 | TEAM_B | #?`).
- [team_contact_sheet.jpg](outputs/validation/stage_05/team_contact_sheet.jpg): 5-frame contact sheet at 0%, 25%, 50%, 75%, 95% demonstrating team stability across broadcast camera pan.
- [team_track_montage.jpg](outputs/validation/stage_05/team_track_montage.jpg): Early, middle, and late observation crops of 5 TEAM_A and 5 TEAM_B player tracks verifying kit consistency.
- [team_cluster_audit.jpg](outputs/validation/stage_05/team_cluster_audit.jpg): 12 representative player crops nearest each team centroid to audit cluster separation.
- [team_low_confidence_montage.jpg](outputs/validation/stage_05/team_low_confidence_montage.jpg): Tracks with lowest team confidence for transparent edge-case review.
- [jersey_evidence_montage.jpg](outputs/validation/stage_05/jersey_evidence_montage.jpg): Evidence crops showing detected OCR digits and consensus voting leading to final numbers.
- [jersey_unknown_montage.jpg](outputs/validation/stage_05/jersey_unknown_montage.jpg): Tracks where no number was found, verifying they are genuinely unreadable or front-facing.
- [jersey_conflicting_montage.jpg](outputs/validation/stage_05/jersey_conflicting_montage.jpg): Audit of ambiguous or competing jersey number votes.
- [manual_stage5_validation_template.json](outputs/validation/stage_05/manual_stage5_validation_template.json): Template for manual verification spot checks (unfilled ground truth).
- [validation.json](outputs/validation/stage_05/validation.json): Validation manifest (`status: USER_VALIDATION_PENDING`).

#### What a GOOD Team & Jersey Recognition Looks Like
- **Kit Consistency**: Same kit consistently receives the same anonymous team (`TEAM_A` white, `TEAM_B` green).
- **Referee Isolation**: No referee is assigned to either football team (`REF` only).
- **Goalkeeper Handling**: Conservative goalkeeper affiliation based on pitch side and defending third.
- **Cross-Pan Stability**: Team labels remain stable across camera pan without frame-by-frame swapping.
- **Multi-Frame Jersey Consensus**: Confident jersey numbers are supported by multiple high-quality frames.
- **Honest Fallback**: Unreadable, distant, or front-facing players remain `#?` without hallucination.

#### BAD Signs (Rejection Criteria)
- **Mid-Video Swapping**: Green and white outfield players swap team labels mid-video.
- **Referee Clustered**: Referees forced into `TEAM_A` or `TEAM_B`.
- **Forced Numbers**: Every player receives a jersey number regardless of visibility.
- **Single-Frame Overconfidence**: One blurry frame determines a permanent incorrect jersey number.
- **Hallucinated Ad Text**: Background advertising or sponsor text is captured as player numbers.
- **Hidden Conflicts**: Conflicting OCR votes are silently hidden instead of flagged.> [!IMPORTANT]
> **Stage 5 Status: PASS (USER APPROVED)**
>
> Stage 5 team affiliation (`TorsoKit_KMeans_Deterministic`) and jersey number recognition (`Precision_BackTorso_ROI_Enhanced_Consensus`) are approved. Its canonical identity outputs (`track_attributes.json`, `jersey_evidence.jsonl`) serve as immutable input for Stage 6.

---

### Validate Stage 6 (Game State Reconstruction)

Stage 6 fuses all approved upstream spatial, temporal, kit appearance, and camera calibration information into one canonical per-frame `GameStateFrame` representation on a standard metric pitch.

#### Semantic Rules
1. **Spatial & Identity Reconstruction ONLY**: Tracks, pitch coordinates, team affiliations, and confident jersey numbers. Action spotting, possession, passes, shots, and tactical features belong strictly to Stage 7+.
2. **Canonical Pitch Coordinates**: Center origin $(0, 0)$, $X \in [-52.5, +52.5]\text{m}$ (length along touchlines), $Y \in [-34.0, +34.0]\text{m}$ (width along goal lines), in meters.
3. **Player Ground-Contact Anchor**: Bounding-box bottom-center $(u, v) = ((x_1+x_2)/2, y_2)$ approximates feet on turf. Bounding box center is NEVER used.
4. **Ball Ground-Plane Approximation**: Planar pitch homography assumes ground turf contact ($Z = 0$). An airborne ball is an approximate planar projection, NOT true 3D position (`ground_plane_assumption = true`).
5. **No Silent Pitch-Boundary Clamping**: Projected positions outside regulation pitch markings remain raw and are classified as `VALID_OFF_PITCH` (e.g. assistant referees, technical areas) or `OUTLIER`.
6. **Raw vs. Filtered Pitch Positions**: Both `pitch_position_raw` and conservative track-aware `pitch_position_filtered` are stored separately.
7. **Anonymous Identities Only**: Tracks remain anonymous temporal identities (e.g. `T034`, `T192 #1`). No fabricated player names.

#### Commands
1. **Run full automated test suite**:
   ```bash
   pytest tests/test_gamestate.py -v
   ```
2. **Run Stage 6 validation demo**:
   ```bash
   python -m replay demo stage-6 --video data/test/sample_match.mp4
   ```

#### Validation Artifacts to Inspect
Inspect the generated artifacts in `outputs/validation/stage_06/`:
- `outputs/validation/stage_06/topdown_gamestate.mp4`: Full 30-second video (750 frames @ 25 FPS) of the reconstructed 2D tactical pitch view.
- `outputs/validation/stage_06/broadcast_topdown_comparison.mp4`: Synchronized side-by-side video (LEFT: broadcast source, RIGHT: reconstructed top-down GameState) with single-source frame identity.
- [gamestate_contact_sheet.jpg](outputs/validation/stage_06/gamestate_contact_sheet.jpg): 5-sample contact sheet at 0%, 25%, 50%, 75%, 95% comparing broadcast and top-down reconstruction.
- [entity_trajectory_montage.jpg](outputs/validation/stage_06/entity_trajectory_montage.jpg): Top-down movement trails of long player tracks verifying smooth physical motion without pitch teleportation.
- [projection_outlier_montage.jpg](outputs/validation/stage_06/projection_outlier_montage.jpg): Audit of off-pitch assistant referees and high-speed diagnostic flags.
- [calibration_transition_montage.jpg](outputs/validation/stage_06/calibration_transition_montage.jpg): Pitch reconstruction across transitions between direct, interpolated, and held calibration.
- [ball_ground_projection_montage.jpg](outputs/validation/stage_06/ball_ground_projection_montage.jpg): Ball tracking overlay highlighting ground-plane approximation warning.
- [manual_gamestate_validation_template.json](outputs/validation/stage_06/manual_gamestate_validation_template.json): Template for human validation spot-checks (unfilled ground truth).
- [validation.json](outputs/validation/stage_06/validation.json): Validation manifest (`status: USER_VALIDATION_PENDING`).

#### What a GOOD Game State Reconstruction Looks Like
- **Spatial Correspondence**: Top-down player layout corresponds to the visible spatial arrangement in the broadcast frame.
- **Pitch Orientation**: Left/right orientation is correct (center circle, penalty areas match source video geometry).
- **Smooth Trajectories**: Players move continuously and realistically in metric pitch coordinates without teleporting.
- **Track ID Consistency**: The same Track ID follows a sensible world trajectory across the pitch.
- **Team Distribution**: Team colors (`TEAM_A` white, `TEAM_B` green) reflect realistic tactical formations.
- **Predicted Observation Clarity**: Extrapolated tracking predictions are visually distinguishable (hollow markers).
- **Ball Plausibility**: Ball ground-plane projection follows the general pitch region of play.

#### BAD Signs (Rejection Criteria)
- **Field Mirrored**: Pitch axes or team positions are flipped or mirrored.
- **Spatial Teleportation**: Players abruptly teleport across distant field regions between frames.
- **Position Bunching**: Multiple players collapse into a single degenerate point.
- **Silent Clamping**: Off-pitch assistant referees are artificially forced onto the touchline.
- **Camera Pan Discontinuity**: Panning camera causes all pitch coordinates to jump violently.
- **Frame Desynchronization**: Broadcast panel and top-down panel show different timestamps.
- **Airborne Ball Claim**: Planar ball projection presented as true 3D position without turf approximation disclaimers.

---

### Validate Stage 7 (Team Ball Action Spotting)

Stage 7 performs **dense temporal ball action spotting and event-local team attribution** across the untrimmed broadcast using the official SoccerNet T-DEED (*Temporal-Discriminability Enhancer Encoder-Decoder*) baseline architecture.

#### Semantic Rules & Contracts
1. **Temporal Spotting & Team Attribution ONLY**: Detects WHAT ball action occurred, WHEN it occurred, and WHICH TEAM performed it.
2. **Strict Scope Boundaries**: Possession sequences, pass receiver identity, individual player attribution, pressure, passing lanes, and mistake detection belong strictly to Stage 8+ and are NOT implemented.
3. **12-Class Ball Action Taxonomy**: Strictly operates on the official SoccerNet Team Ball Action Spotting classes: `PASS`, `DRIVE`, `HEADER`, `HIGH_PASS`, `OUT`, `CROSS`, `THROW_IN`, `SHOT`, `BALL_PLAYER_BLOCK`, `PLAYER_SUCCESSFUL_TACKLE`, `FREE_KICK`, `GOAL`. The legacy 17-class taxonomy is explicitly rejected.
4. **Dual Baseline Architecture**:
   - **Baseline A — Official T-DEED + Official SNMS (Primary Reference Backend)**: Pinned official SoccerNet `sn-teamspotting` (commit `091fed2fc35c33f7489f3596958a2fe385e37d65`) inference and evaluation post-processing (`process_frame_predictions(threshold=0.01)` + `soft_non_maximum_supression(window=12, threshold=0.01)`).
   - **Baseline B — RE:PLAY Conservative Hard-NMS (Comparison / Provisional)**: `candidate_export_threshold=0.02`, `confidence_threshold=0.25`, hard class-aware NMS $\pm 1.0\text{s}$. Status: `EXPERIMENTAL / NOT USER APPROVED`. Provenance: Provisional threshold introduced from candidate inspection; not claimed as official.
5. **True Raw Model Output Preservation**: Temporally aggregated unthresholded model score matrix is preserved in `outputs/sample_match/actions/raw_model_scores.npz` (contains full action-class scores, support counts, raw displacement and team features before any thresholding).
6. **Isolated Environment Provenance**: Third-party PyTorch and CUDA runtime reside in `external/replay-teamspotting`, which is an NTFS junction to `external/replay-det` (shared isolated CUDA environment, Python 3.11, PyTorch 2.5.1+cu121). The clean main `.venv` remains untouched.
7. **Conservative Team Reconciliation**: Raw model team side (`LEFT` / `RIGHT`) is preserved and reconciled with persistent RE:PLAY `TEAM_A` / `TEAM_B` via broadcast screen arrangement and local ball proximity. Ambiguous or conflicting cases remain `team_label = null` (`CONFLICTING_EVIDENCE` or `AMBIGUOUS`). All team mappings remain `USER_VALIDATION_PENDING`.
8. **Downstream Stage 6 Contract**: Human tactical consumers must use ONLY `tactical_analysis_eligible == True`. Extrapolated ghost tracker states are strictly excluded.
9. **No Fabricated Player Identifiers**: Outputs team-level attribution only. Player IDs and jersey numbers are never invented.

#### Commands
1. **Run full automated test suite**:
   ```bash
   pytest tests/test_action_spotting.py -v
   ```
2. **Run Stage 7 validation demo**:
   ```bash
   python -m replay demo stage-7 --video data/test/sample_match.mp4
   ```

#### Validation Artifacts to Inspect
Inspect the generated artifacts in `outputs/sample_match/actions/` and `outputs/validation/stage_07/`:
- **Model Output Artifacts**:
  - [raw_model_scores.npz](outputs/sample_match/actions/raw_model_scores.npz): True raw model scores (375 steps × 25 action classes, unthresholded, with frame mapping, support count, and features).
  - [candidate_predictions_ge_0p02.jsonl](outputs/sample_match/actions/candidate_predictions_ge_0p02.jsonl): Extracted raw candidate detections $\ge 0.02$ (1,138 candidates).
  - [action_spots_baseline_a.jsonl](outputs/sample_match/actions/action_spots_baseline_a.jsonl): Baseline A (Official T-DEED + Official SNMS) selected events (88 events).
  - [action_spots_baseline_b.jsonl](outputs/sample_match/actions/action_spots_baseline_b.jsonl): Baseline B (RE:PLAY Conservative Hard-NMS) selected events (9 events).
  - [action_baseline_comparison.json](outputs/sample_match/actions/action_baseline_comparison.json): Systematic comparison and event matching between Baselines A and B.
- **Visual Audit Artifacts**:
  - [action_official_snms_audit.jpg](outputs/validation/stage_07/action_official_snms_audit.jpg): Official Soft-NMS score decay curves before and after quadratic suppression around top peaks.
  - [action_baseline_comparison.jpg](outputs/validation/stage_07/action_baseline_comparison.jpg): Multi-panel visual comparison of broadcast frames where Baselines A and B disagree.
  - [action_timeline.jpg](outputs/validation/stage_07/action_timeline.jpg): 0–30s horizontal event timeline displaying canonical Baseline A action classes, confidence scores, and mapped team badges.
  - [action_event_contact_sheet.jpg](outputs/validation/stage_07/action_event_contact_sheet.jpg): 3-panel contact sheet ($-0.5\text{s}$, event frame, $+0.5\text{s}$) for detected actions.
  - `outputs/validation/stage_07/action_spotting_overlay.mp4`: Full 30s broadcast video (750 frames @ 25 FPS) with animated event banners.
  - [team_action_mapping_audit.jpg](outputs/validation/stage_07/team_action_mapping_audit.jpg): Broadcast frame alongside 2D top-down pitch view auditing team attribution and ball proximity.
  - [action_low_confidence_montage.jpg](outputs/validation/stage_07/action_low_confidence_montage.jpg): Montage of near-threshold candidates.
  - [action_temporal_nms_audit.jpg](outputs/validation/stage_07/action_temporal_nms_audit.jpg): Temporal duplicate suppression audit curves.
  - `outputs/validation/stage_07/event_clips/`: Centered 4.0s validation clips ($-2.0\text{s}$ to $+2.0\text{s}$) for detected action spots.
  - [manual_action_validation_template.json](outputs/validation/stage_07/manual_action_validation_template.json): Template for human validation spot-checks (unfilled ground truth).
  - [validation.json](outputs/validation/stage_07/validation.json): Stage 7 validation manifest (`status: USER_VALIDATION_PENDING`, `user_approved: false`).

#### What a GOOD Stage 7 Action Spotting Looks Like
- **Temporal Alignment**: Predicted event occurs at the exact shown timestamp/frame.
- **Visual Plausibility**: Event class is visually plausible (a `PASS` is actually a pass, a `DRIVE` is actually a player carrying the ball).
- **Correct Team Mapping**: Reconciled team label visually matches the acting team in the broadcast.
- **Duplicate Suppression**: Dense model probability peaks around an action are collapsed to a single winner.
- **Semantic Diversity**: Distinct consecutive actions (e.g. `HIGH_PASS` followed by `HEADER`) remain distinct and are not merged.
- **Honest Uncertainty**: Ambiguous or conflicting team situations remain unmapped (`team_label = null`, `CONFLICTING_EVIDENCE`).

#### BAD Signs (Rejection Criteria)
- **Timestamp Shift**: Event timestamp is visibly shifted from the physical ball action.
- **Phantom Actions**: Model predicts `PASS` or `SHOT` during periods of no ball interaction.
- **Unsuppressed Duplicates**: Multiple duplicated event predictions for a single pass or drive.
- **Blind Side Mapping**: Camera `LEFT` / `RIGHT` is blindly mapped to `TEAM_A` / `TEAM_B` without GameState spatial verification.
- **Taxonomy Pollution**: Legacy 17-class labels (e.g. `Foul`, `Corner`, `Offside`) appear unexpectedly.
- **Possession Leaks**: Possession sequences or durations are inferred despite Stage 8 not existing.
- **Fabricated Player Identities**: Individual player actors are guessed or forced using jersey OCR.
- **Overconfident Display**: Low-confidence or near-threshold predictions presented as certain.

</details>
