# RE:PLAY Stage 4 — Multi-Object Tracking & ReID Architecture

## 1. Executive Summary

Stage 4 establishes **Multi-Object Tracking (MOT) and Re-Identification (ReID)** for RE:PLAY, consuming the frozen, approved Stage 3 raw detections (`outputs/sample_match/detections/detections.jsonl`) as immutable input.

### Critical Semantic Boundary:
- **Track ID $\neq$ Player Identity:** A Stage 4 `track_id` (e.g. `T017`) represents visual temporal continuity across frames ("the same physical entity over time"). It does **not** signify jersey #17, a team roster name, or a database ID.
- **Stage 5 Separation:** Team affiliation, kit-color clustering, and jersey number OCR are strictly deferred to Stage 5.
- **Stage 3 Immutability:** Stage 4 consumes raw detection coordinates without altering Stage 3 canonical files.

---

## 2. SoccerNet Reference Architecture Audit

We conducted an architectural investigation of the current official SoccerNet repositories:
- [SoccerNet/sn-gamestate](https://github.com/SoccerNet/sn-gamestate)
- [SoccerNet/sn-tracking](https://github.com/SoccerNet/sn-tracking)
- [SoccerNet/sn-trackeval](https://github.com/SoccerNet/sn-trackeval)

### Key Architectural Findings:
1. **Multi-Stage Decoupling:**
   In modern SoccerNet Game State Reconstruction (GSR), tracking is fundamentally separated into three steps:
   $$\text{Bbox Proposals (YOLO)} \longrightarrow \text{Appearance Feature Extraction (PR-TReID / BPBReID)} \longrightarrow \text{Spatio-Temporal Association (StrongSORT / ByteTrack)}$$
2. **Current Baseline Implementations:**
   - **TrackLab Orchestrator:** SoccerNet's end-to-end framework uses Hydra configurations to chain modules.
   - **BPBReID / PR-TReID:** Body Part-Based ReID divides player crops into horizontal stripes/parts to separate torso, shorts, and socks, generating high-dimensional identity embeddings.
   - **StrongSORT:** Enhances classic DeepSORT with camera motion compensation (GMC), exponential moving average (EMA) appearance bank updates, and spatial-appearance gating.
3. **Environment and Licensing Constraints:**
   - `sn-gamestate` is licensed under **GPL-3.0**.
   - Full TrackLab setups require legacy dependencies (specific PyTorch 1.x / 2.0 builds, MMCV, older Torchvision).
   - RE:PLAY adopts SoccerNet's modular pipeline concepts (separating raw detections, appearance embeddings, and spatial gating).
   - **Environment Disclosure:** The CUDA worker environment at `external/replay-track` is configured as a shared inference environment with `external/replay-det` via an NTFS directory junction (`mklink /J external\replay-track external\replay-det`). It is not physically isolated, sharing Python 3.11 and PyTorch 2.6.0+cu124 with CUDA acceleration on the host NVIDIA RTX 3050 Laptop GPU.

---

## 3. Evaluated Tracking Baselines

RE:PLAY implements and compares two distinct tracking baselines:

| Attribute | Baseline A: ByteTrackBaseline | Baseline B: StrongSORTReIDBaseline |
| :--- | :--- | :--- |
| **Label** | Pure Motion / Spatial IoU Baseline | Appearance-Enhanced StrongSORT Baseline |
| **Association Type** | 2-Stage Pure Motion / Spatial IoU | Spatial Kalman Gating + Cosine Appearance Distance |
| **Appearance Model** | None (Zero visual features) | MobileNet-V3 Small (576-dim L2-normalized) |
| **Model Domain** | N/A | ImageNet-1K pretrained (general visual semantics; **not** specialized football ReID) |
| **Appearance Gating** | None | Yes ($D_{\text{appearance}} \le 0.40$ max cosine distance) |
| **Model Checkpoint** | None | `models/tracking/reid_mobilenet_v3_small.pth` (9.83 MB) |
| **Model License** | N/A (Algorithmic) | BSD 3-Clause |
| **Weights SHA-256** | N/A | `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f` |
| **Occlusion Handling** | Short Kalman extrapolation ($\le 30$ frames) | Appearance recovery across player crossings |
| **Hardware** | Pure CPU-safe | GPU CUDA accelerated crop embedding |
| **Track ID Policy** | Monotonically increasing, non-recycled | Monotonically increasing, non-recycled |
| **Primary Advantage** | Extremely fast, zero GPU overhead | Substantially suppresses track fragmentation |

> [!IMPORTANT]
> **Appearance Model Semantics & Limitations:**
> Baseline B currently uses an ImageNet-pretrained MobileNet-V3 Small feature extractor. While this general visual embedding provides sufficient color/texture contrast to disambiguate crossing players and prevent catastrophic track fragmentation, it is **not** a specialized person or football ReID network (such as SoccerNet Body Part-Based ReID `BPBReID` or Part-based Relational `PR-TReID`). Integrating true football-specific ReID remains a future upgrade path.

---

## 4. Dedicated Football (Ball) Tracking Logic

The football exhibits motion dynamics distinct from human bodies:
1. **High velocity & sudden acceleration:** Kicks produce speeds up to 35 m/s (~150-200 px/frame at 25 FPS).
2. **Motion blur misses:** High-speed balls frequently drop below detection thresholds.
3. **Sporadic false positives:** White boots and touchline intersections occasionally generate false candidates.

### `BallTracker` Implementation:
- **Velocity Gating:** Maximum displacement filter ($200\text{ px/frame}$) rejects candidate detections that teleport across the pitch.
- **Temporal Persistence:** Single-frame isolated false candidates are penalized; only candidates consistent with previous velocity vectors are tracked.
- **Short-Gap Extrapolation:** When the detector misses the ball (under motion blur), `BallTracker` extrapolates up to 10 frames using constant-velocity motion with an aerodynamic drag decay factor ($0.95$). All such observations are explicitly tagged `is_predicted = True`.

---

## 5. Canonical Artifact Schemas

1. **`TrackObservation`** (stored in `outputs/<match_id>/tracking/tracks.jsonl`):
   - Every frame in the video is represented, even when empty.
   - Contains: `frame_id`, `timestamp_ms`, `track_id`, `detection_id` (None for predicted), `class_name`, `bbox` (in original 1920×1080 source pixels), `confidence`, `is_predicted: bool`.
2. **`Tracklet`** (stored in `outputs/<match_id>/tracking/tracklets.json`):
   - Trajectory lifecycle summary: `track_id`, `class_name`, `start_frame`, `end_frame`, `observation_count`, `detected_observation_count`, `predicted_observation_count`, `max_gap_frames`, `mean_confidence`, `status`.
3. **`tracking_run.json`**:
   - Comprehensive provenance: tracker backend, visual feature extractor architecture, weights hash, source detection hash, and descriptive sanity metrics.

---

## 6. Descriptive Sanity Metrics (Without Ground Truth)

Without manually annotated track IDs on `sample_match.mp4`, RE:PLAY explicitly does **NOT** report synthetic or fabricated mAP, HOTA, MOTA, or IDF1. Instead, it computes authoritative descriptive sanity metrics:

### Human Tracking Continuity:
- `total_tracks`, `player_tracks`, `referee_tracks`, `goalkeeper_tracks`
- `median_player_track_length_frames` (and p10/p90 percentiles)
- `track_fragmentation_proxy`
- `reappearance_recovered_count`, `average_occlusion_gap_frames`
- `suspected_id_switch_events` (with detailed Before-Event-After visual triplets)
- `average_active_human_tracks_per_frame`
- `detected_human_observations`, `predicted_human_observations`, `predicted_observation_ratio`

### Separated Ball Metrics:
- `raw_ball_observed_frames`: frames with genuine matched Stage 3 detector outputs
- `raw_ball_observation_coverage`: raw ball frames / total video frames (~83.9%)
- `tracked_ball_frames`: total frames with an active ball track state (100.0%)
- `tracked_ball_coverage`: tracked ball frames / total video frames
- `predicted_ball_frames`: frames propagated via aerodynamic Kalman extrapolation
- `predicted_ball_ratio`: predicted ball frames / total tracked ball frames
- `longest_raw_ball_detection_gap_frames`: longest streak of consecutive detector misses
- `longest_predicted_only_run_frames`: longest streak of extrapolated observations
- `ball_reacquisition_count`: number of times detector re-grounded the extrapolated track
