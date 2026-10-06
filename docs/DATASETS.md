# RE:PLAY v2 — Dataset Strategy & Data Catalog

## 1. Overview & Operational Principles

RE:PLAY adopts an **On-Demand & Sample-First** data strategy. Full football broadcast datasets (such as the entire SoccerNet archive) measure multiple terabytes and require substantial download time and storage capacity.

### Strict Data Rules:
1. **NO DOWNLOADS DURING INITIAL SETUP**: No dataset or video archive shall be downloaded during architecture, schema creation, or baseline framework setup.
2. **Clear Classification**: Every data dependency is explicitly categorized as either:
   - **Runtime Dependency**: Essential weights/models required to process a user video.
   - **Training / Evaluation Dataset**: Datasets used to benchmark, fine-tune, or validate models against published ground truth.
   - **Reference Implementation**: Code / annotation examples used to verify schema alignment and format conversions.
3. **Storage Awareness**: The local development machine (Windows, 32GB RAM, local SSD) must maintain strict disk quotas. Raw videos must be pre-trimmed or sampled in minimal development clips (5–15 seconds) before processing.

---

## 2. Dataset Catalog

### 2.1 SoccerNet-Game-State (SN-GS)
- **Source**: `SoccerNet/sn-gamestate` / SoccerNet pip package
- **Purpose**: Ground truth annotations for player detection, tracking, camera homography, jersey numbers, and team assignments on broadcast clips.
- **Role**: **Evaluation & Benchmarking Dataset** (for Stage 2–6 validation).
- **Expected Storage**:
  - Sample split (few clips): ~500 MB – 2 GB.
  - Full Challenge Split: ~40 GB – 100 GB.
- **Download Required Now?**: **NO**.
- **Licensing / Access**: Research use; free registration via SoccerNet terms.
- **Relevant RE:PLAY Stages**: Stage 2 (Calibration), Stage 3 (Detection), Stage 4 (Tracking), Stage 5 (Identity), Stage 6 (Game State Reconstruction).

---

### 2.2 SoccerNet-Team-Spotting
- **Source**: `SoccerNet/sn-teamspotting`
- **Purpose**: Annotations for temporal action localization, action classification (passes, shots, drives), and team affiliation of the action.
- **Role**: **Evaluation & Model Reference Dataset** (for Stage 7 action spotting).
- **Expected Storage**:
  - Pre-extracted features / sample clips: ~1 GB – 5 GB.
  - Full untrimmed matches: > 200 GB.
- **Download Required Now?**: **NO**.
- **Licensing / Access**: Research use under SoccerNet agreement.
- **Relevant RE:PLAY Stages**: Stage 7 (Team Action Spotting).

---

### 2.3 SoccerNet-v3
- **Source**: `SoccerNet/SoccerNet-v3`
- **Purpose**: Multi-view synchronization, live-to-replay broadcast correspondences, player bounding boxes, and pitch line annotations.
- **Role**: **Reference Implementation & Future Multi-View Evaluation Dataset**.
- **Expected Storage**:
  - Annotations only: ~200 MB.
  - Associated multi-angle video archive: > 500 GB.
- **Download Required Now?**: **NO**.
- **Licensing / Access**: Academic / Research use.
- **Relevant RE:PLAY Stages**: Future Research (Live-Replay Correspondence, Replay Grounding).

---

### 2.4 SoccerNet-Jersey
- **Source**: `SoccerNet/sn-jersey`
- **Purpose**: Cropped player jersey images with labeled jersey digits for training and evaluating jersey OCR models under broadcast blur and occlusions.
- **Role**: **Evaluation / Fine-tuning Dataset**.
- **Expected Storage**: ~1.5 GB (image crops + metadata).
- **Download Required Now?**: **NO**.
- **Licensing / Access**: Permissive research license.
- **Relevant RE:PLAY Stages**: Stage 5 (Jersey Recognition evaluation).

---

### 2.5 SoccerNet-Calibration Benchmark (WorldCup / Euro Clips)
- **Source**: `SoccerNet/sn-calibration` / TVCalib / TS-WorldCup
- **Purpose**: Calibrated broadcast frames with ground truth pitch line markings and 3×3 projective homography matrices.
- **Role**: **Evaluation Dataset** (for benchmarking TVCalib vs PnLCalib vs RE:PLAY baseline).
- **Expected Storage**: ~2 GB – 8 GB.
- **Download Required Now?**: **NO**.
- **Licensing / Access**: Open research benchmark.
- **Relevant RE:PLAY Stages**: Stage 2 (Camera Calibration Baselines).

---

### 2.6 Local Sample Clip (Developer Sandbox Clip)
- **Source**: User-provided single match clip or open-access short football video (10–30 seconds, 1080p, 25/30 fps).
- **Purpose**: Smoke-testing the video reader, frame-to-timestamp mapping, and pipeline orchestration.
- **Role**: **Runtime Smoke-Test Data**.
- **Expected Storage**: < 100 MB.
- **Download Required Now?**: **NO** (to be supplied by developer/user during Stage 1 verification).
- **Licensing / Access**: Local test asset.
- **Relevant RE:PLAY Stages**: Stage 1 (Video Ingestion).

---

## 3. Dataset Summary Matrix

| Dataset | Primary Source | Use Type | Expected Disk Size | Required Now? | Targeted Stages |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SoccerNet-Game-State** | `SoccerNet/sn-gamestate` | Evaluation / Benchmark | 2 GB (Sample) / 50 GB (Full) | **NO** | Stage 2, 3, 4, 5, 6 |
| **SoccerNet-Team-Spotting**| `SoccerNet/sn-teamspotting` | Evaluation / Reference | 1 GB (Sample) / 200 GB (Full) | **NO** | Stage 7 |
| **SoccerNet-v3** | `SoccerNet/SoccerNet-v3` | Reference / Annotations | 200 MB (Labels) / 500 GB (Video)| **NO** | Future (Multi-View) |
| **SoccerNet-Jersey** | `SoccerNet/sn-jersey` | Evaluation / Benchmark | 1.5 GB | **NO** | Stage 5 |
| **SoccerNet-Calibration** | `SoccerNet/sn-calibration` | Evaluation / Benchmark | 2 GB – 8 GB | **NO** | Stage 2 |
| **Developer Sample Clip** | Local asset | Runtime Smoke-Test | < 100 MB | **NO** (Stage 1) | Stage 1 |
