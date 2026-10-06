# Team Affiliation & Jersey Number Recognition Backends in RE:PLAY

## 1. Approved Pipeline State & Substage Decision

Following user manual review of Stage 5:
- **Team Affiliation Substage**: **PASS (USER APPROVED)**.
  - The team clustering (Torso Kit HSV histogram with turf filtering + deterministic KMeans $k=2$, canonical centroid sorting, referee isolation, and goalkeeper goal-line spatial proximity) is frozen as the approved Stage 5 team backend.
- **Jersey Recognition Baseline A**: **FAILED MANUAL VALIDATION**.
  - Generic scene-text EasyOCR on raw full-body crops accepted weak visual evidence, produced single-frame fabric fold hallucinations (T110 $\rightarrow$ #1, T121 $\rightarrow$ #5, T160 $\rightarrow$ #9, T184 $\rightarrow$ #1), and improperly picked a winner on conflicting temporal evidence (T149: #1 vs #4, #4).
- **Jersey Recognition Baseline B**: **SELECTED / USER APPROVED**.
  - Implements precision back-torso ROI localization, contrast enhancement (bilateral + CLAHE + unsharp masking), back-side orientation prioritization, audited conflict resolution to `null`, single-frame noise rejection, temporal independence verification ($\ge 3\text{f}$ spacing), partial-digit safeguards, and strict display status policy (only `CONFIDENT` displays `#<num>`, all others display `#?`).

---

## 2. Reference Architecture: SoccerNet Game State & Jersey Pipeline

The official [SoccerNet Game State Reconstruction (GSR)](https://github.com/SoccerNet/sn-gamestate) and [SoccerNet Jersey Recognition](https://github.com/SoccerNet/sn-jersey) benchmarks establish modern standard practices for player attribute extraction:

In the reference TrackLab / SoccerNet Game State baseline, identity attribute estimation consists of:
1. **Team Affiliation (`kmeans_embeddings`)**:
   - ReID appearance vectors extracted from player tracklets are clustered into 2 groups using $K$-Means clustering ($k=2$).
   - Team side determination (`mean_position`): Computes mean horizontal coordinates $(X)$ on the pitch to establish attacking direction / side of the pitch.
2. **Jersey Number Detection (`jersey_number_detect` / MMOCR / EasyOCR)**:
   - Text detection (DBNet) and text recognition (SAR / CRNN / ABINet) from MMOCR or EasyOCR applied to player bounding box crops.
3. **Tracklet Aggregation (`voting_tracklet_jn_api` / `voting_role_jn`)**:
   - Temporal voting across detections within a tracklet using `select_highest_voted_att` to produce tracklet-level consensus.

---

## 3. Technical Audit: Why Baseline A Failed & How Baseline B Resolves It

### A. The T149 Conflict Audit
In Baseline A, Track T149 had:
- Frame 742: detected `1` (conf: 0.667, weight: 0.603)
- Frame 743: detected `4` (conf: 0.494, weight: 0.438)
- Frame 744: detected `4` (conf: 0.069, weight: 0.059)
- Total candidate weights: `#1` $\rightarrow$ 0.603 (1 obs), `#4` $\rightarrow$ 0.497 (2 obs).
- **Flaw in Baseline A**: An arbitrary threshold (`runner_up_votes >= 0.8`) prevented this close contest from triggering `CONFLICTING`. Since 0.603 > 0.497, `#1` was erroneously picked as the leader!
- **Baseline B Resolution**: When two competing numbers exist with relative margin $< 0.40$ or when the runner-up has more observations than the leader, Baseline B strictly flags `status: CONFLICTING` and sets `number: null`! Ambiguity is never forced into a false winner.

### B. Single-Frame Fabric Fold Hallucinations (T110, T121, T160, T184)
- **Flaw in Baseline A**: In broadcast footage (~60–100px player height), full-body crops include shorts, boots, numbers on shorts, and fabric folds. When CRAFT detector ran with low text thresholds, vertical folds or sponsor borders produced isolated single-frame detections (e.g. `1`, `5`, `9`).
- **Baseline B Resolution**:
  1. Precision Back-Torso ROI ($Y \in [0.14, 0.65]$, $X \in [0.16, 0.84]$) isolates the back where digits actually reside.
  2. Single-frame detections with OCR confidence $< 0.85$ or weighted vote $< 1.0$ are honestly rejected as `status: UNKNOWN` and `number: null`.

### C. Strict Display Policy in Overlays
- **Flaw in Baseline A**: The overlay displayed `#<num>` whenever `number` was not null, so players with `LOW_CONFIDENCE` were visually shown as `#1`, `#5`, etc., creating false certainty.
- **Baseline B Resolution**: Only `CONFIDENT` is displayed as `#<num>`. `LOW_CONFIDENCE`, `CONFLICTING`, and `UNKNOWN` are all displayed as `#?`.

---

## 4. Evaluated Backends & Model Details

| Component | Backend / Model | Training Domain | License | Environment | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Team Affiliation** | Torso HSV Histogram + Deterministic KMeans ($k=2$) | Turf-masked kit color representation | Apache 2.0 | `replay-main` (.venv) | **PASS (USER APPROVED)** |
| **Jersey Baseline A** | EasyOCR Generic Scene-Text on Full-Body BBoxes | General English scene text | Apache 2.0 | `external/replay-track` | **FAILED MANUAL VALIDATION** |
| **Jersey Baseline B** | Back-Torso Precision ROI + Bilateral/CLAHE/Unsharp + Audited Consensus | Precision football back ROI + EasyOCR | Apache 2.0 | `external/replay-track` (CUDA) | **SELECTED / USER APPROVED** |
| **Goal/GK Geometry** | Stage 2 Calibrated Metric Homography Coordinates | Pitch line calibration | AGPL-3.0 | `external/replay-calib` | **PASS (APPROVED IN STAGE 2)** |

---

## 5. Performance & Resource Profiles

- **Team Feature Extraction**: ~0.05s (from frozen cache)
- **Jersey ROI Extraction & Preprocessing**: 87.04s (420 frames, precision back-torso crops)
- **Subprocess GPU OCR Inference**: 22.99s (~35.5 crops/second on NVIDIA RTX GPU)
- **Consensus & Conflict Aggregation**: 0.06s (instantaneous)
- **Total Stage 5 Baseline B Runtime**: **110.37s** (~1.8 minutes)
- **GPU VRAM**: Isolated subprocess guarantees 100% VRAM reclamation upon completion.
