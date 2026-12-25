# Stage 7 — Team Ball Action Spotting Documentation

## 1. Task Definition & Objectives

Given untrimmed broadcast video (`data/test/sample_match.mp4`, 750 frames, 25.0 FPS, 30.0s), Stage 7 detects:
1. **WHAT** ball-related action occurred
2. **WHEN** it occurred (canonical timestamps aligned with the source broadcast)
3. **WHICH TEAM** performed the action

Stage 7 performs **temporal action spotting and team attribution only**.

### Strict Scope Boundaries: What Stage 7 Explicitly Does NOT Do
Stage 7 strictly does NOT implement:
- Ball possession sequences (`team_in_possession`, `possession_start`, `possession_end`)
- Pass receiver identification
- Individual player action attribution (e.g., "Player #1 made the pass")
- Jersey OCR forced attribution
- Tactical feature extraction (pressure, passing lanes, pitch control, team shape)
- Mistake detection or decision evaluation
- Counterfactual generation or replay clip ranking

Those belong strictly to **Stage 8 and later stages**, which remain **NOT STARTED**.

---

## 2. Action Taxonomy: 12-Class Ball Action Spotting vs Old 17-Class

Stage 7 strictly operates on the official **SoccerNet Team Ball Action Spotting (SN-BAS 2025)** taxonomy containing 12 dense ball-action classes:

1. `PASS`
2. `DRIVE`
3. `HEADER`
4. `HIGH_PASS` (raw: `HIGH PASS`)
5. `OUT`
6. `CROSS`
7. `THROW_IN` (raw: `THROW IN`)
8. `SHOT`
9. `BALL_PLAYER_BLOCK` (raw: `BALL PLAYER BLOCK`)
10. `PLAYER_SUCCESSFUL_TACKLE` (raw: `PLAYER SUCCESSFUL TACKLE`)
11. `FREE_KICK` (raw: `FREE KICK`)
12. `GOAL`

### Explicit Rejection of Legacy 17-Class Taxonomy
The older SoccerNet Action Spotting (SNAS) benchmark focused on 17 sparse match events:
`Penalty`, `Kick-off`, `Goal`, `Substitution`, `Offside`, `Shots on target`, `Shots off target`, `Clearance`, `Ball out of play`, `Throw-in`, `Foul`, `Indirect free-kick`, `Direct free-kick`, `Corner`, `Yellow card`, `Red card`, `Yellow->red card`.

Stage 7 records `task_family = "TEAM_BALL_ACTION_SPOTTING"` and strictly rejects any legacy class labels at schema validation time.

---

## 3. Official Pinned Provenance & Model Checkpoint

Stage 7 integrates the official **T-DEED** (*Temporal-Discriminability Enhancer Encoder-Decoder*) baseline architecture:
- **Paper**: *T-DEED: Temporal-Discriminability Enhancer Encoder-Decoder for Precise Event Spotting in Sports Videos* (CVsports CVPR 2024, winning architecture of 2024 SoccerNet Ball Action Spotting Challenge).
- **Official Repository**: [SoccerNet/sn-teamspotting](https://github.com/SoccerNet/sn-teamspotting)
- **Pinned Git Commit**: `091fed2fc35c33f7489f3596958a2fe385e37d65`
- **Repository License**: `GNU General Public License v3.0 (GPL-3.0)`
- **Checkpoint Source**: Official Google Drive (`SoccerNetTeamBall/SoccerNetBall_baseline/checkpoint_best.pt`, File ID: `1Dp2tqDIrNwLmfuUJPPhpz1db7DZjxIzd`)
- **Checkpoint Filename**: `SoccerNetTeamBall_baseline.pt`
- **Checkpoint SHA-256**: `ed7c558d575eba1918be8f67813571723962eeff807dba68a12a2d794dd1c72a`
- **Model Architecture**:
  - Backbone: `RegNetY-002` with Gate Shift Module (`GSF`)
  - Temporal Module: `ED-SGP-Mixer` (2 layers, kernel size 9, $r=4$)
  - Heads: Dual classification head (`FC2Layers([13, 18])` for ball actions + joint training), displacement regression head (`radi_displacement = 4`), and binary team prediction head (`pred_team`).

### Environment Provenance (Truthful Junction Recording)
- Isolation Directory: `external/replay-teamspotting/`
- NTFS Junction: `True` (points to `external/replay-det`)
- Description: Shared isolated CUDA environment with `replay-det` (clean main `.venv` remains untouched)
- Python Version: `3.11.0`
- PyTorch Version: `2.6.0+cu124` (CUDA 12.4)
- Device: `NVIDIA GeForce RTX 3050 Laptop GPU` (4.0 GB VRAM)
- Inference Runtime: `54.0s` for 750 frames on CUDA (13.9 FPS full video decoding + batching)

---

## 4. True Raw Model Scores Preservation & Candidate Extraction

### 1. True Raw Model Scores Artifact
Before any thresholding or filtering is applied, the pipeline preserves the complete, temporally aggregated model output:
- **Artifact**: `outputs/sample_match/actions/raw_model_scores.npz`
- **SHA-256**: `d6646c98d00ffe282481c96fe958f563ee92def0175651774a3ed0bc457785ac`
- **Shape**: `(375, 25)` unthresholded float32 score matrix
- **Sub-0.02 Preservation**: $7,864$ of $9,375$ values ($83.9\%$) are below $0.02$, confirming true unthresholded preservation.
- **Preserved Metadata Arrays**:
  - `model_time_indices`: Integer time indices `[0..374]`
  - `original_frame_ids`: Exact source frame indices `[0, 2, 4, ..., 748]`
  - `original_timestamps_ms`: Frame millisecond timestamps `[0, 80, 160, ..., 29920]`
  - `action_scores`: Full 25-channel score matrix (1 background + 12 classes $\times$ 2 team sides)
  - `support`: Overlap-support count per step from sliding-window aggregation `[0..4]`
  - `raw_displ_feat`: Continuous temporal displacement regression output
  - `raw_team_feat`: Sigmoid-normalized binary team feature vector

### 2. Candidate Extraction Layer
Candidate extraction occurs strictly AFTER raw score preservation:
- **Artifact**: `outputs/sample_match/actions/candidate_predictions_ge_0p02.jsonl`
- **Candidate Export Threshold**: $0.02$
- **Candidate Count**: $1,138$ records

---

## 5. Dual Baseline Architecture: Baseline A vs Baseline B

Both baselines consume the **exact same cached TRUE RAW model scores** from `raw_model_scores.npz`:

### Baseline A — Official T-DEED + Official SNMS (Primary Reference Backend)
- **Status**: `PRIMARY_REFERENCE_BACKEND / USER_VALIDATION_PENDING`
- **Source**: Pinned SoccerNet `sn-teamspotting` commit `091fed2fc35c33f7489f3596958a2fe385e37d65`
- **Candidate Extraction**: `process_frame_predictions(threshold=0.01)` (1,712 candidates $\ge 0.01$)
- **Post-Processing**: Official `soft_non_maximum_supression(window=12, threshold=0.01)` (`WINDOWS_SNB[1] = 12`)
- **Score Decay**: Surrounding duplicate candidates of the same class within 12 steps (24 frames $\approx 0.96\text{s}$) decay quadratically:
  $$s_{\text{decayed}} = s \times \frac{(|t - t_{\text{peak}}|)^2}{W^2}$$
- **Selected Spots**: $88$ events
- **Class Distribution**: PASS (33), DRIVE (33), HIGH_PASS (7), HEADER (6), THROW_IN (4), OUT (2), CROSS (1), BALL_PLAYER_BLOCK (1), PLAYER_SUCCESSFUL_TACKLE (1)
- **Team Sides**: LEFT (68), RIGHT (20)
- **Canonical Output**: `outputs/sample_match/actions/action_spots_baseline_a.jsonl` (and canonical `action_spots.jsonl`)

### Baseline B — REPLAY Conservative Hard-NMS (Comparison / Provisional)
- **Status**: `EXPERIMENTAL / NOT USER APPROVED`
- **Threshold Provenance**: The value $0.25$ was introduced provisionally after inspecting candidate counts on `sample_match.mp4`. It is **NOT** an official or default SoccerNet threshold.
- **Candidate Layer**: $0.02$
- **Confidence Threshold**: $0.25$
- **Post-Processing**: Hard class-aware NMS $\pm 1.0\text{s}$ ($25\text{ frames}$)
- **Selected Spots**: $9$ events
- **Class Distribution**: PASS (5), DRIVE (4)
- **Team Sides**: LEFT (6), RIGHT (3)
- **Output**: `outputs/sample_match/actions/action_spots_baseline_b.jsonl`

---

## 6. Baseline Matching & Disagreement Analysis

Comparison artifact: `outputs/sample_match/actions/action_baseline_comparison.json`.

### Matching Results:
- **Matched Events in Both**: $9$ pairs
  - Every single event of Baseline B matches a peak in Baseline A with $\Delta t = 0\text{ ms}$ and identical confidence to 6 decimal places:
    1. DRIVE @ 0.88s (F22) — Conf 0.544 (LEFT)
    2. PASS @ 2.08s (F52) — Conf 0.313 (LEFT)
    3. PASS @ 5.04s (F126) — Conf 0.275 (LEFT)
    4. DRIVE @ 6.80s (F170) — Conf 0.455 (LEFT)
    5. PASS @ 12.00s (F300) — Conf 0.833 (LEFT)
    6. DRIVE @ 17.92s (F448) — Conf 0.284 (LEFT)
    7. PASS @ 27.20s (F680) — Conf 0.666 (RIGHT)
    8. PASS @ 28.24s (F706) — Conf 0.329 (RIGHT)
    9. DRIVE @ 29.20s (F730) — Conf 0.334 (RIGHT)
- **Events Only in Baseline A**: $79$ events
  - Primarily low-to-medium confidence events ($0.01 \le \text{score} < 0.25$) that the official SoccerNet SNMS preserves, which Baseline B cuts off via the $0.25$ application threshold.
- **Events Only in Baseline B**: $0$ events
- **Neutrality Commitment**: Neither baseline is declared the "winner" or "ground truth" prior to human visual validation.

---

## 7. Team Semantics & Event-Local Reconciliation

The external model outputs a camera-relative side: `LEFT` or `RIGHT`. RE:PLAY Stage 5 provides anonymous persistent teams: `TEAM_A` and `TEAM_B`.

`LEFT` / `RIGHT` is **never blindly equated** to `TEAM_A` / `TEAM_B`.

### Reconciliation Algorithm:
1. **Downstream Stage 6 Contract**:
   Only humans with `tactical_analysis_eligible == True` are included. Predicted ghost tracker states are strictly ignored.
2. **Broadcast Spatial Layout**:
   The average screen $X$-coordinate is computed for `TEAM_A` vs `TEAM_B`. For `sample_match.mp4`, `TEAM_A` is consistently positioned on the screen left half ($X \approx 850\text{--}950\text{px}$) and `TEAM_B` on screen right ($X \approx 1100\text{--}1300\text{px}$).
3. **Ball Proximity Check**:
   The nearest `tactical_analysis_eligible` player to the ball ($Z=0$ ground-plane approximation) is identified.
4. **Attribution Status**:
   - `MAPPED`: Screen side and ball proximity agree.
   - `CONFLICTING_EVIDENCE`: Model side contradicts ball proximity. `team_label` is set to `null` to preserve honesty.
   - `AMBIGUOUS`: Mixed spatial evidence or ball is distant.
   - `NO_GAMESTATE_SUPPORT`: No tactical players or ball state available.
   - `NO_TEAM_OUTPUT`: Model produced `UNKNOWN` team side.

All mapped teams remain **`USER_VALIDATION_PENDING`** until manual audit.

---

## 8. Validation Artifacts

Generated under `outputs/validation/stage_07/`:
1. `action_timeline.jpg`: 0--30s horizontal event timeline of canonical Baseline A spots with highlighted top peaks.
2. `action_official_snms_audit.jpg`: Audit sheet demonstrating quadratic decay curves before and after official Soft-NMS around top peaks.
3. `action_baseline_comparison.jpg`: Visual disagreement montage comparing frames where Baseline A and Baseline B disagree.
4. `action_event_contact_sheet.jpg`: 3-panel contact sheet ($-0.5\text{s}$, event frame, $+0.5\text{s}$) for prominent events.
5. `action_spotting_overlay.mp4`: Full 30s broadcast video with animated event banners.
6. `team_action_mapping_audit.jpg`: Broadcast frame alongside 2D top-down pitch view auditing team attribution.
7. `action_low_confidence_montage.jpg`: Montage of near-threshold candidates preserved in candidate JSONL.
8. `action_temporal_nms_audit.jpg`: Duplicate suppression audit curves showing peak selection and duplicate suppression.
9. `event_clips/`: 9 centered validation video clips for primary events.
10. `manual_action_validation_template.json`: Recorded human verification judgments.
11. `validation.json`: Validation manifest with status `USER_VALIDATION_PENDING` (`user_approved: false`).
12. `baseline_b_ball_action_zoom_audit.jpg`: 5-frame dynamic ball zoom contact sheet for all 9 Baseline B events.
13. `baseline_b_ball_action_zoom_slowmo.mp4`: 0.5x speed ball-centered validation video.
14. `baseline_a_near_threshold_ball_zoom_audit.jpg`: 5-frame dynamic ball zoom audit for top near-threshold Baseline A events.
15. `baseline_b_team_mapping_audit.jpg`: Detailed team reconciliation audit for all 9 Baseline B events.

---

## 9. Action Reliability Semantics & Operational Streams

### Official Model Confidence != Ground Truth
Manual visual inspection demonstrates that official raw model confidence is **not calibrated truth**:
1. **0.25 is NOT a universal correctness threshold**: Visually clear, definitive passes occur immediately below 0.25 (e.g. PASS @ 14.56s with score 0.2424, PASS @ 16.32s with score 0.2392). Setting a single hard threshold of 0.25 discards real actions.
2. **High confidence does NOT guarantee action correctness**: An event can score $\ge 0.25$ while exhibiting kinematic conflict (e.g. F448 @ 17.92s DRIVE with score 0.2839, where the ball rapidly separates $4.88\text{m}$ from the player, resembling a pass or clearance rather than a sustained drive).
3. **Predicted ball markers cannot serve as proof of actions**: When the ball at the action peak is predicted rather than directly observed (e.g. F730 @ 29.20s DRIVE), the event cannot be validated as definitive truth solely from a predicted marker.

### Provisional Triage Bands (Confidence Tiers)
To balance precision and recall without making uncalibrated probability claims, RE:PLAY exposes explicit triage bands:
- `HIGH` ($\text{score} \ge 0.25$): High-confidence reference stream (Baseline B).
- `REVIEW` ($0.15 \le \text{score} < 0.25$): Near-threshold candidate stream preserved for recall and human/downstream review.
- `LOW` ($\text{score} < 0.15$): Background reference stream preserved in official Baseline A artifacts.

### Event-Local Kinematic Support Diagnostic
Stage 7 introduces an event-local kinematic diagnostic using Stage 6 tracking data across a short window ($\pm 0.32\text{s}$):
- **Scope Boundary**: Does **NOT** perform possession analysis, pass receiver identification, or tactical evaluation.
- **Diagnostics**:
  - `PASS` / `HIGH_PASS`: Ball near plausible local player around event followed by meaningful ball separation/displacement $\implies$ `CONSISTENT`.
  - `DRIVE`: Ball remaining spatially close to nearby tactical human while both move coherently. If the ball rapidly separates and travels away $\implies$ `CONFLICT`.
  - **Class Invariance**: Kinematic conflict **NEVER** rewrites the model prediction class (e.g. F448 remains `DRIVE`, flagged with `kinematic_support_status = CONFLICT`).
  - **Predicted Ball Policy**: If the ball at the action peak is predicted, `ball_evidence_status = PREDICTED_AT_PEAK` and `kinematic_support_status = UNAVAILABLE`.

### Operational Action Stream
Downstream stages (Stage 8+) consume `outputs/sample_match/actions/operational_action_spots.jsonl`, which contains both:
1. `ACCEPT`: High confidence + kinematic consistency + observed ball evidence (7 events).
2. `REVIEW`: Events requiring downstream verification (6 events, including high-confidence kinematic conflicts, peak-predicted balls, and review-tier candidates).
Review events are explicitly marked and never presented as confirmed action truth.

