# RE:PLAY Stage 3 — Detection Backends & Reference Architecture

## 1. Executive Summary

Stage 3 implements **Entity Detection** for football broadcast video, localizing:
- `player`
- `goalkeeper`
- `referee`
- `ball`
- `sports_person` (fallback for generic person detections)

**Architectural Boundary:**
Stage 3 is strictly **detection-only**. In accordance with RE:PLAY pipeline principles:
- No tracking algorithms (ByteTrack, StrongSORT, Kalman filtering, optical flow)
- No persistent track IDs (e.g. `Player 1` or `track_17`); only frame-local IDs (e.g. `f000100_d01`)
- No ReID embeddings
- No team classification or jersey number recognition
- No temporal smoothing or carrying forward missed detections

---

## 2. SoccerNet Game State Reference Architecture Audit

We conducted an architectural inspection of the official **SoccerNet Game State (sn-gamestate)** framework:
- Repository: [SoccerNet/sn-gamestate](https://github.com/SoccerNet/sn-gamestate)
- Reference Papers: *SoccerNet-Game-State: A benchmark for athlete detection, Re-ID, and team classification*, CVPR / MMSports.

### Architectural Findings:
1. **Decoupled Detection Module:**
   SoccerNet GameState structures perception as modular stages. Bounding box detection is treated as an independent front-end module. Downstream tasks (ReID, role classification, tracking, and pitch localization) consume bounding box crops or detection records.
2. **Current Detector Standard:**
   Modern SoccerNet configurations employ Ultralytics YOLO models (specifically fine-tuned YOLOv8 / YOLO11 variants) as their default bounding-box proposals, replacing older Mask R-CNN or Faster R-CNN pipelines for real-time inference speed.
3. **Dependency and Licensing Constraints:**
   - `sn-gamestate` and its parent framework `TrackLab` have rigid dependency graphs (specific older PyTorch, MMCV/MMDetection, and Hydra configurations).
   - `sn-gamestate` is licensed under **GPL-3.0**.
   - Installing the entire TrackLab/GameState stack brings hundreds of megabytes of conflicting dependencies and forces copyleft licensing across the host codebase if tightly coupled.
4. **Decision for RE:PLAY:**
   - **Do NOT install or merge the entire `sn-gamestate` repository into RE:PLAY.**
   - Adopt SoccerNet's modular pipeline pattern: clean front-end detection producing standardized detection items, keeping downstream ReID, role classification, and tracking strictly decoupled.
   - Isolate any model code/weights within an external environment (`external/replay-det`) and invoke via subprocess CLI.

---

## 3. Evaluated Detector Candidates & Selection

| Metric / Attribute | Candidate A: Pretrained Football YOLO (Selected) | Candidate B: SoccerNet TrackLab Stack | Candidate C: COCO YOLO Baseline |
| :--- | :--- | :--- | :--- |
| **Model / Origin** | `martinjolif/yolo-football-player-detection` | SoccerNet GameState TrackLab pipeline | `yolo11m.pt` (generic COCO) |
| **Architecture** | Ultralytics YOLO11m | YOLOv8x / Faster R-CNN + ReID | Ultralytics YOLO11m |
| **Classes** | `{0: ball, 1: goalkeeper, 2: player, 3: referee}` | Persons + ReID embeddings | `{0: person, 32: sports ball}` |
| **Model Weights File** | `yolo_football_player_detection.pt` | Multi-gigabyte checkpoints | `yolo11m.pt` |
| **Weights SHA-256** | `69c652bfa9814ef882c439617f04b8fd5749b6b8455aaa3c36110bc2e802aadd` | Variable | Variable |
| **Model File Size** | 38.70 MB | > 1.5 GB | 40.3 MB |
| **Inference Resolution**| 1280 px (letterboxed) | 1280 px | 1280 px |
| **Measured Peak VRAM** | **165 MB (FP16) / 293 MB (FP32)** | ~2.5 - 3.5 GB | ~300 MB |
| **Runtime / Frame** | **~35 - 50 ms (RTX 3050)** | ~180 - 300 ms | ~45 ms |
| **Football Detection** | **High** (fine-tuned on broadcast soccer) | Moderate to High | **Poor** (COCO misses tiny balls) |
| **License** | AGPL-3.0 | GPL-3.0 | AGPL-3.0 |
| **Selection Status** | **WINNER (Selected Stage 3 Backend)** | Evaluated / Rejected for Stage 3 | Fallback only |

### Rationale:
- **Football-specific tuning:** Candidate A was explicitly trained on broadcast soccer footage, reliably separating `player`, `goalkeeper`, `referee`, and the tiny `ball`.
- **Hardware fit:** RTX 3050 Laptop GPU (4 GB VRAM) easily accommodates Candidate A's < 300 MB footprint, leaving ample headroom and avoiding Out-Of-Memory (OOM) errors.
- **Lightweight deployment:** 38.7 MB single-file checkpoint vs multi-GB TrackLab monolithic weights.

---

## 4. Hardware Verification & GPU Acceleration

- **Target Device:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM).
- **Execution Environment:** `external/replay-det` (Python 3.11.0, PyTorch `2.6.0+cu124`, CUDA `12.4`, cuDNN enabled).
- **Host Isolation:** `replay-main` remains pure Python 3.11 with no CUDA driver or PyTorch dependencies installed.
- **Batch Size:** 1 (sequential frame processing, no full-match buffering into memory).
- **Precision:** FP16/FP32 adaptive inference verified numerically.

---

## 5. Canonical Schema & Coordinate Contract

1. **Pixel Coordinates Restoration:**
   Inference is run at 1280 px letterbox. All detections are mapped back to **original source video pixels (1920×1080)** before writing to disk:
   $$\text{gain} = \min(W_{\text{inf}} / W_{\text{orig}}, H_{\text{inf}} / H_{\text{orig}})$$
   $$\text{pad}_x = (W_{\text{inf}} - W_{\text{orig}} \cdot \text{gain}) / 2, \quad \text{pad}_y = (H_{\text{inf}} - H_{\text{orig}} \cdot \text{gain}) / 2$$
   $$x_1 = (x_{1,\text{inf}} - \text{pad}_x) / \text{gain}, \quad y_1 = (y_{1,\text{inf}} - \text{pad}_y) / \text{gain}$$
   All bounding boxes satisfy $0 \le x_1 < x_2 \le 1920$ and $0 \le y_1 < y_2 \le 1080$.

2. **Frame-Local IDs:**
   Every detection ID follows the template: `f{frame_id:06d}_d{det_index:02d}` (e.g. `f000250_d01`). Under no circumstances are persistent track IDs assigned in Stage 3.

3. **Empty Frame Preservation:**
   Every frame in the video sequence is represented in `outputs/<match_id>/detections/detections.jsonl`. If a frame has 0 detections, `"detections": []` is written. No frames are omitted.

4. **Pitch-Aware Annotation:**
   When calibration homography is present, player foot-contact points $((x_1 + x_2)/2, y_2)$ are projected to pitch coordinates to assign `inside_pitch_hint: bool` in `metadata`. Detections outside the pitch (assistant referees, coaches) are **never deleted**.

---

## 6. Licensing & Compliance Isolation

- **Ultralytics YOLO & Weights:** Licensed under **AGPL-3.0**.
- **Isolation Boundary:** Model loading and tensor inference reside strictly inside `external/replay-det` and are executed via CLI subprocess (`python external/detection_worker.py ...`).
- **Data Exchange:** Subprocess communicates exclusively via standard CLI flags, canonical JSONL artifacts (`detections.jsonl`), and stdout metadata JSON.
- **Core Repository:** RE:PLAY core library code (`replay/`) retains independent proprietary/MIT compatibility without linking directly to AGPL-3.0 binary libraries in runtime memory.
