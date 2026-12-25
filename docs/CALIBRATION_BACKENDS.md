# RE:PLAY v2 — Calibration Backends & SoccerNet Baseline Investigation

## 1. Executive Summary

Camera calibration transforms 2D broadcast pixel coordinates $(u, v)$ into 3D metric ground-plane coordinates $(X, Y, Z=0)$ in the canonical RE:PLAY reference pitch frame.

To prevent vendor and research-code lock-in, RE:PLAY adopts a **multi-backend abstraction boundary**:
- `BaseCalibrator` defines the common abstraction boundary.
- All backends output the canonical `CalibrationResult` contract schema.
- Coordinate transformations convert external coordinate standards to the canonical RE:PLAY invariant pitch frame ($[ -52.5, +52.5 ]\text{ m} \times [ -34.0, +34.0 ]\text{ m}$, origin $(0, 0)$ at center spot).

---

## 2. SoccerNet Calibration Baseline Investigation (`sn-calibration`)

We conducted an exhaustive technical audit of the official [SoccerNet/sn-calibration](https://github.com/SoccerNet/sn-calibration) repository.

### 2.1 Repository Audit Summary
- **Official Repository**: `https://github.com/SoccerNet/sn-calibration`
- **Challenge Sponsor**: EVS Broadcast Equipment & SoccerNet Team (CVPR CVSports Workshop).
- **Core Methodology**: Semantic line segmentation (DeepLabv3 / HRNet) $\rightarrow$ line clustering & circle fitting $\rightarrow$ correspondence-based camera parameter / homography optimization.

### 2.2 Dependency & Compatibility Audit
From the repository's `requirements.txt`:
```text
numpy~>1.21
torch~=1.10.0
torchvision~=0.11.1
pillow~>9.0.0
tqdm~=4.62.3
SoccerNet>=0.1.23
opencv-python~=4.5.5
matplotlib~=3.5.1
```

**CRITICAL COMPATIBILITY CONFLICT**:
1. **Python Version**: `torch~=1.10.0` and `torchvision~=0.11.1` were released in October 2021 and require **Python 3.8 or 3.9**.
2. **Incompatibility with Modern Python (3.11+)**: PyTorch 1.10 wheels do **not** exist for Python 3.11, 3.12, or 3.13. Attempting to install PyTorch 1.10 into `replay-main` causes immediate dependency resolution failure or C-extension build errors.
3. **NumPy 2.x Incompatibility**: PyTorch 1.10 pre-dates NumPy 2.0 ABI changes and crashes when imported alongside NumPy 2.x.
4. **Architectural Mandate**: `replay-main` must **never** be downgraded or contaminated with old research dependencies.

### 2.3 Intellectual Property & Licensing
- **License File**: There is **no explicit `LICENSE` file** in the root of `SoccerNet/sn-calibration` (HTTP 404). Under standard GitHub Terms of Service, all rights are reserved by the original copyright holders unless stated otherwise.
- **Dataset Terms**: The underlying video broadcast clips are protected by broadcaster rights; access to raw dataset tasks requires agreeing to a research-only Non-Disclosure Agreement (NDA).
- **Compliance Policy**:
  - We do **not** copy, repackage, or vendor `sn-calibration` source code into the `replay/` package.
  - Integration is strictly maintained as an external subprocess adapter (`SoccerNetCalibrationAdapter`).

### 2.4 Model Weights
- **Storage Policy**: Weights are **never** committed to Git repository tracking.
- **Location**: Stored locally under `models/calibration/soccernet_weights.pth` (gitignored).
- **Download Source**: External Google Drive link provided in SoccerNet challenge documentation (`1dbN7LdMV03BR1Eda8n7iKNIyYp9r07sM`).
- **File Size**: ~120 MB.

---

## 3. Environment Isolation Specification (`replay-calib`)

To run the SoccerNet deep baseline without breaking `replay-main`, SoccerNet executes inside a dedicated, isolated Python 3.9 virtual environment.

### 3.1 Environment Creation Command
```bash
# Create dedicated Python 3.9 environment
conda create -n replay-calib python=3.9 -y
conda activate replay-calib

# Install pinned research dependencies
pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
pip install SoccerNet opencv-python==4.5.5.64 matplotlib==3.5.1 tqdm
```

### 3.2 Inter-Process Communication Contract
Communication between `replay-main` and `replay-calib` occurs via the Stage 0 `SubprocessRunner`:

```mermaid
sequenceDiagram
    participant Main as RE:PLAY Main (Python 3.11/3.13)
    participant Worker as SoccerNet Worker (replay-calib Python 3.9)
    participant Disk as Artifacts (models / tmp)

    Main->>Disk: Write input frame (JPEG)
    Main->>Worker: Spawn subprocess (run_command) with frame path
    Worker->>Disk: Load weights (models/calibration/soccernet_weights.pth)
    Worker->>Worker: DeepLabv3 line inference + homography solve
    Worker->>Disk: Write output JSON (homography, correspondences, conf)
    Worker-->>Main: Exit code 0
    Main->>Disk: Read output JSON
    Main->>Main: Convert homography to canonical RE:PLAY coordinates
    Main->>Main: Validate homography (validate_homography)
```

### 3.3 Worker JSON Contract Schema
```json
{
  "success": true,
  "homography": [
    [0.024, -0.001, -12.4],
    [0.002, 0.031, -5.2],
    [0.0001, 0.0003, 1.0]
  ],
  "confidence": 0.85,
  "correspondence_count": 18,
  "reprojection_error_px": 4.2,
  "flip_y": false,
  "metadata": {
    "detected_lines": 12,
    "inference_time_ms": 78.4
  }
}
```

---

## 4. Supported Calibration Backends in Stage 2

| Backend Identifier | Class Name | Implementation Type | Description |
| :--- | :--- | :--- | :--- |
| `pitch_line` | `PitchLineCalibrator` | Native OpenCV / Geometry | **Default automatic calibrator**. Detects pitch turf, extracts field markings (halfway line, touchlines), fits projective pitch homography, tracks across frames. Requires zero heavy deep learning weights. |
| `opencv_homography` | `OpenCVHomographyCalibrator` | Direct OpenCV RANSAC | Computes homography from known 2D image and pitch correspondences. Used for unit testing, synthetic benchmarks, and manual ground truth. |
| `soccernet` | `SoccerNetCalibrationAdapter` | Subprocess / `replay-calib` | External research baseline adapter invoking DeepLabv3 line segmentation in isolated environment. |
| *Future Backends* | `TVCalib`, `PnLCalib` | Planned | Future learning-based camera calibration baselines. |

---

## 5. Homography Sanity & Validation Rules

Every estimated homography $H$ must pass strict numerical and physical validation in `validate_homography`:
1. **Numerical Non-degeneracy**:
   - $\det(H) \neq 0$, all elements finite (no `NaN` or `Inf`).
   - Condition number $\kappa(H) < 10^{10}$.
   - Not an identity matrix fallback.
2. **Projected Pitch Landmark Depth**:
   - Denominator $w = H_{3,1} X + H_{3,2} Y + H_{3,3} > 0$ for pitch center $(0, 0)$ and halfway extremities (landmarks cannot project behind camera plane).
3. **Viewport Overlap**:
   - Projected pitch points must overlap the image sensor ($[0, W] \times [0, H]$) with at least $2\%$ visible pitch fraction.
4. **Orientation Invariance**:
   - Projected halfway line orientation must match physical broadcast perspective (near touchline lower in frame than far touchline; no inverted or mirrored solutions).

---

## 6. Stage 2 Backend Decision & Winner Selection

Following manual visual review and quantitative evaluation on `data/test/sample_match.mp4`, the Stage 2 calibration backend selection is:

- **Selected Winner Backend**: `learned_yolo_pitch_baseline` (`LearnedPitchCalibrator`)
- **Baseline Status**: Baseline A (`replay_pitch_line_baseline`) is retained for regression testing and debugging. Baseline A is NOT deleted.
- **Selection Reason**: Baseline B achieved an approximate 75% reduction in median independent projected-line distance (from 30.56 px down to 7.51 px; P90 improved from 101.19 px to 25.86 px) and demonstrated substantially better visual alignment with halfway line, center circle, and penalty geometry across the full 30-second validation clip.

### 6.1 Benchmark Summary

| Metric | Baseline A (`replay_pitch_line_baseline`) | Baseline B (`learned_yolo_pitch_baseline`) | Relative Change |
| :--- | :--- | :--- | :--- |
| **Median Independent Line Distance** | 30.56 px | **7.51 px** | **-75.4%** |
| **P90 Independent Line Distance** | 101.19 px | **25.86 px** | **-74.4%** |
| **Visible Line Marking Overlap** | 0.204 | **0.220** | +7.8% |
| **Solution Coverage** | 100% | 100% | Maintained |
| **Runtime per Frame (CPU)** | 89.4 ms | 1278.1 ms | Batch size 1 CPU inference |

---

## 7. Model Licensing & External Component Record

### 7.1 Learned Pitch Keypoint Model (`learned_yolo_pitch_baseline`)

| Property | Record |
| :--- | :--- |
| **Model Repository** | `martinjolif/yolo-football-pitch-detection` |
| **Model License** | **AGPL-3.0** |
| **Base Model Family** | Ultralytics YOLOv8x Pose |
| **Task** | 32 football pitch keypoints (IFAB standard coordinates) |
| **Weights Source** | [HuggingFace: martinjolif/yolo-football-pitch-detection](https://huggingface.co/martinjolif/yolo-football-pitch-detection) |
| **Weights Path** | `models/calibration/yolo_pitch_detection.pt` |
| **Weights SHA-256** | `06623b51f77f51695cde731da146596e6df73c95a5b4776f6afe7094389ed209` |
| **Execution Environment** | Isolated subprocess worker (`external/replay-calib`) |

### 7.2 Licensing Boundary & Isolation Rationale
- The model and downloaded weights are published under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.
- No legal or commercial compatibility claims are made beyond documenting the AGPL-3.0 license.
- To maintain strict architectural and licensing boundaries, the model executes entirely within an isolated subprocess (`external/replay-calib`), communicating with RE:PLAY core only via standard inter-process JSON/CLI exchange.
- This design guarantees that `learned_yolo_pitch_baseline` can be easily replaced by alternative commercial or permissive models (e.g., TVCalib, PnLCalib) if licensing requirements change in future development.

