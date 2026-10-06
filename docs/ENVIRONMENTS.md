# RE:PLAY v2 — Multi-Environment Strategy & Process Isolation

## 1. Problem Statement & Motivation

Football computer vision pipelines routinely integrate diverse research repositories developed across different years and frameworks. 

Specifically:
- **`SoccerNet/sn-gamestate`**: Built on top of **TrackLab**, strictly requires `Python >= 3.9, < 3.10`. It depends on tightly pinned, older versions of PyTorch, TorchVision, MMCV/MMDetection, and Hydra that conflict directly with modern Python 3.10/3.11 tooling and current CUDA wheels on Windows.
- **Modern RE:PLAY Core**: Requires **Python 3.10 or 3.11** for modern Pydantic v2 schemas, async I/O, modern NumPy 2.x/SciPy vector operations, FastAPI/WebSockets, modern OpenCV, and stable Windows multiprocessing.
- **Hardware Profile (RTX 3050 4GB VRAM)**: In-process multi-model loading causes unrecoverable CUDA Out-of-Memory (OOM) errors and CUDA memory fragmentation in long-running PyTorch processes.

Attempting to force all components into a single monolithic Python virtual environment results in irreconcilable dependency conflicts or broken Windows builds.

---

## 2. Environment Architecture & Process Boundaries

RE:PLAY enforces a **multi-environment, process-isolated architecture**. Incompatible external codebases execute in their own isolated virtual environments and communicate exclusively via standard disk artifacts (Parquet, JSONL, JSON) and CLI subprocess invocation.

```mermaid
graph TD
    subgraph Host OS Windows 11
        subgraph Main RE PLAY Environment: replay-main Python 3.10/3.11
            A[CLI / Orchestrator: run_pipeline.py]
            B[Video Ingestion: PyAV / OpenCV]
            C[Canonical Schemas: Pydantic v2]
            D[Tactical Engine: Pitch Control, xT, Pressure]
            E[Mistake Engine & Counterfactuals]
            F[2D Visualizer & Export Server]
        end

        subgraph SoccerNet GameState Subprocess: replay-sn-py39 Python 3.9
            G[sn-gamestate Runner Wrapper]
            H[TrackLab Pipeline]
            I[Pinned PyTorch / MMCV / BPBreID]
        end

        subgraph Independent Modern ML Subprocess optional: replay-modern-torch
            J[Ultralytics / Modern PyTorch 2.x]
            K[TVCalib / PnLCalib / Modern Calibrator]
        end

        A -- "Subprocess CLI (flags, config.yaml)" --> G
        G -- Writes Artifacts --> L[(Stage Artifacts: Parquet / JSONL)]
        L -- Reads Artifacts --> A

        A -- "Subprocess CLI (flags, config.yaml)" --> J
        J -- Writes Artifacts --> L
    end
```

---

## 3. Environment Specifications

### 3.1 Environment 1: `replay-main` (Primary Orchestration & Analytics)
- **Python Version**: `3.10.x` or `3.11.x`
- **Purpose**: Core platform orchestration, data schemas, video reading, spatial coordinate fusion, tactical analytics, decision analysis, mistake detection, 2D/3D visualization export, and test harness.
- **Key Dependencies**:
  - `pydantic >= 2.6.0` (Canonical data contracts)
  - `numpy >= 1.24.0`, `scipy >= 1.11.0` (Coordinate geometry, Kalman filters, pitch control)
  - `polars >= 0.20.0` / `pyarrow >= 14.0.0` (High-speed Parquet serialization)
  - `opencv-python-headless >= 4.8.0`, `av >= 11.0.0` (Memory-safe frame streaming & PTS seeking)
  - `fastapi`, `uvicorn`, `matplotlib` (Interactive 2D visualization & scenario export)
  - `pyyaml`, `click`, `rich`, `pytest`
- **GPU Usage**: Minimal or zero GPU footprint (runs primarily on CPU to preserve VRAM for inference subprocesses).
- **Execution Model**: Host orchestration process.

### 3.2 Environment 2: `replay-sn-py39` (Legacy SoccerNet / TrackLab Subprocess)
- **Python Version**: `3.9.x` (`3.9.18` recommended)
- **Purpose**: Isolated runner for `sn-gamestate` and `TrackLab` components (baseline detection, BPBreID feature extraction, TrackLab tracking, baseline camera homography).
- **Key Dependencies**:
  - Pinned TrackLab requirements (e.g., `torch==1.13.1+cu117` or compatible, `torchvision`, `mmcv-full`, `hydra-core`, `filterpy`, `lap`).
  - `sn-gamestate` repository packages.
- **GPU Usage**: Transient (allocated during Stage 2/3/4 execution, entirely reclaimed by OS upon process exit).
- **Execution Model**: Invoked strictly via `subprocess.run(["conda", "run", "-n", "replay-sn-py39", "python", "-m", "replay_subprocesses.sn_gamestate_runner", ...])`.

### 3.3 Environment 3: `replay-action` (Team Ball Action Spotting Subprocess)
- **Python Version**: `3.10.x`
- **Purpose**: Isolated runner for `sn-teamspotting` (Team Ball Action Spotting).
- **Key Dependencies**:
  - PyTorch (FP16 inference), PyAV, SoccerNet action spotting requirements.
- **GPU Usage**: Transient (~600 MB VRAM during candidate clip spotting, then terminated).
- **Execution Model**: Invoked via CLI subprocess wrapper reading video clips and outputting `events.parquet`.

---

## 4. Inter-Process Communication (IPC) Protocol

Direct in-memory Python object passing across environments is strictly forbidden. All communication follows a formal **Disk-First Contract**:

1. **Invocation Contract**:
   The orchestrator invokes the external environment via a standardized CLI command:
   ```bash
   conda run -n <env_name> python -m replay.subprocesses.<runner> \
       --config <path_to_stage_config.yaml> \
       --input <path_to_input_artifact> \
       --output <path_to_output_artifact> \
       --clip-id <clip_id> \
       --device cuda:0 \
       --batch-size <size>
   ```

2. **Artifact Exchange Format**:
   - **Tabular Frame Data** (`detections`, `tracks`, `calibration`, `gamestate`): Stored in Apache **Parquet** format. Parquet provides zero-copy memory mapping, compact disk footprint (Snappy compression), strict schema validation, and instant interoperability across Python 3.9, 3.10, and 3.11.
   - **Discrete Event Data** (`events`, `mistakes`, `decisions`): Stored in **JSONL** (newline-delimited JSON) or formatted **JSON** conforming to canonical RE:PLAY Pydantic schemas.
   - **Video Streams**: High-precision frame extraction passing PTS timestamps or pre-cut H.264 lossless candidate clips.

3. **Status & Error Reporting**:
   - Subprocesses emit JSON status lines over `stdout` (`{"status": "progress", "progress": 0.45, "vram_mb": 1150}`).
   - Non-zero exit codes raise a typed `SubprocessStageFailedError` in `replay-main`, capturing `stderr` logs to `outputs/{match_id}/logs/{stage_name}.log`.

---

## 5. Hardware Safety Guarantees (RTX 3050 4GB)

1. **Deterministic VRAM Reclamation**: Under Windows WDDM, terminating a Python process immediately returns 100% of GPU memory to the OS. Subprocess isolation guarantees that memory leaks inside legacy research code cannot compromise downstream stages.
2. **Sequential Concurrency Limit**: The orchestrator enforces `MAX_GPU_SUBPROCESSES = 1`. No two neural models ever share GPU memory simultaneously.
3. **Resumability**: If a subprocess fails due to an unexpected CUDA anomaly, all previously completed stages remain intact in the artifact cache.
