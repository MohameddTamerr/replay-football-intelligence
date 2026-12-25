# RE:PLAY Phase 0 — Dual-Camera Architecture

## Recommendation

Keep one shared perception and game-state pipeline. Introduce an interchangeable `CalibrationStrategy` selected from source metadata, and make camera-cut/reset events part of its input contract. Do not fork detection, tracking, identity, or game-state reconstruction into broadcast and fixed-camera copies.

```mermaid
flowchart TD
    S[VideoSourceDescriptor] --> R{camera_mode}
    R -->|broadcast| BC[BroadcastDynamicCalibration]
    R -->|fixed| FC[FixedCameraCalibration]
    CE[Camera events: cut/PTZ/zoom] --> BC
    BC --> CS[CalibrationState per frame]
    FC --> CS
    D[Shared detector] --> T[Shared tracker]
    CS --> T
    T --> F[Shared GameState fusion]
    CS --> F
    F --> O[Versioned engine-neutral game state]
```

## Strategy contract

Each strategy should expose:

- `initialize(source, pitch, optional_seed)`;
- `update(frame, frame_id, timestamp, camera_event) -> CalibrationState`;
- `reset(reason)`;
- `finalize() -> diagnostics`.

`CalibrationState` should contain image↔pitch homographies, optional intrinsic/extrinsic parameters, source type (`detected`, `tracked`, `held`, `reused`, `reacquired`, `unavailable`), validity, confidence, uncertainty, correspondence/inlier counts, failure category, and runtime. Downstream modules consume this state without knowing the strategy.

## Mode A: broadcast camera

Required behavior:

- ingest persisted camera cuts from `replay/broadcast` and forbid propagation across cuts;
- run learned landmark/line measurement at initialization, after cuts, on confidence decay, and periodically;
- propagate between accepted measurements with verified turf features;
- classify and retain PTZ motion evidence rather than smoothing raw homography entries;
- treat zoom as camera motion and revalidate projected pitch landmarks;
- enter `UNKNOWN` when evidence is insufficient rather than indefinitely holding a stale matrix;
- record cut-to-reacquisition latency and failed reacquisitions.

Reusable code: broadcast cut/segment artifacts, learned keypoint backend, pitch model, homography validator, experimental temporal state machine, feature tracker, measurement gate, artifact layer, and visualizers.

## Mode B: fixed/wide camera

Required behavior:

- calibrate once from reviewed landmarks or a high-confidence automatic solution;
- persist a camera-profile ID and immutable calibration version;
- reuse the approved profile across frames and sessions only after verifying resolution/crop/orientation;
- periodically check alignment against visible markings and re-estimate only after a documented threshold breach;
- support lens distortion and, when needed for ball height/3D reconstruction, full intrinsics/extrinsics;
- optimize tracking for long duration and stable world coordinates, with calibration changes treated as explicit epochs.

Reusable code: ingestion, detector, trackers, pitch model, homography projection, game-state reconstruction, artifact hashing, and Phase 0 evaluation. The fixed strategy can bypass broadcast segmentation except for discontinuity detection in edited files.

## Shared versus mode-specific components

| Component | Shared | Broadcast-specific | Fixed-specific |
|---|---:|---:|---:|
| Decode, timestamps, metadata | Yes |  |  |
| Detection and class schemas | Yes |  |  |
| Tracking/ReID and ball tracking | Yes | Tune gates for camera motion | Tune lifespan and long occlusion |
| Pitch model and coordinates | Yes |  |  |
| Calibration state schema/evaluation | Yes |  |  |
| Cut/PTZ event stream |  | Yes | Optional edit discontinuities |
| Measurement cadence |  | Dynamic/on-demand | Initial + health checks |
| Calibration reuse/profile registry |  | Per shot only | Yes, across sessions if verified |
| Intrinsic/extrinsic model | Shared contract | Needed for future 3D | Strongly recommended and reusable |

## Migration sequence

1. Define `CalibrationState` and `CalibrationStrategy` without changing algorithms.
2. Wrap the existing sparse learned path as `BroadcastSparseStrategy` and the reviewed constant homography as `FixedStaticStrategy`.
3. Wire broadcast cut artifacts to reset semantics and persist one state per frame.
4. Promote the experimental temporal tracker only after frozen-set ground-position and cut-reacquisition gates pass.
5. Add full camera pose as optional fields; do not block planar consumers.

This sequence preserves current working backends and avoids an immediate rewrite.
