# CV 4.1 Independent Evaluation

## Evidence available

The existing Stage 2 comparison uses the same 63 sampled frames from `sample_match` for two candidate backends. The stored comparison reports:

| Backend | Structural success | Median independent line distance | P90 independent line distance | Median projected-line overlap | Runtime / sampled frame |
|---|---:|---:|---:|---:|---:|
| `replay_pitch_line_baseline` | 63/63 | 35.34 px | 101.19 px | 0.204 | 89.4 ms |
| `learned_yolo_pitch_baseline` | 63/63 | 7.51 px | 25.86 px | 0.220 | 1278.1 ms |

The independent-line signal is a turf/marking detector overlap proxy, not a human-labelled set of ground-truth landmarks. The small fitted residual (learned median 2.57 px) measures self-fit and is not independent accuracy. Both methods' 100% structural success is not 100% accurate calibration.

## Manual benchmark state

No manually annotated independent landmark/world-coordinate benchmark was found in the repository. The review overlays identify the exact source frame, timestamp, direct sample evidence when available, and explicit absence of landmark/inlier data. Human labels remain `PENDING`; independent median/P90 world error, calibrated coverage, and position accuracy are therefore **UNAVAILABLE**. No review decision or ground truth is fabricated in CV41.

## Comparison boundary

CV41 changes only calibration-availability diagnostics; it makes no calibration model change. Therefore independent accuracy delta for CV41 versus either prior backend is **not applicable / unavailable**. The Stage 2 proxy comparison is historical evidence for the two backends only and must not be reinterpreted as CV41 validation.

## Source-specific exploratory probe

The direct native line-calibration probe ran at 2 Hz without interpolation on all three source hashes. It returned 63/63 estimates on `sample_match`, 31/178 on `known_true_replay`, and 211/397 on `broadcast_replay_test`. Of the latter two results, 10 estimates in `known_true_replay` and 27 in `broadcast_replay_test` fall in segments classified UNKNOWN. Partial-pitch segments yielded 11/13 estimates. These are structural availability counts only; they are not precision/recall, and none of the UNKNOWN-span estimates were promoted to game state. Exact stratified results and per-frame evidence are under `outputs/validation/cv41/multisource_probe/`.
