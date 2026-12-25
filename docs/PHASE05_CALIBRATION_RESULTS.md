# RE:PLAY Phase 0.5 — Calibration Results

## Result status

The independent benchmark tooling is implemented, but the ground-truth file is currently an empty annotation template. Therefore no geometric-accuracy, confidence-reliability, cut-accuracy, reacquisition, or temporal-accuracy result is available yet.

This is a deliberate result, not a failed run: the evaluator persisted `unavailable` rather than substituting self-fit residuals, line overlap, smoothness, or filenames for independent truth.

## Verified repository findings

- The main Stage 6 reconstruction requires calibration records from `learned_yolo_pitch_baseline`; sparse results map image↔pitch and are interpolated/held downstream.
- Learned calibration predicts 32 semantic keypoints, maps them by index to the nominal pitch model, and estimates pitch→image homography with OpenCV RANSAC. The inverse is image→pitch.
- The coordinate model is centered on the pitch with nominal dimensions 105×68 m.
- Validity checks numerical shape, finiteness, invertibility, condition, correspondence count, self-fit residual, orientation, and visible pitch fraction. They do not compare independent landmarks.
- Self-fit residual is calculated on the same inlier landmark set used to estimate/refine the transform.
- Sparse gap filling linearly interpolates homography entries; other experimental paths propagate pitch/turf features with optical flow.
- Camera cuts are detected by the broadcast subsystem. Only the experimental state-machine runner consumes cut events explicitly; the separate continuous tracker has no cut input.
- Confidence is heuristic and no calibrated uncertainty distribution is stored.
- Reconstruction can reuse nearest/previous calibration after a missing observation, with reduced confidence.

## Registered data

Three available videos are registered by hash. The detector artifacts contain 0 predicted cuts for `sample_match`, 9 for `known_true_replay`, and 46 for `broadcast_replay_test`. These are predictions, not verified cut counts.

The generated annotation subset uses uniform frames, a bounded sample of predicted-cut contexts, and Phase 0 high-motion review candidates. Selection reasons identify why a frame should be reviewed; they do not assert a failure or scene condition.

## Current metric availability

| Result | Status | Reason |
|---|---|---|
| Independent image reprojection error | Unavailable | Zero validated manual landmarks |
| Independent ground-position error | Unavailable | Zero validated landmarks and unverified source pitch dimensions |
| Geometric pass rate | Unavailable | No preregistered independent quality threshold |
| Temporal drift/error | Unavailable | No dense consecutive landmark labels |
| Cut precision/recall/F1 | Unavailable | No complete validated cut-review range |
| Reacquisition latency | Unavailable | No cut labels plus independent geometric pass threshold |
| Confidence/error correlation | Unavailable | Zero confidence/error pairs |
| Confirmed failure categories | Unavailable | No reviewed failure evidence |

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts/prepare_phase05_benchmark.py `
  --output-dir outputs/validation/phase05/benchmark_v1

.\.venv\Scripts\python.exe scripts/run_phase05_evaluation.py `
  --manifest outputs/validation/phase05/benchmark_v1/benchmark_manifest.json `
  --annotations outputs/validation/phase05/benchmark_v1/ground_truth_annotations.json `
  --output-dir outputs/validation/phase05/benchmark_v1

.\.venv\Scripts\python.exe -m pytest tests/test_phase05_evaluation.py -q
```

When validated labels exist, the same evaluation command computes independent image error, meter error only for verified dimensions, structural coverage, confidence/error pairs, cut metrics for completed ranges, evidence-backed failure counts, field overlays, error vectors, projected field models, and error-over-time plots.
