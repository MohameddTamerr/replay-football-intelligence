# CV 4.1 Calibration Improvements

## Implemented

- Continuous reconstruction now records source `calibration_mode/status` as upstream provenance even when the matrix is not embedded in GameState v2.
- Matrix serialization is measured separately under `calibration_matrix_embedded` and in the calibration timeline, avoiding the false `UNAVAILABLE` inference.
- The output semantics explicitly warn that accepted mode and matrix presence do not establish independent world-coordinate accuracy.
- Format revision was bumped to invalidate stale resumed chunks.
- Added an isolated CV41 frame audit, source-hash-checked segment join, visual overlays with explicit missing-evidence labels, and synthetic coordinate checks.

## Intentionally not changed

No detector, tracking, identity, calibration model, calibration default, interpolation threshold, renderer, or source game-state artifact was changed. No temporal fallback or threshold relaxation was added. The frame audit uses the existing production interpolation policy only to describe the accepted upstream mapping on this single-shot sample; it is not a new calibration model.

## Measured effect

On the same 750-row input, old CV40 materialization reported 750 `UNAVAILABLE`. CV41 reports 63 `DIRECT`, 682 `INTERPOLATED`, 5 `HELD`, and separately `NOT_EMBEDDED: 750`. That is a diagnostic correction; calibration accuracy is unchanged and unverified.
