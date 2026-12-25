# RE:PLAY — Pitch Calibration Improvement Report

## Evidence status

The requested continuous ablation did not complete and wrote no result JSON files under `outputs/validation/continuous_calibration_ablation_20261017/`. It therefore provides no valid before/after coverage, runtime, drift, reprojection, or refinement comparison for `sample_match`, `known_true_replay`, or `broadcast_replay_test`. No calibration-algorithm modification is justified from that absent evidence.

The earlier sparse artifacts in `outputs/validation/combined_best_pipeline/<video>/calibration.json` persist only ten raw sample homographies per video despite reporting aggregate coverage. They do not contain per-frame keypoints, confidence, correspondence counts, rejection reasons, propagated states, or per-frame homographies. Missing entries cannot be classified as inference failure, rejection, or non-persistence from those files alone.

## Confirmed implementation facts

`TemporalPitchTracker` initializes with YOLO keypoints and RANSAC, then propagates an accepted homography with optical-flow point correspondences. It periodically invokes `refine_homography_with_pitch_lines`; that function uses HSV turf segmentation, 11x11 close, brightness/saturation/local-contrast paint extraction, 2x2 open, and Hough reinforcement. It accepts a refinement only when the distance-transform objective improves and its visible shift/determinant guards pass.

The DIP renderer exposed the following evidence-supported risks, not measured regressions: the broad HSV turf mask can include green boundary/advertising regions, morphological closing can bridge small gaps, bright desaturated players/boards can meet the white-paint rule inside that mask, and Hough grouping has no pitch-semantic constraint. Conversely, shadow, occlusion, low local contrast, and broken markings can remove genuine line pixels before Hough. Hough evidence is used only by the refinement stage; YOLO/RANSAC remains the initialization route.

## Safe diagnostic changes

- `extract_pitch_paint_diagnostics` exposes exactly the existing turf, raw paint, morphology, Hough, and distance-transform intermediates. `extract_pitch_paint_evidence` keeps its original contract.
- A non-positive `refine_interval` disables the existing periodic refinement call only for an ablation run. Default behavior (`8`) is unchanged.
- `scripts/run_continuous_calibration_ablation.py` records both modes separately when the tracker completes. It must be rerun with enough memory/runtime before conclusions are drawn.

## What remains required

1. Complete the ablation and persist records incrementally, rather than only at end of process, so a resource interruption does not erase evidence.
2. Add per-frame tracker provenance: fresh YOLO/RANSAC, optical-flow propagated, line-refined, rejected, or unavailable; retain keypoints and gate diagnostics.
3. Evaluate adaptive/LAB masks, connected components, resolution-aware morphology, and pitch-model-compatible line filtering only against the same independent landmarks or reviewed overlays. Do not accept lower internal fitting error as accuracy proof.
4. Render continuous comparisons only from the persisted per-frame records and explicitly show unavailable/rejected states.

## Scope

No tracking, ball, OCR, or Stage 5b code changed. No claim of improved calibration accuracy is made.
