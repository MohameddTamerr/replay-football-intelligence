# RE:PLAY Phase 0 — Calibration Failure Analysis

## Executive finding

The available evidence does **not** support one proven root cause for all videos. It does support several concrete failure mechanisms and an evaluation gap: structurally valid, low self-fit homographies can still be semantically wrong, temporally discontinuous, or inaccurate in pitch coordinates. Existing validation generally measures solver consistency and heuristic line agreement, not independent geometric truth.

## Pipeline by stage

1. **Pitch segmentation.** The native calibrator thresholds green turf in HSV and white pixels near dilated turf. The learned backend does not segment the pitch; it predicts 32 keypoints. `compute_visible_line_metrics` repeats HSV/white extraction for independent-looking diagnostics, but shares image assumptions with the native method. DeepLabV3 is not implemented in the inspected source.
2. **White-line extraction.** `PitchLineCalibrator._extract_frame_lines` uses fixed thresholds and `HoughLinesP`. `temporal_pitch_tracker.extract_pitch_paint_diagnostics` adds morphology, local contrast, Hough reinforcement, and a distance transform. These are useful but have no semantic pitch-line classifier.
3. **Correspondence.** Learned keypoints are matched by array index to `CANONICAL_KEYPOINTS_M`. The heuristic path assumes the longest near-vertical segment is the halfway line and the extreme near-horizontal segments are touchlines. Both can produce coherent but incorrect correspondence sets.
4. **Homography.** The learned worker uses `cv2.findHomography(..., RANSAC, 10 px)` followed by an inlier-only unconstrained refit. The minimum is four inliers. The native and direct backends also use OpenCV homography estimation. No explicit normalized-DLT implementation was found.
5. **Camera parameters.** Only a planar 3×3 homography is estimated. Intrinsics, distortion, rotation, translation, camera height, and PnP/decomposition are not produced.
6. **Temporal stabilization.** The canonical runner samples and optionally linearly interpolates homography matrix coefficients. Reconstruction repeats interpolation/nearest hold. Experimental code tracks pitch anchors via optical flow, gates detector updates, and resets at supplied cuts. A separate continuous tracker propagates one initial solution and periodically refines lines, but has no internal camera-cut reset or periodic learned re-detection unless explicit keyframe overrides are supplied.
7. **Confidence.** Learned confidence is a weighted function of inlier count and residual on the same inliers used to fit. Native confidence combines turf ratio, line count, pitch span, and overlap. These scores are heuristics, not probabilities calibrated on correct/incorrect labels.
8. **Failure handling.** Frame calibrators return structured failure reasons. The experimental temporal state machine supports SEARCHING, HOLD, REACQUIRE, UNKNOWN, and cut reset. Other paths may interpolate or retain a previous valid matrix, which improves coverage but can hide measurement failure.

## Evidence-backed failure risks

### 1. Self-fit can certify the wrong geometry

`external/pitch_calibration_worker.py` evaluates reprojection only on RANSAC inliers used to estimate/refine the homography. `HomographyValidator` receives that same residual. Therefore a low residual proves internal consistency with predicted keypoints, not correctness against independently annotated pitch landmarks.

The persisted learned sample artifact has 63/63 structurally valid records and median fitted residual 2.57 px, yet its independent line-distance summary is 7.51 px median and 25.86 px visible-line p90. This is evidence that success/residual and line agreement are materially different signals; it is not ground-truth error.

### 2. Four-point and semantic-degeneracy exposure

The worker accepts four inliers and does not test the spatial span or non-collinearity of the accepted canonical points before `findHomography`. The newer `solve_robust_pitch_homography` experimental helper does add span and collinearity guards, confirming that this risk is recognized but not present in the canonical learned worker.

### 3. Invalid temporal operations are possible

`CalibrationSequenceRunner._interpolate_gaps` and `GameStateReconstructor.load_calibration_index` linearly interpolate raw homography entries. Projective transforms do not form a Euclidean vector space; entry-wise interpolation can create implausible intermediate cameras even when both endpoints are valid. The validator is run in reconstruction, but no independently observed landmarks validate the interpolated result.

### 4. Camera cuts are not universally enforced

The broadcast subsystem persists cut boundaries. `TemporalCalibrationRunner` can consume and reset on them. `TemporalPitchTracker`, however, has no cut input and can propagate optical flow across any adjacent frames. This is a direct architectural failure path for broadcast videos with shot changes.

### 5. Coverage can conceal stale or weak states

The continuous-ablation summary reports 100% `valid_frames` for `sample_match` and `known_true_replay`, including frames labeled `INSUFFICIENT_TRACKED_POINTS`. Validity means a matrix remained invertible, not that it stayed accurate. The run contains no independent per-frame ground truth, and no completed result for `broadcast_replay_test`; it cannot establish generalization or accuracy.

### 6. Artifact provenance is inconsistent

`outputs/validation/stage_02/calibration.json` contains `learned_yolo_pitch_baseline` records, while the generic `calibration_metrics.json` identifies `replay_pitch_line_baseline`; the matching learned runtime is in `calibration_metrics_baseline_b.json`. A consumer selecting files by generic name can combine predictions and metrics from different backends. Phase 0 reproduction uses the baseline-B metrics file to avoid this mismatch.

### 7. HSV/Hough evidence is vulnerable to scene content

Fixed HSV thresholds and broad dilation can include boards, kits, boundary paint, or highlights and can exclude shaded/occluded markings. Hough reinforcement has no pitch-model compatibility constraint. These are code-supported mechanisms; without annotations they remain plausible failure contributors, not proven causes of a particular bad frame.

## What the tests establish—and do not establish

The calibration suite covers exact/noisy synthetic homographies, matrix validity, coordinate transforms, failure codes, artifact persistence, state-machine behavior, timing, and comparison synchronization. This is useful implementation coverage.

It does not adequately measure real-video geometric accuracy:

- no completed per-frame landmark ground truth is present for the three test videos;
- no ground-position error distribution is computed;
- no real-video camera pose/intrinsic error is possible because pose is not estimated;
- line alignment depends on automatically thresholded paint rather than independent labels;
- temporal tests validate state transitions and guards, not drift against a known camera trajectory;
- the tracking “gold” file is an unapproved template with null user labels.

Accordingly, the Phase 0 persisted evaluation marks ground error, HOTA, IDF1, identity switches, fragmentation, and recall as unavailable.

## Phase 0 measured baseline

From `outputs/validation/phase0/sample_match/evaluation.json`, generated from existing artifacts:

- calibration records: 63; structurally valid: 63; structural success rate: 1.0;
- fitted self-residual: median 2.57 px, p95 3.878 px;
- inter-sample projected-anchor motion: median 41.46 px, p95 183.80 px across 12-frame sample gaps; this combines camera motion and estimator error;
- tracking frames: 750; observations: 24,262; tracker IDs: 192;
- predicted-observation ratio: 0.2454;
- image-step review triggers above 100 px: 12;
- calibration ground-position error and all identity/detection accuracy metrics: unavailable.

These values are diagnostics, not accuracy claims.

## Highest-priority corrective action

Create and freeze a small, independently annotated calibration benchmark before replacing algorithms: landmark correspondences on every selected keyframe, camera-cut labels, visible-pitch masks, and a held-out stadium/video split. Then make every calibration strategy emit per-frame source state and evaluate ground-position error plus cut reacquisition. This converts current hypotheses into falsifiable evidence.
