# Phase 0.8 AI Calibration Implementation

## Status

Implemented as an optional experimental backend. It is not registered as the production default and does not replace any existing calibration implementation. The checkpoint remains subject to AGPL-3.0 review.

## Repository audit

- Homographies: `OpenCVHomographyCalibrator` uses `cv2.findHomography`; `PitchLineCalibrator` derives five geometry correspondences; `LearnedPitchCalibrator` consumes the isolated YOLO worker output.
- Normalized DLT: no explicit repository implementation was found. Phase 0.8 adds a private Hartley-normalized DLT used only to refine RANSAC inliers.
- Robust estimation: OpenCV RANSAC existed in the OpenCV backend and `temporal_pitch_tracker.solve_robust_pitch_homography`; Phase 0.8 uses OpenCV RANSAC plus normalized-DLT refinement.
- Coordinates: `PitchModel` is centre-origin, metres, X along 105 m length and Y across 68 m width. These dimensions are canonical assumptions and are not verified for `sample_match`.
- Semantics: the 29-item `PitchModel` landmark catalog and Phase 0.7 28-of-32 mapping are reused. The model has no centre-spot output.
- Camera model: current stable contracts are planar image↔pitch homographies. Temporal code tracks image-space anchors; no generally applicable physical PTZ parameter solver is in the production path.
- Confidence: existing backends expose heuristic scalar confidence. Phase 0.8 deliberately emits `confidence=0` and separate diagnostics because no calibration curve relates scores to independent error.
- Cuts: broadcast cut artifacts and Phase 0.5/0.6 cut evaluation exist. The new independent-frame pilot does not maintain temporal state.
- Temporal code: `TemporalPitchTracker` uses optical flow, keyframe redetection and bounded line refinement. `sequence_runner` also has raw matrix interpolation; Phase 0.8 does not use it.
- Evaluation: Phase 0.5/0.6 evaluates only validated independent annotations. The current file has 20 frames, zero validated frames and five draft landmarks, so real accuracy is unavailable.

## Implemented path

`YoloSemanticCalibrator` validates the required fields, rejects unsupported/duplicate/invisible/non-finite/out-of-frame/invalid-score observations, requires at least six exact correspondences, checks spatial diversity, applies RANSAC, refines inliers with normalized DLT, calculates both transforms, checks numerical/geometric validity, and measures projected-paint alignment independently from fitted semantic points.

The Phase 0.7 cache predates the strict record schema. `adapt_phase07_suggestions` explicitly adds its known visibility/model metadata before strict validation; the core validator itself does not silently accept missing fields.

Circle policy:

- `center_circle_top` and `center_circle_bottom` are used as fixed physical intersections between the halfway line and centre circle.
- `center_circle_left` and `center_circle_right` are excluded. They are smooth-curve apex labels without a painted intersection and could be interpreted as projected ellipse extrema or approximate visual points.

Left/right absolute pitch identity is reported as model-assigned and not externally verified. It is not silently claimed to be resolved.

The hybrid implementation is real but experimental: it initializes from an accepted semantic homography and calls the existing bounded white-line alignment optimizer. It accepts the update only when the line objective improves and the canonical validator still passes.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\run_phase08_calibration_experiment.py `
  --manifest outputs\validation\phase06\annotation_queue_v1\annotation_manifest.json `
  --annotations outputs\validation\phase06\annotation_queue_v1\ground_truth_annotations.json `
  --suggestions outputs\validation\phase07\suggestions\sample_match_pilot_suggestions.json `
  --output-dir outputs\validation\phase08

.\.venv\Scripts\python.exe -m pytest tests\test_yolo_semantic_calibrator.py -q
.\.venv\Scripts\python.exe -m pytest -q
```

