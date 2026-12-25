# RE:PLAY Phase 0.5 — Next Steps and Decision Gate

## Current decision

There is not enough independent evidence to select among:

- A. improving the current implementation;
- B. introducing a new learned semantic keypoint/line system;
- C. building a hybrid system.

The current system already uses learned semantic keypoints, so option B is not a cleanly distinct future direction unless it means a separately evaluated model or semantic line detector. Architectural preference is not evidence.

## Required measurements before selection

1. Complete and adjudicate the development landmarks.
2. Verify source pitch dimensions or explicitly restrict reporting to pixel reprojection error.
3. Preregister geometric pass thresholds on development data only.
4. Complete at least one dense cut-review range and dense landmarks around every cut in that range.
5. Evaluate sparse observed, interpolated, and experimental propagated calibration separately on identical frames.
6. Freeze configuration, then evaluate validation and held-out test sources once.
7. Add at least one licensed fixed-camera source before making a dual-camera recommendation.

## Evidence-driven selection rule

- Choose **A** if the learned measurements are usually accurate and failures concentrate in gating, interpolation, confidence, or cut handling.
- Choose **B** only if independent annotations show that the current keypoint/line observations themselves fail systematically and a candidate learned alternative wins on frozen validation data.
- Choose **C** if keypoints and semantic lines have complementary failure modes and a preregistered fusion strategy improves held-out accuracy, coverage, and cut reacquisition without unacceptable runtime.

## Next engineering change

The immediate engineering change is not a calibrator replacement. It is to complete the independent development annotation set and wire per-frame calibration provenance (`observed`, `propagated`, `interpolated`, `held`, `reacquired`) into the evaluated artifact. Without that provenance, temporal comparisons cannot isolate measurement error from propagation behavior.

## Final assessment status

1. **Current geometric accuracy:** unavailable; no completed independent landmarks.
2. **Self-fit versus ground error:** unavailable; self-fit exists, ground error does not.
3. **Largest-error frames:** unavailable; candidate review frames are not error labels.
4. **Causes:** none confirmed; code-supported hypotheses are documented separately.
5. **Temporal improvement/worsening:** unavailable without identical-frame independent labels.
6. **Camera-cut correctness:** unavailable; detector predictions exist but independent cut labels do not.
7. **Confidence reliability:** unavailable; no confidence/error pairs.
8. **Preserve:** calibration adapters, pitch model, structured results/failures, artifact hashes, cut detector, experimental temporal alternatives, and visualizers.
9. **Evidence-supported weaknesses:** non-independent residual/validity, raw homography interpolation, incomplete cut integration, uncalibrated confidence, nominal unverified dimensions, and inconsistent artifact naming/provenance.
10. **Next change:** complete independent annotations and per-frame provenance, then make the strategy choice from frozen-set measurements.
