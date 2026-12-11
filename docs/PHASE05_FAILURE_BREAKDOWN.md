# RE:PLAY Phase 0.5 — Failure Breakdown

## Confirmed failures

None are independently confirmed yet. The persisted `failure_cases.json` is empty and marked unavailable because no validated human annotation contains an evidence-backed classification.

## Supported weaknesses awaiting measurement

| Mechanism | Code evidence | Measurement needed |
|---|---|---|
| Wrong semantic correspondence can self-fit | Learned worker maps model output by fixed index and measures residual on fit inliers | Independent semantic landmarks and overlays |
| Degenerate four-point support | Canonical worker accepts four inliers without explicit 2D span guard | Landmark layout and inlier geometry per failed frame |
| Homography interpolation artifacts | Sparse runner and reconstruction interpolate raw matrix entries | Dense labels between detector frames |
| Propagation across camera cuts | Continuous tracker has no cut input; cut-aware behavior exists only in experimental runner | Independent cuts and per-frame error around each cut |
| Stale state reuse | Reconstruction may hold nearest/previous calibration with reduced confidence | Source-state persistence plus dense accuracy |
| Pitch-dimension mismatch | All sources currently inherit nominal 105×68 m dimensions | Verified stadium pitch measurements |
| Segmentation contamination | Native/diagnostic line extraction uses HSV masks, dilation, morphology, and Hough | Human line masks or reviewed failure overlays |
| Confidence miscalibration | Score derives from inliers/self-fit or heuristic image evidence | Independent error versus confidence pairs |

These are candidates, not conclusions about particular frames.

## Classification protocol

Allowed confirmed categories are:

- `wrong_semantic_correspondences`
- `insufficient_landmarks`
- `degenerate_geometry`
- `incorrect_homography`
- `camera_cut_propagation`
- `temporal_interpolation_artifact`
- `stale_calibration_state`
- `incorrect_pitch_dimensions`
- `segmentation_contamination`
- `unknown_cause`

Each case must identify source, frame, annotation version, prediction artifact hash, error measurements, visible evidence, and a concise explanation. If multiple mechanisms remain plausible, classify `unknown_cause` and list hypotheses separately.

## Diagnostic interpretation

- Large image reprojection error with low self-fit residual supports a correspondence/model failure but does not by itself distinguish semantic mismatch from bad keypoint localization.
- A jump exactly at a verified cut with a carried source state supports cut propagation.
- Error increasing between observed calibration frames while a state is interpolated/propagated supports a temporal artifact only if real camera motion is accounted for by independent landmark positions.
- High error shared consistently by all landmarks may indicate wrong dimensions or global homography error; source dimensions must be verified before choosing between them.
- White-mask disagreement alone cannot confirm segmentation contamination because the mask is not independent truth.
