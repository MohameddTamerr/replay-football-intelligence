# RE:PLAY CV 4.0 — Interim Recommendations

## What is implemented in this increment

1. Repository and dataset audit with a reproducible hashed source inventory.
2. Additive experimental broadcast sidecar with separate `scene_category` and `tracking_suitability` axes. Fine categories remain UNKNOWN when legacy features cannot establish them.
3. Source video SHA-256/source IDs on CV 4.0 sidecar segments; the existing hash-frozen broadcast core stays unchanged.
4. Optional source-time-preserving broadcast filtering in the continuous runner; unsuitable/uncovered rows remain explicit and their detections are withheld, never compressed into a continuous sequence. Sidecar/source-hash mismatches are rejected.
5. Regression tests for scene/suitability separation, source provenance, exclusions, time continuity, boundaries, and ball reacquisition.
6. An 18-item stratified human-review queue plus contact sheet; predictions remain separate and all decisions are blank/UNREVIEWED.

## Still open

- No independent fine-grained scene labels; correct exclusion counts and false exclusion counts are unavailable.
- The review queue is prepared but not adjudicated; no scene precision/recall is reported.
- The three-source Stage B cut/feature runs are feasibility outputs only: replay matching was mocked on 30/85 seconds and skipped on 190.56 seconds; none is human reviewed.
- No independently adjudicated cross-cut or re-entry player identity set; verified identity count is unavailable.
- Jersey OCR gain is unavailable; jersey review is incomplete.
- Detection accuracy, HOTA/IDF1, calibration meter error, and multi-match ball accuracy are unavailable without matching ground truth.
- A complete 60-second upstream detector + tracker + calibration + game-state run remains unproduced. Existing complete sample game state is 30 seconds; 85-second raw detection/tracking does not include matched full-span calibrated game state.
- The old 190.56-second broadcast run's replay-matching stage consumed about 81 minutes and used unverified replay candidates; bounded cached inference and review are required before rerunning it.
- Cross-match/stadium generalization and low-quality/resolution failure slices remain unresolved.

## Decision

Keep production detection/tracking/calibration defaults and all prior outputs frozen. Continue Stage B with a stratified human-reviewed broadcast scene set and a bounded, source-hashed manifest run. Then verify shot-local tracker/calibration resets, evaluate identity proposals on reviewed examples, and only attempt 60-second reconstruction after full-duration upstream inputs are available. Do not make universal accuracy or readiness claims from the present single-source artifacts.
