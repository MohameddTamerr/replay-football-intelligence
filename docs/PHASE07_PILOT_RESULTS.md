# Phase 0.7 — Five-Frame Pilot Results

## Scope

The pilot used only five Phase 0.6 development frames:

| Frame | Condition | Raw suggestions ≥ 0.50 |
|---:|---|---:|
| 0 | easy representative; halfway line and center circle | 10 |
| 110 | high camera-motion proxy | 6 |
| 185 | tighter/partial vertical pitch coverage | 11 |
| 340 | mid-clip representative after camera motion | 8 |
| 590 | weak-marking-visibility stress frame | 15 |

All five frames received suggestions. Total suggestions: **50**. All 50 passed structural semantic validity: catalog ID, unique ID per frame, score threshold, and image bounds. This is not a correctness measurement. Across five frames, 95 of the 145 possible catalog slots had no suggestion; invisible landmarks should normally remain absent, and the model cannot emit the center spot.

## Runtime and memory

- Device used: CPU (`torch 2.14.1+cpu` in the isolated environment).
- Batch wall time: **14.220365 s**.
- Worker time including model load and warmup: **13.397 s**.
- Mean wall time: **2.844073 s/frame** for this five-frame process.
- Peak measured process-tree RSS: **1,195,749,376 bytes** (about 1.11 GiB).
- Peak GPU memory: unavailable because the selected runtime is CPU-only.
- Second identical invocation: cache hit; no repeated inference.

The timing includes one-time process/model initialization and should not be interpreted as steady-state GPU throughput.

## Visual sanity review

The generated contact sheet shows suggestions aligned with several visible halfway-line, center-circle, boundary, penalty-area, and goal-area markings. It also demonstrates why human review is mandatory: high raw scores can be saturated and semantic/location correctness has not been measured against independent labels.

## Unavailable metrics

- point localization error;
- semantic precision and recall;
- visible-landmark recall;
- accept/correct/reject rates and time saved;
- calibration improvement from reviewed points;
- GPU inference time and peak VRAM;
- generalization to fixed/wide-angle club footage;
- held-out test performance.

These require human-reviewed or fully manual reference annotations. No Phase 0.6 ground-truth point was written by the pilot.

## Artifacts

- `outputs/validation/phase07/suggestions/sample_match_pilot_suggestions.json`
- `outputs/validation/phase07/review/sample_match_pilot_review.json`
- `outputs/validation/phase07/pilot/pilot_results.json`
- `outputs/validation/phase07/pilot/suggestion_contact_sheet.jpg`

## Next gate

Review these 50 suggestions in the assisted UI, record accept/correct/reject outcomes, and independently annotate at least one or two of the same frames without suggestions. Compare review time, semantic precision/recall, and point error. Do not expand to all 20 frames or the held-out split until that pilot establishes useful and trustworthy acceleration.

