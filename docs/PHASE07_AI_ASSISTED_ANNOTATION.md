# Phase 0.7 — AI-Assisted Pitch Annotation

## Implemented outcome

RE:PLAY now has an optional AI-assistance path that proposes semantic pitch landmarks without changing the calibration pipeline or treating predictions as ground truth.

```text
local YOLO pose model -> raw suggestion cache -> explicit human decision
                                             -> accepted/corrected final annotation
                                             -> rejected review record only
```

The manual annotation workflow remains available when `--suggestions` and `--review-decisions` are omitted.

## Predictor contract

`replay/calibration/landmark_predictor.py` defines `PitchLandmarkPredictor` and the local `YoloPitchLandmarkPredictor` adapter. The adapter invokes the existing isolated worker and 140,147,688-byte YOLOv8x-pose checkpoint rather than duplicating inference code.

The local checkpoint emits 32 indexed points. Four indices are helper samples on the penalty-box front lines rather than painted-line intersections, so they are deliberately excluded. The remaining 28 map exactly to the Phase 0.6 29-point catalog. The center spot is the one catalog point that this model cannot emit.

Every suggestion contains:

- stable suggestion and semantic landmark IDs;
- original-resolution image coordinates;
- raw model keypoint score, explicitly marked as **not a calibrated correctness probability**;
- model identifier, keypoint index, and weights SHA-256;
- `pending` review status.

Absent, low-score, zero-coordinate, out-of-image, unsupported, and duplicate outputs are omitted. The default raw-score threshold is 0.50 and can be changed without altering the meaning of the score.

Batch inference is capped at five frames by the Phase 0.7 pilot CLI. The exact video hash, model hash, selected frames, threshold, and requested device form the cache key. A matching cache prevents repeated inference.

## Human-review interface

The existing Tk interface now optionally displays pending AI suggestions as magenta crosses. Human annotations remain green/amber. The reviewer can:

- filter by raw score;
- select one or several inspected suggestions;
- accept selected suggestions;
- enter correction mode and click a corrected location;
- reject selected suggestions;
- see generated, accepted, corrected, rejected, and validated-frame counts.

Accept/correct/reject requires an annotator name and an explicit “I inspected” confirmation. Accepting or correcting a suggestion creates or updates a draft annotation but does **not** validate the frame. The existing frame-validation checkbox and QC checks still apply.

## Storage and benchmark protection

| Data | Location | Evaluation role |
|---|---|---|
| Raw model output | `outputs/validation/phase07/suggestions/` | Never ground truth |
| Human decisions | `outputs/validation/phase07/review/` | Audit trail |
| Accepted/corrected final points | Phase 0.6 `ground_truth_annotations.json` | Eligible only after frame validation |
| Pilot diagnostics | `outputs/validation/phase07/pilot/` | Development evidence only |

Unreviewed suggestions are never copied to annotations. Rejected suggestions never become annotations. Accepted/corrected points retain the model score and model hash plus reviewer identity and `human_inspected=true`. AI-assisted validated frames are marked `assistance_mode=ai_assisted`.

Because the chosen detector is also related to the learned calibration backend under evaluation, assisted annotations are not fully model-independent. Highest-confidence evaluation must preserve a small fully manual or independently adjudicated subset, and the held-out split must not be used for detector tuning.

## Commands

Generate the five-frame pilot:

```powershell
.\.venv\Scripts\python.exe scripts\run_landmark_suggestions.py --manifest outputs\validation\phase06\annotation_queue_v1\annotation_manifest.json --source-id sample_match --frame-ids 0,110,185,340,590 --output outputs\validation\phase07\suggestions\sample_match_pilot_suggestions.json --review-output outputs\validation\phase07\review\sample_match_pilot_review.json --pilot-report outputs\validation\phase07\pilot\pilot_results.json --device cpu --raw-score-threshold 0.50
```

Launch assisted review:

```powershell
.\.venv\Scripts\python.exe scripts\phase05_annotation_tool.py --manifest outputs\validation\phase06\annotation_queue_v1\annotation_manifest.json --annotations outputs\validation\phase06\annotation_queue_v1\ground_truth_annotations.json --source-id sample_match --suggestions outputs\validation\phase07\suggestions\sample_match_pilot_suggestions.json --review-decisions outputs\validation\phase07\review\sample_match_pilot_review.json
```

Launch fully manual review by omitting the final two arguments.

## Production boundary

This is an optional annotation adapter only. It does not replace HSV/Hough observations, homography estimation, validation, or temporal tracking. Production integration should be considered only after independent point-level recall/error evaluation, calibration impact evaluation, camera-condition breakdowns, latency/memory testing on the deployment GPU, and license review.

