# Ball Detection Failure Analysis

## Scope and claim boundary

The interactive reconstruction covers source frames 0–249. The known penalty-spot branch occurs later in the same 750-frame source, mainly at frames 600–737, so it is audited separately and is not described as a failure inside the 10-second viewer clip. No independent human reference labels have been supplied. Consequently, precision, recall, localization error, and independently confirmed false-positive counts are unavailable.

## Detector and production path

- `yolo11m_football` emits raw `ball` candidates in `outputs/sample_match/detections/detections.jsonl`.
- Production `BallTracker` selects the highest-confidence candidate at initialization, then associates candidates to a decayed image-space velocity prediction within a pixel-distance gate.
- The production tracker does not use pitch-marking geometry or camera-motion compensation. It extrapolates up to ten missed frames and correctly marks those records as predicted, but uses confidence `0.5` for predictions regardless of prediction age.
- The scenario is subsequently projected through per-frame homographies. The export distinguishes observed, inferred, and missing samples, but those state labels do not prove that detector-backed observations are correct.

## Penalty-spot mechanism

The detector assigns the `ball` class to a small, round, high-contrast white image region. A penalty spot shares those local visual properties. When the real ball is missed, the original single-track association can reset or reacquire the static marking because the production tracker has no field-marking model. Per-frame camera motion makes a static field feature move in image pixels, so image-space motion alone is insufficient.

The existing full-source audit flags 13 candidates near canonical pitch markings and rejects 24 candidates using combined temporal and geometric evidence. Eight frames previously exported as observed were rejected by that experiment: 600, 627, 632, 661, 662, 666, 668, and 737. These are **algorithmic suspects, not independently confirmed false positives**. Frames 600, 627, 661, and 737 are particularly strong penalty-spot candidates because they project within 2.01 m of the right penalty spot while requiring 20–42 m branch jumps.

## Ten-second scenario findings

The new experimental pass retains every rejected alternative instead of hiding it. Within frames 0–249 it rejects seven candidates:

- Four hard kinematic alternatives at frames 4, 71, 91, and 106, implying 83–1,130 m/s relative to the active branch.
- Three multi-candidate alternatives at frames 199, 203, and 218 that lose the association score but remain reviewable.
- No canonical penalty-spot candidate is found in this 10-second interval.

These seven records use the required `REJECTED_FALSE_POSITIVE` state in the experimental schema, but the name denotes a pipeline decision, not a human-confirmed label.

## Review evidence

- `outputs/validation/cv_reliability/manual_review_queue.json` contains 40 unlabeled representative frames.
- `outputs/validation/cv_reliability/visuals/manual_review_contact_sheet.jpg` shows candidate boxes without inserting model predictions into the human-reference field.
- Human review status at generation time: 0 complete, 40 pending.

## Data-quality assessment

| Finding | Evidence | Risk | Severity / confidence |
|---|---|---|---|
| Detector observations are not ground truth | No independent labels; 204 original observed frames | Smooth playback can conceal wrong detections | High / high |
| Penalty spot is a repeatable detector attractor in the full source | 13 marking suspects; reset branch near `(41.5, 0)` | False tactical ball location | High / medium until human review |
| Source lineage is preserved | Detection ID, confidence, bbox, homography status, rejection reasons | Enables audit and rollback | Positive control / high |
| Ten-second clip has no penalty-spot event | No candidate projects near a canonical penalty spot | Prevents overgeneralizing the later failure | Medium / high |

