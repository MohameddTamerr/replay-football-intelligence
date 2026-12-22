# RE:PLAY — Stage 5b Human Review and Ground-Truth Validation

## Review packages

The static, offline review packages are under `outputs/validation/stage5b_human_review_20261016/`:

| Video | Tracks sampled | Crop examples | Package contents |
|---|---:|---:|---|
| `sample_match.mp4` | 50 | 132 | `review.html`, `review_manifest.json`, `annotations.template.json`, copied crop and full-frame assets |
| `known_true_replay.mp4` | 9 | 17 | same; only nine upstream tracks retained reviewable OCR/candidate crops |
| `broadcast_replay_test.mp4` | 25 | 68 | same; source is the existing recovered 189-frame Stage 5 slice |

Open each local `review.html` alongside its `review_manifest.json`. The page groups up to three crops from a track, shows a contextual original video frame, separates amber model context from blank human fields, and downloads schema-compatible annotation JSON. It does not submit data anywhere or modify Stage 5/5b artifacts.

## Sampling method and limits

Tracks were stratified to retain OCR disagreements, number candidates, and no-OCR cases where upstream retained a reviewable crop. Per track, at most three temporally separated samples are ranked by existing crop quality, image sharpness, back-facing orientation, OCR candidate availability, disagreement, and camera-cut adjacency when a cut flag is available. Full-frame images are extracted at the leading selected sample.

This is a review sample, not a player census. The existing cut file contained no usable cut flags for these packages. More importantly, Stage 5 did not retain a candidate crop/frame for every anonymous track, so silent tracks without a retained crop cannot be honestly reconstructed here. `known_true_replay` is particularly sparse (nine reviewable tracks despite 120 upstream human tracklets). The broadcast package remains restricted to its recovered slice.

## Annotation instructions and schema

Reviewers should enter a verified team only when visually or provenance-confirmed; enter a jersey only when readable; use `unreadable`, `not_visible`, and blank identity fields otherwise. A verified player ID requires an approved match roster/substitution source. Record occlusion and uncertainty, add notes, and leave unknown values explicit. Model team, candidate number, OCR score, crop quality, and Stage 5b state are read-only review context—not labels.

`IdentityGroundTruthRecord` now carries `verified_team`, `occlusion_status`, and `annotation_uncertainty` with unknown-safe defaults. `validate_annotation_records` rejects malformed fields, invalid numbers, invalid video/frame/track references when supplied the package manifest, duplicates, and conflicting duplicate annotations. It retains the existing guard that a readable number and verified identity require their corresponding human values.

## Evaluation status

No completed human annotations were supplied in this run. Therefore jersey accuracy/coverage, confirmed-identity precision/recall, false confirmations, identity persistence, and IDF1 remain **blocked**. Synthetic roster identities and OCR candidates remain excluded from real evaluation. Once annotations are returned, validate them against `review_manifest.json` references and run `evaluate_identity_labels`; it will calculate only metrics with human-established denominators.

## Regression and scope

Executed:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_stage5b_real_identity_review.py
.\.venv\Scripts\pytest.exe tests\test_identity_evaluation.py tests\test_stage5b_identity.py tests\test_identity.py tests\test_tracking.py -q
```

Result: **65 passed**. `compileall` also completed for the changed evaluation and export modules. `git diff --check` reported only pre-existing end-of-file whitespace in `replay/tracking/kalman.py` and `tests/test_tracking.py`.

Changed: `replay/identity/evaluation.py`, `replay/identity/__init__.py`, `scripts/prepare_stage5b_real_identity_review.py`, `tests/test_identity_evaluation.py`, this report, and `docs/STAGE_CHANGELOG.md`. No detection, tracking, OCR, calibration, ball tracking, or Stage 5b inference algorithm changed.

## Recommended next step

Have a reviewer complete a stratified subset containing clear backs, OCR disagreements, unreadable/occluded players, and known roster-backed identities. Obtain match-provenanced roster and substitution data before allowing any real identity confirmation. Use the resulting labels to evaluate conservative roster-plus-jersey behavior before considering OCR or fusion changes.
