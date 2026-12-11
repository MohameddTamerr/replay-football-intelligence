# RE:PLAY Stage Change Log

## 2026-10-16 — Project audit documentation

Stage: Cross-cutting documentation and quality assurance  
File: `docs/REPLAY_COMPLETE_PROJECT_HANDOFF.md`, `docs/STAGE_CHANGELOG.md`  
Problem: The repository had substantial code, outputs and roadmap documentation, but no single source-traced handoff that distinguishes implemented work, historical artifact claims, and unvalidated capability.  
Root cause: Development evolved through stages and generated artifacts, while the planned architecture and current source diverged.  
Modification: Added source- and artifact-based project handoff, stage ownership map, video inventory, evidence limits, reproducibility guidance, and identity-engine integration plan.  
Expected effect: Future engineers can locate responsibility, avoid treating roadmap stages as implementation, and establish reproducible baselines.  
Tests performed: Source inventory, Git status/history inspection, model inventory, three video metadata probes, validation-manifest inspection; `test_tracking.py` (29 passed), `test_calibration_sequence.py` (4 passed), and `test_identity.py` (23 passed). Broader grouped pytest runs detached before an aggregate summary.  
Observed result: Three readable local videos were verified; no annotations were found; source implementation exists through Stage 11, while Stages 12–16 are absent.  
Regression status: Documentation-only; no implementation or generated result was changed.  
Remaining concerns: Existing dirty working tree and mutable historic outputs require reconciliation before a release baseline.

## Existing uncommitted implementation changes (not modified by this audit)

Stage: 2, 4, 5, 6 and CLI/test integration  
Files: See `git status --short` at audit start, especially `replay/calibration/*`, `replay/tracking/*`, `replay/identity/*`, `replay/gamestate/*`, `replay/cli.py`, `tests/test_tracking.py`, new `replay/live/*`, and scripts/output directories.  
Problem/root cause/modification: Not attributed here because they predated this audit and are user working-tree changes.  
Expected effect/Tests/Observed result: Must be determined by a dedicated diff review and fresh multi-video regression run.  
Regression status: Unknown.  
Remaining concerns: Do not reset or overwrite these changes; commit or patch-stack them before mixing further implementation fixes.

## 2026-10-16 — Stage 5b roster-backed identity fusion

Stage: 5b — Intelligent Player Identity Engine  
File: `replay/identity/stage5b.py`, `replay/identity/__init__.py`, `tests/test_stage5b_identity.py`, `scripts/run_stage5b_evaluation.py`, `docs/STAGE_5B_IMPLEMENTATION_REPORT.md`  
Problem: Stage 5 provided anonymous temporal labels and jersey/team evidence but no roster-backed player identity contract.  
Root cause: Roster data, availability/substitution intervals, and an identity-level mutual exclusion layer were absent.  
Modification: Added optional, non-destructive roster association with hard team/jersey/availability gates, evidence-state output, temporal overlap exclusion, optional ReID support, and isolated per-video evaluation summaries.  
Expected effect: Real identities are only emitted where roster evidence supports them; unknown evidence remains null without changing tracker IDs.  
Tests performed: `tests/test_stage5b_identity.py tests/test_identity.py tests/test_tracking.py -q` → 62 passed. Three-video evaluator ran against supplied videos.  
Observed result: `sample_match` generated 164 unknown assignments without a roster; `known_true_replay` and `broadcast_replay_test` were explicitly blocked for absent matching Stage 4/5 artifacts.  
Regression status: Focused identity/tracking regression passed; no detection, tracking, ball, calibration, or existing Stage 5 artifact was changed.  
Remaining concerns: Synthetic roster tests establish behavior, not real-world recognition accuracy; integrate actual roster/substitution and annotated validation data before deployment.

## 2026-10-16 — Stage 5b artifact recovery and full supplied-video validation

Stage: 5b integration / Stage 5 input adapter  
File: `scripts/run_stage5b_evaluation.py`, `scripts/recover_stage5_inputs.py`, `tests/test_stage5b_identity.py`, `tests/fixtures/stage5b_synthetic_roster.json`, `docs/STAGE_5B_FULL_VALIDATION_REPORT.md`  
Problem: Stage 5b wrongly reported two videos blocked because its evaluator hard-coded sample-match paths, while compatible upstream outputs existed. Broadcast had only a wrapped combined tracking slice.  
Root cause: Artifact discovery was not match-keyed; the combined validation JSONL differed from the legacy Stage 5 frame/box representation.  
Modification: Added match-keyed discovery and an isolated adapter that copies combined tracking observations, inherits wrapper metadata, normalizes list boxes, and derives tracklet spans. Ran existing Stage 5 only into the new validation directory. Added an explicitly synthetic roster fixture.  
Expected effect: All supplied videos can be evaluated without touching previous artifacts or inventing identities.  
Tests performed: `tests/test_stage5b_identity.py tests/test_identity.py tests/test_tracking.py -q` → 63 passed; Stage 5b evaluation completed for all three videos; isolated broadcast Stage 5 recovery completed.  
Observed result: No-roster runs produced 164, 120, and 27 unknown human-track identities for sample, known-true, and recovered broadcast slice respectively. Controlled synthetic roster test produced one confirmed synthetic match only.  
Regression status: No shared pipeline interface changed; focused Stage 5/5b/tracking regression passed.  
Remaining concerns: Broadcast validation represents only 189 recovered frames, no true roster or annotations are available, and current Stage 6 deliberately does not consume Stage 5b identities.

## 2026-10-16 — Stage 5b real-identity evaluation infrastructure

Stage: 5 / 5b identity evaluation  
File: `replay/identity/evaluation.py`, `replay/identity/__init__.py`, `scripts/prepare_stage5b_real_identity_review.py`, `tests/test_identity_evaluation.py`, `docs/STAGE_5B_REAL_IDENTITY_EVALUATION.md`  
Problem: Stage 5b had no human-ground-truth contract, so OCR/identity metrics could be accidentally inferred from model output.  
Root cause: The repository contains OCR evidence but no verified real roster or player annotations.  
Modification: Added typed, human-only labels; metric gating; per-video OCR evidence inventories; and blank review templates with crop/frame references.  
Expected effect: Human review can establish valid metric denominators without model predictions being treated as truth.  
Tests performed: review export across all three videos; `tests/test_identity_evaluation.py tests/test_stage5b_identity.py tests/test_identity.py tests/test_tracking.py -q` → 63 passed.  
Observed result: OCR candidate evidence is sparse/ambiguous (sample 34 candidate tracks, known-true 4, recovered broadcast slice 6); all real accuracy metrics remain unavailable.  
Regression status: No tracking, calibration, ball, Stage 5 OCR, or Stage 5b fusion algorithm changed.  
Remaining concerns: Requires a verified roster and reviewed annotations; recovered broadcast evidence covers only a 189-frame slice.

## 2026-10-16 — Stage 5b human review packages and annotation validation

Stage: 5 / 5b identity evaluation tooling  
File: `replay/identity/evaluation.py`, `replay/identity/__init__.py`, `scripts/prepare_stage5b_real_identity_review.py`, `tests/test_identity_evaluation.py`, `docs/STAGE_5B_HUMAN_REVIEW_REPORT.md`  
Problem: Existing real-identity evaluation exported evidence inventories but did not provide human-reviewable crops, original frame context, or a compact annotation interface.  
Root cause: OCR evidence and templates existed separately; no verified human labels or match roster exists.  
Modification: Added stratified static review packages with copied crops, source-frame context, a local HTML annotation/download interface, explicit human team/occlusion/uncertainty fields, and schema/reference/duplicate validation.  
Expected effect: Reviewers can create unknown-safe, schema-valid labels without predictions becoming ground truth.  
Tests performed: Generated all three packages; `tests/test_identity_evaluation.py tests/test_stage5b_identity.py tests/test_identity.py tests/test_tracking.py -q` → 65 passed.  
Observed result: Packages contain 50/132 sample, 9/17 known-true, and 25/68 broadcast track/crop examples. No human annotations were provided, so real metrics remain blocked.  
Regression status: No identity inference, OCR, tracking, calibration, detection, or ball algorithms changed.  
Remaining concerns: Upstream did not retain crops for every silent track; broadcast review is only the recovered 189-frame slice; a match-provenanced roster and human review are still required.
