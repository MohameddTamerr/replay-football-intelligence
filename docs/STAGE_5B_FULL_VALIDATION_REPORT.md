# RE:PLAY — Stage 5b Full Integration and Real-Video Validation

**Run root:** `outputs/validation/stage5b_full_20261016/`  
**Scope:** Stage 5b and its input-artifact adapter only. Existing tracking, calibration, ball tracking, and Stage 5 algorithms were not changed.

## 1. Verified implementation overview

`replay/identity/stage5b.py` is an opt-in roster identity layer. It consumes Stage 4 tracklet spans and Stage 5 team/jersey records, retains the original `track_id`, and emits a separate nullable roster `player_id`. It uses compatibility gates for team, confident jersey conflicts, availability intervals, and temporal overlap. It emits `CONFIRMED`, `PROBABLE`, `UNCERTAIN`, or `UNKNOWN`; evidence scores are explicitly non-probabilistic.

The Stage 5b evaluator was verified to run with no roster: it produces `UNKNOWN` rather than inventing player names. Existing Stage 6 and replay readers remain unchanged, so Stage 5b is safely disabled by omission.

## 2. Artifact dependency analysis and recovery

Required Stage 5b inputs are `tracklets.json` (Stage 4) and `track_attributes.json` (Stage 5). The original evaluator incorrectly searched only the `sample_match` canonical paths.

| Video | Located inputs | Resolution |
|---|---|---|
| `sample_match.mp4` | `outputs/sample_match/tracking/tracklets.json`; `outputs/sample_match/identity/track_attributes.json` | canonical artifacts already present |
| `known_true_replay.mp4` | `outputs/known_true_replay/tracking/tracklets.json`; `outputs/known_true_replay/identity/track_attributes.json` | canonical artifacts already present; previous block was evaluator discovery defect |
| `broadcast_replay_test.mp4` | compatible `outputs/validation/combined_best_pipeline/broadcast_replay_test/tracks.jsonl` only | recovered isolated Stage 5-compatible input slice: 4,005 observations / 34 tracklets; then ran the existing Stage 5 pipeline into an isolated directory |

`scripts/recover_stage5_inputs.py` preserves the source tracking observations and derives only tracklet spans. Two source-contract differences were handled in that adapter: frame-level wrapper metadata missing from some inner ball records, and list-form ball boxes. Neither changed tracking data or algorithms. The recovered source is a 189-frame slice (frames 491–679), not the full 190.56-second video.

## 3. Three-video Stage 5b results

| Video | Upstream status | Stage 5b status | Unique human track IDs considered | Roster identities | Unknown | Conflicts/runtime failure |
|---|---|---:|---:|---:|---:|---|
| `sample_match.mp4` | canonical Stage 4/5 | completed, no roster | 164 | 0 | 164 | no Stage 5b conflict/failure |
| `known_true_replay.mp4` | canonical Stage 4/5 | completed, no roster | 120 | 0 | 120 | no Stage 5b conflict/failure |
| `broadcast_replay_test.mp4` | recovered Stage 4 slice + isolated recovered Stage 5 | completed, no roster | 27 | 0 | 27 | no Stage 5b failure; source coverage limited to slice |

These are temporary visual tracks, not counts of physical players. There is no real roster or identity ground truth, so no recognition accuracy, IDF1, MOTA, or identity persistence accuracy is claimed. Processing time for the no-roster Stage 5b association is negligible (no model inference); the recovered broadcast Stage 5 run used existing OCR and completed with artifacts, but a durable per-stage wall-clock manifest was not produced by the pre-existing Stage 5 runner.

## 4. Roster and persistence validation

No real team roster associated with the three videos was found. A clearly labelled controlled fixture was added at `tests/fixtures/stage5b_synthetic_roster.json`; it is not a match roster and is never used by real-video evaluation.

Controlled integration against `sample_match` yielded one **synthetic** confirmed assignment: Stage 5 track `192` with its existing multi-frame confident `TEAM_A #1` evidence was assigned `synthetic-team-a-1`. Summary: 164 tracks considered, 1 confirmed, 87 uncertain, 76 unknown. This demonstrates the roster/jersey path only; it does not identify a real player.

Automated coverage verifies no-roster handling, multi-frame jersey association, simultaneous-track exclusion, appearance-only non-assignment, availability/substitution bounds, and cut-aware suppression of ReID/motion continuity. A declared camera cut disables normal continuity bridging; a strong independent jersey observation can still identify a fragment. Unknown/invisible jersey observations remain neutral and cannot revoke prior evidence by themselves.

## 5. Integration status

| Contract | Status |
|---|---|
| Stage 4 `track_id` preservation | verified: Stage 5b emits a sidecar mapping only |
| Existing Stage 5 compatibility | verified: untouched canonical files consumed read-only |
| Disabled/no-roster behavior | verified on all three videos: explicit unknowns |
| Downstream safety | verified by design: no shared Stage 6 interface changed; consumers do not receive roster IDs unless explicitly updated later |
| Camera-cut handling | verified in focused test; optional `camera_cut_frames` disables continuity/ReID bridge |
| Appearance evidence | supporting only; cannot assign a player by itself |

## 6. Bugs discovered and fixes

1. **Artifact discovery defect:** evaluator hard-coded `sample_match` paths. Fixed to resolve canonical per-video paths and the recovered broadcast slice.
2. **Combined tracker artifact incompatibility:** broadcast combined JSONL uses frame wrappers and has a few inner ball records without repeated frame fields/list-form boxes. Fixed in the new recovery adapter only.

No calibration, detection, tracker, ball, OCR, or identity-fusion scoring algorithm was modified as part of recovery.

## 7. Regression results

Executed: `tests/test_stage5b_identity.py tests/test_identity.py tests/test_tracking.py -q` → **63 passed**. The new fixture test accounts for the increase from 62. The real-video runs are output-generation checks, not ground-truth evaluations.

## 8. Remaining limitations and next priority

- Obtain a match-verified roster, substitutions, and identity annotations before enabling real player IDs.
- Recover/run full canonical Stage 4/5 artifacts for the complete broadcast video; do not generalize the 189-frame recovered slice.
- Add a reviewed Stage 6 opt-in reader for `identity_assignments.json` only after a versioned downstream contract is approved.
- Persist run timing, source hashes, and model/environment provenance in the Stage 5 runner for future reproducibility.

## 9. Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\recover_stage5_inputs.py `
  --source outputs\validation\combined_best_pipeline\broadcast_replay_test\tracks.jsonl `
  --output-dir outputs\validation\stage5b_full_20261016\broadcast_replay_test\upstream_recovery_v4
.\.venv\Scripts\python.exe scripts\run_stage5b_evaluation.py --run-id stage5b_full_20261016
.\.venv\Scripts\pytest.exe tests\test_stage5b_identity.py tests\test_identity.py tests\test_tracking.py -q
```
