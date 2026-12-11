# RE:PLAY — Stage 5b Intelligent Player Identity Engine

## 1. Architecture

Stage 5b is an optional identity-fusion layer located at `replay/identity/stage5b.py`. It runs after Stage 5 and emits a new `identity_assignments.json`; it never alters Stage 4 `track_id`, Stage 5 `track_attributes.json`, detection, tracking, ball tracking, or calibration artifacts.

```text
Stage 4 tracklets + Stage 5 team/OCR attributes + optional roster
  + optional cached OSNet track embeddings + optional calibration confidence
  -> compatibility gates -> evidence scoring -> temporal conflict check
  -> Stage 5b assignments (roster player_id | null, state, evidence trace)
```

## 2. Reused and new components

Reused: Stage 4 tracklet spans, Stage 5 team labels and multi-frame jersey consensus, and the OSNet embedding contract (`ReIDFeatureExtractor`) when embeddings are supplied by a caller. Stage 5b does not call OCR per frame and does not add a model. It reuses pitch/calibration only through an optional confidence value; role/pitch context is disabled below the configured `0.60` confidence gate.

New: `RosterPlayer`, `IdentityFusionConfig`, `Stage5BIdentityEngine`, its isolated evaluator script, and focused tests. Roster JSON is either a list of players or `{ "players": [...] }`. Each player requires `player_id`, `name`, `jersey_number`, `team_id`; optional `primary_position`, availability status and frame interval support substitutions.

## 3. Identity association policy

Hard rejects: unavailable player, outside availability interval, known team mismatch, and a confident conflicting jersey. Positive evidence uses a multi-frame confident exact jersey match (weight 5), plus supporting ReID and short temporal-continuity evidence (1 each). Role is a 0.25 weak tie-breaker only with sufficient calibration confidence. Missing evidence is neutral.

Scores are interpretable rules, **not probabilities**. States are:

- `CONFIRMED`: compatible roster/team plus multi-frame confident jersey match and score ≥ 5.
- `PROBABLE`: compatible evidence score ≥ 3 without the confirmation policy.
- `UNCERTAIN`: compatible but insufficient evidence; `player_id` remains null.
- `UNKNOWN`: no roster, no compatible roster entry, or a global conflict; `player_id` remains null.

Only one roster identity can be assigned to overlapping track intervals. A later fragment can receive ReID/temporal support only after a prior non-overlapping fragment has already been associated with the same roster identity. `camera_cut_frames` explicitly disables that normal-motion/ReID bridge across a cut (a confident jersey can still independently identify a later fragment). Appearance alone is therefore never a confirmed—or even assigned—identity.

## 4. Input/output contract and integration

Inputs are `track_attributes.json` from Stage 5 and `tracklets.json` from Stage 4. Optional inputs are a roster, `{track_id: numpy embedding}` mapping, and aggregate calibration confidence. Output fields per track: `track_id`, nullable `player_id`, `identity_state`, non-probabilistic `evidence_score`, evidence tags, team, frame interval, candidate count and reason. Downstream consumers must prefer this new artifact only if identity inference is enabled and the state meets their own policy; existing Stage 6 behavior remains unchanged.

## 5. Modified paths

- `replay/identity/stage5b.py`
- `replay/identity/__init__.py`
- `tests/test_stage5b_identity.py`
- `scripts/run_stage5b_evaluation.py`
- `docs/STAGE_5B_IMPLEMENTATION_REPORT.md`
- `docs/STAGE_CHANGELOG.md`

## 6. Tests and evaluation

Focused synthetic tests cover no-roster handling, confirmed jersey/roster linkage, concurrent-track mutual exclusion, appearance-only non-assignment, substitution availability, and cut-aware ReID suppression. Regression command result: `tests/test_stage5b_identity.py tests/test_identity.py tests/test_tracking.py -q` → **62 passed**.

Three-video output root: `outputs/validation/stage5b_audit_20261016/`.

| Video | Result | Interpretation |
|---|---|---|
| `data/test/sample_match.mp4` | `COMPLETED_NO_ROSTER`; 164 considered, 164 unknown | Stage 5b preserved non-invention when no roster is supplied. |
| `data/test/known_true_replay.mp4` | `BLOCKED_MISSING_STAGE4_STAGE5_ARTIFACTS` | No matching upstream artifacts were available. |
| `data/test/broadcast_replay_test.mp4` | `BLOCKED_MISSING_STAGE4_STAGE5_ARTIFACTS` | No matching upstream artifacts were available. |

This is not recognition-accuracy validation: the repository has no player identity annotations or real rosters. No IDF1, MOTA, OCR accuracy, or player-recognition accuracy is claimed. Runtime for the no-roster sample artifact was under one second; it performs no model inference.

## 7. Reproduction

```powershell
.\.venv\Scripts\pytest.exe tests\test_stage5b_identity.py tests\test_identity.py tests\test_tracking.py -q
.\.venv\Scripts\python.exe scripts\run_stage5b_evaluation.py --run-id stage5b_audit_20261016
```

For roster inference, construct roster rows with Stage 5 team labels (`TEAM_A`/`TEAM_B`) and call `Stage5BIdentityEngine.run_to_directory(...)` with the exact Stage 4/5 artifacts. Store real roster data outside version control unless explicitly authorized.

## 8. Remaining limitations and next work

Stage 5b does not infer substitutions from disappearance, does not manufacture a full roster, and does not yet load per-track embedding summaries or calibrated per-frame pitch trajectories itself. A production integration should add a stage-local adapter that derives stable track embeddings from existing ReID caches and aggregates calibration confidence/pitch-motion diagnostics, then validate it against annotated matches and official substitution feeds. Add a downstream Stage 6 opt-in reader only after a versioned identity contract is approved.
