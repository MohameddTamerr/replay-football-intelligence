# RE:PLAY Phase 3D 1.7 — Automatic Tactical Event Candidate Discovery

## Outcome

Phase 3D 1.7 adds an experimental, engine-neutral candidate detector and an evidence-linked Coach Mode review queue. The system proactively surfaces measurable spatial and temporal patterns. It does **not** declare possession, verified football actions, player identity, tactical correctness, or player ratings.

The existing 3D viewer, heatmaps, video synchronization, first-person training, Free Scanning, and Pause & Decide flows remain available. Production detection, tracking, calibration, and their defaults were not changed.

## Evidence and claim boundary

Automatic output uses `replay.tactical-event-candidate.v1`. Every proposal stores:

- tracker identity and its provenance;
- scenario timestamp, source timestamp, source frame, and video mapping;
- a candidate category and plain-language geometric pattern;
- the measurements which triggered the proposal;
- evidence grade and explicit limitations;
- `tactical_polarity: UNASSESSED`, `automatic_score: null`, and `is_verified_action: false`;
- an initial review state of `PROPOSED`.

Ball-dependent proposals require directly observed ball samples at both ends of the analysis window. Inferred or missing ball samples do not create ball reception, transfer, progression, separation, or passing-window proposals. Ball proximity is never converted to possession.

The detector currently supports these proposal categories:

| Candidate | Measured pattern | Not established |
|---|---|---|
| Potential ball reception | Ball-player distance enters a near window | Reception or possession |
| Potential ball transfer | Ball displacement plus a change in nearest tracker | Pass, sender, receiver, or intent |
| Potential ball progression | Material pitch-plane ball displacement | Attacking progression or possession |
| Supporting run pattern | Off-ball movement reduces distance to the observed ball | Tactical purpose or positive value |
| Positioning change pattern | Player displacement in a bounded time window | Role compliance or contribution |
| Defensive proximity pattern | Opposing trackers enter a close spatial window | Defensive pressure or success |
| Off-ball movement pattern | Movement outside the immediate ball area | Tactical benefit or involvement quality |
| Passing-window hypothesis | Near-ball tracker plus a spatially separated teammate | Possession, passing lane, or missed opportunity |
| Potential ball separation | Ball-player distance leaves a near window | Ball loss, error, or intent |

## Coach review workflow

Coach Mode contains a filterable candidate timeline and queue. A coach can:

1. Inspect the synchronized moment and measured evidence.
2. Accept, reject, or correct the geometric category.
3. Add a review note or tactical interpretation.
4. Load the proposal into the existing coach-authored annotation form.
5. Open an accepted or corrected proposal in Player Experience → First-Person → Free Scanning → Pause & Decide.

Review records use `replay.tactical-event-candidate-review.v1` and retain an immutable prediction snapshot. They are stored separately from predictions under the browser key `replay-tactical-candidate-reviews-v1`. Accepting a proposal makes it eligible as a training discussion point; it does not turn it into independent ground truth. Coach-authored contribution events can link back through `source_candidate_id`.

## Actual 9.96-second run

The checked-in run uses the real reconstructed scenario `sample-match-real-10s` (250 frames, 0–9,960 ms):

| Result | Count |
|---|---:|
| Total candidates | 47 |
| Medium evidence | 27 |
| Limited evidence | 20 |
| Insufficient evidence | 0 |
| Suppressed by per-player/category cooldown | 65 |
| Windows rejected for missing focal observations | 25 |

Category counts are descriptive, not accuracy statistics: 25 defensive-proximity patterns, 9 off-ball movement patterns, 3 potential transfers, 3 passing-window hypotheses, 3 supporting-run patterns, 2 positioning changes, 1 ball progression, and 1 ball separation. No potential reception crossed the configured thresholds in this clip. The absence of that proposal does not establish that no reception occurred.

The proposals are saved in `outputs/validation/phase3d17/candidates_sample_match_10s.json`. The human-review file intentionally begins empty at `outputs/validation/phase3d17/review_decisions.json`; no decisions were fabricated.

## Evaluation status

No independently reviewed tactical-event reference set exists for this scenario. Therefore candidate precision, recall, and temporal-localization error are all reported as `UNAVAILABLE` in `outputs/validation/phase3d17/evaluation.json`.

The evaluation utility will calculate subset metrics only for labels explicitly marked `independently_reviewed: true`, matching by player, geometric category, and a declared temporal tolerance. Such results apply only to that reviewed subset and must not be extrapolated to match-level player performance.

Existing action-spotting predictions, possession estimates, tactical snapshots, and mistake assessments were inspected as contextual artifacts but were not treated as independent ground truth.

## Longer-segment feasibility

The repository does not yet contain a continuous 2–5 minute source with a verified, matching engine-neutral reconstruction:

- `sample_match.mp4` has a complete 750-frame reconstruction, but lasts only 30 seconds.
- `known_true_replay.mp4` lasts about 85 seconds and has tracking artifacts, but still falls below two minutes and lacks a verified matching engine-neutral game-state export for this viewer.
- `broadcast_replay_test.mp4` lasts about 190.6 seconds, but the available combined-pipeline output covers only about 7.56 seconds.

The next controlled step is a full 29.96-second run on `sample_match`, followed by a separately versioned 120-second broadcast reconstruction with camera-cut boundaries, timestamp continuity, identity provenance, and explicit ball uncertainty. See `outputs/validation/phase3d17/longer_segment_feasibility.json`.

## Reproducible commands

From the repository root:

```powershell
node scripts/run_event_candidate_discovery.mjs
cd viewer\tactical-3d
npm test
npm run build
npm run dev -- --port 4173
```

Open:

```text
http://127.0.0.1:4173/?coach=1&player=track%3A8&t=4.8
```

Optional independently reviewed references can be supplied without changing detector output:

```powershell
node scripts/run_event_candidate_discovery.mjs `
  --scenario viewer\tactical-3d\public\data\sample_match_10s.json `
  --output outputs\validation\phase3d17\candidates_review_run.json `
  --evaluation outputs\validation\phase3d17\evaluation_review_run.json `
  --references path\to\independently_reviewed_events.json
```

## Files

- Detector: `viewer/tactical-3d/src/eventCandidateDiscovery.js`
- Coach review UI: `viewer/tactical-3d/src/main.js`, `viewer/tactical-3d/index.html`, `viewer/tactical-3d/src/coach.css`
- Detector tests: `viewer/tactical-3d/tests/eventCandidateDiscovery.test.mjs`
- Reproducible runner: `scripts/run_event_candidate_discovery.mjs`
- Experimental outputs: `outputs/validation/phase3d17/`

## Known limitations

- Tracker IDs are not verified physical or roster identities.
- Calibration and ball detections are experimental and have no independent tactical-event ground truth.
- Attack direction, tactical role, formation, coach instructions, possession, and intent are not reliably known.
- A close opponent is not necessarily applying pressure.
- A geometrically available teammate is not necessarily a viable pass and cannot establish a missed opportunity.
- A 9.96-second clip cannot support full-match contribution or involvement conclusions.
- Review decisions in browser local storage remain local until explicitly exported or incorporated into a versioned review artifact.

These limitations are why the implementation surfaces evidence for human interpretation rather than inventing automatic positive, negative, neutral, or low-impact judgments.
