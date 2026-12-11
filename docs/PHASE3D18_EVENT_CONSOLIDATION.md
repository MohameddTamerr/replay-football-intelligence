# RE:PLAY Phase 3D 1.8 — Intelligent Event Consolidation and Longer Match Analysis

## Outcome

Phase 3D 1.8 adds a conservative consolidation layer above the Phase 1.7 geometric proposals, a documented evidence-ranking rubric, before/after context windows, a balanced unlabeled review queue, a validated 29.96-second scenario, and a consolidated Coach Mode timeline.

No production detection, tracking, calibration, ball-tracking, or tactical-scoring defaults were changed. The system still does not infer possession from proximity, assign tactical polarity, or produce player ratings.

## Baseline consolidation results

All 47 Phase 1.7 candidates were inspected by the consolidation engine.

| Measure | Before | After |
|---|---:|---:|
| Geometric proposals/events | 47 | 46 |
| Redundant source proposals | — | 1 |
| Consolidated multi-proposal situations | — | 1 |
| Strong geometric evidence | — | 17 |
| Medium geometric evidence | — | 24 |
| Limited geometric evidence | — | 2 |
| Insufficient evidence | — | 3 |

The one merge joins two `DEFENSIVE_PROXIMITY_PATTERN` proposals for `track:32` at 7.6 s and 8.8 s into a 7.2–9.2 s situation. Both proposals name the same nearby tracker, remain in one shot, and have compatible focal-player geometry. Both original candidate IDs remain in provenance.

Only 2.13% of Phase 1.7 proposals were removed from the review surface. This modest reduction is expected because Phase 1.7 already applied a per-player/category cooldown that suppressed 65 triggers. The consolidation policy intentionally prefers duplicate review burden over accidentally merging distinct actions.

Independent review has not established whether the merge preserved a genuinely continuous football situation. False-merge rate is therefore unavailable.

## Consolidation policy

Candidates can merge only when all supported checks pass:

1. Same tracker identity and candidate category.
2. Adjacent proposal gap no greater than 1,600 ms.
3. No camera-cut boundary in either context window.
4. Same relevant player when the pattern names an opponent, teammate, or nearest tracker.
5. Focal-player displacement no greater than 6 m between representative samples.
6. For ball-dependent categories, observed ball displacement no greater than 8 m.

A changed opponent, teammate, ball context, shot, category, player, or spatial context prevents merging. The audit records merge and non-merge reasons. Original candidates are never deleted from the consolidated artifact.

## Evidence ranking

Evidence rank measures only whether geometry is well supported. It does not measure tactical importance, correctness, contribution, or match impact.

Six equally weighted diagnostics are used:

- at least 80% directly observed focal-player coverage;
- at least 70% continuous observed focal-player coverage;
- at least 60% observed ball coverage for ball-dependent categories;
- at least 95% reliable calibration coverage;
- supported temporal steps without greater-than-15 m/s discontinuities;
- at least 75% populated category-specific geometric measurements.

The published rubric is:

- **Strong geometric evidence:** 6/6 checks.
- **Medium geometric evidence:** 4–5/6 checks.
- **Limited geometric evidence:** 2–3/6 checks.
- **Insufficient evidence:** 0–1/6, focal observation completeness below 35%, or a context window crossing a camera cut.

Ball-dependent evidence is capped at limited when fewer than 35% of context frames have observed ball positions. This prevents an otherwise complete player trajectory from masking unsupported ball evidence.

## Context windows

Each original proposal receives an 800 ms before/after window containing:

- observed, inferred, and missing focal-player counts;
- focal-player trajectory and continuity diagnostics;
- nearby teammate and opponent-or-unknown tracker IDs and minimum distances;
- descriptive local-space proxies;
- observed, inferred, and missing ball samples;
- ball-to-player distance when available;
- calibration coverage and shot IDs;
- tracker identity provenance.

Missing players remain missing. Inferred samples remain inferred. Local-space measurements are descriptive geometry and are not presented as pass availability or tactical space.

## Human-review sample

The baseline review queue contains 15 events selected deterministically across merged, ball-dependent, movement, strong, limited, and insufficient-evidence strata:

- 7 defensive-proximity patterns;
- 2 potential ball transfers;
- 1 passing-window hypothesis;
- 1 potential ball progression;
- 1 potential ball separation;
- 1 off-ball movement pattern;
- 1 positioning-change pattern;
- 1 supporting-run pattern.

Evidence composition is 9 strong, 2 medium, 2 limited, and 2 insufficient events. Every review record starts blank. No coach decisions were fabricated.

Coach Mode records four judgments separately:

1. whether the geometric event occurred;
2. whether the situation is tactically relevant;
3. whether the available evidence is sufficient;
4. whether the proposed geometric category is correct.

Coach interpretation is a fifth, separate field. A reviewed event becomes training-eligible only when geometric occurrence and evidence sufficiency are explicitly confirmed. Tactical relevance is not automatically equated with occurrence.

## 29.96-second continuous analysis

The complete `sample_match` reconstruction is suitable for this controlled analysis:

- 750 monotonically indexed frames from 0 to 749;
- timestamps from 0 to 29,960 ms at 25 fps;
- matching 30-second source video;
- 40 tracker identities;
- 16,623 observed and 186 inferred entity samples;
- 588 observed and 120 inferred ball frames;
- calibration provenance and homographies;
- one continuous broadcast segment with no detected camera cuts;
- valid engine-neutral schema and exact missing-entity sets.

The previous validator had a hard-coded ten-second expectation. It now accepts an explicit expected duration while retaining ten seconds as its backward-compatible default.

Full-run results:

| Measure | 9.96 seconds | 29.96 seconds |
|---|---:|---:|
| Raw candidates | 47 | 245 |
| Consolidated events | 46 | 207 |
| Redundant proposals | 1 | 38 |
| Multi-proposal consolidated events | 1 | 24 |
| Strong evidence | 17 | 73 |
| Medium evidence | 24 | 125 |
| Limited evidence | 2 | 2 |
| Insufficient evidence | 3 | 7 |

These are direct run counts, not scaled estimates. Candidate rates should not be extrapolated to a full match.

## Two-to-five-minute feasibility

The 190.61-second `broadcast_replay_test.mp4` is long enough, but its available combined reconstruction covers only about 7.56 seconds. The 85.01-second `known_true_replay.mp4` remains below the two-minute minimum and lacks a verified matching engine-neutral scenario. A real 2–5 minute analysis is therefore blocked on continuous CV processing, not on the consolidation layer.

The proposed incremental design uses 30-second chunks with two-second overlaps while preserving global frame IDs and timestamps. Camera cuts close active clusters and reset local calibration/tracking state. Cross-chunk identity associations retain uncertainty. Ball gaps stay `UNKNOWN` or `MISSING`. Invalid calibration spans cannot produce pitch-space evidence. Overlap events are stitched with the same identity, time, spatial, ball, related-player, and cut checks used by the consolidation engine. Frames can be stored as append-only JSONL with compact event indexes so context windows do not require the full match in memory.

## Coach Mode

The event timeline now displays:

- category and time range;
- focal tracker;
- geometric evidence grade;
- relevant tracker IDs;
- observed/inferred/missing ball counts;
- source-proposal count and provenance;
- review state and coach interpretation controls;
- synchronized evidence and training actions.

The 29.96-second scenario is selectable in both Coach Mode and the validation interface. Reviewed, evidence-sufficient events retain the Player Experience → First-Person → Free Scanning → Pause & Decide handoff.

## Reproducible commands

```powershell
.\.venv\Scripts\python.exe scripts\export_3d_scenario.py `
  --game-state outputs\validation\combined_best_pipeline\sample_match\gamestate.jsonl `
  --team-source outputs\sample_match\gamestate\game_state.jsonl `
  --duration-seconds 30 `
  --scenario-id sample-match-real-30s `
  --output outputs\validation\phase3d18\sample_match_30s.json

.\.venv\Scripts\python.exe scripts\validate_3d_scenario.py `
  --scenario outputs\validation\phase3d18\sample_match_30s.json `
  --expected-duration-seconds 30 `
  --output outputs\validation\phase3d18\sample_match_30s_validation.json

node scripts\run_event_consolidation.mjs `
  --scenario viewer\tactical-3d\public\data\sample_match_10s.json `
  --candidates outputs\validation\phase3d17\candidates_sample_match_10s.json `
  --output-dir outputs\validation\phase3d18\baseline_10s

node scripts\run_event_consolidation.mjs `
  --scenario outputs\validation\phase3d18\sample_match_30s.json `
  --output-dir outputs\validation\phase3d18\full_30s

cd viewer\tactical-3d
npm test
npm run build

cd ..\..
.\.venv\Scripts\python.exe -m pytest -q
```

## Validation results

- Repository suite: 756/756 tests passed. The run emitted 450 existing NumPy deprecation warnings and one FFmpeg `moov atom not found` diagnostic.
- Viewer suite: 42/42 tests passed.
- Vite production build: passed. The main JavaScript bundle still triggers Vite's advisory greater-than-500 kB chunk warning.
- Browser verification: the Phase 1.8 dashboard loaded at `http://127.0.0.1:4173/?coach=1&player=track%3A8&t=4.8`; both scenario lengths loaded, the four independent review judgments were present, and the coach-to-training handoff retained `track:8` and the 4.8-second decision context. Training began at 2.8 seconds to preserve the two-second lead-in.
- Browser console: zero errors and zero warnings during the verified flow.

No browser review decision was saved during verification. Review-derived metrics remain unavailable until a human supplies genuine labels.

## Final questions

1. **How many of the 47 candidates were redundant?** One under the conservative supported rule.
2. **How many consolidated events remain?** 46.
3. **Which have sufficient geometric evidence?** 41 events rank strong or medium; their IDs and diagnostics are in `baseline_10s/consolidated_events.json`. Five rank limited or insufficient.
4. **How many events were independently reviewed?** Zero. A balanced 15-event queue is prepared.
5. **Did consolidation remove valid distinct events?** Unknown without independent review. The single merge is fully auditable and the false-merge rate is unavailable.
6. **Can 29.96 seconds be analyzed?** Yes. Schema, timestamps, frame IDs, source mapping, calibration, tracking, ball states, and cut metadata passed the controlled checks.
7. **What prevents 2–5 minutes?** No source currently has both the requested duration and a continuous matching engine-neutral CV reconstruction.
8. **Largest evidence risks?** Unverified tracker identity, inferred/missing ball periods, experimental calibration, unknown tactical roles and instructions, no possession truth, and no independent tactical-event labels.
9. **Can reviewed events still launch training?** Yes; eligibility requires explicit occurrence and evidence-sufficiency confirmation, and timestamp/player context is preserved.
10. **What must improve before full-match analysis?** Continuous multi-minute reconstruction, cut-aware calibration and identity continuity, trustworthy ball uncertainty, scalable chunk storage/stitching, and genuine stratified event labels.

## Deliverables

- Consolidation and ranking: `viewer/tactical-3d/src/eventConsolidation.js`
- Automated tests: `viewer/tactical-3d/tests/eventConsolidation.test.mjs`
- Runner: `scripts/run_event_consolidation.mjs`
- Baseline artifacts: `outputs/validation/phase3d18/baseline_10s/`
- Full 29.96-second artifacts: `outputs/validation/phase3d18/full_30s/`
- Review evaluation: `outputs/validation/phase3d18/review_evaluation.json`
- Longer-processing design: `outputs/validation/phase3d18/longer_processing_feasibility.json`
- Automated and browser validation summary: `outputs/validation/phase3d18/validation_summary.json`
