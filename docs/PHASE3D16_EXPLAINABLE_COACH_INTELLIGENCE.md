# RE:PLAY Phase 3D 1.6 — Explainable Coach Intelligence

## Scope

Phase 3D 1.6 extends Coach Mode with evidence-linked contribution events. It does not change production detection, tracking, calibration, or identity logic. The demonstration remains a 9.96-second reconstructed clip and cannot support a full-match performance rating.

## Contribution event contract

`replay.player-contribution-event.v1` is engine-neutral and stores:

- scenario, source-frame, and source-time linkage;
- focal tracker identity and its unverified-roster provenance;
- an immutable observed-evidence snapshot;
- a separate coach-authored tactical interpretation;
- evidence quality and explicit limitation codes;
- role, instruction, formation, and match-phase context;
- coach assessment and review state;
- an optional alternative movement marked `COACH_HYPOTHESIS_NOT_RECONSTRUCTED_GROUND_TRUTH`;
- no automatic score or player rating.

Events begin as `DRAFT`. A coach can set `VALIDATED`, `REJECTED`, or `NEEDS_MORE_EVIDENCE`. A directional label cannot be validated when the focal evidence is insufficient. `INSUFFICIENT_EVIDENCE` events must use the `UNCERTAIN` label.

## Observations versus interpretation

The evidence snapshot records the matched frame, focal position/state, original image box where available, calibration status, ball state, geometric ball distance, and nearby teammate/opponent geometry. These are measurements from the scenario export.

The following remain interpretations and are never generated automatically:

- successful or unsuccessful contribution;
- supporting or defensive movement;
- off-ball value;
- missed tactical opportunity;
- pass availability, pressure, marking, possession, or optimal movement.

The interface visibly separates these layers. Hypothetical movement is a coach-authored training idea, not reconstructed ground truth.

## Supported involvement measures

The player analysis window exposes:

- observed and inferred-supported sample coverage;
- missing samples;
- observed distance over consecutive observed samples;
- distance involving inferred-supported samples as a separate value;
- occupied heatmap cells;
- observed player/ball pair count;
- observed ball-proximity samples.

Missing positions break movement segments and do not become zero movement. Ball proximity is not possession. Low observed movement is not a performance judgment.

## Coach workflow

1. Open Coach Mode and select a scenario, tracker identity, and moment.
2. Inspect the synchronized movement, scanning, and evidence panels.
3. Add a tactical category, contribution label, description, and available role context.
4. Optionally describe an alternative movement; it remains explicitly hypothetical.
5. Save the event as a draft.
6. Validate, reject, or request more evidence through explicit coach review.
7. Open the exact source moment in synchronized video/3D validation, or send a reviewed event into first-person Free Scanning and Pause & Decide.

The contribution timeline filters coach-authored events by positive, negative, neutral, or uncertain label. It never fills gaps with inferred events and does not calculate an aggregate rating.

## Training and future MR compatibility

Training handoff uses `replay.training-launch-context.v1`, preserving scenario ID, focal tracker, timestamp, quality warnings, free-scanning mode, and orientation-input provenance. The event and launch contracts are renderer-independent and can later be consumed by browser, VR, OpenXR, MR anchors, or physical-tracking adapters. No MR hardware integration is implemented in this phase.

## Reproducible commands

```powershell
cd viewer\tactical-3d
npm test
npm run build
npm run dev -- --port 4173
```

Open:

`http://127.0.0.1:4173/?coach=1&player=track%3A8&t=4.8`

Run the complete Python regression suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Export the evidence-only analysis for a selected player and moment:

```powershell
node scripts\export_contribution_evidence.mjs `
  --scenario viewer\tactical-3d\public\data\sample_match_10s.json `
  --player track:8 --time-ms 4800 `
  --output outputs\validation\phase3d16\contribution_evidence_track8_4800ms.json
```

The export intentionally contains an empty `contribution_events` array. Tactical labels must come from a real coach review and are never fabricated by the exporter.

## Validation boundaries

- Tracker IDs are not verified roster identities.
- Pitch dimensions are canonical assumptions and calibration is not independently verified ground truth.
- Unknown or inferred ball states cannot establish possession or involvement.
- Historical gaze remains UNKNOWN without supported head-orientation evidence.
- Coach validation establishes a human-reviewed training label, not objective tactical truth.
- No full-match rating, passive-player label, or automatic good/bad judgment is produced.
