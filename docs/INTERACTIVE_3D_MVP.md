# RE:PLAY Interactive 3D Tactical Replay MVP

## What is implemented

The MVP loads an engine-neutral JSON scenario and renders a regulation 105 × 68 m pitch with Three.js. It supports real-time playback, pause, timeline scrubbing, 0.25×–2× speed, orbit/free camera, top-down tactical view, player selection, a follow camera, position/velocity inspection, two team colors, neutral officials, ball playback, and file-based loading of other compatible scenarios.

The renderer contains no match-specific coordinates or identities. The bundled scenario is data loaded from `public/data/sample_match_10s.json`; future broadcast, fixed-camera, or Unity consumers can use the same schema.

## Real scenario provenance

The scenario uses frames 0–249 from `outputs/validation/combined_best_pipeline/sample_match/gamestate.jsonl`, a real-video-derived repaired game-state export. Existing team classifications are joined by source track ID from `outputs/sample_match/gamestate/game_state.jsonl`.

It contains 250 frames over 9.96 seconds, 28 tracker identities, 5,474 observed entity samples, 54 explicitly inferred samples, 365 rejected off-pitch/invalid source samples, 204 observed ball frames, and 14 inferred ball frames.

These are reconstructed CV outputs, not ground truth. Tracker IDs such as `P003` are track identities, not verified roster identities. The field dimensions are the canonical 105 × 68 m assumption and are not source-verified.

## Coordinate mapping

The portable data remains in RE:PLAY coordinates:

- X: pitch length, −52.5 m to +52.5 m.
- Y: pitch width, −34 m to +34 m.
- Z: height above turf.

Three.js uses `world.x = pitch.x`, `world.y = pitch.z`, and `world.z = -pitch.y`. This preserves a right-handed Y-up rendering space without changing the engine-neutral payload. Unity can apply its own explicit axis adapter.

## Missing data and interpolation

Observed and upstream inferred samples remain distinct. Invalid and off-pitch projections are rejected rather than clamped. Each frame lists absent scenario identities in `missing_entity_ids`.

The viewer linearly interpolates only when both bracketing samples are observed and no more than 120 ms apart. Inferred samples are shown translucently only at their own sample time and are never interpolation endpoints. Missing positions remain missing. Velocity is computed only from nearby observed samples.

## Launch

```powershell
.\.venv\Scripts\python.exe scripts\export_3d_scenario.py

cd viewer\tactical-3d
npm install
npm run dev -- --port 4173
```

Open `http://127.0.0.1:4173/`.

Production build:

```powershell
cd viewer\tactical-3d
npm run build
npm run preview -- --port 4173
```

Validation:

```powershell
.\.venv\Scripts\python.exe scripts\validate_3d_scenario.py
.\.venv\Scripts\python.exe -m pytest tests\test_scenario_adapter.py -q
.\.venv\Scripts\python.exe -m pytest -q
```

## Architecture

- `replay/scenario/schema.py`: strict portable scenario contract.
- `replay/scenario/adapter.py`: GameState-to-scenario adapter, team join, observation states, missing handling, and observed-only velocity calculation.
- `scripts/export_3d_scenario.py`: reproducible exporter.
- `viewer/tactical-3d/`: data-driven Three.js application.
- `scripts/validate_3d_scenario.py`: artifact-level consistency checks.

No production calibration, tracking, or game-state generation code was modified.
