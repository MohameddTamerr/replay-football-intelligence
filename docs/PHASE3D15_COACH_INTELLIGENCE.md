# RE:PLAY — Phase 3D 1.5 Coach Intelligence Foundation

## Delivered experience

The existing developer validation workspace is preserved. Two additional surfaces now sit on top of the same engine-neutral game-state JSON:

- **Immersive Training** hides source video, tracker IDs, coordinates, trajectories, inspector panels, and debugging controls. It retains first-person free scanning, a compact transport bar, a quality-warning entry point, and a reduced Pause & Decide panel.
- **Coach Mode** provides scenario and tracker selection, player-specific heatmaps, a movement timeline, scanning-session review, coach-authored contribution tags, and a direct handoff into an immersive training exercise.

## Heatmap definitions

All figures cover only the 9.96-second reconstructed clip. They are not full-match summaries.

### Position occupancy

Each supported player sample contributes one count to a 21×14 metric-pitch grid. Observed samples use green fills. Inferred samples use amber outlines. Missing, rejected, non-finite, and off-pitch samples contribute no cell value.

### Movement intensity

Intensity is the Euclidean distance in metres between consecutive supported samples. A segment is included only when its timestamp separation is at most 1.5 nominal frame intervals. Missing gaps therefore break the path rather than creating a long synthetic movement segment. Segments involving an inferred endpoint remain separately identified.

### Observed ball proximity

A sample is eligible only when both the player and ball are directly observed. Eligible player locations within 10 metres of the ball increment the proximity grid. This is spatial proximity—not verified possession, a touch, or an on-ball contribution.

### Coverage

Coach Mode displays observed, inferred, and missing sample counts plus the duration represented by consecutive supported movement segments. Tracker IDs retain `tracker_identity` provenance and are not roster-verified identities.

## Coach-to-player workflow

1. Open **Coach Mode** and select the scenario and tracker identity.
2. Inspect occupancy, intensity, or observed ball-proximity evidence.
3. Click a supported point on the movement timeline or trajectory map.
4. Select **Train from selected moment**.
5. RE:PLAY preserves the scenario, focal tracker, decision timestamp, and reconstruction warnings.
6. The immersive view opens two seconds before the selected timestamp with Free Scanning Training and an armed pause.
7. Press **Play**. Playback freezes exactly at the selected moment and presents the reduced decision interaction.

Automatic camera assistance is disabled in this training path.

## Scanning review

Coach Mode accepts `replay.scanning-session.v1`. The chart displays user-controlled camera yaw and derived left/right or backward-scan events where available. It reports decision time and response data when the session contains a decision. These are camera-orientation measurements, not eye fixation, visual attention, or proof that an object was noticed. Historical scanning remains UNKNOWN for the current footage.

## Contribution-analysis foundation

`replay.coach-contribution-tag.v1` supports:

- positive contribution;
- negative contribution;
- neutral action;
- low involvement;
- missed tactical opportunity.

Every record requires a coach note and stores the scenario, tracker identity, timestamp, tactical role, coach instruction, match context, evidence references, author, and provenance. `automatic_score` is always null. The interface does not infer passivity from low observed movement and does not create tactical assessments automatically.

## Mixed Reality compatibility

The player-analysis, training-launch, coach-tag, and scanning-session contracts contain no Three.js objects. Orientation input provenance currently uses `DESKTOP_MOUSE`; reserved future sources identify OpenXR headset orientation and MR spatial anchors without pretending those integrations exist. World positions remain metric pitch coordinates, allowing a future runtime to add physical boundaries, spatial anchors, headset transforms, and simulated agents without rewriting the source game state.

## Reproduction

```powershell
node scripts\export_coach_analysis.mjs `
  --scenario viewer\tactical-3d\public\data\sample_match_10s.json `
  --entity-id track:8 `
  --output outputs\validation\phase3d15\coach_analysis_track8.json

cd viewer\tactical-3d
npm test
npm run build
npm run dev -- --port 4173
```

Viewer URLs:

- Coach Mode: `http://127.0.0.1:4173/?coach=1&player=track%3A8&t=4.8`
- Immersive Training: `http://127.0.0.1:4173/?immersive=1&player=track%3A8&t=3`

## Validation boundaries

- Coordinate mapping uses the scenario definition: pitch `(x,y,z)` maps to Three.js `(x,z,-y)` and to the Coach canvas with `x` left-to-right and positive pitch `y` upward.
- Missing player samples are excluded from grids and break movement paths.
- Observed and inferred samples remain visually and numerically separate.
- Selecting a movement sample preserves its exact scenario timestamp for the training pause.
- Existing developer validation, gaze modes, video synchronization, and scenario variants remain available after exiting the new modes.
- No production CV defaults were changed.

