# RE:PLAY — Phase 3D 1.3 First-Person Player Experience

## Delivered experience

The existing synchronized Video-to-3D viewer now supports three explicit camera modes:

- **Tactical View** — top-down reconstruction view.
- **Third-Person View** — smooth camera following the selected tracker.
- **First-Person View** — camera anchored at the selected tracker’s reconstructed pitch position and configurable eye height.

The Player Experience panel adds focal-player selection, eye-height control, a configurable decision timestamp, scenario-quality warnings, passing targets, pitch-direction options, response-time recording, and downloadable decision records.

Production detection, tracking, calibration, and their defaults were not modified.

## First-person camera semantics

The camera position is derived from the selected entity’s current scenario sample:

```text
world position = [pitch x, configured eye height, -pitch y]
```

The default eye height is 1.72 m and the UI supports 1.45–2.05 m. Initial horizontal orientation uses current velocity when it is available; it is only a convenient starting direction. Mouse drag then controls horizontal and vertical head rotation independently.

This is **not reconstructed historical gaze or head pose**. The interface states this explicitly.

The selected avatar’s body and head are hidden from its own first-person render to prevent camera clipping. Other reconstructed entities and the ball remain visible according to their existing states. If the focal tracker is missing, the camera freezes at the last supported position and shows a warning instead of interpolating or teleporting to a fabricated location.

## Pause & Decide

1. Select a reconstructed tracker identity.
2. Set the decision timestamp.
3. Select **Arm pause**, then play the scenario.
4. Playback pauses exactly when the scenario clock crosses that timestamp.
5. Choose an available same-team reconstructed sample or a pitch direction.

Each decision record contains:

- scenario and source timestamps;
- source frame ID;
- focal tracker identity;
- target tracker or pitch-direction vector;
- response time;
- current ball state;
- reconstruction warnings;
- `correctness: null` and an explicit no-scoring reason.

Records are stored locally in the browser and can be downloaded as engine-neutral JSON. They never modify the scenario or tracking observations.

## Scenario-quality checks

The training panel evaluates the current frame for:

- focal tracker availability and coverage;
- known identity or movement anomaly records;
- ball observed, inferred, missing, or unknown state;
- nearby reconstructed-player availability;
- calibration presence and independent-validation boundary;
- experimental reconstruction status.

The status remains **EXPERIMENTAL**. A present homography is not described as spatial ground truth, and no scenario is marked training-grade.

## Missing and uncertain data

- Player samples are rendered only under the existing observed/inferred and maximum-gap rules.
- Missing focal samples freeze the first-person camera.
- Missing teammates are not shown as passing targets.
- Inferred teammates are labelled `inferred` in the target list.
- `UNKNOWN` or missing balls are not rendered at invented positions and produce a quality warning.

## Coach Intelligence compatibility

Raw scenario observations remain separate from user decisions in `src/playerExperience.js`. Decision records contain no automatic tactical score. Future heatmaps, contribution analysis, off-ball analysis, and coach-selected opportunities can consume the same scenario timestamps and tracker keys without altering raw tracking data.

## Controls

| Action | Control |
|---|---|
| Select focal tracker | Entity selector or Player Experience focal-player selector |
| Enter first person | **First-Person View** or **Player Experience** |
| Look horizontally/vertically | Drag inside the 3D view |
| Adjust eye height | Player Experience eye-height slider |
| Configure decision moment | Decision timestamp slider |
| Pause automatically | **Arm pause**, then **Play** |
| Choose pass | Teammate target button or click a teammate avatar while paused |
| Choose direction | Direction buttons |
| Resume | **Play** |
| Export actions | **Download decisions** |

## Reproducible launch

```powershell
cd viewer\tactical-3d
npm install
npm run dev -- --port 4173
```

Open:

```text
http://127.0.0.1:4173/?experience=1&camera=first&player=track%3A2&t=4.8
```

## Validation

```powershell
cd viewer\tactical-3d
npm test
npm run build

cd ..\..
.\.venv\Scripts\python.exe -m pytest -q
```

Browser verification covered:

- focal-player selection and synchronized selectors;
- first-person entry at configurable eye height;
- horizontal and vertical mouse look;
- timestamp-exact pause at 5.000 s / frame 125;
- observed and inferred passing-target labels;
- response-time and unscored-action recording;
- local-record clearing;
- tactical, third-person, and first-person mode availability;
- no browser console warnings or errors.

## Limitations

- Tracker identity is not necessarily roster or physical-player identity.
- Initial facing direction is velocity-derived, not historical gaze.
- Reconstructed pitch coordinates inherit calibration error.
- Ball height is not independently reconstructed.
- Teammate classification comes from current experimental team labels.
- Available targets are spatial options, not tactical recommendations.
- No automatic decision correctness or player-performance scoring is implemented.
