# Phase 3D 1.3 — First-Person Visual Repair

## Outcome

The first-person view now opens on a useful reconstructed scene instead of an empty dark grid. It shows the pitch, markings, goals, nearby reconstructed players, team kits, identity labels, and the ball when its state is supported. The view remains experimental: the camera location is reconstructed, while head direction is explicitly approximate and user-controlled.

No production detection, tracking, or calibration code or defaults were changed.

## Root causes found

1. **Mirrored initial yaw.** Pitch coordinates are mapped to Three.js as `(x, height, -y)`, but the initial yaw used `atan2(vx, -vy)`. This reversed pitch depth. A player near a touchline could start by looking away from the field.
2. **Poor default focal tracker.** The first non-referee tracker was selected even when it was missing or close to the pitch boundary. The default is now ranked at the target time by local/global coverage, nearby reconstructed entities, and boundary margin.
3. **Low scene legibility.** The original dark background, narrow 48° field of view, dark turf, and cylinder avatars made valid geometry difficult to see from eye height.
4. **No reset path.** Mouse look could leave the view facing away from play with no deterministic way back.
5. **Misleading ball height.** A `z_m` field was rendered as airborne height even when the export declared `ground_plane_assumption: true`. Ground-plane projections are now shown on the ground unless height is explicitly verified.
6. **Incomplete focal-body hiding.** Only two pieces of the focal avatar were hidden in first-person mode. All focal avatar body parts are now hidden so they cannot occlude the eye camera.

## Changes

- Corrected the pitch-to-world yaw calculation.
- Added a ball-aware approximate initial direction, with an in-pitch velocity check and an explicit pitch-centre fallback.
- Added stable focal-player recommendation without changing or merging tracker identities.
- Added a 64° first-person field of view, brighter turf/lighting, a daylight background, and pitch goals.
- Replaced cylinders with lightweight humanoids using team-coloured shirts, shorts, head, arms, and legs.
- Added velocity-oriented avatar facing and small visual walking motion. Tracking positions are unchanged.
- Added **Reset view**. It restores the approximate direction but never claims to reconstruct gaze.
- Added visible ball-state HUD text. Observed and inferred states are distinct; unsupported states remain hidden.
- If the focal sample is initially missing, the viewer shows an explicitly labelled overview rather than fabricating a camera position. If tracking drops after a supported sample, it holds the last supported camera position.
- Preserved synchronized playback, scrubbing, player selection, free look, Pause & Decide, unscored decision records, diagnostics, scenario variants, and engine-neutral scenario data.

## Browser validation matrix

| Case | Time/frame | Result |
|---|---:|---|
| Recommended interior focal (`track:8`) | 4.800 s / 120 | Multiple players, pitch, markings, team kits, and ball visible |
| Touchline focal (`track:2`) | 4.800 s / 120 | Initial direction points into play rather than off-pitch |
| Halfway-area focal (`track:12`) | 5.000 s / 125 | Stable first-person scene with nearby avatars |
| Missing focal (`track:2`) | 0.000 s / 0 | Blocking warning and overview; no focal position fabricated |
| Inferred ball | 2.040 s / 51 | HUD and visual styling identify `INFERRED`; not presented as observed |
| Pause & Decide | 5.000 s / 125 | Exact freeze, same-team pass targets, and direction controls visible |

Browser console check reported no errors or warnings. Screenshots are under `outputs/validation/phase3d13_visual_repair/screenshots/`.

## Reproduce

```powershell
cd viewer\tactical-3d
npm install
npm test
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```

Open the recommended case:

```text
http://127.0.0.1:4173/?experience=1&camera=first&t=4.8
```

Repeatable diagnostic URLs can specify `player`, `t`, and `pause-decision=1`, for example:

```text
http://127.0.0.1:4173/?experience=1&camera=first&player=track%3A2&t=4.8
http://127.0.0.1:4173/?experience=1&camera=first&player=track%3A8&t=5.0&pause-decision=1
```

## Evidence boundaries and remaining limitations

- Tracker keys are not verified physical-player identities.
- Homography presence is not independent calibration accuracy.
- Initial heading is a viewing aid derived from supported ball position, velocity, or pitch-centre fallback; it is not head pose or gaze.
- Avatar animation is illustrative and does not reconstruct biomechanics.
- The original sample has incomplete player coverage and known movement/identity anomalies.
- Ground-plane ball projection does not establish ball height.
- This phase improves usability and debugging, not reconstruction accuracy. The experience is not yet suitable for validated VR training.
