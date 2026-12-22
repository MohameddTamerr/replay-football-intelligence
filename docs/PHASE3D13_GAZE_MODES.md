# Phase 3D 1.3 — First-Person Head Orientation and Intelligent Gaze

## Outcome

The first-person viewer now has three explicit orientation modes: **Free Look**, **Assisted Look**, and **Approx. Heading**. All modes keep the camera at the selected tracker's reconstructed eye position. The latter two are labelled simulated camera behavior and are not presented as recovered historical head pose or gaze.

No production detection, tracking, calibration, identity, or game-state export behavior was changed.

## Investigation

Before this change, first-person orientation was initialized once from a supported ball position, player velocity, or pitch-centre fallback. After initialization, focal-player movement updated only the camera position. `headYaw` and `headPitch` changed only through mouse input or Reset View. Consequently, match context could move outside the frustum while the camera continued looking in its old direction.

The coordinate conversion is correct: pitch `(x, y)` maps to Three.js `(x, height, -y)`, and yaw zero looks along world `-Z` / pitch `+y`. The loss of relevant action was not another coordinate sign error; it was the absence of a temporal orientation policy.

## Modes

### Free Look

- Default mode, including the normal default for Pause & Decide.
- Player movement changes the eye position but never overwrites manual yaw or pitch.
- Reset View returns to an explicitly approximate initial direction.

### Assisted Look

- Optional and visibly labelled `SIMULATED`.
- An observed ball receives full target weight.
- An inferred ball receives 0.28 target weight and is blended with nearby reconstructed-player context.
- `UNKNOWN`, `MISSING`, and rejected ball states receive zero ball weight.
- When the ball is unsupported, nearby reconstructed players may supply a contextual direction; the HUD reports `nearby player context`, never a ball target.
- The camera is not locked to the ball. It uses a dead zone, limited angular velocity, context blending, and target-source hysteresis.

### Approx. Heading

- Optional and visibly labelled `SIMULATED`.
- Uses velocity only between 0.65 and 10 m/s and only if an eight-metre projection remains on the pitch.
- When motion is insufficient or implausible, it may use observed play context or preserve the prior stable heading.
- Movement direction is explicitly not equated with gaze.

## Comfort and override behavior

Configuration lives in `DEFAULT_GAZE_CONFIG`:

- Assisted maximum yaw speed: 32°/s
- Approximate-heading maximum yaw speed: 24°/s
- Dead zone: 5°
- Target-source hysteresis: 650 ms
- Manual override: 4 seconds after mouse release

Angles use wrap-safe shortest-path stepping. Camera orientation uses quaternion slerp after angular-rate limiting. A manual drag always takes priority, immediately displays `MANUAL OVERRIDE`, pauses automation, and then allows a gradual resume after the cooldown. Reset View clears the override and returns to an approximate supported orientation.

## Training integrity

- The HUD and mode selector explicitly distinguish manual, assisted, and approximate-heading behavior.
- Simulated modes do not alter tracking data or game-state JSON.
- Pause & Decide remains unscored and defaults to Free Look unless assistance was deliberately selected.
- Assistance is not a tactical recommendation and does not identify the correct decision.
- No claim is made that the modes reproduce the original player's head or eye movement.

## Validation on the real 10-second scenario

| Check | Evidence | Result |
|---|---|---|
| Eye camera follows focal position | Existing pose mapping plus live playback | Pass |
| Assisted response to observed ball | Frame 156 HUD source: `observed ball context` | Pass |
| Reduced inferred-ball reliance | Unit test verifies 0.28 weighting | Pass |
| Missing/unknown ball | Frame 35 HUD source: `nearby player context`; ball shown as missing | Pass |
| Bounded wrap-safe rotation | Unit test crosses ±π with rate cap | Pass |
| Manual priority | Live drag displayed `MANUAL OVERRIDE`; automatic source resumed after four seconds | Pass |
| No fabricated focal position | Existing missing-player overview policy preserved | Pass |
| Pause & Decide | Exact 5.000 s freeze in Free Look with pass targets | Pass |
| Browser runtime | No console errors or warnings after final reload | Pass |

Thirteen focused Node tests and the full Python repository suite pass. The production Vite build also succeeds.

## Reproduce

```powershell
cd viewer\tactical-3d
npm test
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```

Mode URLs:

```text
http://127.0.0.1:4173/?experience=1&camera=first&t=4.8&gaze=free
http://127.0.0.1:4173/?experience=1&camera=first&t=4.8&gaze=assisted
http://127.0.0.1:4173/?experience=1&camera=first&t=4.8&gaze=heading
```

Browser demonstration and screenshots are under `outputs/validation/phase3d13_gaze/browser_demo/`.

## Remaining limitations

- No head-pose, gaze, pose-estimation, or independently verified orientation labels exist for this scenario.
- Ball and nearby-player context inherit tracking and calibration uncertainty.
- Approximate heading cannot distinguish running direction from torso or head direction.
- The current assistance policy is a transparent simulation heuristic and requires user studies before comfort or training-effectiveness claims.
- Smooth camera behavior is not evidence of correct reconstruction.
